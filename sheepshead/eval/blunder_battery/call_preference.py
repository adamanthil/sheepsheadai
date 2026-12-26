"""Which suit a picker calls, and whether the suit's name decides it.

The rules treat clubs, spades and hearts alike and every other card is
trump, so renaming the fail suits of a deal gives an equivalent deal. Each
hand is read under all six renamings, and two things come out:

- LOW SUIT: with a lone 7, 8 or 9 in one callable suit and a lone 10 or
  King in the other, calling the low card's suit frees the point card to be
  buried and scores more (Suit_Bias_202612 section 3). The share that calls
  it should rise toward 100%; a policy that ignores its holding gives 50%.
- SUIT ORDER: over the six renamings each suit name holds each holding
  equally often, so the share calling one name over another is exactly 50%
  for a policy without a favorite, whatever it thinks of the holdings.

Shares are of the two calls alone, so how often the policy goes alone does
not enter. A share is None when the deployed sampler never calls.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass

import numpy as np
import torch

from sheepshead.agent.sampling import DeploySampling
from sheepshead.agent.traced_game import run_inference_step, set_seed
from sheepshead.eval.blunder_battery.game_walk import cached_agent, map_chunks
from sheepshead.game import (
    ACTION_IDS,
    PARTNER_BY_CALLED_ACE,
    TRUMP_SET,
    Game,
    get_callable_cards,
    get_card_suit,
)

SUITS: tuple[str, ...] = ("C", "S", "H")
RENAMINGS: tuple[dict[str, str], ...] = tuple(
    dict(zip(SUITS, names)) for names in itertools.permutations(SUITS)
)
LOW_RANKS = frozenset({"7", "8", "9"})
POINT_RANKS = frozenset({"10", "K"})
MIN_TRUMP = 4  # a hand worth picking
FIRST_SEED = 40_000_000  # clear of the node sets' deals

# The deployed call sampler (models/manifest.json, 1.1).
CALL_SAMPLER = DeploySampling(temperature={"partner": 0.5}, band=1.0)


@dataclass(frozen=True)
class CallHand:
    """A picker's hand with two callable suits, one card in each."""

    seed: int
    seat: int
    low_suit: str
    point_suit: str


@dataclass(frozen=True)
class CallRead:
    hands: int
    # Shares under the deployed sampler, from 0 to 1.
    low_suit: float
    low_suit_error: float
    # (first, second) -> share calling the first name over the second.
    suit_order: dict[str, float]


def lone_holdings(cards: list[str]) -> tuple[str, str] | None:
    """(low suit, point suit) when the eight cards leave exactly two suits
    to call, a lone 7, 8 or 9 in one and a lone 10 or King in the other."""
    held = {}
    for card in get_callable_cards(cards):
        if card not in ("AC", "AS", "AH"):
            return None
        suit = get_card_suit(card)
        held[suit] = [
            c[:-1] for c in cards if c not in TRUMP_SET and get_card_suit(c) == suit
        ]
    low = [s for s, ranks in held.items() if len(ranks) == 1 and ranks[0] in LOW_RANKS]
    point = [
        s for s, ranks in held.items() if len(ranks) == 1 and ranks[0] in POINT_RANKS
    ]
    if len(held) != 2 or len(low) != 1 or len(point) != 1:
        return None
    return low[0], point[0]


@functools.cache
def call_hands(count: int) -> tuple[CallHand, ...]:
    """The first ``count`` such hands from FIRST_SEED on."""
    hands: list[CallHand] = []
    seed = FIRST_SEED
    while len(hands) < count:
        seed += 1
        seat = seed % 5 + 1
        game = Game(partner_selection_mode=PARTNER_BY_CALLED_ACE, seed=seed)
        cards = game.players[seat - 1].hand + game.blind
        if sum(c in TRUMP_SET for c in cards) < MIN_TRUMP:
            continue
        lone = lone_holdings(cards)
        if lone:
            hands.append(CallHand(seed, seat, *lone))
    return tuple(hands)


def _rename(card: str, names: dict[str, str]) -> str:
    return card if card in TRUMP_SET else card[:-1] + names[card[-1]]


def _low_share(probe: str, hand: CallHand, names: dict[str, str]) -> float | None:
    """The deployed share calling the low suit in one renaming of the hand."""
    agent = cached_agent(probe)
    device = torch.device("cpu")
    set_seed(hand.seed)
    game = Game(partner_selection_mode=PARTNER_BY_CALLED_ACE, seed=hand.seed)
    game.last_passed = hand.seat - 1
    game.blind = [_rename(c, names) for c in game.blind]
    picker = game.players[hand.seat - 1]
    picker.hand = [_rename(c, names) for c in picker.hand]
    agent.reset_recurrent_state()
    run_inference_step(agent, picker, device)
    picker.act(ACTION_IDS["PICK"])
    step = run_inference_step(agent, picker, device)
    log_probs = torch.log(step.action_probs[0].clamp(min=1e-30)).numpy()
    deployed = CALL_SAMPLER.distribution(log_probs, sorted(step.valid_actions))
    low, point = (
        float(deployed[ACTION_IDS[f"CALL A{names[suit]}"] - 1])
        for suit in (hand.low_suit, hand.point_suit)
    )
    return low / (low + point) if low + point > 0 else None


def _read_chunk(jobs: list[tuple[str, CallHand]]) -> list[list[float | None]]:
    with torch.no_grad():
        return [[_low_share(p, hand, n) for n in RENAMINGS] for p, hand in jobs]


def summarize(
    hands: tuple[CallHand, ...], shares: list[list[float | None]]
) -> CallRead:
    """Both reads from each hand's low-suit share under each renaming."""
    # A hand that never calls in some renaming would unbalance the names.
    kept = [
        (hand, called)
        for hand, row in zip(hands, shares)
        if len(called := [p for p in row if p is not None]) == len(RENAMINGS)
    ]
    rows = np.array([called for _, called in kept])
    per_hand = rows.mean(axis=1)
    order: dict[str, list[float]] = {}
    for hand, row in kept:
        for names, share in zip(RENAMINGS, row):
            low, point = names[hand.low_suit], names[hand.point_suit]
            for first, second, p in ((low, point, share), (point, low, 1 - share)):
                if SUITS.index(first) > SUITS.index(second):
                    order.setdefault(f"{first} over {second}", []).append(p)
    return CallRead(
        hands=len(kept),
        low_suit=float(per_hand.mean()),
        low_suit_error=float(per_hand.std(ddof=1) / len(kept) ** 0.5),
        suit_order={pair: float(np.mean(ps)) for pair, ps in sorted(order.items())},
    )


def read_calls(probe: str, count: int, workers: int) -> CallRead:
    hands = call_hands(count)
    return summarize(
        hands, map_chunks(_read_chunk, [(probe, h) for h in hands], workers)
    )
