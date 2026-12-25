"""The search's hidden worlds: deals of the cards the observer cannot see,
replayed to its decision and weighted by how well they explain the hand.

A world's weight is the probability, under the policies that played the hand,
of the public actions taken in it: bids at full strength, plays at
``play_weight_exponent``. The observer's own hand is the same in every world,
so its actions cancel out. Weighting by plays follows Rebstock, Solinas, Buro &
Sturtevant, "Policy Based Inference in Trick-Taking Card Games," 2019.

The weight starts at ``exp(-log_q)``, one over the chance of the draws that
dealt the world (``Determinizer``), so that before any action is weighed
every deal consistent with the record counts the same.
"""

from __future__ import annotations

import math
import warnings
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import torch

from sheepshead.game import ACTION_IDS, DECK_IDS, Game
from sheepshead.search.decisions import is_play_action
from sheepshead.search.determinizer import Deal, Determinizer, NoConsistentDeal
from sheepshead.search.oracle_streams import OracleStreams
from sheepshead.search.seat_models import SeatModels


class World(NamedTuple):
    """One hidden world, at the observer's decision."""

    game: Game
    memory: dict[int, torch.Tensor]  # each seat's recurrent memory
    log_weight: float
    oracle_stream: list  # what the observer saw on the way (``OracleStreams``)


class Step(NamedTuple):
    """One action of the replayed hand. ``action_id`` is None for the picker's
    hidden discards, which differ between worlds."""

    seat: int
    action_id: int | None


def hand_steps(game: Game, public: list[tuple[int, int]]) -> list[Step]:
    """The hand up to the live decision: the bids, the picker's discards so far,
    then the plays."""
    plays = next(
        (i for i, (_, action) in enumerate(public) if is_play_action(action)),
        len(public),
    )
    discards = len(game.bury) + (game.under_card is not None)
    steps = [Step(seat, action) for seat, action in public]
    return steps[:plays] + [Step(game.picker, None)] * discards + steps[plays:]


class PolicyDiscards:
    """The picker's hidden discards in one sampled world, drawn from the policy
    among those the public record allows (``Determinizer.discard_options``).

    Only the discards that fit the record can be drawn, so the world's weight
    gains the policy's probability of drawing one of them. It loses their
    number, because the determinizer deals the picker an eight in proportion
    to how many discards fit it. Each draw owes its share of both."""

    def __init__(self, options: list[tuple[int, ...]], draws: list[float]):
        self._options = options  # action ids, in the order they are taken
        self._draws = draws  # one uniform per discard
        self._taken = 0

    def draw(self, probs) -> tuple[int, float]:
        """The next discard under the policy's ``probs`` (indexed by action id
        - 1), and its share of the world's log-weight."""
        step = self._taken
        allowed = sorted({option[step] for option in self._options})
        mass = [max(float(probs[action_id - 1]), 1e-12) for action_id in allowed]
        point = self._draws[step] * sum(mass)
        action_id = allowed[-1]
        for candidate, share in zip(allowed, mass):
            point -= share
            if point < 0:
                action_id = candidate
                break
        left = [option for option in self._options if option[step] == action_id]
        log_weight = math.log(sum(mass) * len(left) / len(self._options))
        self._options = left
        self._taken += 1
        return action_id, log_weight


@dataclass
class _Batch:
    """Worlds replayed side by side."""

    games: list[Game]
    discards: list[list[int]]  # each world's own, from its deal
    drawn: list[PolicyDiscards] | None  # set when the policy chooses instead
    memory: dict[int, torch.Tensor]  # seat -> (n, state) rows
    log_weights: torch.Tensor
    streams: list[list] = field(default_factory=list)

    def keep(self, rows: list[int]) -> None:
        """Drop every other world."""
        self.games = [self.games[i] for i in rows]
        self.discards = [self.discards[i] for i in rows]
        self.drawn = [self.drawn[i] for i in rows] if self.drawn else None
        self.streams = [self.streams[i] for i in rows]
        self.log_weights = self.log_weights[rows]
        self.memory = {seat: rows_[rows] for seat, rows_ in self.memory.items()}


class WorldBuilder:
    """Builds hidden worlds for one decision. Every world replays the same
    public actions and differs only in hidden cards, so all of them step
    together and each decision is one network call."""

    def __init__(
        self,
        game: Game,
        observer: int,
        public: list[tuple[int, int]],
        models: SeatModels,
        streams: OracleStreams,
        *,
        play_weight_exponent: float = 0.0,
        policy_discards: bool = False,
        max_tries: int = 2000,
    ):
        self._game = game
        self._observer = observer
        self._steps = hand_steps(game, public)
        self._models = models
        self._streams = streams
        self._exponent = play_weight_exponent
        self._determinizer = Determinizer(game, observer, max_tries)
        self._policy_discards = policy_discards and game.picker not in (0, observer)

    def build(self, n_worlds: int, rng) -> list[World]:
        """Up to ``n_worlds`` worlds; fewer if deals do not fit the record."""
        deals = []
        for _ in range(n_worlds):
            try:
                deals.append(self._determinizer.deal(rng))
            except NoConsistentDeal:
                warnings.warn("no deal of the hidden cards fitted the hand")
        if not deals:
            return []
        drawn = None
        if self._policy_discards:
            drawn = [self._policy_discards_of(deal, rng) for deal in deals]
        return self.replay(deals, drawn)

    def replay(
        self, deals: list[Deal], drawn: list[PolicyDiscards] | None = None
    ) -> list[World]:
        """The worlds of ``deals`` at the decision. ``drawn`` leaves the
        picker's discards to the policy."""
        device, size = self._models.device, self._models[self._observer].state_size
        batch = _Batch(
            games=[deal_world(self._game, deal) for deal in deals],
            discards=[_own_discards(deal) for deal in deals],
            drawn=drawn,
            memory={
                seat: torch.zeros((len(deals), size), device=device)
                for seat in range(1, 6)
            },
            log_weights=torch.tensor(
                [-deal["log_q"] for deal in deals],
                dtype=torch.float32,
                device=device,
            ),
            streams=[[] for _ in deals],
        )
        for step in self._steps:
            self._take(batch, step)
            if not batch.games:
                return []
        return [
            World(
                game,
                {seat: rows[i].detach().clone() for seat, rows in batch.memory.items()},
                float(batch.log_weights[i].item()),
                batch.streams[i],
            )
            for i, game in enumerate(batch.games)
        ]

    def _take(self, batch: _Batch, step: Step) -> None:
        """Take one step in every world: encode it, weigh it, act."""
        seat = step.seat
        players = [game.players[seat - 1] for game in batch.games]
        states, encoded = self._models.encode(seat, players, batch.memory[seat])
        batch.memory[seat] = encoded["memory_out"].detach()
        valid = [player.get_valid_action_ids() for player in players]

        def probs():
            return self._models.probs(seat, encoded, states, valid)

        if step.action_id is not None:
            actions = [step.action_id] * len(players)
            exponent = self._exponent if is_play_action(step.action_id) else 1.0
            if exponent > 0:
                taken = probs()[:, step.action_id - 1].clamp_min(1e-8)
                batch.log_weights = batch.log_weights + exponent * torch.log(taken)
        elif batch.drawn is None:
            actions = [own.pop(0) for own in batch.discards]
        else:
            rows = probs().detach().cpu().numpy()
            chosen = [drawn.draw(row) for drawn, row in zip(batch.drawn, rows)]
            actions = [action_id for action_id, _ in chosen]
            shares = batch.log_weights.new_tensor([share for _, share in chosen])
            batch.log_weights = batch.log_weights + shares

        legal = [i for i, action in enumerate(actions) if action in valid[i]]
        if len(legal) < len(actions):
            warnings.warn("a sampled world could not replay the hand")
            batch.keep(legal)
            actions = [actions[i] for i in legal]
        for game, action_id, stream in zip(batch.games, actions, batch.streams):
            if seat == self._observer:
                self._streams.record_decision(stream, game.players[seat - 1])
            game.players[seat - 1].act(action_id)
        self._observe_trick(batch)

    def _observe_trick(self, batch: _Batch) -> None:
        """Every seat sees the trick end, at the same step in every world."""
        if not batch.games or not batch.games[0].was_trick_just_completed:
            return
        for seat in range(1, 6):
            players = [game.players[seat - 1] for game in batch.games]
            batch.memory[seat] = self._models.observe_trick(
                seat, players, batch.memory[seat]
            )
        for game, stream in zip(batch.games, batch.streams):
            self._streams.record_trick(stream, game.players[self._observer - 1])

    def _policy_discards_of(self, deal: Deal, rng) -> PolicyDiscards:
        """Leave this world's discards to the policy: the ones that fit the
        record, and the random numbers that will choose among them."""
        eight = deal["initial_hands"][self._game.picker] + deal["blind"]
        options = [
            _discard_ids(cards, self._game.is_called_under)
            for cards in self._determinizer.discard_options(eight)
        ]
        size = 3 if self._game.is_called_under else 2
        return PolicyDiscards(options, [rng.random() for _ in range(size)])


def _discard_ids(cards, with_under: bool) -> tuple[int, ...]:
    kinds = ("UNDER", "BURY", "BURY")[0 if with_under else 1 :]
    return tuple(ACTION_IDS[f"{kind} {card}"] for kind, card in zip(kinds, cards))


def _own_discards(deal: Deal) -> list[int]:
    under = deal["under_card"]
    cards = ([under] if under else []) + deal["bury"]
    return list(_discard_ids(cards, with_under=bool(under)))


def deal_world(game: Game, deal: Deal) -> Game:
    """A fresh game holding ``deal``, before anyone has acted.

    Its own random numbers are seeded from the deal. A world draws at most
    once, to break a tie for the leaster win; an unseeded ``Game`` would take
    the operating system's randomness, and two runs of one seeded search would
    then disagree.

    Each hand is held in deck order, so worlds that deal a seat the same cards
    give it the same observation and its encoder calls can be shared
    (``SeatModels.encode_rows``). The seed is taken from the hands as dealt,
    so sorting changes no world's draw."""
    hands = [deal["initial_hands"][seat] for seat in range(1, 6)]
    seed = zlib.crc32(repr((hands, deal["blind"])).encode())
    world = Game(partner_selection_mode=game.partner_mode_flag, seed=seed)
    for player, hand in zip(world.players, hands):
        held = sorted(hand, key=DECK_IDS.__getitem__)
        player.hand = held
        player.initial_hand = held[:]
    world.blind = deal["blind"][:]
    return world


def pool_to_target(
    build: Callable[[int], list[World]],
    n_iters: int,
    ess_fraction: float,
    max_worlds: int,
    min_step: int,
) -> list[World]:
    """The worlds a search of ``n_iters`` iterations draws from: one per
    iteration, grown until their effective sample size is ``ess_fraction`` of
    the iterations or ``max_worlds`` have been dealt. Each growth step assumes
    the worlds so far are typical, and is at least ``min_step`` wide."""
    pool = build(n_iters)
    target = ess_fraction * n_iters
    dealt = n_iters
    while pool and dealt < max_worlds:
        ess = pool_ess(pool)
        if ess >= target:
            break
        wanted = math.ceil(dealt * target / ess) - dealt
        step = min(max(wanted, min_step), max_worlds - dealt)
        pool += build(step)
        dealt += step
    return pool


def _relative_weights(pool) -> np.ndarray:
    log_weights = np.array([world.log_weight for world in pool], dtype=np.float64)
    return np.exp(log_weights - log_weights.max())


def pool_probs(pool) -> list[float]:
    """The probability of drawing each world."""
    weights = _relative_weights(pool)
    return (weights / weights.sum()).tolist()


def pool_ess(pool) -> float:
    """Effective sample size of the pool's weights."""
    if not pool:
        return 0.0
    weights = _relative_weights(pool)
    total = weights.sum()
    if total <= 0:
        return 0.0
    return float(total * total / np.square(weights).sum())
