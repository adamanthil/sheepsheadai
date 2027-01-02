"""Acceptance for perceiver-recall-v3 (Sheepshead_3.0_Plan_202612 section
13.7, checks 1-3): rename the fail suits throughout a game and the network
does the same thing under the new names.

Each game is played twice in lockstep, as dealt and with every hand and
the blind renamed, the renamed game taking the renamed action. At every
decision the policy (by renamed action), the limited critic's value, the
auxiliary heads, the oracle's value and the state carried in (its suit
rows permuted) must agree to 1e-5. Memory is carried through the whole
game, trick ends included, in both partner modes, in leasters, alone
hands and under calls, under all six namings, on an untrained network and
after a few training steps.
"""

import copy
import random
from dataclasses import dataclass
from typing import Callable

import pytest
import torch
import torch.nn as nn

from sheepshead.agent.architectures.encoders import SuitSymmetricEncoder
from sheepshead.agent.encoder import FAIL_SUITS, TransformerCardReasoning
from sheepshead.agent.observation import (
    observation_for,
    observe_trick_end,
    oracle_observation_for,
)
from sheepshead.agent.ppo import PPOAgent
from sheepshead.game import (
    ACTION_IDS,
    ACTIONS,
    PARTNER_BY_CALLED_ACE,
    PARTNER_BY_JD,
    TRUMP,
    Game,
    turns,
)
from sheepshead.tests.game_test_utils import make_game
from sheepshead.tests.ppo_test_helpers import play_episodes
from sheepshead.tests.seeding import seed_all
from sheepshead.tests.suit_renaming_helpers import (
    FAIL_SUIT_RENAMINGS,
    Renaming,
    rename_action,
    rename_card,
)

V3 = "perceiver-recall-v3"
TOLERANCE = 1e-5
GENERAL = 256  # the general state's width; the suit rows follow


def _agent() -> PPOAgent:
    seed_all(0)
    return PPOAgent(len(ACTIONS), arch=V3, critic_mode="oracle", oracle_aux_heads=True)


_TRAINED: list[PPOAgent] = []


def _trained_agent() -> PPOAgent:
    """v3 after a few real PPO updates, oracle included (built once)."""
    if not _TRAINED:
        agent = _agent()
        for round_ in range(3):
            play_episodes(agent, 6, collect_oracle=True, seed0=100 + 10 * round_)
            agent.update(epochs=1, batch_size=8)
        _TRAINED.append(agent)
    return _TRAINED[0]


# --- games -------------------------------------------------------------------

Chooser = Callable[[Game, object, set, random.Random], int]


def _named(valid, *names):
    """The first of ``names`` that is legal, else None."""
    for name in names:
        if ACTION_IDS.get(name) in valid:
            return ACTION_IDS[name]
    return None


def _random(game, player, valid, rng):
    return rng.choice(sorted(valid))


def _leaster(game, player, valid, rng):
    return _named(valid, "PASS") or _random(game, player, valid, rng)


def _call(game, player, valid, rng):
    calls = [a for a in sorted(valid) if ACTIONS[a - 1].startswith("CALL ")]
    plain = [a for a in calls if not ACTIONS[a - 1].endswith(" UNDER")]
    if plain:
        return rng.choice(plain)
    return _named(valid, "PICK") or _random(game, player, valid, rng)


def _alone(game, player, valid, rng):
    return _named(valid, "PICK", "ALONE") or _random(game, player, valid, rng)


def _under(game, player, valid, rng):
    calls = [a for a in sorted(valid) if ACTIONS[a - 1].endswith(" UNDER")]
    if calls and ACTIONS[calls[0] - 1].startswith("CALL"):
        return calls[0]
    return _named(valid, "PICK") or _random(game, player, valid, rng)


def _void_picker_deal(mode):
    """A deal whose first bidder, picking, holds trump and two clubs only:
    the aces of spades and hearts are callable only as under calls."""
    first = next(turns(Game(seed=0)))[0].position
    special = ["QC", "QS", "QH", "QD", "JC", "JS"]
    blind = ["AC", "10C"]
    rest = [c for c in TRUMP + _FAIL if c not in special + blind]
    hands = [rest[6 * i : 6 * i + 6] for i in range(4)]
    hands.insert(first - 1, special)
    return make_game(hands, blind, partner_selection_mode=mode)


_FAIL = [rank + suit for suit in FAIL_SUITS for rank in ("A", "10", "K", "9", "8", "7")]


def _renamed(game: Game, renaming: Renaming) -> Game:
    """``game`` before anyone acts, its fail suits renamed in every hand,
    the blind and the deck; everything else is the same."""
    twin = copy.deepcopy(game)
    for player in twin.players:
        player.hand = [rename_card(c, renaming) for c in player.hand]
        player.initial_hand = [rename_card(c, renaming) for c in player.initial_hand]
    twin.blind = [rename_card(c, renaming) for c in twin.blind]
    twin.deck = [rename_card(c, renaming) for c in twin.deck]
    return twin


@dataclass
class Scenario:
    name: str
    deal: Callable[[], Game]
    chooser: Chooser


SCENARIOS = [
    Scenario(
        "called ace",
        lambda: Game(seed=3, partner_selection_mode=PARTNER_BY_CALLED_ACE),
        _call,
    ),
    Scenario(
        "called ace 2",
        lambda: Game(seed=8, partner_selection_mode=PARTNER_BY_CALLED_ACE),
        _random,
    ),
    Scenario(
        "jack of diamonds",
        lambda: Game(seed=4, partner_selection_mode=PARTNER_BY_JD),
        _random,
    ),
    Scenario(
        "leaster",
        lambda: Game(seed=5, partner_selection_mode=PARTNER_BY_CALLED_ACE),
        _leaster,
    ),
    Scenario(
        "alone",
        lambda: Game(seed=6, partner_selection_mode=PARTNER_BY_CALLED_ACE),
        _alone,
    ),
    Scenario("under call", lambda: _void_picker_deal(PARTNER_BY_CALLED_ACE), _under),
]


# --- reads -------------------------------------------------------------------


@dataclass
class Read:
    probs: torch.Tensor  # by action id - 1
    value: float
    aux: torch.Tensor  # win, return, secret partner, 5 points, trump probes
    state: torch.Tensor  # carried in: general then the suit rows
    oracle: float


def _read(agent: PPOAgent, player, valid) -> Read:
    pid = player.position
    state_in = agent.get_recurrent_memory(pid, device=torch.device("cpu")).clone()
    obs = observation_for(player, agent)
    with torch.no_grad():
        probs, _, enc = agent.get_action_probs_logits_and_encoder_out(
            obs, valid, player_id=pid
        )
        value = float(agent.critic(enc).item())
        win, ret, secret, points = agent.critic.aux_predictions(enc)
        probe = agent.aux_probe(enc)
        assert probe is not None and agent.oracle_critic is not None
        oracle = agent.oracle_critic.forward_sequences(
            [[oracle_observation_for(player, agent)]]
        )
    aux = torch.cat(
        [
            torch.tensor([win, ret, secret, *points]),
            probe["seen_trump"],
            probe["unseen_higher"].view(1),
            probe["points"],
        ]
    )
    return Read(probs[0], value, aux, state_in, float(oracle.item()))


def _action_table(renaming: Renaming) -> torch.Tensor:
    """[i] = the renamed action id - 1 of action id i + 1."""
    return torch.tensor(
        [rename_action(a, renaming) - 1 for a in range(1, len(ACTIONS) + 1)]
    )


def _suit_rows(state: torch.Tensor) -> torch.Tensor:
    return state[GENERAL:].view(len(FAIL_SUITS), -1)


def _deviation(a: Read, b: Read, renaming: Renaming) -> float:
    """The largest disagreement between a read and its renamed twin's."""
    to_new = [FAIL_SUITS.index(renaming[s]) for s in FAIL_SUITS]
    rows_a, rows_b = _suit_rows(a.state), _suit_rows(b.state)
    return max(
        float((a.probs - b.probs[_action_table(renaming)]).abs().max()),
        abs(a.value - b.value),
        float((a.aux - b.aux).abs().max()),
        float((a.state[:GENERAL] - b.state[:GENERAL]).abs().max()),
        float((rows_a - rows_b[to_new]).abs().max()),
        abs(a.oracle - b.oracle),
    )


def _play_pair(agent: PPOAgent, scenario: Scenario, renaming: Renaming):
    """Play the scenario and its renamed twin in lockstep; returns the
    largest deviation over every decision and the decisions' actions."""
    game = scenario.deal()
    twin = _renamed(game, renaming)
    twin_agent = copy.deepcopy(agent)
    agent.reset_recurrent_state()
    twin_agent.reset_recurrent_state()
    rng = random.Random(scenario.name)
    worst, actions = 0.0, []
    for (player, valid), (twin_player, twin_valid) in zip(turns(game), turns(twin)):
        assert player.position == twin_player.position
        assert {rename_action(a, renaming) for a in valid} == set(twin_valid)
        worst = max(
            worst,
            _deviation(
                _read(agent, player, valid),
                _read(twin_agent, twin_player, twin_valid),
                renaming,
            ),
        )
        action = scenario.chooser(game, player, valid, rng)
        actions.append(ACTIONS[action - 1])
        assert player.act(action)
        assert twin_player.act(rename_action(action, renaming))
        observe_trick_end(game, agent)
        observe_trick_end(twin, twin_agent)
    assert game.is_done() and twin.is_done()
    for seat in range(1, 6):
        to_new = [FAIL_SUITS.index(renaming[s]) for s in FAIL_SUITS]
        mine = agent.get_recurrent_memory(seat, device=torch.device("cpu"))
        theirs = twin_agent.get_recurrent_memory(seat, device=torch.device("cpu"))
        worst = max(
            worst,
            float((mine[:GENERAL] - theirs[:GENERAL]).abs().max()),
            float((_suit_rows(mine) - _suit_rows(theirs)[to_new]).abs().max()),
        )
    return worst, actions


# --- the scenarios cover what they say ---------------------------------------


def test_the_scenarios_reach_every_kind_of_hand():
    agent = _agent()
    seen = {}
    for scenario in SCENARIOS:
        _, actions = _play_pair(agent, scenario, FAIL_SUIT_RENAMINGS[0])
        seen[scenario.name] = actions
    assert any(a.startswith("CALL ") for a in seen["called ace"])
    assert (
        "JD PARTNER" in seen["jack of diamonds"] or "ALONE" in seen["jack of diamonds"]
    )
    assert "PICK" not in seen["leaster"]
    assert "ALONE" in seen["alone"]
    assert any(
        a.startswith("CALL ") and a.endswith(" UNDER") for a in seen["under call"]
    )
    assert "PLAY UNDER" in seen["under call"]


# --- check 1: exact renaming on whole games ----------------------------------


@pytest.mark.parametrize(
    "renaming", FAIL_SUIT_RENAMINGS, ids=lambda r: "".join(r.values())
)
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_renaming_the_suits_renames_everything_untrained(scenario, renaming):
    worst, _ = _play_pair(_agent(), scenario, renaming)
    assert worst <= TOLERANCE


@pytest.mark.slow
@pytest.mark.parametrize(
    "renaming", FAIL_SUIT_RENAMINGS, ids=lambda r: "".join(r.values())
)
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_renaming_the_suits_renames_everything_after_training(scenario, renaming):
    worst, _ = _play_pair(_trained_agent(), scenario, renaming)
    assert worst <= TOLERANCE


@pytest.mark.slow
def test_training_moved_the_network():
    """The trained check reads a network that training has moved, its new
    weights included."""
    fresh, trained = _agent(), _trained_agent()
    start = dict(fresh.encoder.named_parameters())
    moved = {
        name
        for name, p in trained.encoder.named_parameters()
        if not torch.equal(p, start[name])
    }
    assert {
        "card.rows.weight",
        "card_reasoner.group_bias",
        "suit_gru.weight_ih",
    } <= moved
    assert any(
        not torch.equal(p, q)
        for p, q in zip(
            trained.oracle_critic.parameters(), fresh.oracle_critic.parameters()
        )
    )


# --- check 2: the check can fail ---------------------------------------------


class _GroupEmbedding(nn.Module):
    """Adds a learned vector per group number to every token before the
    transformer: the one thing the network must never do."""

    def __init__(self, reasoner: TransformerCardReasoning, d_token: int):
        super().__init__()
        self.inner = reasoner
        self.by_group = nn.Embedding(len(FAIL_SUITS) + 1, d_token)

    def forward(self, tokens, mask, groups=None):
        assert groups is not None
        return self.inner(tokens + self.by_group(groups + 1), mask, groups)


class _SuitRowScale(nn.Module):
    """Scales each suit's memory row by its own learned number on the way in:
    a weight indexed by the suit."""

    def __init__(self, proj: nn.Linear):
        super().__init__()
        self.inner = proj
        self.scale = nn.Parameter(torch.tensor([[0.5], [1.0], [2.0]]))

    def forward(self, rows):
        return self.inner(rows * self.scale)


def _leaky(kind: str) -> PPOAgent:
    agent = _agent()
    encoder = agent.encoder
    assert isinstance(encoder, SuitSymmetricEncoder)
    torch.manual_seed(1)
    if kind == "group embedded":
        encoder.card_reasoner = _GroupEmbedding(
            encoder.card_reasoner, encoder.d_token_dim
        )
    else:
        encoder.suit_in_proj = _SuitRowScale(encoder.suit_in_proj)
    return agent


@pytest.mark.parametrize("kind", ["group embedded", "suit-indexed weight"])
def test_a_network_that_sees_a_suit_number_fails_the_check(kind):
    scenario, renaming = SCENARIOS[0], FAIL_SUIT_RENAMINGS[3]
    worst, _ = _play_pair(_leaky(kind), scenario, renaming)
    assert worst > 1e-3


# --- check 3: two suits alike in every respect -------------------------------


def _picker_at_call(fail):
    game = Game(partner_selection_mode=PARTNER_BY_CALLED_ACE, seed=5)
    picker = game.players[0]
    picker.act(ACTION_IDS["PICK"])
    picker.hand = ["QC", "QS", "JD", "9D", "8D"] + list(fail)
    return picker


@pytest.mark.parametrize(
    "trained",
    [False, pytest.param(True, marks=pytest.mark.slow)],
    ids=["untrained", "trained"],
)
def test_two_suits_alike_get_equal_probability(trained):
    """Clubs and spades hold the same ranks and nothing has been played: the
    calls of their aces, and the buries and plays of their cards, are
    equally likely, and hearts, which holds a 10, is not."""
    agent = _trained_agent() if trained else _agent()
    picker = _picker_at_call(["7C", "7S", "10H"])
    everything = set(range(1, len(ACTIONS) + 1))
    agent.reset_recurrent_state()
    with torch.no_grad():
        _, logits = agent.get_action_probs_with_logits(
            observation_for(picker, agent), everything, player_id=1
        )
    at_call = dict(zip(ACTIONS, logits[0].tolist()))
    # Alike: equal to float rounding (about 1e-7). Unlike: 4e-4 or more,
    # even untrained.
    assert at_call["CALL AC"] == pytest.approx(at_call["CALL AS"], abs=1e-6)
    assert abs(at_call["CALL AC"] - at_call["CALL AH"]) > 1e-4
    for clubs, spades in (("BURY 7C", "BURY 7S"), ("PLAY 7C", "PLAY 7S")):
        assert at_call[clubs] == pytest.approx(at_call[spades], abs=1e-6)
