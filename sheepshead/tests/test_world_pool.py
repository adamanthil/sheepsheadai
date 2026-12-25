"""The search's hidden worlds: built as a live game would be, weighted by what
the hand's public actions say, and sized to an effective sample.

Model-free: uses freshly initialized agents and tiny pools."""

from __future__ import annotations

import random
import zlib

import numpy as np
import pytest
import torch

from sheepshead.agent.observation import last_trick_observation_for, observation_for
from sheepshead.agent.ppo import PPOAgent
from sheepshead.game import (
    ACTION_IDS,
    ACTIONS,
    PARTNER_BY_CALLED_ACE,
    PARTNER_BY_JD,
    TRUMP_SET,
    Game,
    turns,
)
from sheepshead.search.decisions import infer_head, is_private_decision
from sheepshead.search.determinizer import Determinizer
from sheepshead.search.ismcts import ISMCTSConfig, ISMCTSTeacher
from sheepshead.search.oracle_streams import OracleStreams
from sheepshead.search.seat_models import SeatModels
from sheepshead.search.world_pool import (
    PolicyDiscards,
    World,
    WorldBuilder,
    deal_world,
    hand_steps,
    pool_ess,
    pool_to_target,
)
from sheepshead.tests.ismcts_test_helpers import drive_to_second_bury, fresh_agent

# Builds real worlds with network encodes (~20 s).
pytestmark = pytest.mark.slow

SEED = 77201


@pytest.fixture(autouse=True)
def _seeded():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def _drive_to(game, rng, want_head, min_public=0, trick_boundary=None):
    """Random legal play until the first ``want_head`` decision; returns
    (observer, public record) or None. ``trick_boundary``: True for a lead
    after the first trick, False for a play mid-trick. For "leaster" every
    seat passes."""
    public = []
    for player, valid in turns(game):
        names = {ACTIONS[action_id - 1] for action_id in valid}
        if want_head == "leaster":
            if game.is_leaster and any(name.startswith("PLAY ") for name in names):
                return player.position, public
        elif not game.is_leaster and infer_head(valid) == want_head:
            boundary = game.cards_played == 0 and game.current_trick > 0
            if len(public) >= min_public and trick_boundary in (None, boundary):
                return player.position, public
        action_id = rng.choice(sorted(valid))
        if want_head == "leaster" and ACTION_IDS["PASS"] in valid:
            action_id = ACTION_IDS["PASS"]
        if not is_private_decision(valid):
            public.append((player.position, action_id))
        player.act(action_id)
    return None


def _nodes(spec, mode, count, **kwargs):
    """The first ``count`` decisions matching ``spec`` in dealt order."""
    found = []
    for seed in range(300):
        game = Game(partner_selection_mode=mode, seed=seed)
        node = _drive_to(game, random.Random(SEED + seed), spec, **kwargs)
        if node is not None:
            found.append((game, *node))
            if len(found) == count:
                return found
    raise AssertionError(f"no {spec} decision found")


def _panel():
    """Decisions of every kind, in both partner modes."""
    nodes = [
        *_nodes("pick", PARTNER_BY_CALLED_ACE, 2),
        *_nodes("pick", PARTNER_BY_JD, 2, min_public=2),
        *_nodes("partner", PARTNER_BY_JD, 2),
        *_nodes("bury", PARTNER_BY_CALLED_ACE, 2),
        *_nodes("play", PARTNER_BY_CALLED_ACE, 3, trick_boundary=False),
        *_nodes("play", PARTNER_BY_JD, 3, trick_boundary=True, min_public=12),
        *_nodes("leaster", PARTNER_BY_CALLED_ACE, 2),
    ]
    for seed in range(300):
        game = Game(partner_selection_mode=PARTNER_BY_JD, seed=seed)
        node = drive_to_second_bury(game)
        if node is not None and len(game.bury) == 1:
            return [*nodes, (game, *node)]
    raise AssertionError("no second-bury decision found")


def _builder(agent, game, observer, public, models=None, **kwargs):
    return WorldBuilder(
        game,
        observer,
        public,
        models or SeatModels(agent, observer),
        OracleStreams(False),
        **kwargs,
    )


def _live_world(models, game, deal, public, observer, exponent, drawn=None):
    """One world, rebuilt the way an agent plays a live game: one decision at a
    time, each seat's own agent keeping its own memory. Returns the finished
    game, the seats' memories and the weight, independently of WorldBuilder."""
    for agent in {models[seat] for seat in range(1, 6)}:
        agent.reset_recurrent_state()
    world = deal_world(game, deal)
    record = list(public)
    under = deal["under_card"]
    own = [f"UNDER {under}"] * bool(under) + [f"BURY {card}" for card in deal["bury"]]
    log_weight = -deal["log_q"]  # one over the chance of the deal
    for player, valid in turns(world):
        hidden = is_private_decision(valid)
        done = len(world.bury) + (world.under_card is not None)
        wanted = len(game.bury) + (game.under_card is not None)
        if not record and player.position == observer and done == wanted:
            break
        agent = models[player.position]
        probs, _ = agent.get_action_probs_with_logits(
            observation_for(player, agent), valid, player_id=player.position
        )
        if hidden and drawn is not None:
            action_id, share = drawn.draw(probs[0])
            log_weight += share
        elif hidden:
            action_id = ACTION_IDS[own.pop(0)]
        else:
            seat, action_id = record.pop(0)
            assert seat == player.position
            strength = exponent if ACTIONS[action_id - 1].startswith("PLAY ") else 1.0
            log_weight += strength * np.log(max(float(probs[0][action_id - 1]), 1e-8))
        player.act(action_id)
        if world.was_trick_just_completed:
            for seat in world.players:
                agent = models[seat.position]
                agent.observe(
                    last_trick_observation_for(seat, agent), player_id=seat.position
                )
    memory = {seat: models[seat]._player_memories.get(seat) for seat in range(1, 6)}
    return world, memory, log_weight


@pytest.mark.parametrize(
    "exponent, policy_discards, grounded",
    [
        (0.0, False, False),
        (0.25, False, False),
        (0.25, True, False),
        (0.25, True, True),
    ],
)
def test_worlds_match_a_live_game(exponent, policy_discards, grounded):
    """Replaying many worlds side by side gives each the hands, weight and
    memory it would have had alone."""
    agent, other = fresh_agent(), fresh_agent()
    rng = random.Random(SEED)
    drawn_worlds = 0
    for game, observer, public in _panel():
        policies = {seat: other for seat in range(1, 6)} if grounded else None
        models = SeatModels(agent, observer, policies)
        builder = _builder(
            agent,
            game,
            observer,
            public,
            models,
            play_weight_exponent=exponent,
            policy_discards=policy_discards,
        )
        deals = [Determinizer(game, observer).deal(rng) for _ in range(4)]
        choosing = policy_discards and game.picker not in (0, observer)
        seeds = [rng.random() for _ in range(3)]

        def discards(deal) -> PolicyDiscards:
            chosen = builder._policy_discards_of(deal, random.Random(1))
            chosen._draws = seeds
            return chosen

        drawn = [discards(deal) for deal in deals] if choosing else None
        worlds = builder.replay(deals, drawn)
        assert len(worlds) == len(deals)
        drawn_worlds += choosing
        for world, deal in zip(worlds, deals):
            lone, memory, log_weight = _live_world(
                models,
                game,
                deal,
                public,
                observer,
                exponent,
                discards(deal) if choosing else None,
            )
            assert world.game.history == lone.history == game.history
            assert world.game.bury == lone.bury
            assert world.game.under_card == lone.under_card
            for ours, theirs in zip(world.game.players, lone.players):
                assert ours.hand == theirs.hand
            assert world.log_weight == pytest.approx(log_weight, abs=1e-2)
            for seat, rows in memory.items():
                expected = (
                    torch.zeros_like(world.memory[seat]) if rows is None else rows
                )
                assert (world.memory[seat] - expected).abs().max() < 1e-2
    assert bool(drawn_worlds) == policy_discards


def test_a_search_leaves_live_memories_alone():
    agent = fresh_agent()
    game, observer, public = _nodes("play", PARTNER_BY_JD, 1, min_public=12)[0]
    player = game.players[observer - 1]
    agent.get_action_probs_with_logits(
        observation_for(player, agent),
        player.get_valid_action_ids(),
        player_id=observer,
    )
    before = {seat: row.clone() for seat, row in agent._player_memories.items()}
    teacher = ISMCTSTeacher(
        agent, ISMCTSConfig(iters=dict.fromkeys(("pick", "partner", "bury", "play"), 8))
    )
    teacher.search(game, observer, public, random.Random(1))
    assert agent._player_memories.keys() == before.keys()
    assert all(torch.equal(agent._player_memories[s], row) for s, row in before.items())


def test_play_weights_scale_only_the_plays():
    """A world's log-weight is its bids' log-likelihood plus the exponent times
    its plays'; before any play the exponent changes nothing."""
    agent = fresh_agent()
    cases = [
        ("partner", *_nodes("partner", PARTNER_BY_CALLED_ACE, 1)[0]),
        ("play", *_nodes("play", PARTNER_BY_JD, 1, trick_boundary=True)[0]),
    ]
    for kind, game, observer, public in cases:
        deals = [Determinizer(game, observer).deal(random.Random(i)) for i in range(4)]
        bids, quarter, full = (
            np.array(
                [
                    world.log_weight
                    for world in _builder(
                        agent, game, observer, public, play_weight_exponent=exponent
                    ).replay(deals)
                ]
            )
            for exponent in (0.0, 0.25, 1.0)
        )
        if kind == "partner":
            np.testing.assert_array_equal(bids, full)
        else:
            assert np.all(full < bids)
            np.testing.assert_allclose(quarter, bids + 0.25 * (full - bids), atol=1e-4)


def test_world_weights_match_plain_rules():
    """Under a policy uniform over the legal actions, a public action's
    probability is one over the legal count, which plain game rules give. The
    pool's weights must equal that count's product, plays at the exponent,
    times one over the chance of the deal (its ``log_q``)."""
    models = SeatModels(fresh_agent())

    def uniform(seat, encoded, states, valid_lists):
        probs = torch.zeros((len(valid_lists), len(ACTIONS)))
        for row, valid in enumerate(valid_lists):
            for action_id in valid:
                probs[row, action_id - 1] = 1.0 / len(valid)
        return probs

    models.probs = uniform
    rng = random.Random(SEED)
    spreads = []
    for game, observer, public in _nodes(
        "play", PARTNER_BY_CALLED_ACE, 4, min_public=14
    ):
        deals = [Determinizer(game, observer).deal(rng) for _ in range(6)]
        worlds = _builder(
            None, game, observer, public, models, play_weight_exponent=0.25
        ).replay(deals)
        expected = []
        for deal in deals:
            world, weight = deal_world(game, deal), -deal["log_q"]
            own = [*([f"UNDER {deal['under_card']}"] if deal["under_card"] else [])]
            own += [f"BURY {card}" for card in deal["bury"]]
            for step in hand_steps(game, public):
                player = world.players[step.seat - 1]
                n_legal = len(player.get_valid_action_ids())
                if step.action_id is None:
                    player.act(ACTION_IDS[own.pop(0)])
                    continue
                play = ACTIONS[step.action_id - 1].startswith("PLAY ")
                weight -= np.log(n_legal) * (0.25 if play else 1.0)
                player.act(step.action_id)
            expected.append(weight)
        weights = [world.log_weight for world in worlds]
        np.testing.assert_allclose(weights, expected, atol=1e-4)
        spreads.append(np.ptp(weights))
    assert max(spreads) > 0.1


def test_a_world_that_cannot_replay_the_hand_is_dropped():
    """The worlds that can are the same as without it, and someone hears."""
    agent = fresh_agent()
    for game, observer, public in _nodes("play", PARTNER_BY_JD, 40, min_public=10):
        deals = [Determinizer(game, observer).deal(random.Random(i)) for i in range(3)]
        played = {
            (seat, ACTIONS[action - 1][5:])
            for seat, action in public
            if ACTIONS[action - 1].startswith("PLAY ")
        }
        # Swap a card a hidden seat has played for one another seat still holds.
        seats = [s for s in range(1, 6) if s not in (observer, game.picker)]
        swap = next(
            (
                (a, card_a, b, card_b)
                for a in seats
                for card_a in deals[1]["initial_hands"][a]
                if (a, card_a) in played
                for b in seats
                if b != a
                for card_b in deals[1]["initial_hands"][b]
                if (b, card_b) not in played
            ),
            None,
        )
        if swap is None:
            continue
        a, card_a, b, card_b = swap
        hands = deals[1]["initial_hands"]
        hands[a] = [card_b if card == card_a else card for card in hands[a]]
        hands[b] = [card_a if card == card_b else card for card in hands[b]]
        builder = _builder(agent, game, observer, public)
        with pytest.warns(UserWarning, match="could not replay"):
            worlds = builder.replay(deals)
        assert len(worlds) == 2
        for world, deal in zip(worlds, (deals[0], deals[2])):
            (alone,) = builder.replay([deal])
            assert world.game.history == game.history
            assert world.log_weight == pytest.approx(alone.log_weight, abs=1e-3)
            for seat in range(1, 6):
                assert (world.memory[seat] - alone.memory[seat]).abs().max() < 1e-3
        return
    raise AssertionError("no hand with a card to swap")


# ---------------------------------------------------------------------------
# The picker's discards
# ---------------------------------------------------------------------------
def test_discard_weights_undo_the_draw():
    """Drawing a discard and weighting it must leave the policy's probability
    of that discard, over the number the determinizer chose among."""
    options = [(1, 2), (2, 1), (1, 3), (3, 1)]
    probs = [0.1, 0.2, 0.3, 0.4]  # action 4 is legal but no longer possible
    n = 400
    found: dict[tuple[int, ...], float] = {}
    for i in range(n):
        for j in range(n):
            discards = PolicyDiscards(options, [(i + 0.5) / n, (j + 0.5) / n])
            (first, w1), (second, w2) = discards.draw(probs), discards.draw(probs)
            key = (first, second)
            found[key] = found.get(key, 0.0) + np.exp(w1 + w2) / n**2
    expected = {(a, b): probs[a - 1] * probs[b - 1] / len(options) for a, b in options}
    assert found.keys() == expected.keys()
    for key, value in expected.items():
        assert found[key] == pytest.approx(value, rel=0.02)


def test_the_policy_chooses_the_discards():
    """With a policy that buries only fail, no sampled world buries trump while
    the picker had fail to bury. The determinizer's own discards do."""

    def buries_fail(seat, encoded, states, valid_lists):
        probs = torch.zeros((len(valid_lists), len(ACTIONS)))
        for row, valid in enumerate(valid_lists):
            for action_id in valid:
                kind, _, card = ACTIONS[action_id - 1].partition(" ")
                avoid = kind == "BURY" and card in TRUMP_SET
                probs[row, action_id - 1] = 1e-6 if avoid else 1.0
        return probs / probs.sum(dim=1, keepdim=True)

    nodes = [
        node
        for mode in (PARTNER_BY_JD, PARTNER_BY_CALLED_ACE)
        for node in _nodes("play", mode, 12, min_public=14)
        if node[0].picker != node[1]
    ]
    trump_buried = {False: 0, True: 0}
    for policy_discards in trump_buried:
        for game, observer, public in nodes:
            models = SeatModels(fresh_agent(), observer)
            models.probs = buries_fail
            builder = _builder(
                None, game, observer, public, models, policy_discards=policy_discards
            )
            for world in builder.build(24, random.Random(SEED)):
                picker = world.game.players[game.picker - 1]
                eight = picker.initial_hand + world.game.blind
                options = Determinizer(game, observer).discard_options(eight)
                if any(not TRUMP_SET & set(cards[-2:]) for cards in options):
                    trump_buried[policy_discards] += bool(
                        TRUMP_SET & set(world.game.bury)
                    )
    assert trump_buried[False] > 20
    assert trump_buried[True] == 0


# ---------------------------------------------------------------------------
# Pool size
# ---------------------------------------------------------------------------
def _fake_worlds(weights):
    return [World(None, {}, weight, []) for weight in weights]  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "ess_fraction, max_worlds, expected",
    [
        (0.0, 2048, 64),  # sizing off: one world per iteration
        (0.1, 2048, 64),  # the first pool already reaches the target
        (0.25, 2048, 128),  # grown until ESS is a quarter of the iterations
        (0.5, 100, 100),  # stopped by the cap
        (0.5, 32, 64),  # a cap below the iterations never shrinks the pool
    ],
)
def test_pool_grows_to_its_ess_target(ess_fraction, max_worlds, expected):
    """One world in eight carries all the weight, so a pool of n worlds has
    an effective sample size of n / 8."""

    def build(n):
        return _fake_worlds(0.0 if i % 8 == 0 else -50.0 for i in range(n))

    assert len(pool_to_target(build, 64, ess_fraction, max_worlds, 32)) == expected


def test_a_pool_that_cannot_grow_stops():
    """Deals that fail leave the pool short of its target; growth still ends."""
    built = []

    def build(n):
        built.append(n)
        return _fake_worlds(-50.0 * i for i in range(n)) if len(built) == 1 else []

    assert len(pool_to_target(build, 64, 0.5, 2048, 32)) == 64
    assert sum(built) == 2048
    assert pool_to_target(lambda n: [], 64, 0.5, 2048, 32) == []
    assert pool_ess([]) == 0.0


@pytest.mark.parametrize(
    "bad", [{"play_weight_exponent": -0.1}, {"pool_ess_fraction": 1.0}]
)
def test_config_refuses_settings_out_of_range(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        ISMCTSConfig(**bad)


def test_a_grown_pool_leaves_the_iterations_alone(monkeypatch):
    """Grown worlds are extra ones to draw from, with the event streams oracle
    leaves need; the iterations stay the same."""
    config = ISMCTSConfig(
        play_weight_exponent=0.25, pool_ess_fraction=0.5, pool_max_worlds=64
    )
    config.iters["play"] = 32
    teacher = ISMCTSTeacher(PPOAgent(len(ACTIONS), critic_mode="oracle"), config)
    replay = WorldBuilder.replay
    missing = []

    def uneven(self, deals, drawn=None):
        worlds = replay(self, deals, drawn)
        missing.extend(world for world in worlds if not world.oracle_stream)
        # One world in sixteen carries the weight, so the pool must grow.
        return [
            world._replace(log_weight=0.0 if i % 16 == 0 else -50.0)
            for i, world in enumerate(worlds)
        ]

    monkeypatch.setattr(WorldBuilder, "replay", uneven)
    game, observer, public = _nodes("play", PARTNER_BY_CALLED_ACE, 1, min_public=12)[0]
    result = teacher.search(game, observer, public, random.Random(7), d_rollout=1)
    assert result["n_iter"] == 64
    assert sum(result["root_n"].values()) <= 32
    assert not missing


def test_a_world_holds_each_hand_in_deck_order_seeded_as_dealt():
    """Shuffling a dealt hand gives the same world: every hand is held in
    deck order, so the seats' observations repeat across worlds. The world's
    random numbers are still seeded from the hands as dealt."""
    from sheepshead.game import DECK
    from sheepshead.search.determinizer import Deal

    game = Game(seed=11)
    cards = DECK[:]
    random.Random(3).shuffle(cards)
    hands = {seat: cards[6 * (seat - 1) : 6 * seat] for seat in range(1, 6)}
    deal = Deal(
        initial_hands=hands, blind=cards[30:], bury=[], under_card=None, log_q=0.0
    )
    rng = random.Random(4)
    shuffled = {seat: rng.sample(hand, len(hand)) for seat, hand in hands.items()}
    world = deal_world(game, deal)
    again = deal_world(game, Deal(**{**deal, "initial_hands": shuffled}))
    for seat in range(1, 6):
        held = world.players[seat - 1].hand
        assert held == sorted(hands[seat], key=DECK.index)
        assert again.players[seat - 1].hand == held
        assert world.players[seat - 1].initial_hand == held
    as_dealt = [hands[seat] for seat in range(1, 6)]
    seed = zlib.crc32(repr((as_dealt, deal["blind"])).encode())
    reference = Game(partner_selection_mode=game.partner_mode_flag, seed=seed)
    assert world.rng.random() == reference.rng.random()
