"""De-risking regression tests for the forced-replay unification (Step 7b).

The ISMCTS world builders exist twice — the per-world sequential
``_build_world`` and the batched ``_build_worlds_lockstep`` — and are being
unified behind a single replay director. These tests were added BEFORE that
unification and pass against the dual implementation; they pin, at much wider
node coverage than ``test_batched_pool_matches_sequential``:

* executor equivalence at every root category the director must reproduce
  (pre-pick, partner, first bury, second-bury private root, mid-trick play,
  trick-boundary play, leaster play, both partner modes);
* the sequential drop semantics on an inconsistent deal (previously only the
  lockstep raise path was tested, and only via monkeypatch);
* the organic (non-monkeypatched) lockstep raise -> sequential fallback on a
  mixed good/corrupted pool, including the exact fail-counter mapping.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import pytest
import torch

from sheepshead.agent.ppo import PPOAgent
from sheepshead.game import (
    ACTIONS,
    PARTNER_BY_CALLED_ACE,
    PARTNER_BY_JD,
    TRUMP_SET,
    UNDER_TOKEN,
    Game,
    get_card_suit,
    turns,
)
from sheepshead.search.determinizer import Determinizer, NoConsistentDeal
from sheepshead.search.ismcts import (
    ISMCTSConfig,
    ISMCTSTeacher,
    PolicyDiscards,
    infer_head,
    is_private_decision,
)
from sheepshead.tests.ismcts_test_helpers import drive_to_second_bury, fresh_agent

# Runs real forced replays with network encodes (~1 min).
pytestmark = pytest.mark.slow

SEED = 77201


def _seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def _drive_to_node(game, rng, want_head, min_public=0, trick_boundary=None):
    """Random-legal play until the first ``want_head`` decision satisfying the
    filters; returns (observer, forced_public) or None. ``trick_boundary``:
    True -> only accept a play decision leading a NEW trick after >= 1
    completed trick (cards_played is per-trick and 0 at the boundary);
    False -> only accept a mid-trick decision; None -> accept either.
    For "leaster" every seat passes."""
    pass_id = ACTIONS.index("PASS") + 1
    forced_public = []
    for player, valid in turns(game):
        if want_head == "leaster":
            if game.is_leaster and any(
                ACTIONS[a - 1].startswith("PLAY ") for a in valid
            ):
                return player.position, forced_public
        elif not game.is_leaster and infer_head(valid) == want_head:
            at_boundary = game.cards_played == 0 and game.current_trick > 0
            if len(forced_public) >= min_public and (
                trick_boundary is None
                or (want_head != "play")
                or (at_boundary == trick_boundary)
            ):
                return player.position, forced_public
        if want_head == "leaster" and pass_id in valid:
            action_id = pass_id
        else:
            action_id = rng.choice(sorted(valid))
        if not is_private_decision(valid):
            forced_public.append((player.position, action_id))
        player.act(action_id)
    return None


# (label, want_head, partner_mode, kwargs for _drive_to_node)
_PANEL_SPECS = [
    ("prepick", "pick", PARTNER_BY_CALLED_ACE, {}),
    ("pick_after_passes", "pick", PARTNER_BY_JD, {"min_public": 2}),
    ("partner_jd", "partner", PARTNER_BY_JD, {}),
    ("partner_ca", "partner", PARTNER_BY_CALLED_ACE, {}),
    ("first_bury", "bury", PARTNER_BY_CALLED_ACE, {}),
    ("play_midtrick_ca", "play", PARTNER_BY_CALLED_ACE, {"trick_boundary": False}),
    ("play_boundary_jd", "play", PARTNER_BY_JD, {"trick_boundary": True}),
    ("leaster", "leaster", PARTNER_BY_CALLED_ACE, {}),
]
_NODES_PER_SPEC = 3
_WORLDS_PER_NODE = 4


def _collect_panel_nodes():
    """Deterministic (game, observer, forced_public, label) panel across the
    root categories, plus second-bury private roots."""
    nodes = []
    for label, want, mode, kwargs in _PANEL_SPECS:
        found = 0
        for game_seed in range(300):
            game = Game(partner_selection_mode=mode, seed=game_seed)
            out = _drive_to_node(game, random.Random(SEED + game_seed), want, **kwargs)
            if out is None:
                continue
            observer, forced_public = out
            nodes.append((game, observer, forced_public, label))
            found += 1
            if found >= _NODES_PER_SPEC:
                break
        assert found > 0, f"no node found for panel spec {label}"
    # Second-bury private roots (deterministic drive, JD mode).
    found = 0
    for game_seed in range(300):
        game = Game(partner_selection_mode=PARTNER_BY_JD, seed=game_seed)
        out = drive_to_second_bury(game)
        if out is None or len(game.bury) != 1:
            continue
        observer, forced_public = out
        nodes.append((game, observer, forced_public, "second_bury"))
        found += 1
        if found >= _NODES_PER_SPEC:
            break
    assert found > 0, "no second-bury node found"
    return nodes


def assert_pools_equivalent(seq_pool, batched_pool, label=""):
    """Batched-vs-sequential pool equivalence at the tolerances pinned by
    test_batched_pool_matches_sequential (log_w 1e-2; memories 1e-2, with
    seats unset in the sparse sequential snapshot zero to 1e-6 batched)."""
    assert len(seq_pool) == len(batched_pool), f"{label}: pool size mismatch"
    for (gs, ms, lws), (gb, mb, lwb) in zip(seq_pool, batched_pool):
        for s in range(1, 6):
            assert sorted(gs.players[s - 1].initial_hand) == sorted(
                gb.players[s - 1].initial_hand
            ), f"{label}: seat {s} initial hand mismatch"
            assert gs.players[s - 1].hand == gb.players[s - 1].hand, (
                f"{label}: seat {s} hand mismatch"
            )
        assert gs.history == gb.history, f"{label}: history mismatch"
        assert gs.bury == gb.bury, f"{label}: bury mismatch"
        assert gs.under_card == gb.under_card, f"{label}: under_card mismatch"
        assert abs(lws - lwb) < 1e-2, f"{label}: log_w {lws} vs {lwb}"
        for s in range(1, 6):
            ms_s = ms.get(s)
            if ms_s is None:
                assert mb[s].abs().max().item() < 1e-6, (
                    f"{label}: seat {s} unset in seq but nonzero batched"
                )
            else:
                assert (ms_s - mb[s]).abs().max().item() < 1e-2, (
                    f"{label}: seat {s} memory mismatch"
                )


@pytest.mark.parametrize(
    "play_weight_exponent, policy_discards", [(0.0, False), (0.25, False), (0.25, True)]
)
def test_replay_equivalence_panel(play_weight_exponent, policy_discards):
    """Sequential and lockstep builds agree world-by-world at every root
    category (the control-flow surface the unified director must cover)."""
    _seed()
    agent = fresh_agent()
    teacher = ISMCTSTeacher(
        agent,
        ISMCTSConfig(det_max_tries=2000, play_weight_exponent=play_weight_exponent),
    )
    rng = teacher._rng = random.Random(SEED)
    checked = discards_drawn = 0
    for game, observer, forced_public, label in _collect_panel_nodes():
        try:
            deals = [
                Determinizer(game, observer).deal(rng) for _ in range(_WORLDS_PER_NODE)
            ]
        except NoConsistentDeal:
            continue  # rare unsatisfiable node; panel breadth covers it
        if policy_discards and game.picker not in (0, observer):
            for deal in deals:
                teacher._offer_discards(game, Determinizer(game, observer), deal)
            discards_drawn += 1
        seq_pool = teacher._build_pool_sequential(
            game, [copy.deepcopy(d) for d in deals], forced_public, observer
        )
        assert len(seq_pool) == _WORLDS_PER_NODE, (
            f"{label}: sequential build dropped a consistent deal"
        )
        batched_pool = teacher._build_worlds_lockstep(
            copy.deepcopy(game),
            [copy.deepcopy(d) for d in deals],
            forced_public,
            observer,
        )
        assert_pools_equivalent(seq_pool, batched_pool, label)
        # Private roots must have replayed the completed private actions.
        if label == "second_bury":
            for world, _, _ in batched_pool:
                assert world.bury == game.bury, (
                    "second-bury root did not replay the first bury"
                )
        checked += 1
    assert checked >= len(_PANEL_SPECS), f"only {checked} panel nodes checked"
    assert bool(discards_drawn) == policy_discards


def test_play_weight_exponent_scales_only_the_plays():
    """A world's log-weight is its bids' log-likelihood plus the exponent
    times its plays', so it is linear in the exponent; before any play the
    exponent changes nothing."""
    _seed()
    agent = fresh_agent()
    rng = random.Random(SEED)

    def log_weights(game, observer, forced_public, deals, exponent):
        teacher = ISMCTSTeacher(agent, ISMCTSConfig(play_weight_exponent=exponent))
        pool = teacher._build_worlds_lockstep(
            game, copy.deepcopy(deals), forced_public, observer
        )
        return np.array([log_weight for _, _, log_weight in pool])

    labels = set()
    for game, observer, forced_public, label in _collect_panel_nodes():
        if label not in ("partner_ca", "play_boundary_jd") or label in labels:
            continue
        labels.add(label)
        deals = [Determinizer(game, observer).deal(rng) for _ in range(4)]
        bids, quarter, full = (
            log_weights(game, observer, forced_public, deals, exponent)
            for exponent in (0.0, 0.25, 1.0)
        )
        if label == "partner_ca":
            np.testing.assert_array_equal(bids, full)
        else:
            assert np.all(full < bids)
            np.testing.assert_allclose(quarter, bids + 0.25 * (full - bids), atol=1e-4)
    assert len(labels) == 2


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
def test_search_pool_grows_to_its_ess_target(
    monkeypatch, ess_fraction, max_worlds, expected
):
    """One world in eight carries all the weight, so a pool of n worlds has
    an effective sample size of n / 8."""
    teacher = ISMCTSTeacher(
        fresh_agent(),
        ISMCTSConfig(pool_ess_fraction=ess_fraction, pool_max_worlds=max_worlds),
    )
    monkeypatch.setattr(
        teacher,
        "_build_pool",
        lambda game, observer, forced_public, n: [
            (None, {}, 0.0 if i % 8 == 0 else -50.0) for i in range(n)
        ],
    )
    pool = teacher._build_search_pool(None, 1, [], 64)
    assert len(pool) == expected


def test_a_pool_that_cannot_grow_stops():
    """Deals that fail leave the pool short of its target; growth still ends."""
    teacher = ISMCTSTeacher(fresh_agent(), ISMCTSConfig(pool_ess_fraction=0.5))
    built = []

    def build(game, observer, forced_public, n):
        built.append(n)
        return [(None, {}, -50.0 * i) for i in range(n)] if len(built) == 1 else []

    teacher._build_pool = build
    assert len(teacher._build_search_pool(None, 1, [], 64)) == 64
    assert sum(built) == 2048
    built.clear()
    teacher._build_pool = lambda game, observer, forced_public, n: []
    assert teacher._build_search_pool(None, 1, [], 64) == []


@pytest.mark.parametrize(
    "bad", [{"play_weight_exponent": -0.1}, {"pool_ess_fraction": 1.0}]
)
def test_config_refuses_settings_out_of_range(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        ISMCTSConfig(**bad)


def test_a_grown_pool_searches_alike_alone_and_in_committee(monkeypatch):
    """A grown pool adds worlds and leaves the iterations alone, and one
    replicate in lockstep still equals the serial search. Oracle leaves are
    armed, so the added worlds need their event streams too."""
    _seed()
    config = ISMCTSConfig(
        play_weight_exponent=0.25, pool_ess_fraction=0.5, pool_max_worlds=64
    )
    config.iters["play"] = 32
    agent = PPOAgent(len(ACTIONS), critic_mode="oracle")
    teacher = ISMCTSTeacher(agent, config)
    build = teacher._build_pool
    missing = []

    def uneven_pool(*args):
        pool = build(*args)
        missing.extend(
            world for world, _, _ in pool if not teacher._oracle.seq_for_world(world)
        )
        # One world in sixteen carries the weight, so the pool must grow.
        return [
            (w, m, 0.0 if i % 16 == 0 else -50.0) for i, (w, m, _) in enumerate(pool)
        ]

    monkeypatch.setattr(teacher, "_build_pool", uneven_pool)
    game = Game(partner_selection_mode=PARTNER_BY_CALLED_ACE, seed=3)
    node = _drive_to_node(game, random.Random(SEED), "play", min_public=12)
    assert node is not None
    observer, forced_public = node
    serial = teacher.search(
        game, observer, forced_public, random.Random(7), d_rollout=1
    )
    (lockstep,) = teacher.search_committee(
        game, observer, forced_public, [random.Random(7)], d_rollout=1
    )
    for result in (serial, lockstep):
        assert result["n_iter"] == 64
        assert sum(result["root_n"].values()) <= 32
    assert lockstep["root_n"] == serial["root_n"]
    assert lockstep["root_q"] == serial["root_q"]
    assert lockstep["ess"] == serial["ess"]
    assert not missing


def test_world_weights_match_a_replay_without_the_search():
    """Under a policy uniform over the legal actions, a public action's
    probability is one over the legal count, which plain game rules give. The
    pool's weights must equal that count's product, plays at the exponent."""
    _seed()
    teacher = ISMCTSTeacher(fresh_agent(), ISMCTSConfig(play_weight_exponent=0.25))

    def uniform_policy(encoded, states, valid_lists, seat):
        probs = torch.zeros((len(valid_lists), len(ACTIONS)))
        for row, valid in enumerate(valid_lists):
            for action_id in valid:
                probs[row, action_id - 1] = 1.0 / len(valid)
        return probs

    teacher._actor_probs_batched = uniform_policy
    rng = random.Random(SEED)
    spreads = []
    for game_seed in range(300):
        game = Game(partner_selection_mode=PARTNER_BY_CALLED_ACE, seed=game_seed)
        node = _drive_to_node(
            game, random.Random(SEED + game_seed), "play", min_public=14
        )
        if node is None:
            continue
        observer, forced_public = node
        deals = [Determinizer(game, observer).deal(rng) for _ in range(6)]
        pool = teacher._build_worlds_lockstep(
            game, copy.deepcopy(deals), forced_public, observer
        )
        expected, own_plays = [], []
        for deal in deals:
            _, _, legal = _drain_director(game, deal, forced_public, observer)
            expected.append(
                sum(
                    -np.log(n) * (0.25 if ACTIONS[a - 1].startswith("PLAY ") else 1.0)
                    for _, a, n in legal
                )
            )
            own_plays.append([n for seat, _, n in legal if seat == observer])
        weights = [log_weight for _, _, log_weight in pool]
        np.testing.assert_allclose(weights, expected, atol=1e-4)
        # The observer's own hand is the same in every world, so its own
        # actions cannot tell worlds apart.
        assert all(counts == own_plays[0] for counts in own_plays)
        spreads.append(np.ptp(weights))
        if len(spreads) == 4:
            break
    assert len(spreads) == 4 and max(spreads) > 0.1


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


def _defender_play_nodes(count):
    """Mid-hand play decisions of someone other than the picker, with the
    picker's real eight and discards."""
    found = []
    for mode in (PARTNER_BY_JD, PARTNER_BY_CALLED_ACE):
        in_mode = 0
        for game_seed in range(400):
            game = Game(partner_selection_mode=mode, seed=game_seed)
            node = _drive_to_node(
                game, random.Random(SEED + game_seed), "play", min_public=14
            )
            if node is None or game.picker == node[0]:
                continue
            found.append((game, *node))
            in_mode += 1
            if in_mode == count:
                break
        assert in_mode == count
    return found


def test_discard_options_fit_the_public_record():
    """The picker's real discards are always an option. Every option keeps the
    cards the picker has played since and empties the suits it has shown void."""
    unders = voids = 0
    for game, _, _ in _defender_play_nodes(60):
        picker = game.players[game.picker - 1]
        eight = list(picker.initial_hand) + list(game.blind)
        options = Determinizer(game, game.picker).discard_options(eight)
        real = ([game.under_card] if game.is_called_under else []) + list(game.bury)
        assert tuple(real) in options
        assert len(set(options)) == len(options)
        played = {trick[game.picker - 1] for trick in game.history} - {"", UNDER_TOKEN}
        void_suits = Determinizer(game, game.picker).voids[game.picker]
        for option in options:
            kept = set(eight) - set(option)
            assert played <= kept
            assert not {get_card_suit(c) for c in kept - played} & void_suits
        unders += game.is_called_under
        voids += bool(void_suits)
    assert unders and voids


def test_the_policy_chooses_the_discards():
    """With a policy that buries only fail, no sampled world buries trump while
    the picker had fail to bury. The determinizer's own discards do."""
    _seed()
    agent = fresh_agent()
    trump_buried = {False: 0, True: 0}
    for policy_discards in trump_buried:
        teacher = ISMCTSTeacher(agent, ISMCTSConfig(policy_discards=policy_discards))
        teacher._rng = random.Random(SEED)

        def buries_fail(encoded, states, valid_lists, seat):
            probs = torch.zeros((len(valid_lists), len(ACTIONS)))
            for row, valid in enumerate(valid_lists):
                for action_id in valid:
                    kind, _, card = ACTIONS[action_id - 1].partition(" ")
                    avoid = kind == "BURY" and card in TRUMP_SET
                    probs[row, action_id - 1] = 1e-6 if avoid else 1.0
            return probs / probs.sum(dim=1, keepdim=True)

        teacher._actor_probs_batched = buries_fail
        for game, observer, forced_public in _defender_play_nodes(6):
            pool = teacher._build_pool(game, observer, forced_public, 24)
            assert len(pool) == 24
            for world, _, _ in pool:
                assert world.history == game.history
                assert len(world.bury) == 2
                eight = world.players[game.picker - 1].initial_hand + world.blind
                fail_options = [
                    option
                    for option in Determinizer(game, game.picker).discard_options(eight)
                    if not TRUMP_SET & set(option[-2:])
                ]
                if fail_options:
                    trump_buried[policy_discards] += bool(TRUMP_SET & set(world.bury))
        assert not teacher.fail
    assert trump_buried[False] > 20
    assert trump_buried[True] == 0


def _find_corruptible_node_and_deal(agent, rng):
    """A play node plus (good_deal, corrupted_deal): the corrupted deal removes
    from a non-observer, non-picker seat the card it is recorded to play and
    swaps in a card from another such seat — so the forced replay must find the
    recorded play illegal in that world (FAIL_BAD_PUBLIC)."""
    for game_seed in range(300):
        game = Game(partner_selection_mode=PARTNER_BY_CALLED_ACE, seed=game_seed)
        out = _drive_to_node(
            game, random.Random(SEED + game_seed), "play", min_public=8
        )
        if out is None:
            continue
        observer, forced_public = out
        try:
            deal = Determinizer(game, observer).deal(rng)
        except NoConsistentDeal:
            continue
        # Cards each seat is recorded to play (public record).
        plays_by_seat = {s: [] for s in range(1, 6)}
        for seat, action_id in forced_public:
            name = ACTIONS[action_id - 1]
            if name.startswith("PLAY "):
                plays_by_seat[seat].append(name[len("PLAY ") :])
        candidates = [
            s
            for s in range(1, 6)
            if s != observer and s != game.picker and plays_by_seat[s]
        ]
        for victim in candidates:
            card = plays_by_seat[victim][-1]
            if card not in deal["initial_hands"][victim]:
                continue  # e.g. UNDER token; pick another seat
            donors = [
                s
                for s in range(1, 6)
                if s not in (observer, game.picker, victim)
                and any(c not in plays_by_seat[s] for c in deal["initial_hands"][s])
            ]
            if not donors:
                continue
            donor = donors[0]
            swap_in = next(
                c for c in deal["initial_hands"][donor] if c not in plays_by_seat[donor]
            )
            corrupted = copy.deepcopy(deal)
            corrupted["initial_hands"][victim] = [
                swap_in if c == card else c for c in corrupted["initial_hands"][victim]
            ]
            corrupted["initial_hands"][donor] = [
                card if c == swap_in else c for c in corrupted["initial_hands"][donor]
            ]
            return game, observer, forced_public, deal, corrupted
    raise AssertionError("no corruptible play node found")


def test_sequential_drop_on_inconsistent_deal():
    """_build_world must DROP an inconsistent world — (None, None) plus a
    bad_public counter — never raise (the previously untested half of the
    raise-vs-drop contract)."""
    _seed()
    agent = fresh_agent()
    rng = random.Random(SEED)
    game, observer, forced_public, good, corrupted = _find_corruptible_node_and_deal(
        agent, rng
    )

    teacher = ISMCTSTeacher(agent, ISMCTSConfig(det_max_tries=2000))
    world, log_w = teacher._build_world(
        game, copy.deepcopy(good), forced_public, observer
    )
    assert world is not None and log_w is not None, "good deal failed to build"
    assert np.isfinite(log_w), "good deal built with a non-finite log-weight"
    assert teacher.fail["bad_public"] == 0

    world, log_w = teacher._build_world(
        game, copy.deepcopy(corrupted), forced_public, observer
    )
    assert world is None and log_w is None, "corrupted deal was not dropped"
    assert teacher.fail["bad_public"] == 1, dict(teacher.fail)


def test_batched_fallback_on_organic_inconsistency():
    """A mixed good/corrupted pool must trigger the REAL (not monkeypatched)
    lockstep raise -> sequential fallback, keep exactly the consistent worlds,
    and produce the exact exception->counter mapping."""
    _seed()
    agent = fresh_agent()
    rng = random.Random(SEED)
    game, observer, forced_public, good, corrupted = _find_corruptible_node_and_deal(
        agent, rng
    )

    teacher = ISMCTSTeacher(agent, ISMCTSConfig(det_max_tries=2000))
    pool = teacher._build_worlds_batched(
        copy.deepcopy(game),
        [copy.deepcopy(good), copy.deepcopy(corrupted)],
        forced_public,
        observer,
    )
    assert teacher.fail["batched_fallback"] == 1, dict(teacher.fail)
    # bad_public increments once in the lockstep attempt (raise) and once in
    # the sequential fallback (drop) — the mapping the unification must keep.
    assert teacher.fail["bad_public"] == 2, dict(teacher.fail)
    assert len(pool) == 1, f"fallback pool kept {len(pool)} worlds, wanted 1"
    world, memory_snapshot, log_w = pool[0]
    assert world.history == game.history, "surviving world history mismatch"
    assert np.isfinite(log_w)
    assert memory_snapshot, "surviving world lost its memory snapshot"


def _drain_director(real_game, deal, forced_public, observer):
    """Network-free run of the replay director: apply each yielded event to a
    fresh determinized world directly (no encodes, no weights); return the
    finished world, the event trace, and (seat, action, legal count) of each
    public action."""
    from collections import deque

    from sheepshead.search.ismcts import (
        ISMCTSTeacher,
        PrivateDecision,
        replay_events,
    )

    world = Game(partner_selection_mode=real_game.partner_mode_flag)
    for seat in range(1, 6):
        hand = deal["initial_hands"][seat][:]
        world.players[seat - 1].hand = hand
        world.players[seat - 1].initial_hand = hand[:]
    world.blind = deal["blind"][:]
    det_bury = deque(deal["bury"])
    det_under = deal["under_card"]
    events = []
    legal = []
    for event in replay_events(real_game, world, forced_public, observer):
        events.append(event)
        player = world.players[event.seat - 1]
        if isinstance(event, PrivateDecision):
            action_id = ISMCTSTeacher._forced_private(
                player.get_valid_action_ids(), det_bury, det_under
            )
        else:
            action_id = event.action_id
            n_legal = len(player.get_valid_action_ids())
            legal.append((event.seat, action_id, n_legal))
        assert action_id in player.get_valid_action_ids()
        player.act(action_id)
    return world, events, legal


def test_director_event_trace():
    """The director's event sequence is exactly the public record in order
    (with scheme-B weighted flags) interleaved with one PrivateDecision per
    completed private action, terminating at the root (no raise)."""
    from sheepshead.search.ismcts import (
        PrivateDecision,
        PublicAction,
        is_weighted_bidding_action,
    )

    _seed()
    rng = random.Random(SEED)
    cases = []
    for game_seed in range(300):  # mid-trick play node
        game = Game(partner_selection_mode=PARTNER_BY_CALLED_ACE, seed=game_seed)
        out = _drive_to_node(
            game, random.Random(SEED + game_seed), "play", trick_boundary=False
        )
        if out is not None:
            cases.append((game, *out))
            break
    for game_seed in range(300):  # second-bury private root
        game = Game(partner_selection_mode=PARTNER_BY_JD, seed=game_seed)
        out = drive_to_second_bury(game)
        if out is not None and len(game.bury) == 1:
            cases.append((game, *out))
            break
    assert len(cases) == 2, "could not build both director trace cases"

    for game, observer, forced_public in cases:
        deal = Determinizer(game, observer).deal(rng)
        world, events, _ = _drain_director(game, deal, forced_public, observer)

        public_events = [e for e in events if isinstance(e, PublicAction)]
        assert [(e.seat, e.action_id) for e in public_events] == list(forced_public), (
            "public events must be the forced record, in order"
        )
        for e in public_events:
            assert e.weighted == is_weighted_bidding_action(e.action_id)

        private_events = [e for e in events if isinstance(e, PrivateDecision)]
        expected_private = len(game.bury) + (1 if game.under_card else 0)
        assert len(private_events) == expected_private, (
            f"{len(private_events)} private events, expected {expected_private}"
        )
        assert all(e.seat == game.picker for e in private_events), (
            "private decisions must belong to the picker"
        )
        assert world.history == game.history, "director replay history mismatch"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
