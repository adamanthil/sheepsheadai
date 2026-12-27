"""Search corpus generation and the policy-iteration projection loop.

Corpus generation is tested with a scripted committee (deterministic
material targets, no real search); the projection's channel alignment,
loss masking and the retention anchor's zero-gradient-at-init property are
tested on real generated corpora with the same agent that produced them.
"""

import copy
import random

import numpy as np
import pytest
import torch

from sheepshead.game import ACTIONS, PARTNER_BY_CALLED_ACE, PARTNER_BY_JD
from sheepshead.search.decisions import infer_head
from sheepshead.tests.distill_test_helpers import (
    always_pass,
    as_targeted,
    fresh_agent,
    generate_game,
    worker_state,
)
from sheepshead.training import policy_iteration
from sheepshead.training.distill_corpus import (
    LEASTER_D_ROLLOUT,
    clear_worker_state,
    play_corpus_game,
    schedule_p,
    set_worker_state,
)
from sheepshead.training.policy_iteration import (
    SET_CODES,
    PolicyIterationArgs,
    distill_losses,
    flat_channels,
    kd_kl,
    store_episodes,
    student_regret,
)


# --------------------------------------------------------------------------- #
# p-schedule and loss primitives
# --------------------------------------------------------------------------- #
def test_schedule_p_boosts_and_clip():
    kw = dict(p_base=0.10, boost_lead=1.25, boost_cs=1.5, p_min=0.05, p_max=0.25)
    assert schedule_p(False, False, **kw) == pytest.approx(0.10)
    assert schedule_p(True, False, **kw) == pytest.approx(0.125)
    assert schedule_p(True, True, **kw) == pytest.approx(0.1875)
    # clip both ways
    kw["p_base"] = 0.30
    assert schedule_p(True, True, **kw) == pytest.approx(0.25)
    kw["p_base"] = 0.01
    assert schedule_p(False, False, **kw) == pytest.approx(0.05)


def test_kd_kl_zero_at_anchor():
    torch.manual_seed(0)
    logits = torch.randn(4, 12)
    logits[:, 8:] = -1e9  # illegal tail
    anchor = torch.softmax(logits, dim=-1)
    anchor = torch.where(anchor > 1e-8, anchor, torch.zeros_like(anchor))
    anchor = anchor / anchor.sum(dim=-1, keepdim=True)
    student = logits.clone().requires_grad_(True)
    kl = kd_kl(anchor, student)
    assert float(kl.detach().abs().max()) < 1e-5
    kl.sum().backward()
    assert float(student.grad.abs().max()) < 1e-4
    # a perturbed student sees positive KL
    student = logits.clone()
    student[:, 0] += 1.0
    assert float(kd_kl(anchor, student).min()) > 0.0


# --------------------------------------------------------------------------- #
# Corpus generation (scripted committee)
# --------------------------------------------------------------------------- #
def test_partition_assignment_and_schema():
    agent = fresh_agent()
    res = generate_game(agent, collect_oracle=True)
    assert len(res["episodes"]) == 5
    saw = {"searched": 0, "retention": 0, "none": 0}
    for ep in res["episodes"]:
        actions = [e for e in ep if e["kind"] == "action"]
        assert actions, "every seat stream has action rows"
        # terminal reward on the last action only; labels on every row
        rewards = [e["reward"] for e in actions]
        assert all(r == 0.0 for r in rewards[:-1])
        for ev in actions:
            saw[ev["distill_set"]] += 1
            assert "oracle_state" in ev
            head_is_play = ev["node_class"].startswith(("std|", "alone|", "leaster|"))
            n_valid = len(ev["valid_actions"])
            # The act-time stash rides on every multi-action row.
            if n_valid >= 2:
                assert ev["anchor_probs"] is not None
                assert sum(ev["anchor_probs"]) == pytest.approx(1.0, abs=1e-6)
            else:
                assert ev["anchor_probs"] is None
            # The raw corpus carries evidence, never a target.
            assert "search_target" not in ev and "has_search_target" not in ev
            if ev["distill_set"] == "searched":
                assert head_is_play
                assert ev["search_gap"] > 0.0
                # Pooled committee evidence on every searched row.
                assert ev["search_stats_source"] == "committee"
                assert len(ev["search_q"]) == n_valid == len(ev["search_q_var"])
                assert len(ev["search_n"]) == n_valid == len(ev["search_prior"])
                assert ev["search_noise_var"] > 0.0
                assert ev["search_spread"] >= ev["search_gap"] > 0.0
                assert ev["search_w"] > 0.0
            elif ev["distill_set"] == "retention":
                # bidding heads and leaster play (alone play is searched)
                assert "search_q" not in ev
            elif ev["distill_set"] == "none":
                assert n_valid == 1 or head_is_play
                assert "search_q" not in ev
    # p=1 + scripted-material committee: every eligible non-leaster play
    # node (std AND alone) searched and material; bidding rows all retention
    assert saw["searched"] > 0
    assert saw["retention"] > 0
    counts = res["counts"]
    play_cells = [c for c in counts if c.startswith(("std|", "alone|"))]
    assert sum(counts[c]["searched"] for c in play_cells) == saw["searched"]
    assert sum(counts[c]["resolved"] for c in play_cells) == saw["searched"]
    assert sum(counts[c]["unresolved"] for c in play_cells) == 0
    assert all(
        counts[h]["searched"] == 0 for h in ("pick", "partner", "bury") if h in counts
    )
    assert res["telemetry"], "searched nodes emit telemetry rows"
    for row in res["telemetry"]:
        assert row["pair_diffs"] and len(row["top_pair"]) == 2


def test_unsearched_play_is_no_loss_not_retention():
    """The §16.9 addendum-3 invariant: eligible-but-unsearched play rows
    carry NO anchor (never merely-unasked anchoring)."""
    agent = fresh_agent()
    play_rows = []
    for game_idx in range(2, 9):  # skip leaster/alone-only draws
        res = generate_game(agent, game_idx=game_idx, p_base=0.0, p_min=0.0, p_max=0.0)
        play_rows = [
            e
            for ep in res["episodes"]
            for e in ep
            if e["kind"] == "action"
            and e["node_class"].startswith("std|")
            and len(e["valid_actions"]) >= 2
        ]
        if play_rows:
            break
    assert play_rows
    assert all(e["distill_set"] == "none" for e in play_rows)
    # Schema 2 stores the stash on these rows too; the invariant is that
    # the trainer gives "none" rows no policy loss (SET_CODES["none"] = 0),
    # which test_channel_alignment_and_loss_masking covers.
    assert all(e["anchor_probs"] is not None for e in play_rows)


def _leaster_searched_game(agent, game_idx):
    return as_targeted(generate_game(agent, game_idx, search_leasters=True)["episodes"])


def test_refreshing_with_the_player_reproduces_its_anchors():
    """Retention anchors recomputed from the network that played the chunk
    are the anchors it stored (episode openings, zero memory)."""
    agent = fresh_agent()
    episodes = []
    for g in (3, 4, 5):
        episodes += _leaster_searched_game(agent, g)
    stored = {
        id(ev): list(ev["anchor_probs"])
        for ep in episodes
        for ev in ep
        if ev["kind"] == "action" and ev.get("distill_set") == "retention"
    }
    assert stored
    stats = policy_iteration.refresh_retention_anchors(agent, episodes)
    assert sum(v["rows"] for v in stats.values()) == len(stored)
    assert set(stats) <= {"pick", "partner", "bury"}
    for ep in episodes:
        for ev in ep:
            if id(ev) in stored:
                assert ev["anchor_probs"] == pytest.approx(stored[id(ev)], abs=1e-5)


def test_refreshing_with_another_network_moves_only_the_retention_anchors():
    played_by = fresh_agent()
    episodes = _leaster_searched_game(played_by, 3)
    before = copy.deepcopy(episodes)
    other = fresh_agent()
    with torch.no_grad():
        for prm in other.actor.parameters():
            prm.add_(0.05 * torch.randn_like(prm))
    policy_iteration.refresh_retention_anchors(other, episodes)
    moved = 0
    for ep_new, ep_old in zip(episodes, before):
        for new, old in zip(ep_new, ep_old):
            retention = (
                new["kind"] == "action" and new.get("distill_set") == "retention"
            )
            assert new.keys() == old.keys()
            for key in new:
                if retention and key == "anchor_probs":
                    moved += new[key] != pytest.approx(old[key], abs=1e-6)
                else:
                    assert _equal(new[key], old[key]), key
    assert moved > 0


def _retention_anchors(episodes) -> list:
    return [
        ev["anchor_probs"]
        for ep in episodes
        for ev in ep
        if ev["kind"] == "action" and ev.get("distill_set") == "retention"
    ]


def test_refreshing_in_chunks_matches_one_batch():
    """Chunks of two episodes cross several boundaries, mid-game included,
    and give the anchors and per-head statistics of one batch."""
    played_by = fresh_agent()
    episodes = []
    for g in (3, 4, 5):
        episodes += _leaster_searched_game(played_by, g)
    other = fresh_agent()
    with torch.no_grad():
        for prm in other.actor.parameters():
            prm.add_(0.05 * torch.randn_like(prm))
    whole, chunked = copy.deepcopy(episodes), copy.deepcopy(episodes)
    one = policy_iteration.refresh_retention_anchors(other, whole, chunk=len(whole))
    many = policy_iteration.refresh_retention_anchors(other, chunked, chunk=2)
    assert one.keys() == many.keys()
    for head in one:
        assert many[head]["rows"] == one[head]["rows"]
        # Absolute, as for the anchors: the KL is a small difference of
        # float32 probabilities, whose rounding depends on the batch size.
        assert many[head]["kl_refreshed_stored"] == pytest.approx(
            one[head]["kl_refreshed_stored"], abs=1e-7
        )
    a, b = _retention_anchors(whole), _retention_anchors(chunked)
    assert len(a) == len(b) > 0
    for x, y in zip(a, b):
        assert y == pytest.approx(x, abs=1e-6)
    assert a != _retention_anchors(episodes)


def test_a_refused_corpus_leaves_every_anchor_as_stored():
    """The refusal comes before any chunk is refreshed: a bad row in the
    last episode leaves the first chunks' anchors untouched."""
    agent = fresh_agent()
    episodes = _leaster_searched_game(agent, 3)
    with torch.no_grad():
        for prm in agent.actor.parameters():
            prm.add_(0.05 * torch.randn_like(prm))
    play = next(
        ev
        for ev in episodes[-1]
        if ev["kind"] == "action"
        and len(ev["valid_actions"]) > 1
        and all(ACTIONS[a - 1].startswith("PLAY ") for a in ev["valid_actions"])
    )
    play["distill_set"] = "retention"
    stored = copy.deepcopy(_retention_anchors(episodes))
    with pytest.raises(SystemExit, match="retention row comes after a play"):
        policy_iteration.refresh_retention_anchors(agent, episodes, chunk=1)
    assert _retention_anchors(episodes) == stored


def _equal(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    return a == b


def test_a_play_row_marked_retention_is_refused():
    agent = fresh_agent()
    episodes = _leaster_searched_game(agent, 3)
    play = next(
        ev
        for ep in episodes
        for ev in ep
        if ev["kind"] == "action"
        and len(ev["valid_actions"]) > 1
        and all(ACTIONS[a - 1].startswith("PLAY ") for a in ev["valid_actions"])
    )
    play["distill_set"] = "retention"
    with pytest.raises(SystemExit, match="retention row comes after a play"):
        policy_iteration.refresh_retention_anchors(agent, episodes)


# --------------------------------------------------------------------------- #
# Trainer: channel alignment, loss masking, zero-gradient anchors
# --------------------------------------------------------------------------- #
def _trainer_args(**overrides):
    args = PolicyIterationArgs(
        stage="distill",
        ckpt="theta.pt",
        out_dir="out",
        lambda_ce=1.0,
        lambda_ret=1.0,
        train_oracle=False,
        buffer_episodes=64,
        batch_segments=8,
    )
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def _store_and_batch(agent, episodes):
    agent.reset_storage()
    store_episodes(agent, episodes)
    states, masks_t, kinds = agent._prepare_training_views()
    segments = agent._segments_from_events(kinds)
    minibatch = agent._build_minibatch_tensors(segments, states, masks_t, kinds)
    forward = agent._forward_vectorized(minibatch.states_seqs, minibatch.masks_bt)
    flat = agent._flatten_action_steps(minibatch, forward)
    dchan = flat_channels(agent, segments, kinds)
    return minibatch, forward, flat, dchan


def test_channel_alignment_and_loss_masking():
    agent = fresh_agent()
    res = generate_game(agent, game_idx=3)
    as_targeted(res["episodes"])
    with torch.no_grad():
        minibatch, forward, flat, dchan = _store_and_batch(agent, res["episodes"])
        set_flat, weight_flat, anchor_flat, _ = dchan

        src = [e for ep in res["episodes"] for e in ep if e["kind"] == "action"]
        # Row counts per partition match the source events exactly.
        for name, code in SET_CODES.items():
            assert int((set_flat == code).sum()) == sum(
                e["distill_set"] == name for e in src
            )
        # Alignment: targeted rows carry the dense target exactly where
        # has_search does; anchors normalize on anchor rows and are zero
        # elsewhere.
        tg = set_flat == SET_CODES["targeted"]
        assert torch.equal(tg, flat.has_search_flat > 0.5)
        assert torch.all(flat.search_target_flat[tg].sum(dim=-1) > 0.99)
        anchored = set_flat == SET_CODES["retention"]
        assert torch.allclose(
            anchor_flat[anchored].sum(dim=-1),
            torch.ones(int(anchored.sum())),
            atol=1e-5,
        )
        # Schema 2 stores the stash on every multi-action row (targeted
        # rows included); only forced rows carry no anchor. Which rows get
        # an anchor LOSS is decided by the partition code in
        # distill_losses, not by data presence.
        multi = flat.search_target_flat.new_tensor(
            [len(e["valid_actions"]) >= 2 for e in src]
        ).bool()
        assert torch.allclose(
            anchor_flat[multi].sum(dim=-1), torch.ones(int(multi.sum())), atol=1e-5
        )
        assert float(anchor_flat[~multi].abs().sum()) == 0.0
        # No explicit CE weight in a raw corpus: every row weighs 1.
        assert torch.all(weight_flat == 1.0)

        total, stats = distill_losses(
            agent, minibatch, forward, flat, dchan, _trainer_args()
        )
        assert torch.isfinite(total)
        assert stats["target_rows"] == int(tg.sum())
        # Zero-gradient-at-init property (§17.3): the anchors were stashed
        # from THIS agent's own act() calls, and the replayed unroll
        # reproduces them — the retention KL starts ~0.
        assert stats["retention_kl"] < 1e-3


def test_student_regret_reads_only_the_legal_set():
    """sum_a pi(a) (Q_max - Q(a)): an illegal action neither takes mass
    nor sets Q_max, however high its Q."""
    logits = torch.tensor([[0.0, 0.0, -1e8], [50.0, 0.0, -1e8]])
    q = torch.tensor([[1.0, 0.0, 5.0], [1.0, 0.0, 5.0]])
    regret = student_regret(logits, q)
    assert regret[0].item() == pytest.approx(0.5)
    assert regret[1].item() == pytest.approx(0.0, abs=1e-6)


def test_search_q_channel_carries_the_legal_q():
    """Targeted rows carry their search Q on the legal set, in order."""
    agent = fresh_agent()
    res = generate_game(agent, game_idx=3)
    as_targeted(res["episodes"])
    with torch.no_grad():
        _, _, _, dchan = _store_and_batch(agent, res["episodes"])
    tg = dchan.set == SET_CODES["targeted"]
    src = [
        e
        for ep in res["episodes"]
        for e in ep
        if e["kind"] == "action" and e.get("distill_set") == "targeted"
    ]
    assert src
    for row, ev in zip(dchan.search_q[tg], src, strict=True):
        valid = sorted(ev["valid_actions"])
        assert row[[a - 1 for a in valid]].tolist() == pytest.approx(ev["search_q"])


def test_expected_q_term():
    """--q-weight adds q_weight * E_pi[Q_max - Q] / eta per targeted row to
    the CE, leaving the CE itself unchanged."""
    agent = fresh_agent()
    res = generate_game(agent, game_idx=3)
    as_targeted(res["episodes"])
    with torch.no_grad():
        minibatch, forward, flat, dchan = _store_and_batch(agent, res["episodes"])
        tg = dchan.set == SET_CODES["targeted"]
        args = _trainer_args(q_weight=0.5)
        plain = distill_losses(agent, minibatch, forward, flat, dchan, _trainer_args())
        with_q = distill_losses(agent, minibatch, forward, flat, dchan, args)
        miss = student_regret(flat.logits_flat[tg], dchan.search_q[tg])
    assert "expected_miss" not in plain[1]
    assert with_q[1]["expected_miss"] == pytest.approx(float(miss.mean()))
    assert with_q[1]["target_ce"] == pytest.approx(plain[1]["target_ce"])
    extra = args.lambda_ce * 0.5 / args.eta * float(miss.mean())
    assert float(with_q[0]) - float(plain[0]) == pytest.approx(extra, rel=1e-4)


def test_searched_calls_average_on_their_own():
    """The targeted loss is the plays' mean plus the bidding decisions'
    mean, so a call weighs the same however many plays share its batch."""
    agent = fresh_agent()
    episodes = _called_ace_games(agent)
    with torch.no_grad():
        minibatch, forward, flat, dchan = _store_and_batch(agent, episodes)
        total, stats = distill_losses(
            agent, minibatch, forward, flat, dchan, _trainer_args(q_weight=0.5)
        )
        halves = []
        for drop in ("targeted", "targeted_bidding"):
            kept = dchan._replace(
                set=dchan.set.masked_fill(dchan.set == SET_CODES[drop], 0.0)
            )
            halves.append(
                distill_losses(
                    agent, minibatch, forward, flat, kept, _trainer_args(q_weight=0.5)
                )
            )
        neither = dchan._replace(
            set=dchan.set.masked_fill(
                (dchan.set == SET_CODES["targeted"])
                | (dchan.set == SET_CODES["targeted_bidding"]),
                0.0,
            )
        )
        rest, _ = distill_losses(
            agent, minibatch, forward, flat, neither, _trainer_args(q_weight=0.5)
        )
    assert stats["target_rows"] > stats["bid_rows"] > 0
    assert halves[0][1]["bid_ce"] == pytest.approx(stats["bid_ce"])
    assert halves[1][1]["target_ce"] == pytest.approx(stats["target_ce"])
    parts = sum(float(h[0]) - float(rest) for h in halves)
    assert float(total) - float(rest) == pytest.approx(parts, rel=1e-4)


def test_cosine_schedule_steps_the_rate():
    assert policy_iteration.cosine_scale(0.0) == 1.0
    assert policy_iteration.cosine_scale(0.5) == pytest.approx(0.5)
    assert policy_iteration.cosine_scale(1.0) == pytest.approx(0.0)
    agent = fresh_agent()
    episodes = []
    for g in range(10, 14):
        episodes.extend(as_targeted(generate_game(agent, game_idx=g)["episodes"]))
    args = _trainer_args(batch_segments=4, buffer_episodes=8)
    seen = []

    def lr_at(frac):
        seen.append(frac)
        agent.set_learning_rates(actor_lr=1e-3 * policy_iteration.cosine_scale(frac))

    _, steps = policy_iteration.run_epoch(agent, episodes, args, True, lr_at=lr_at)
    assert len(seen) == steps > 1
    assert seen[0] == 0.0 and all(0.0 <= f < 1.0 for f in seen)
    assert seen == sorted(seen)
    lr = agent.actor_optimizer.param_groups[0]["lr"]
    assert lr == pytest.approx(1e-3 * policy_iteration.cosine_scale(seen[-1]))


def test_convention_telemetry_rates():
    """convention_rows + accumulate + report on hand-built rows: a defender
    lead holding both classes (also called-suit eligible), a partner lead,
    and an ineligible follow row."""

    agent = fresh_agent()
    n = agent.action_size
    play_ids = [i + 1 for i, name in enumerate(ACTIONS) if name.startswith("PLAY ")]
    from sheepshead.game import TRUMP

    trump_id = next(a for a in play_ids if ACTIONS[a - 1][5:] in TRUMP)
    fail_id = next(a for a in play_ids if ACTIONS[a - 1][5:] not in TRUMP)

    def mask_for(ids):
        m = torch.zeros(n, dtype=torch.bool)
        for a in ids:
            m[a - 1] = True
        return m

    agent.events = [
        {
            "kind": "action",
            "node_class": "std|t0-defender-lead",
            "mask": mask_for([trump_id, fail_id]),
            "conv_cs_ids": [fail_id],
        },
        {
            "kind": "action",
            "node_class": "std|t1-partner-lead",
            "mask": mask_for([trump_id, fail_id]),
            "conv_cs_ids": None,
        },
        {
            "kind": "action",
            "node_class": "std|t1-defender-follow",
            "mask": mask_for([trump_id, fail_id]),
            "conv_cs_ids": None,
        },
    ]
    batch = [(0, 2)]
    kinds = ["action"] * 3
    rows = policy_iteration.convention_rows(agent, batch, kinds)
    assert len(rows) == 3
    assert {e[0] for e in rows[0]} == {"def_trump_lead", "called_suit_lead"}
    assert [e[0] for e in rows[1]] == ["partner_trump_lead"]
    assert rows[2] == []

    # Greedy plays: fail at the defender lead, trump at the partner lead.
    logits = torch.full((3, n), -1e9)
    logits[0, fail_id - 1] = 1.0
    logits[1, trump_id - 1] = 1.0
    logits[2, fail_id - 1] = 1.0
    counts: dict = {}
    policy_iteration.accumulate_conventions(counts, rows, logits)
    report = policy_iteration.convention_report(counts)
    assert report["t0_def_trump_lead_rate"] == 0.0  # led fail, not trump
    assert report["t0_called_suit_lead_rate"] == 100.0  # fail IS the called suit
    assert report["partner_trump_lead_rate"] == 100.0
    assert "t0_partner_trump_lead_rate" not in report  # partner row was t1
    assert report["def_trump_lead_n"] == 1


def test_split_by_game_keeps_siblings_together():
    # 40 synthetic episodes = 8 games of 5; tag each episode with its game.
    episodes = [
        [{"kind": "observation", "game": g}] for g in range(8) for _ in range(5)
    ]
    train, hold = policy_iteration.split_by_game(episodes, holdout_frac=0.25, seed=3)
    assert len(train) + len(hold) == 40
    assert len(hold) == 10  # 2 games x 5 seats
    hold_games = {ep[0]["game"] for ep in hold}
    train_games = {ep[0]["game"] for ep in train}
    assert hold_games.isdisjoint(train_games)
    # deterministic given the seed
    train2, hold2 = policy_iteration.split_by_game(episodes, holdout_frac=0.25, seed=3)
    assert [ep[0]["game"] for ep in hold2] == [ep[0]["game"] for ep in hold]
    with pytest.raises(SystemExit):
        policy_iteration.split_by_game(episodes[:7], 0.25, 3)


def test_run_epoch_steps_and_updates_weights():
    agent = fresh_agent()
    episodes = []
    resolved = 0
    for g in range(10, 20):  # collect until a resolved row exists
        res = generate_game(agent, game_idx=g)
        episodes.extend(as_targeted(res["episodes"]))
        resolved += sum(c["resolved"] for c in res["counts"].values())
        if len(episodes) >= 10 and resolved:
            break
    assert resolved
    ref = agent.encoder.card.weight.detach().clone()
    args = _trainer_args(batch_segments=4, buffer_episodes=16)
    stats, steps = policy_iteration.run_epoch(agent, episodes, args, train=True)
    assert steps > 0
    assert stats["target_rows"] > 0
    assert torch.isfinite(torch.tensor(stats["value_mse"]))
    assert not torch.equal(ref, agent.encoder.card.weight.detach())
    # Eval pass leaves weights untouched.
    ref2 = agent.encoder.card.weight.detach().clone()
    policy_iteration.run_epoch(agent, episodes, args, train=False)
    assert torch.equal(ref2, agent.encoder.card.weight.detach())


@pytest.mark.slow
def test_generator_end_to_end_real_search(tmp_path):
    """Smoke: the real ISMCTS committee through play_corpus_game at a tiny
    budget (uncertified; schema only)."""
    from sheepshead.search.ismcts import ISMCTSConfig, ISMCTSTeacher

    agent = fresh_agent()
    args = worker_state(agent, p_base=0.3, p_min=0.0, p_max=0.3)
    set_worker_state(
        agent,
        ISMCTSTeacher(
            agent,
            ISMCTSConfig(iters={h: 8 for h in ("pick", "partner", "bury", "play")}),
        ),
        args,
    )
    res = play_corpus_game((0, PARTNER_BY_CALLED_ACE))
    assert len(res["episodes"]) == 5
    sets = {
        e["distill_set"] for ep in res["episodes"] for e in ep if e["kind"] == "action"
    }
    assert "retention" in sets


def teardown_function(_fn):
    clear_worker_state()
    random.seed()


# --------------------------------------------------------------------------- #
# Leaster search (Sheepshead_2.0_Plan_202611 section 4)
# --------------------------------------------------------------------------- #
def _leaster_game(**overrides):
    from sheepshead.training import distill_corpus

    agent = always_pass(fresh_agent())
    res = generate_game(agent, **overrides)
    assert res["is_leaster"]
    return res, distill_corpus._W["teacher"]


def test_leaster_play_is_retention_without_the_flag():
    res, committee = _leaster_game()
    plays = [
        ev
        for ep in res["episodes"]
        for ev in ep
        if ev["kind"] == "action" and ev["node_class"].startswith("leaster|")
    ]
    assert plays and committee.calls == []
    assert {ev["distill_set"] for ev in plays} <= {"retention", "none"}
    assert all(
        ev["distill_set"] == "retention" for ev in plays if len(ev["valid_actions"]) > 1
    )


def test_leaster_play_is_searched_to_the_end_of_the_hand():
    res, committee = _leaster_game(search_leasters=True)
    plays = [
        ev
        for ep in res["episodes"]
        for ev in ep
        if ev["kind"] == "action" and ev["node_class"].startswith("leaster|")
    ]
    multi = [ev for ev in plays if len(ev["valid_actions"]) > 1]
    assert multi
    # Every unforced leaster play is searched (p = 1) and none is left on
    # retention; forced plays carry no policy loss, as everywhere.
    assert all(ev["distill_set"] == "searched" for ev in multi)
    assert all(ev["search_q"] is not None for ev in multi)
    assert all(
        ev["distill_set"] == "none" for ev in plays if len(ev["valid_actions"]) == 1
    )
    # Terminal rollouts on every leaster search: the labels never read the
    # oracle.
    assert len(committee.calls) == len(multi)
    assert all(
        leaster and depth == LEASTER_D_ROLLOUT for leaster, depth in committee.calls
    )
    # One role for every seat, whoever holds the JD or the called card.
    roles = {ev["node_class"].split("|")[1].split("-")[1] for ev in plays}
    assert roles == {"solo"}
    # The bidding heads stay on retention: every PASS that had a choice.
    passes = [
        ev
        for ep in res["episodes"]
        for ev in ep
        if ev["kind"] == "action" and ev["node_class"] == "pick"
    ]
    assert passes and all(ev["distill_set"] == "retention" for ev in passes)


def test_a_standard_game_keeps_its_rollout_depth_under_the_flag():
    from sheepshead.training import distill_corpus

    agent = fresh_agent()
    for game_idx in range(6):
        res = generate_game(agent, game_idx=game_idx, search_leasters=True)
        if not res["is_leaster"]:
            break
    assert not res["is_leaster"]
    calls = distill_corpus._W["teacher"].calls
    assert calls and all(not leaster and depth == 1 for leaster, depth in calls)


def _called_ace_games(agent, **overrides) -> list:
    """Targeted episodes of a few called-ace games, their calls searched."""
    return [
        ep
        for i in range(8)
        for ep in as_targeted(
            generate_game(agent, game_idx=i, search_calls=True, **overrides)["episodes"]
        )
    ]


def _bidding_sets(episodes) -> dict[str, set[str]]:
    sets: dict[str, set[str]] = {}
    for ev in (e for ep in episodes for e in ep if e["kind"] == "action"):
        head = infer_head(ev["valid_actions"])
        if head != "play" and len(ev["valid_actions"]) > 1:
            sets.setdefault(head, set()).add(ev["distill_set"])
    return sets


def test_called_ace_calls_are_searched_whatever_the_play_schedule():
    agent = fresh_agent()
    episodes = [
        ep
        for i in range(8)
        for ep in generate_game(
            agent, game_idx=i, search_calls=True, p_base=0.0, p_min=0.0
        )["episodes"]
    ]
    sets = _bidding_sets(episodes)
    assert sets["partner"] == {"searched"}
    assert sets["pick"] == sets["bury"] == {"retention"}
    calls = [
        e
        for ep in episodes
        for e in ep
        if e["kind"] == "action" and e["distill_set"] == "searched"
    ]
    for call in calls:
        assert len(call["search_q"]) == len(call["valid_actions"])


def test_jack_of_diamonds_partner_choices_are_searched_too():
    agent = fresh_agent()
    worker_state(agent, search_calls=True)
    episodes = [
        ep for i in range(8) for ep in play_corpus_game((i, PARTNER_BY_JD))["episodes"]
    ]
    sets = _bidding_sets(episodes)
    assert sets["partner"] == {"searched"}
    assert sets["pick"] == sets["bury"] == {"retention"}


def test_calls_are_retention_without_the_flag():
    agent = fresh_agent()
    episodes = [ep for i in range(8) for ep in generate_game(agent, i)["episodes"]]
    assert _bidding_sets(episodes)["partner"] == {"retention"}


def test_only_a_training_pass_renames_the_suits(monkeypatch):
    agent = fresh_agent()
    episodes = _called_ace_games(agent)
    renamed = []
    monkeypatch.setattr(
        policy_iteration,
        "rename_episode",
        lambda ep, renaming: renamed.append(renaming) or ep,
    )
    for train, on, expected in ((False, True, 0), (True, False, 0), (True, True, 40)):
        renamed.clear()
        policy_iteration.run_epoch(
            agent, episodes, _trainer_args(rename_suits=on), train=train
        )
        assert len(renamed) == expected
    assert len({tuple(r.items()) for r in renamed}) > 1
