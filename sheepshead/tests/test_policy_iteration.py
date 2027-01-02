"""Search-Q policy iteration (training/policy_iteration.py): the tilt
target, the targeted corpus, the staged distill and the cert, exercised on
scripted-committee corpora from a real agent.
"""

import json
import os
import shutil

import numpy as np
import pytest
import torch

from sheepshead.game import ACTIONS
from sheepshead.rl.corpus_rows import TARGETED_SUBDIR, sorted_valid_to_dense
from sheepshead.tests.distill_test_helpers import fresh_agent, generate_game
from sheepshead.training import policy_iteration as tpi
from sheepshead.training.distill_corpus import ROW_SCHEMA_VERSION, file_sha16
from sheepshead.training.policy_iteration import (
    PolicyIterationArgs,
    searched_rows,
    tilt_target,
)


def _corpus(agent, game_indices):
    episodes, games = [], []
    for g in game_indices:
        res = generate_game(agent, game_idx=g, search_leasters=True)
        episodes.extend(res["episodes"])
        games.append(
            {
                "game": g,
                "mode": res["mode"],
                "is_leaster": res["is_leaster"],
                "alone_called": res["alone_called"],
            }
        )
    return {"episodes": episodes, "games": games}


def _played_by(targeted_dir, ckpt) -> None:
    """The targeted manifest's record of the chunk's player, which a distill
    with replay checks against --ckpt."""
    (targeted_dir / "manifest.json").write_text(
        json.dumps({"ckpt_sha256_16": file_sha16(str(ckpt))})
    )


def _write_corpus(tmp_path, agent, game_indices):
    ckpt = tmp_path / "theta_k.pt"
    agent.save(str(ckpt))
    shard = _corpus(agent, game_indices)
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    torch.save(shard, corpus_dir / "corpus_0000.pt")
    (corpus_dir / "manifest.json").write_text(
        json.dumps(
            {
                "row_schema": ROW_SCHEMA_VERSION,
                "ckpt": str(ckpt),
                "shards": [{"path": "corpus_0000.pt"}],
            }
        )
    )
    return shard, corpus_dir, ckpt


def test_tilt_identities():
    """A zero advantage returns the prior; one unit of eta is one nat; the
    clip bounds the move; illegal actions get nothing."""
    prior = torch.tensor([[0.5, 0.3, 0.2, 0.0]])
    legal = torch.tensor([[True, True, True, False]])
    same, z = tilt_target(prior, torch.zeros(1, 4), legal, eta=0.01, tilt_max=8.0)
    assert torch.allclose(same, prior) and float(z.abs().max()) == 0.0
    adv = torch.tensor([[0.01, 0.0, -0.01, 5.0]])
    target, z = tilt_target(prior, adv, legal, eta=0.01, tilt_max=8.0)
    assert z[0].tolist() == pytest.approx([1.0, 0.0, -1.0, 0.0])
    expected = torch.tensor([0.5 * np.e, 0.3, 0.2 / np.e])
    assert torch.allclose(target[0, :3], expected / expected.sum(), atol=1e-6)
    assert float(target[0, 3]) == 0.0
    _, z = tilt_target(prior, 100 * adv, legal, eta=0.01, tilt_max=8.0)
    assert z[0].tolist() == pytest.approx([8.0, 0.0, -8.0, 0.0])


def test_a_disastrous_option_does_not_tie_the_good_ones():
    """Two calls a few nats apart beside a hopeless ALONE: measured from the
    best, the better call keeps its lead; from the mean, both hit the clip
    and the target forgets which was better."""
    prior = torch.tensor([[0.45, 0.45, 0.1]])
    legal = torch.ones(1, 3, dtype=torch.bool)
    q = torch.tensor([[0.10, 0.05, -1.0]])
    knobs = dict(eta=0.014, tilt_max=PolicyIterationArgs.tilt_max)
    from_best, _ = tilt_target(prior, q - q.max(), legal, **knobs)
    from_mean, _ = tilt_target(prior, q - q.mean(), legal, **knobs)
    assert from_best[0, 0] / from_best[0, 1] == pytest.approx(np.exp(0.05 / 0.014))
    assert from_mean[0, 0] / from_mean[0, 1] == pytest.approx(1.0)


def test_searched_rows_measure_q_from_the_best_action():
    agent = fresh_agent()
    shard = _corpus(agent, [3])
    rows = searched_rows([shard], len(ACTIONS))
    assert len(rows["refs"]) == len(rows["node_class"]) > 0
    for r, (shard_idx, ep_idx, ev_idx) in enumerate(rows["refs"]):
        event = shard["episodes"][ep_idx][ev_idx]
        assert shard_idx == 0 and event["distill_set"] == "searched"
        valid = sorted(event["valid_actions"])
        legal = rows["legal"][r]
        assert legal.nonzero().flatten().tolist() == [a - 1 for a in valid]
        q = np.asarray(event["search_q"])
        assert torch.allclose(
            rows["advantage"][r][legal], torch.tensor(q - q.max(), dtype=torch.float32)
        )
        assert rows["prior"][r].tolist() == pytest.approx(
            sorted_valid_to_dense(event["anchor_probs"], valid, len(ACTIONS))
        )


def test_the_target_refuses_a_network_that_did_not_play_the_corpus(tmp_path):
    _, corpus_dir, ckpt = _write_corpus(tmp_path, fresh_agent(), [3])
    manifest = json.loads((corpus_dir / "manifest.json").read_text())
    (corpus_dir / "manifest.json").write_text(
        json.dumps({**manifest, "ckpt_sha256_16": "another"})
    )
    args = PolicyIterationArgs(
        stage="target",
        ckpt=str(ckpt),
        out_dir=str(tmp_path),
        corpus_dir=str(corpus_dir),
    )
    with pytest.raises(SystemExit, match="was played by another"):
        tpi.stage_target(args)


def test_end_to_end_stages_on_tiny_corpus(tmp_path):
    agent = fresh_agent()
    shard, corpus_dir, ckpt = _write_corpus(tmp_path, agent, [3, 4, 5])
    n_searched = sum(
        1
        for ep in shard["episodes"]
        for e in ep
        if e.get("kind") == "action" and e["distill_set"] == "searched"
    )
    out_dir = tmp_path / "iter1"
    rc = tpi.main(
        [
            "all",
            "--corpus-dir",
            str(corpus_dir),
            "--ckpt",
            str(ckpt),
            "--out-dir",
            str(out_dir),
            "--buffer-episodes",
            "10",
            "--batch-segments",
            "4",
            "--holdout-frac",
            "0.34",
            "--probe-games",
            "0",
            "--trunk-epochs",
            "1",
            "--head-epochs",
            "0",
            "--no-oracle",
        ]
    )
    assert rc == 0
    targeted = torch.load(
        out_dir / TARGETED_SUBDIR / "corpus_0000.pt", weights_only=False
    )
    relabeled = 0
    for ep in targeted["episodes"]:
        for e in ep:
            if e.get("kind") != "action" or e["distill_set"] != "targeted":
                continue
            relabeled += 1
            assert e["has_search_target"]
            assert len(e["search_target"]) == len(e["valid_actions"])
            assert sum(e["search_target"]) == pytest.approx(1.0, abs=1e-5)
            assert e["pi_kl_to_prior"] >= -1e-6 and e["pi_z_max"] <= 16.0
    assert relabeled == n_searched
    report = json.loads((out_dir / "target_report.json").read_text())
    assert report["rows"] == n_searched and 0.0 <= report["frac_z_clipped"] <= 1.0
    assert report["eta"] == 0.014 and report["kl_target_prior_p50"] > 0.0
    manifest = json.loads((out_dir / TARGETED_SUBDIR / "manifest.json").read_text())
    assert manifest["policy_iteration_target"]["rows"] == n_searched
    assert os.path.exists(out_dir / "distill_epoch1.pt")
    log = [
        json.loads(line)
        for line in (out_dir / "distill_log.jsonl").read_text().splitlines()
    ]
    train = next(r for r in log if r["kind"] == "train")
    assert train["target_rows"] > 0 and train["retention_rows"] > 0
    assert np.isfinite(train["target_ce"])
    best = json.loads((out_dir / "distill_best.json").read_text())
    assert best["best_epoch"] == 1  # the last epoch of the schedule


def test_distill_runs_the_full_schedule_and_certifies_the_last_epoch(tmp_path):
    """The candidate is the last epoch of the schedule; held-out target KL
    is recorded (epoch 0 and every epoch) for the fidelity check but
    selects nothing. On a tiny corpus with a large coefficient the
    projection moves the policy toward the targets (holdout target KL
    falls from epoch 0)."""
    agent = fresh_agent()
    ckpt = tmp_path / "theta_k.pt"
    agent.save(str(ckpt))
    shard = _corpus(agent, [3, 4, 5])
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    torch.save(shard, corpus_dir / "corpus_0000.pt")
    (corpus_dir / "manifest.json").write_text(
        json.dumps(
            {"row_schema": ROW_SCHEMA_VERSION, "shards": [{"path": "corpus_0000.pt"}]}
        )
    )
    out_dir = tmp_path / "iter"
    rc = tpi.main(
        [
            "all",
            "--corpus-dir",
            str(corpus_dir),
            "--ckpt",
            str(ckpt),
            "--out-dir",
            str(out_dir),
            "--buffer-episodes",
            "10",
            "--batch-segments",
            "4",
            "--holdout-frac",
            "0.34",
            "--probe-games",
            "0",
            "--no-oracle",
            "--trunk-epochs",
            "1",
            "--head-epochs",
            "2",
            "--lambda-ce",
            "5",
            "--lr",
            "1e-3",
        ]
    )
    assert rc == 0
    rows = [
        json.loads(line)
        for line in (out_dir / "distill_log.jsonl").read_text().splitlines()
    ]
    hold = {r["epoch"]: r for r in rows if r["kind"] == "holdout"}
    assert 0 in hold and 1 in hold
    assert hold[1]["target_kl"] < hold[0]["target_kl"]
    best = json.loads((out_dir / "distill_best.json").read_text())
    assert best["best_epoch"] == 3  # 1 trunk + 2 head epochs: the last one
    assert best["best_epoch_by_kl"] >= 1
    assert best["checkpoint"].endswith("distill_epoch3.pt")
    log_text = (out_dir / "policy_iteration.log").read_text()
    assert "[distill epoch 1] trunk, lr" in log_text
    assert "[distill epoch 2] bilinear head only" in log_text


def test_target_fails_loudly_on_a_corpus_without_searched_rows(tmp_path):
    """An all-retention corpus (a schedule that never fired) must stop the
    stage with a readable message rather than an empty-tensor error."""
    agent = fresh_agent()
    ckpt = tmp_path / "theta_k.pt"
    agent.save(str(ckpt))
    shard = _corpus(agent, [3, 4])
    for ep in shard["episodes"]:
        for e in ep:
            if e.get("kind") == "action":
                e["distill_set"] = "retention"
                e.pop("search_q", None)
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    torch.save(shard, corpus_dir / "corpus_0000.pt")
    (corpus_dir / "manifest.json").write_text(
        json.dumps(
            {"row_schema": ROW_SCHEMA_VERSION, "shards": [{"path": "corpus_0000.pt"}]}
        )
    )
    with pytest.raises(SystemExit, match="no searched rows"):
        tpi.main(
            [
                "target",
                "--corpus-dir",
                str(corpus_dir),
                "--ckpt",
                str(ckpt),
                "--out-dir",
                str(tmp_path / "iter"),
            ]
        )


@pytest.mark.slow
def test_cert_stage_records_battery_and_enforces_bars(tmp_path):
    """The cert stage on a fresh agent: the battery runs (probes of the
    candidate and of theta_k, the duplicate h2h with its leaster-hand read)
    and --no-bars records the same battery without enforcing it. Which bars
    a random policy misses on two games is luck; the bars themselves are
    tested where their inputs are controlled (test_cert_theta_k)."""
    agent = fresh_agent()
    theta = tmp_path / "theta_k.pt"
    agent.save(str(theta))
    torch.manual_seed(9)
    cand = tmp_path / "cand.pt"
    fresh_agent().save(str(cand))
    common = [
        "cert",
        "--ckpt",
        str(theta),
        "--out-dir",
        str(tmp_path / "iter"),
        "--candidate",
        str(cand),
        "--cert-games",
        "2",
        "--cert-seeds",
        "1",
        "--h2h-deals",
        "2",
    ]
    assert tpi.main(common) == 0
    cert = json.loads((tmp_path / "iter" / "cert.json").read_text())
    assert cert["bars_enforced"] is True
    assert cert["passed"] is (not cert["failures"])
    assert set(cert["theta_k_probe_means"]) == set(cert["probe_means"])
    assert cert["play_logit_spread_drop"] == pytest.approx(
        cert["theta_k_probe_means"]["play_logit_spread_med"]
        - cert["probe_means"]["play_logit_spread_med"]
    )
    assert set(cert["jd_reveal"]) == {"candidate", "theta_k"}
    assert set(cert["h2h"]) >= {"edge", "se", "modes", "leaster"}
    assert cert["h2h"]["leaster"]["n"] >= 0
    assert set(cert["probe_means"]) >= {"partner_trump_lead_rate", "t0_trump_lead_rate"}
    assert tpi.main(common + ["--no-bars"]) == 0
    relaxed = json.loads((tmp_path / "iter" / "cert.json").read_text())
    assert relaxed["bars_enforced"] is False and relaxed["passed"] is True
    # The h2h gate is non-inferiority (§20.14 step 5): a candidate at parity
    # with theta_k does not fail it.
    assert not any("inferior" in f for f in relaxed["failures"])
    assert relaxed["compounding"]["source"] in ("h2h", "searched_only")
    assert relaxed["h2h"]["edge"] + 2.0 * relaxed["h2h"]["se"] >= 0.0


def test_fmt_probe_handles_the_per_trick_lists():
    """The distill-epoch probe line must survive the probe's list-valued
    per-trick keys (763237e); a scalar-only format string crashed the
    stage at epoch 1 on 2026-10-06."""
    line = tpi.fmt_probe(
        {"pick_rate": 35.25, "seen_trump_recall_by_trick": [100.0, 99.5, 0.0]}
    )
    assert line == "pick_rate 35.2  seen_trump_recall_by_trick 100/100/0"


def test_pass_slices_draw_the_budget_in_full_shuffles():
    assert tpi.pass_slices(30, 10) == [10, 10, 10]  # no replay: plain epochs
    assert tpi.pass_slices(10, 25) == [10]  # one update's games, a bigger window
    assert tpi.pass_slices(60, 25) == [25, 25, 10]
    assert tpi.pass_slices(0, 25) == []
    with pytest.raises(ValueError):
        tpi.pass_slices(10, 0)


def _replay_distill(tmp_path, current, replayed, trunk_epochs) -> str:
    """A cosine distill of the ``current`` games' chunk with the
    ``replayed`` games' chunk in its window; returns its out dir."""
    agent = fresh_agent()
    _, corpus_dir, ckpt = _write_corpus(tmp_path, agent, current)
    replay = tmp_path / "replay"
    replay.mkdir()
    torch.save(_corpus(agent, replayed), replay / "corpus_0000.pt")
    out_dir = tmp_path / "iter"
    targeted = out_dir / TARGETED_SUBDIR
    targeted.mkdir(parents=True)
    torch.save(
        torch.load(corpus_dir / "corpus_0000.pt", weights_only=False),
        targeted / "corpus_0000.pt",
    )
    _played_by(targeted, ckpt)
    rc = tpi.main(
        [
            "distill",
            "--corpus-dir",
            str(corpus_dir),
            "--ckpt",
            str(ckpt),
            "--out-dir",
            str(out_dir),
            "--buffer-episodes",
            "10",
            "--batch-segments",
            "4",
            "--holdout-frac",
            "0",
            "--probe-games",
            "0",
            "--no-oracle",
            "--trunk-epochs",
            str(trunk_epochs),
            "--head-epochs",
            "0",
            "--replay-dirs",
            str(replay),
            "--lr-schedule",
            "cosine",
        ]
    )
    assert rc == 0
    return str(out_dir)


def test_replay_draws_the_epochs_budget_from_the_whole_window(tmp_path):
    """With a replayed corpus each epoch's worth of the current corpus's
    episodes comes from the whole window: here two trunk epochs are one
    pass, cut short of the whole window."""
    out_dir = _replay_distill(tmp_path, [3, 4], [5, 6, 7], trunk_epochs=2)
    with open(os.path.join(out_dir, "policy_iteration.log")) as f:
        log_text = f.read()
    # 2 games (10 episodes) current, 3 replayed: a window of 25, and a
    # budget of 2 x 10 = 20 episodes, so one pass cut to 20.
    assert "[distill epoch 1] trunk, lr 3e-05, 20 of 25 episodes" in log_text
    assert "[distill epoch 2]" not in log_text
    with open(os.path.join(out_dir, "distill_best.json")) as f:
        best = json.load(f)
    assert best["best_epoch"] == 1
    assert best["checkpoint"].endswith("distill_epoch1.pt")


def test_a_dose_of_a_shuffle_and_a_fraction_runs_one_cosine_to_zero(
    tmp_path, monkeypatch
):
    """The 2.1 dose at a full window, 20 passes per new game over 12
    updates' games, is 1.67 shuffles: one full pass, then one cut to two
    thirds. Here 1 game current and 2 replayed (a window of 15 episodes)
    at 5 epochs draws 25, the same 1.67. The cosine runs once across both
    passes: it does not restart at the second, and the cut-short pass
    ends it at zero."""
    progress: list[float] = []
    real_scale = tpi.cosine_scale

    def recording_scale(p: float) -> float:
        progress.append(p)
        return real_scale(p)

    monkeypatch.setattr(tpi, "cosine_scale", recording_scale)
    # The rate before each step is set from the episodes already passed;
    # calling a pass's schedule with all of them passed reads where the
    # pass leaves it.
    schedules, starts = [], []
    real_epoch = tpi.run_epoch

    def recording_epoch(*args, **kwargs):
        if kwargs.get("lr_at") is not None:
            schedules.append(kwargs["lr_at"])
            starts.append(len(progress))
        return real_epoch(*args, **kwargs)

    monkeypatch.setattr(tpi, "run_epoch", recording_epoch)
    out_dir = _replay_distill(tmp_path, [3], [5, 6], trunk_epochs=5)
    with open(os.path.join(out_dir, "policy_iteration.log")) as f:
        log_text = f.read()
    assert "[distill epoch 1] trunk, lr 3e-05\n" in log_text
    assert "[distill epoch 2] trunk, lr 3e-05, 10 of 15 episodes" in log_text
    assert "[distill epoch 3]" not in log_text
    assert len(schedules) == 2
    steps = list(progress)
    # One schedule from 0, rising at every step, the second pass
    # starting where the first left off: 15 of 25 episodes, 0.6.
    assert steps[0] == 0.0 and steps == sorted(steps) and len(set(steps)) == len(steps)
    assert all(p < 1.0 for p in steps)
    assert starts[0] == 0 and steps[starts[1]] == pytest.approx(0.6)
    schedules[0](1.0)
    assert progress[-1] == pytest.approx(0.6)
    schedules[1](1.0)
    assert progress[-1] == pytest.approx(1.0)
    assert real_scale(progress[-1]) == pytest.approx(0.0)


def _fingerprint(episode) -> tuple:
    actions = tuple(e["action"] for e in episode if e["kind"] == "action")
    first = next(e for e in episode if e["kind"] == "action")
    return actions, first["state"]["hand_ids"].tobytes()


def _distill_argv(corpus_dir, ckpt, out_dir, *extra):
    return [
        "distill",
        "--corpus-dir",
        str(corpus_dir),
        "--ckpt",
        str(ckpt),
        "--out-dir",
        str(out_dir),
        "--buffer-episodes",
        "10",
        "--batch-segments",
        "4",
        "--probe-games",
        "0",
        "--no-oracle",
        "--trunk-epochs",
        "1",
        "--head-epochs",
        "0",
        *extra,
    ]


def test_the_first_updates_held_out_games_never_reach_a_later_buffer(
    tmp_path, monkeypatch
):
    """Update 1 holds games out and names them; update 2 replays update 1's
    chunk and leaves them out of every training buffer, after update 1's
    directory has moved as well: the holdout names its corpus relative to
    itself."""
    agent = fresh_agent()
    ckpt = tmp_path / "theta.pt"
    agent.save(str(ckpt))
    first, second = tmp_path / "update1", tmp_path / "update2"
    for out, games in ((first, [3, 4, 5, 6, 7, 8]), (second, [9, 10])):
        (out / TARGETED_SUBDIR).mkdir(parents=True)
        torch.save(_corpus(agent, games), out / TARGETED_SUBDIR / "corpus_0000.pt")
        _played_by(out / TARGETED_SUBDIR, ckpt)
    assert tpi.main(_distill_argv(tmp_path, ckpt, first, "--holdout-frac", "0.34")) == 0
    held = json.loads((first / "holdout_games.json").read_text())
    assert len(held["games"]) == 2
    assert held["targeted"] == TARGETED_SUBDIR
    shard = torch.load(first / TARGETED_SUBDIR / "corpus_0000.pt", weights_only=False)
    numbers = tpi.game_indices_of(shard)
    held_prints = {
        _fingerprint(ep)
        for n, ep in zip(numbers, shard["episodes"])
        if n in held["games"]
    }
    assert len(held_prints) == 10
    moved = tmp_path / "moved" / "update1"
    moved.parent.mkdir()
    shutil.move(first, moved)
    first = moved

    stored = []
    store = tpi.store_episodes

    def recording(agent, episodes):
        stored.extend(_fingerprint(ep) for ep in episodes)
        store(agent, episodes)

    monkeypatch.setattr(tpi, "store_episodes", recording)
    rc = tpi.main(
        _distill_argv(
            tmp_path,
            ckpt,
            second,
            "--holdout-frac",
            "0",
            "--replay-dirs",
            str(first / TARGETED_SUBDIR),
            "--exclude-games",
            str(first / "holdout_games.json"),
            "--trunk-epochs",
            "3",
        )
    )
    assert rc == 0
    assert stored and not held_prints & set(stored)
    # The window was 2 + 4 games; three passes' worth of the 2 new games is
    # one pass over it.
    assert len(stored) == 30
    log_text = (second / "policy_iteration.log").read_text()
    assert "(2 held-out games left out)" in log_text


def test_held_out_games_resolve_their_corpus_from_the_files_real_directory(
    tmp_path,
):
    """A relative name is read against the file's real directory, through
    a symlinked one; an absolute name, as older runs recorded, as itself."""
    real = tmp_path / "archive" / "update1"
    (real / TARGETED_SUBDIR).mkdir(parents=True)
    (real / "holdout_games.json").write_text(
        json.dumps({"targeted": TARGETED_SUBDIR, "games": [3, 4]})
    )
    link = tmp_path / "update1"
    link.symlink_to(real)
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"targeted": "/elsewhere/targeted", "games": [1]}))
    held = tpi.held_out_games(
        os.pathsep.join([str(link / "holdout_games.json"), str(old)])
    )
    assert held == {
        os.path.realpath(real / TARGETED_SUBDIR): {3, 4},
        "/elsewhere/targeted": {1},
    }


def test_held_out_games_of_a_corpus_not_replayed_are_refused(tmp_path):
    """Held-out games that match no replayed corpus would leave nothing
    out, silently: the distill refuses them instead."""
    agent = fresh_agent()
    ckpt = tmp_path / "theta.pt"
    agent.save(str(ckpt))
    current = tmp_path / "update2"
    (current / TARGETED_SUBDIR).mkdir(parents=True)
    torch.save(_corpus(agent, [9, 10]), current / TARGETED_SUBDIR / "corpus_0000.pt")
    _played_by(current / TARGETED_SUBDIR, ckpt)
    holdout = tmp_path / "update1" / "holdout_games.json"
    holdout.parent.mkdir()
    holdout.write_text(json.dumps({"targeted": TARGETED_SUBDIR, "games": [3]}))
    argv = _distill_argv(
        tmp_path, ckpt, current, "--holdout-frac", "0", "--exclude-games", str(holdout)
    )
    with pytest.raises(SystemExit, match="does not replay"):
        tpi.main(argv)


def test_a_replayed_chunk_trains_its_bidding_rows_on_the_starting_network(
    tmp_path, monkeypatch
):
    """An iteration's first update after a bidding phase: the replayed chunk
    was played before the phase, and its retention rows train with anchors
    from the network the update starts from (the bidding phase's result),
    the current chunk's with its own. Files on disk are not changed."""
    before = fresh_agent()  # played the earlier chunk
    after = fresh_agent()  # the bidding phase moved the heads
    with torch.no_grad():
        for prm in after.actor.parameters():
            prm.add_(0.05 * torch.randn_like(prm))
    ckpt = tmp_path / "after.pt"
    after.save(str(ckpt))
    earlier, current = tmp_path / "earlier", tmp_path / "current"
    for out, agent, games in ((earlier, before, [3, 4]), (current, after, [5])):
        (out / TARGETED_SUBDIR).mkdir(parents=True)
        torch.save(_corpus(agent, games), out / TARGETED_SUBDIR / "corpus_0000.pt")
    _played_by(current / TARGETED_SUBDIR, ckpt)
    earlier_shard = earlier / TARGETED_SUBDIR / "corpus_0000.pt"
    on_disk = earlier_shard.read_bytes()
    stored = torch.load(earlier_shard, weights_only=False)
    expected = torch.load(earlier_shard, weights_only=False)
    tpi.refresh_retention_anchors(after, expected["episodes"])
    prints = {_fingerprint(ep): ep for ep in expected["episodes"]}
    old = {_fingerprint(ep): ep for ep in stored["episodes"]}
    seen = []
    store = tpi.store_episodes

    def recording(agent, episodes):
        for ep in episodes:
            if _fingerprint(ep) in prints:
                seen.append(ep)
        store(agent, episodes)

    monkeypatch.setattr(tpi, "store_episodes", recording)
    argv = _distill_argv(tmp_path, ckpt, current, "--holdout-frac", "0")
    assert tpi.main([*argv, "--replay-dirs", str(earlier / TARGETED_SUBDIR)]) == 0
    rows = 0
    for ep in seen:
        for ev, want, was in zip(ep, prints[_fingerprint(ep)], old[_fingerprint(ep)]):
            if ev["kind"] == "action" and ev.get("distill_set") == "retention":
                rows += 1
                assert ev["anchor_probs"] == pytest.approx(
                    want["anchor_probs"], abs=1e-6
                )
                assert ev["anchor_probs"] != pytest.approx(
                    was["anchor_probs"], abs=1e-6
                )
    assert rows > 0
    assert earlier_shard.read_bytes() == on_disk
    log_text = (current / "policy_iteration.log").read_text()
    assert "refreshed the replayed retention anchors from --ckpt" in log_text
    refresh = next(
        json.loads(line)
        for line in (current / "distill_log.jsonl").read_text().splitlines()
        if json.loads(line)["kind"] == "refresh"
    )
    assert refresh["heads"]["pick"]["rows"] > 0


def test_replaying_beside_a_chunk_another_network_played_is_refused(tmp_path):
    agent = fresh_agent()
    ckpt = tmp_path / "theta.pt"
    agent.save(str(ckpt))
    other = tmp_path / "other.pt"
    fresh_agent().save(str(other))
    other.write_bytes(other.read_bytes() + b"different")
    earlier, current = tmp_path / "earlier", tmp_path / "current"
    for out, games in ((earlier, [3]), (current, [4])):
        (out / TARGETED_SUBDIR).mkdir(parents=True)
        torch.save(_corpus(agent, games), out / TARGETED_SUBDIR / "corpus_0000.pt")
    _played_by(current / TARGETED_SUBDIR, other)
    argv = _distill_argv(tmp_path, ckpt, current, "--holdout-frac", "0")
    with pytest.raises(SystemExit, match="the current chunk was played by"):
        tpi.main([*argv, "--replay-dirs", str(earlier / TARGETED_SUBDIR)])
