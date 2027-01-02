"""One policy-iteration update's steps in the program, through fake
stages: corpus seeds and resumes, the replay window of whole updates, and
what a relaunch skips, restarts or sends for review."""

import json
import os

import pytest

from sheepshead.tests.program_test_helpers import (
    FakeStages,
    earlier_updates,
    make_program,
    touch,
)
from sheepshead.training.program_config import FinalConfig, ProgramConfig
from sheepshead.training.program_run import NeedsReview, StopAfter
from sheepshead.training.run_training_program import Program


def test_a_partial_corpus_is_resumed_not_restarted(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
    touch("theta.pt")
    p._run = FakeStages(p, partial=True)
    with pytest.raises(StopAfter, match="cut short"):
        p.run_iteration(1, "theta.pt")
    p._run = fake = FakeStages(p)
    with pytest.raises(StopAfter):  # the cert
        p.run_iteration(1, "theta.pt")
    cmds = fake.of("corpus")
    assert "sheepshead.training.distill_corpus" in cmds[0]
    assert "--resume" in cmds[0]
    # The 2.0 corpus searches leasters.
    assert "--search-leasters" in cmds[0]
    # Since 2.2 the corpus searches the partner choice too.
    assert "--search-calls" in cmds[0]
    # Its search weights worlds by plays, from pools sized by ESS, and lets
    # the policy choose the picker's bury.
    for flag in ("--play-weight-exponent", "--pool-ess-fraction"):
        assert cmds[0][cmds[0].index(flag) + 1] == "0.25"
    assert "--policy-discards" in cmds[0]


def test_every_update_deals_games_of_its_own():
    """The deals the corpus generator makes for the first three
    iterations' updates under the default seeds: no deal (five hands and
    the blind) repeats, within an update or across them."""
    from sheepshead.game import PARTNER_BY_CALLED_ACE, PARTNER_BY_JD
    from sheepshead.training.distill_corpus import corpus_game

    pi = ProgramConfig(run_name="x").policy_iteration
    seen = {}
    for k in (1, 2, 3):
        for j in range(1, pi.updates_in(k) + 1):
            seed = pi.corpus_seed_base + pi.update_number(k, j)
            for g in range(60):
                mode = PARTNER_BY_CALLED_ACE if g % 2 == 0 else PARTNER_BY_JD
                game, _ = corpus_game(seed, g, mode)
                deal = (tuple(tuple(p.hand) for p in game.players), tuple(game.blind))
                assert deal not in seen, (k, j, g, seen.get(deal))
                seen[deal] = (k, j, g)
    assert len(seen) == 9 * 60
    # Iteration 1's update keeps the seed C1 was searched with.
    assert pi.corpus_seed_base + pi.update_number(1, 1) == 20260903


def test_a_corpus_seed_is_never_reused(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
    pi = p.cfg.policy_iteration
    iterations = p.state["policy_iteration"]["iterations"]
    iterations["1"] = {"updates": {"1": {"seed": pi.corpus_seed_base + 2}}}
    with pytest.raises(NeedsReview, match="already iter 1 update 1"):
        p.run_update(2, 1, "theta.pt", iterations.setdefault("2", {}))


def test_a_corpus_made_with_another_seed_is_refused(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
    corpus_dir = os.path.join(p.paths.update_dir(1, 1), "corpus")
    os.makedirs(corpus_dir)
    with open(os.path.join(corpus_dir, "manifest.json"), "w") as f:
        json.dump({"kept_games": 1, "config": {"seed": 7}}, f)
    with pytest.raises(NeedsReview, match="made with seed 7"):
        p.run_update(1, 1, "theta.pt", {})


def _windows(p, k, j):
    w = p._window(k, j)
    name = {
        os.path.join(p.paths.update_dir(kk, jj), "targeted"): (kk, jj)
        for kk in range(1, 6)
        for jj in range(1, 5)
    }
    return [name[d] for d in w.replay], w.exclude


def test_the_window_holds_whole_updates_in_run_order(tmp_path, monkeypatch):
    """Default: 12 updates, every earlier chunk replayed whole (its
    retention anchors refreshed at training). The first update's held-out
    games are left out while it is in the window."""
    p = make_program(tmp_path, monkeypatch)
    held = os.path.join(p.paths.update_dir(1, 1), "holdout_games.json")
    os.makedirs(os.path.dirname(held))
    open(held, "w").close()
    assert _windows(p, 1, 1) == ([], [])
    assert _windows(p, 2, 1) == ([(1, 1)], [held])
    assert _windows(p, 2, 3) == ([(1, 1), (2, 1), (2, 2)], [held])
    assert p.cfg.policy_iteration.update_number(4, 3) == 12
    replay, exclude = _windows(p, 4, 3)  # update 12: all eleven before
    assert len(replay) == 11 and replay[0] == (1, 1) and replay[-1] == (4, 2)
    assert exclude == [held]
    replay, exclude = _windows(p, 5, 1)  # update 14: (1, 1) and (2, 1) left
    assert len(replay) == 11 and replay[0] == (2, 2) and exclude == []


def test_the_smoke_window_covers_replay_and_leaving(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch, ProgramConfig.smoke_config("s"))
    assert p.cfg.policy_iteration.window_updates() == 2
    assert _windows(p, 2, 1)[0] == [(1, 1)]
    assert _windows(p, 2, 2)[0] == [(2, 1)]  # (1, 1) has left


def test_the_window_must_be_whole_updates():
    pi = ProgramConfig(run_name="x").policy_iteration
    pi.window_games = 80_000
    with pytest.raises(ValueError, match="whole number of updates"):
        pi.window_updates()
    pi.window_games = 3_000
    with pytest.raises(ValueError):
        pi.window_updates()


def test_a_missing_window_chunk_is_a_review(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
    touch("theta.pt")
    p._run = FakeStages(p)
    # Iteration 1's update is on record, but its chunk is not on disk.
    iterations = p.state["policy_iteration"]["iterations"]
    iterations["1"] = {"updates": {"1": {"policy_in": "theta.pt"}}}
    with pytest.raises(NeedsReview, match="window's .*update1/targeted has no targets"):
        p.run_update(2, 1, "theta.pt", {})


def _one_update(tmp_path, monkeypatch, **fake):
    p = make_program(tmp_path, monkeypatch)
    touch("theta.pt")
    p._run = FakeStages(p, **fake)
    p.run_update(1, 1, "theta.pt", {})
    return p


def test_a_relaunch_skips_an_update_done_from_the_same_inputs(tmp_path, monkeypatch):
    p = _one_update(tmp_path, monkeypatch)
    again = Program(p.cfg)
    again._run = fake = FakeStages(again)
    assert again.run_update(1, 1, "theta.pt", {}) == "u1.pt"
    assert fake.calls == []


def test_a_step_built_from_other_data_is_a_review(tmp_path, monkeypatch):
    """A different player, or a done step with no record of its inputs,
    halts; nothing is reused or rebuilt from what it was not built from."""
    p = _one_update(tmp_path, monkeypatch)
    p._run = FakeStages(p)
    touch("theta.pt", "another theta")
    with pytest.raises(
        NeedsReview, match="corpus was built from other inputs .*policy"
    ):
        p.run_update(1, 1, "theta.pt", {})
    touch("theta.pt")
    p.run_update(1, 1, "theta.pt", {})  # back to what it was built from
    os.remove(os.path.join(p.paths.update_dir(1, 1), "targets.inputs.json"))
    with pytest.raises(NeedsReview, match="exists with no record of its inputs"):
        p.run_update(1, 1, "theta.pt", {})


def test_a_finished_update_keeps_its_settings_and_later_ones_take_the_new(
    tmp_path, monkeypatch, capsys
):
    """Lowering q_weight once iteration 1 has finished: a relaunch skips
    iteration 1 with one line per setting it ran with, and iteration 2
    trains with the new value."""
    p = make_program(tmp_path, monkeypatch)
    touch("theta.pt")
    p._run = FakeStages(p)
    earlier_updates(p, 2)
    p.cfg.policy_iteration.q_weight = 0.5
    again = Program(p.cfg)
    again._run = fake = FakeStages(again)
    rec = again.state["policy_iteration"]["iterations"]
    again.run_update(1, 1, "theta.pt", rec["1"])
    assert fake.calls == []
    assert "iter 1 update 1 distill ran with --q-weight '1.0'; config now '0.5'" in (
        capsys.readouterr().out
    )
    again.run_update(2, 1, "u1.pt", rec.setdefault("2", {}))
    (distill,) = fake.of("distill")
    assert distill[distill.index("--q-weight") + 1] == "0.5"


def test_a_setting_changed_inside_an_update_is_a_review(tmp_path, monkeypatch):
    """An update whose training had started keeps the config it started
    with until it finishes."""
    p = _one_update(tmp_path, monkeypatch)
    up_dir = p.paths.update_dir(1, 1)
    for done in ("distill_best.json", "sharpness.json"):
        os.remove(os.path.join(up_dir, done))  # cut short inside the distill
    p.cfg.policy_iteration.q_weight = 0.5
    with pytest.raises(
        NeedsReview, match="distill was started with other settings --q-weight"
    ):
        p.run_update(1, 1, "theta.pt", {})


def test_fields_that_number_updates_are_fixed_once_one_has_finished(
    tmp_path, monkeypatch
):
    p = _one_update(tmp_path, monkeypatch)
    p.cfg.policy_iteration.updates_per_iteration = 3
    with pytest.raises(NeedsReview, match="updates_per_iteration 4 -> 3"):
        p.run_update(1, 1, "theta.pt", {})


def test_the_first_update_must_hold_games_out(tmp_path, monkeypatch):
    p = make_program(
        tmp_path,
        monkeypatch,
        ProgramConfig(run_name="t", final=FinalConfig(references={})),
    )
    p.cfg.policy_iteration.first_update_holdout = 0.0
    with pytest.raises(SystemExit, match="first_update_holdout"):
        p.preflight()


def test_a_corpus_searched_otherwise_is_a_review(tmp_path, monkeypatch):
    p = _one_update(tmp_path, monkeypatch)
    manifest = os.path.join(p.paths.update_dir(1, 1), "corpus", "manifest.json")
    with open(manifest) as f:
        made = json.load(f)
    made["config"]["replicates"] = 3
    with open(manifest, "w") as f:
        json.dump(made, f)
    with pytest.raises(NeedsReview, match="replicates 3, config 1"):
        p.run_update(1, 1, "theta.pt", {})


def test_a_training_cut_short_restarts_the_update_from_its_start(tmp_path, monkeypatch):
    p = _one_update(tmp_path, monkeypatch)
    up_dir = p.paths.update_dir(1, 1)
    os.remove(os.path.join(up_dir, "distill_best.json"))  # cut short
    touch(os.path.join(up_dir, "distill_epoch2.pt"))
    touch(os.path.join(up_dir, "distill_log.jsonl"))
    seen = []

    def recording(label, cmd, log_name):
        if label.endswith(" distill"):
            seen.append(sorted(os.listdir(up_dir)))
        fake(label, cmd, log_name)

    fake = FakeStages(p)
    p._run = recording
    assert p.run_update(1, 1, "theta.pt", {}) == "u1.pt"
    # The stale passes and log are gone; the inputs record stays.
    assert [c for c in seen[0] if c.startswith("distill_")] == []
    assert "distill.inputs.json" in seen[0]


def test_each_update_records_its_check_and_sharpness(tmp_path, monkeypatch):
    """The check reads the chunk's player and the one before; the
    sharpness read takes theta_0 and the first update's held-out games."""
    p = make_program(tmp_path, monkeypatch)
    touch("theta.pt")
    p._run = fake = FakeStages(p)
    earlier_updates(p, 2)
    rec = p.state["policy_iteration"]["iterations"].setdefault("2", {})
    p.run_update(2, 1, "u1.pt", rec)
    checks, sharps = fake.of("check"), fake.of("sharpness")
    assert "--previous" not in checks[0]  # the run's first update
    assert checks[1][checks[1].index("--previous") + 1] == "theta.pt"
    assert sharps[1][sharps[1].index("--theta0") + 1] == "theta.pt"
    first = p.paths.update_dir(1, 1)
    assert sharps[1][sharps[1].index("--fixed-games") + 1] == os.path.join(
        first, "holdout_games.json"
    )
    urec = rec["updates"]["1"]
    assert urec["check"]["all"]["in"] == 0.1 and urec["check"]["all"]["prev"] == 0.1
    assert urec["sharpness"]["bidding_kl_out_in"] == {"pick": 0.001}


def _through_iteration_two(p):
    """Every update of iterations 1 and 2 through the fake stages."""
    touch("theta.pt")
    p._run = FakeStages(p)
    earlier_updates(p, 3)
    return p.state["policy_iteration"]["iterations"]


def test_a_finished_update_is_checked_against_the_window_it_trained_on(
    tmp_path, monkeypatch, capsys
):
    """Cutting window_games after iteration 2: its finished updates keep
    their windows (their files still checked), and the change is logged."""
    p = make_program(tmp_path, monkeypatch)
    iterations = _through_iteration_two(p)
    capsys.readouterr()
    p.cfg.policy_iteration.window_games = p.cfg.policy_iteration.update_games
    p._run = fake = FakeStages(p)
    p.run_update(2, 3, iterations["2"]["updates"]["3"]["policy_in"], iterations["2"])
    assert fake.calls == []
    assert "iter 2 update 3 distill ran with window 3 entries; config now 0" in (
        capsys.readouterr().out
    )
    # A window chunk changed under a finished update is still a review.
    touch(os.path.join(p.paths.update_dir(2, 1), "targeted", "manifest.json"), "edited")
    with pytest.raises(
        NeedsReview, match="distill was built from other inputs .*window"
    ):
        p.run_update(
            2, 3, iterations["2"]["updates"]["3"]["policy_in"], iterations["2"]
        )


def test_a_window_changed_inside_an_update_is_a_review(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
    iterations = _through_iteration_two(p)
    up_dir = p.paths.update_dir(2, 3)
    for done in ("distill_best.json", "sharpness.json"):
        os.remove(os.path.join(up_dir, done))
    p.cfg.policy_iteration.window_games = p.cfg.policy_iteration.update_games
    with pytest.raises(
        NeedsReview, match="distill was started with other settings .*window"
    ):
        p.run_update(
            2, 3, iterations["2"]["updates"]["3"]["policy_in"], iterations["2"]
        )
