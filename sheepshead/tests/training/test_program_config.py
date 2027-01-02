"""The program orchestrator's config and run control
(run_training_program.py): the config round-trips as the pre-registration
artifact, every phase's command carries its flags and parses, the smoke
preset covers every phase, and stop-after, the run lock, preflight and
relaunches behave."""

import copy
import json
import os
import signal
import sys
import time

import pytest

import sheepshead.training.run_training_program as rtp
from sheepshead.tests.program_test_helpers import (
    make_gated_program,
    make_program,
)
from sheepshead.training import program_run
from sheepshead.training import program_stages as stages
from sheepshead.training.program_config import ProgramConfig
from sheepshead.training.program_run import RunPaths, StopAfter
from sheepshead.training.run_training_program import Program


def test_a_stage_runs_the_code_of_the_program_that_launched_it(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
    os.makedirs(p.program_dir, exist_ok=True)
    show = "import sheepshead.training.program_run as m; print(m.__file__)"
    p._run("show", [sys.executable, "-c", show], "show.log")
    with open(os.path.join(p.program_dir, "show.log")) as f:
        assert f.read().strip() == program_run.__file__


def test_config_round_trips(tmp_path):
    cfg = ProgramConfig(run_name="x")
    cfg.league.max_generations = 5
    cfg.policy_iteration.update_games = 123
    path = tmp_path / "cfg.json"
    path.write_text(cfg.to_json())
    back = ProgramConfig.load(str(path))
    assert back.league.max_generations == 5
    assert back.policy_iteration.update_games == 123
    assert back.gates.gen2_composite_min == cfg.gates.gen2_composite_min
    assert back.oracle.gate_seeds == cfg.oracle.gate_seeds
    assert json.loads(back.to_json()) == json.loads(cfg.to_json())


def test_smoke_preset_is_small_and_complete():
    cfg = ProgramConfig.smoke_config("s")
    assert cfg.smoke and cfg.bootstrap.episodes < 100
    assert cfg.league.max_generations <= 3 and cfg.policy_iteration.update_games <= 12
    assert cfg.policy_iteration.bidding_episodes > 0  # the bidding phase runs
    assert cfg.final.exploit_episodes > 0  # and so does the audit


def test_bidding_command_runs_the_league_greedy_probe(tmp_path, monkeypatch):
    """The bidding phase (fixed coefficients, no controller) carries the
    league's greedy-probe cadence so the sharpening of the bidding heads is
    observed during the phase, not only at the certificate; it still takes
    no population snapshots and checkpoints once, at the end."""
    p = make_program(tmp_path, monkeypatch)
    cmd = stages.bidding_trainer(p.cfg, p.paths, 2, "cand.pt")
    assert cmd[cmd.index("--phase") + 1] == "bidding"
    assert cmd[cmd.index("--resume") + 1] == "cand.pt"
    assert cmd[cmd.index("--greedy-eval-interval") + 1] == str(
        p.cfg.league.greedy_eval_interval
    )
    assert cmd[cmd.index("--greedy-eval-games") + 1] == str(
        p.cfg.league.greedy_eval_games
    )
    assert cmd[cmd.index("--snapshot-interval") + 1] == "0"
    assert cmd[cmd.index("--until") + 1] == str(p.cfg.policy_iteration.bidding_episodes)
    assert cmd[cmd.index("--save-interval") + 1] == str(
        p.cfg.policy_iteration.bidding_episodes
    )
    assert "/pi/iter2/bidding" in cmd[cmd.index("--run-name") + 1]


def test_league_commands_distinguish_generation_one(tmp_path, monkeypatch):
    p = make_gated_program(tmp_path, monkeypatch)
    os.makedirs(p.paths.bootstrap_dir)
    open(p.paths.bootstrap_final, "wb").close()
    gen1 = stages.league_trainer(p.cfg, p.paths, 1, p.paths.bootstrap_final)
    gen2 = stages.league_trainer(p.cfg, p.paths, 2, p.paths.boundary_ckpt(1))
    assert "--no-entropy-controller" in gen1 and "--no-entropy-controller" not in gen2
    assert "--oracle-init" in gen1 and "--oracle-init" not in gen2
    # A relaunch inside generation 1 resumes a checkpoint that already
    # carries a trained oracle.
    mid = stages.league_trainer(
        p.cfg, p.paths, 1, os.path.join(p.paths.league_ckpt_dir, "checkpoint_150000.pt")
    )
    assert "--oracle-init" not in mid and "--shadow-arch" in mid
    assert "--seed-checkpoints" in gen1 and "--seed-checkpoints" not in gen2
    assert gen1[gen1.index("--until") + 1] == str(p.cfg.league.generation_episodes)
    assert gen2[gen2.index("--until") + 1] == str(2 * p.cfg.league.generation_episodes)
    assert "--phase" in gen1 and gen1[gen1.index("--phase") + 1] == "league"
    # Every phase's workers run on CPU unless the config names a device;
    # LeagueConfig can name one for the league generations alone.
    assert "--worker-device" not in gen1 and "--worker-compile" not in gen1
    assert "--worker-device" not in stages.bootstrap_trainer(p.cfg, None)
    p.cfg.league.worker_device, p.cfg.league.worker_compile = "mps", "default"
    on_mps = stages.league_trainer(p.cfg, p.paths, 1, p.paths.bootstrap_final)
    assert on_mps[on_mps.index("--worker-device") + 1] == "mps"
    assert on_mps[on_mps.index("--worker-compile") + 1] == "default"
    assert "--worker-device" not in stages.bootstrap_trainer(p.cfg, None)
    p.cfg.league.worker_device = p.cfg.league.worker_compile = None
    # Rendering the command materializes nothing (--dry-run renders it
    # before any bootstrap exists); the seeds appear when generation 1
    # is about to train.
    assert not os.path.exists(p.paths.seeds_dir)
    assert p.ensure_seeds() == gen1[gen1.index("--seed-checkpoints") + 1]
    assert len(os.listdir(p.paths.seeds_dir)) == p.cfg.league.seed_copies


def test_dry_run_of_a_fresh_program_has_no_side_effects(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rtp, "_REPO_ROOT", str(tmp_path))
    assert rtp.main(["--dry-run", "--run-name", "fresh"]) == 0
    assert not os.path.exists(os.path.join("runs", "fresh", "seeds"))
    assert not os.path.exists(os.path.join("runs", "fresh", "bootstrap"))


def test_state_is_persisted_with_the_config(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
    p._event("hello")
    assert os.path.exists(os.path.join(p.program_dir, "state.json"))
    assert os.path.exists(os.path.join(p.program_dir, "config.json"))
    again = Program(ProgramConfig(run_name="t"))
    assert again.state["events"][-1]["msg"] == "hello"


def test_stop_after_pauses_at_the_named_boundary(tmp_path, monkeypatch):
    """``--stop-after iter<k>.<stage>`` raises at that boundary only; the run
    loop records the pause (status "paused", exit 0) and a relaunch
    without the knob resumes through the ordinary skips."""
    cfg = ProgramConfig(run_name="t", stop_after="iter1.cert")
    p = make_program(tmp_path, monkeypatch, cfg)
    p._check_stop(1, "corpus")
    p._check_stop(2, "cert")
    with pytest.raises(StopAfter, match="iter1.cert"):
        p._check_stop(1, "cert")
    # The run loop: phase 3 entry raises at the boundary -> paused, exit 0.
    theta = tmp_path / "theta0.pt"
    theta.write_bytes(b"x")
    cfg = ProgramConfig(run_name="t", stop_after="iter1.cert")
    cfg.start_phase = "policy_iteration"
    cfg.policy_iteration.theta_0 = str(theta)
    p = Program(cfg)

    def fake_iteration(theta_0):
        p._check_stop(1, "cert")
        return theta_0

    p.run_policy_iteration = fake_iteration
    assert p.run() == 0
    assert p.state["status"] == "paused"
    assert any("PAUSED after iter1.cert" in e["msg"] for e in p.state["events"])
    # Relaunch without the knob: status goes back to running.
    cfg2 = ProgramConfig(run_name="t")
    cfg2.start_phase = "policy_iteration"
    cfg2.policy_iteration.theta_0 = str(theta)
    p2 = Program(cfg2)
    assert p2.state["status"] == "paused"
    seen = []
    p2.run_policy_iteration = lambda t: seen.append(t) or t
    p2.run_final = lambda t: None
    assert p2.run() == 0
    assert seen == [str(theta)] and p2.state["status"] == "finished"


def test_stop_after_cli_validation():
    for stop in ("iter3.update2.distill", "iter1.update1.targets", "iter3.cert"):
        args = rtp.parse_args(["--run-name", "x", "--stop-after", stop])
        assert rtp.build_config(args).stop_after == stop
    assert rtp.build_config(rtp.parse_args(["--run-name", "x"])).stop_after is None
    for phase in ("bootstrap", "oracle"):
        args = rtp.parse_args(["--run-name", "x", "--stop-after", phase])
        assert rtp.build_config(args).stop_after == phase
    with pytest.raises(SystemExit):
        rtp.build_config(rtp.parse_args(["--run-name", "x", "--stop-after", "cert"]))
    for bad in (
        "iter1.fit",
        "iter3.distill",
        "iter2.update1.cert",
        "iter2.updateX.corpus",
    ):
        with pytest.raises(SystemExit):
            rtp.build_config(rtp.parse_args(["--run-name", "x", "--stop-after", bad]))


def test_recipe_ablation_knobs_pass_through_to_the_stages(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
    flags = stages.distill(p.cfg, 1, "theta.pt", "corpus", "out")

    def value(flag):
        return flags[flags.index(flag) + 1]

    # The target temperature, the expected-Q term and the cosine; the first
    # update holds games out and trains for its own passes.
    assert value("--eta") == "0.014" and value("--q-weight") == "1.0"
    assert value("--lr-schedule") == "cosine" and value("--lr") == "0.0001"
    assert value("--holdout-frac") == "0.1"
    assert value("--trunk-epochs") == "10" and value("--head-epochs") == "0"
    assert "--blend" not in flags
    # Later updates draw 20 passes per new game (the rehearsal's dose).
    flags = stages.distill(p.cfg, 2, "theta.pt", "corpus", "out")
    assert value("--holdout-frac") == "0.0" and value("--trunk-epochs") == "20"
    assert value("--seed") == str(p.cfg.seed + 2)


def test_a_second_orchestrator_is_refused_while_the_first_runs(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
    p._acquire_lock()
    with pytest.raises(SystemExit, match="still running"):
        Program(ProgramConfig(run_name="t")).run()
    p._release_lock()
    p2 = Program(ProgramConfig(run_name="t"))
    p2._acquire_lock()  # free again once the holder is gone
    p2._release_lock()


def test_an_orphaned_stage_keeps_the_lock(tmp_path, monkeypatch):
    """A stage that outlives its orchestrator (here: a background process
    the stage left behind, standing in for a child of a killed
    orchestrator) keeps the run locked until it exits."""
    p = make_program(tmp_path, monkeypatch)
    p._acquire_lock()
    pid_file = tmp_path / "orphan.pid"
    p._run("stage", ["sh", "-c", f"sleep 30 & echo $! > {pid_file}"], "stage.log")
    p._release_lock()
    orphan = int(pid_file.read_text())
    try:
        with pytest.raises(SystemExit, match="still running"):
            Program(ProgramConfig(run_name="t"))._acquire_lock()
    finally:
        os.kill(orphan, signal.SIGTERM)
    deadline = time.time() + 10
    while True:
        p2 = Program(ProgramConfig(run_name="t"))
        try:
            p2._acquire_lock()
            break
        except SystemExit:
            if time.time() > deadline:
                raise
            time.sleep(0.05)
    p2._release_lock()


def test_the_default_program_is_the_registered_run():
    cfg = ProgramConfig(run_name="x")
    assert cfg.arch == "perceiver-recall-v3"
    assert cfg.oracle.control_arch is None
    assert cfg.oracle.gate_seeds == [42, 43] and cfg.oracle.shadow_until == 200_000
    pi = cfg.policy_iteration
    assert pi.search_leasters and pi.search_calls
    assert pi.eta == 0.014
    assert list(cfg.final.references) == ["v1_1", "v1_0", "v2_release", "prod_30m"]
    assert cfg.final.release_reference == "v1_1"
    assert (
        cfg.gates.iter1_searched_only_min == 0.010 and cfg.gates.leaster_edge_se == 2.0
    )


def test_stop_after_a_phase(tmp_path, monkeypatch):
    cfg = ProgramConfig(run_name="t", stop_after="oracle")
    p = make_program(tmp_path, monkeypatch, cfg)
    p._check_phase_stop("bootstrap")
    with pytest.raises(StopAfter, match="oracle"):
        p._check_phase_stop("oracle")


def test_preflight_names_every_missing_file(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as err:
        p.preflight()
    message = str(err.value)
    assert "reference v1_1" in message and "PANEL-B member 0" in message
    for path in (
        *p.cfg.final.references.values(),
        *p.cfg.league.panel,
        *p.cfg.league.panel_b,
    ):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
    p.preflight()
    p.cfg.final.release_reference = "nobody"
    with pytest.raises(SystemExit, match="release_reference"):
        p.preflight()


def test_a_config_file_must_be_for_this_recipe(tmp_path):
    good = json.loads(ProgramConfig(run_name="x").to_json())
    assert good["recipe"] == "3.0"
    # Fields left out take their defaults.
    partial = ProgramConfig.from_dict({"recipe": "3.0", "league": {"h2h_deals": 7}})
    assert partial.league.h2h_deals == 7 and partial.oracle.shadow_until == 200_000
    # 1.0's saved config names no recipe: it must not be filled in with
    # this recipe's defaults.
    with pytest.raises(ValueError, match="pipeline-1.0"):
        ProgramConfig.from_dict(
            {"run_name": "202609_recall_rc", "arch": "perceiver-recall"}
        )
    # 2.0's config (the paused run's, before its policy iteration was
    # restarted) names the tag of the code that ran it.
    with pytest.raises(ValueError, match=r"recipe '2.0'.*pipeline-2.0"):
        ProgramConfig.from_dict({**good, "recipe": "2.0"})
    with pytest.raises(ValueError, match=r"recipe '2.1'.*pipeline-2.1"):
        ProgramConfig.from_dict({**good, "recipe": "2.1"})
    # 2.2 never ran, so no tag is named.
    with pytest.raises(ValueError, match=r"recipe '2.2'; this tree runs '3.0'$"):
        ProgramConfig.from_dict({**good, "recipe": "2.2"})
    # A knob this recipe dropped, or a typo, at any depth.
    with pytest.raises(ValueError, match="policy_iteration.committee_act_frac"):
        ProgramConfig.from_dict(
            {"recipe": "3.0", "policy_iteration": {"committee_act_frac": 1.0}}
        )
    with pytest.raises(ValueError, match="unknown config field.*leauge"):
        ProgramConfig.from_dict({"recipe": "3.0", "leauge": {}})
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"run_name": "old"}))
    with pytest.raises(SystemExit, match="pipeline-1.0"):
        rtp.build_config(rtp.parse_args(["--config", str(path)]))


def test_a_relaunch_reports_what_changed_in_the_config(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
    assert p.config_changes() == []  # nothing saved yet
    p._event("first launch")
    cfg = ProgramConfig(run_name="t", stop_after="oracle")
    cfg.policy_iteration.eta = 0.02
    cfg.gates.handoff_composite_min = 0.075
    again = Program(cfg)
    assert again.config_changes() == [
        "gates.handoff_composite_min: 0.07 -> 0.075",
        "policy_iteration.eta: 0.014 -> 0.02",
    ]
    again._event("second launch")  # saves the new config
    assert Program(cfg).config_changes() == []  # saved now


@pytest.mark.parametrize("smoke", [False, True])
def test_every_stage_command_parses(smoke):
    cfg = ProgramConfig.smoke_config("s") if smoke else ProgramConfig(run_name="t")
    paths = RunPaths(cfg)
    gated = copy.deepcopy(cfg)
    gated.oracle.control_arch = "perceiver-recall-v2-gru-oracle"
    cmds = {
        "train_ppo": [
            stages.bootstrap_trainer(cfg, None),
            stages.league_trainer(cfg, paths, 1, paths.bootstrap_final),
            stages.league_trainer(gated, paths, 1, paths.bootstrap_final),
            stages.bidding_trainer(cfg, paths, 1, "cand.pt"),
        ],
        "pretrain_oracle": [
            stages.oracle_generate(cfg, paths),
            stages.oracle_pretrain(cfg, paths),
        ],
        "oracle_gate": [stages.oracle_offline_gate(gated, paths)],
        "distill_corpus": [stages.corpus(cfg, 1, "theta.pt", "corpus")],
        "policy_iteration": [
            stages.targets(cfg, "theta.pt", "corpus", "out"),
            stages.distill(cfg, 1, "theta.pt", "corpus", "out"),
            stages.distill(cfg, 2, "theta.pt", "corpus", "out"),
            stages.cert(cfg, "theta.pt", "out", routed=True),
            stages.cert(cfg, "theta.pt", "out", candidate="cand.pt", routed=False),
        ],
        "exploitability_audit": [stages.exploit_audit(cfg, "release.pt")],
    }
    for module, built in cmds.items():
        for cmd in built:
            assert cmd[:3] == [sys.executable, "-m", f"sheepshead.training.{module}"]
