"""The program orchestrator's wiring (run_training_program.py): phase
commands carry the pre-registered flags, the config round-trips as the
pre-registration artifact, and the smoke preset covers every phase."""

import csv
import json
import os
import signal
import sys
import time

import pytest

import sheepshead.training.run_training_program as rtp
from sheepshead.training import program_stages as stages
from sheepshead.training.distill_corpus import file_sha16
from sheepshead.training.program_config import FinalConfig, ProgramConfig
from sheepshead.training.program_reads import composite
from sheepshead.training.program_run import NeedsReview, RunPaths, StopAfter
from sheepshead.training.run_training_program import Program


def _program(tmp_path, monkeypatch, cfg=None):
    monkeypatch.chdir(tmp_path)
    return Program(cfg or ProgramConfig(run_name="t"))


def _touch(path: str, text: str = "") -> str:
    with open(path, "w") as f:
        f.write(text or path)
    return path


class FakeStages:
    """Stands in for ``Program._run`` on an update's steps: writes what each
    step would, read off its command. The corpus's manifest names its
    player's hash and the config's search, as distill_corpus's does.
    ``checkpoint`` names each update's trained policy; ``partial`` writes a
    corpus one game short and raises, as a search cut short would."""

    def __init__(self, p, checkpoint=lambda k, j: f"u{j}.pt", partial=False):
        self.p, self.calls = p, []
        self.checkpoint, self.partial = checkpoint, partial

    def __call__(self, label, cmd, log_name):
        self.calls.append((label, cmd))
        pi = self.p.cfg.policy_iteration

        def flag(name):
            return cmd[cmd.index(name) + 1]

        if label.endswith(" corpus"):
            out = flag("--out-dir")
            os.makedirs(out, exist_ok=True)
            manifest = {
                "kept_games": pi.update_games - self.partial,
                "ckpt_sha256_16": file_sha16(flag("--ckpt")),
                "config": {"seed": int(flag("--seed")), **self.p._search_settings()},
            }
            with open(os.path.join(out, "manifest.json"), "w") as f:
                json.dump(manifest, f)
            if self.partial:
                raise StopAfter("search cut short")
        elif label.endswith(" targets"):
            out = os.path.join(flag("--out-dir"), "targeted")
            os.makedirs(out, exist_ok=True)
            _touch(os.path.join(out, "manifest.json"), flag("--corpus-dir"))
        elif label.endswith(" distill"):
            k, j = int(label.split()[1]), int(label.split()[3])
            out = flag("--out-dir")
            ckpt = _touch(self.checkpoint(k, j))
            _touch(os.path.join(out, "distill_epoch1.pt"))
            if flag("--holdout-frac") != "0.0":
                with open(os.path.join(out, "holdout_games.json"), "w") as f:
                    json.dump({"targeted": out, "games": [1]}, f)
            with open(os.path.join(out, "distill_best.json"), "w") as f:
                json.dump({"checkpoint": ckpt}, f)
        elif label.endswith(" check"):
            stats = {"mean": 0.1, "se": 0.01, "rows": 5, "games": 2}
            group = {"in": stats} | ({"prev": stats} if "--previous" in cmd else {})
            with open(flag("--out"), "w") as f:
                json.dump({"rows": 5, "all": group, "called_trick": group}, f)
        elif label.endswith(" sharpness"):
            group = {
                "rows": 5,
                "entropy_out": 0.5,
                "entropy_target": 0.6,
                "kl_out_in": 0.01,
            }
            with open(flag("--out"), "w") as f:
                json.dump(
                    {
                        "all": group,
                        "called_trick": group,
                        "bidding_kl_out_in": {"pick": {"rows": 3, "mean": 0.001}},
                        "fixed": {
                            "all": {
                                "rows": 2,
                                "entropy_out": 0.4,
                                "kl_out_theta0": 0.02,
                            }
                        },
                    },
                    f,
                )
        elif label.endswith(" cert"):
            raise StopAfter(flag("--candidate"))

    def of(self, step):
        return [cmd for label, cmd in self.calls if label.endswith(f" {step}")]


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
    p = _program(tmp_path, monkeypatch)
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
    p = _program(tmp_path, monkeypatch)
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
    p = _program(tmp_path, monkeypatch)
    p._event("hello")
    assert os.path.exists(os.path.join(p.program_dir, "state.json"))
    assert os.path.exists(os.path.join(p.program_dir, "config.json"))
    again = Program(ProgramConfig(run_name="t"))
    assert again.state["events"][-1]["msg"] == "hello"


class _Stub:
    """Drive Program.run_league without training: boundary checkpoints are
    touched, h2h/panel/conventions are scripted, the controller sidecar is
    a real one so the entropy step edits real state."""

    def __init__(self, program, edges, aux_ready_from=1):
        self.p = program
        self.edges = edges  # {gen: (primary_edge, confirm_edge)}; se fixed
        self.judged = []
        # The deterministic aux heads read as converged from this generation
        # on (the battery's aux keys, §5.4); before it, they miss every bar.
        self.aux_ready_from = aux_ready_from
        os.makedirs(program.paths.league_ckpt_dir, exist_ok=True)
        from sheepshead.rl.entropy_controller import EntropyTargetController

        ctrl = EntropyTargetController(targets={"play": 0.7})
        ctrl.alphas = {"pick": 0.05, "partner": 0.05, "bury": 0.04, "play": 0.015}
        ctrl.save(
            os.path.join(program.paths.league_ckpt_dir, "entropy_controller.json")
        )
        program.ensure_generation_trained = self.train
        program._h2h = self.h2h
        program._panel = lambda g: None
        program._panel_b = lambda g: None
        program._conventions = self.conventions

    def conventions(self, ckpt, label):
        g = int(label.replace("gen", ""))
        ready = g >= self.aux_ready_from
        return {
            "pick_rate": 30.0,
            "alone_rate": 5.0,
            "leaster_rate": 8.0,
            "t0_trump_lead_rate": 0.5,
            "partner_trump_lead_rate": 97.0,
            "called_suit_lead_rate": 45.0,
            "play_logit_spread_med": 4.0,
            "seen_trump_acc": 99.8 if ready else 90.0,
            "seen_trump_recall": 99.8 if ready else 95.0,
            "seen_trump_false_seen": 0.2 if ready else 16.0,
            "seen_trump_recall_by_trick": [60.0] + [99.5 if ready else 80.0] * 5,
            "seen_trump_false_seen_by_trick": [0.0] + [0.2 if ready else 30.0] * 5,
            "aux_secret_acc": 99.9 if ready else 97.0,
            "aux_points_exact": 99.5 if ready else 90.0,
            "aux_points_mae": 0.05 if ready else 1.5,
            "aux_unseen_higher_acc": 99.5 if ready else 95.0,
        }

    def train(self, g):
        open(self.p.paths.boundary_ckpt(g), "wb").close()

    def h2h(self, g, seed, tag):
        self.judged.append((g, tag))
        primary, confirm = self.edges[g]
        return {"edge": confirm if tag else primary, "se": 0.012, "modes": {}}


def test_league_loop_steps_once_then_hands_off_from_a_settled_boundary(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    cfg = ProgramConfig(run_name="loop")
    p = Program(cfg)
    # gens 1-2 pay, gen 3 misses (confirmation also misses) -> step;
    # gen 4 misses -> handoff from gen 3's boundary (the pre-step one).
    stub = _Stub(p, {1: (0.08, 0.0), 2: (0.10, 0.0), 3: (0.0, 0.0), 4: (0.0, 0.0)})
    theta_0 = p.run_league()
    assert theta_0 == p.paths.boundary_ckpt(3)
    assert p.state["league"]["step_generation"] == 3
    actions = [
        p.state["league"]["generations"][str(g)]["decision"]["action"]
        for g in range(1, 5)
    ]
    assert actions == ["continue", "continue", "entropy_step", "handoff"]
    # The step edited the real sidecar (retain 0.75 toward the 0.28 floor).
    from sheepshead.rl.entropy_controller import EntropyTargetController

    ctrl = EntropyTargetController.load(
        os.path.join(p.paths.league_ckpt_dir, "entropy_controller.json")
    )
    assert ctrl.targets["play"] == pytest.approx(0.28 + 0.75 * (0.7 - 0.28))
    # Confirmation reads happened only on the missing generations.
    assert [j for j in stub.judged if j[1] == "_confirm"] == [
        (3, "_confirm"),
        (4, "_confirm"),
    ]
    # Resume is idempotent: a fresh Program returns the recorded handoff
    # without judging anything again.
    p2 = Program(ProgramConfig.from_dict(json.loads(cfg.to_json())))
    p2.gates = cfg.gates
    calls = []
    p2._h2h = lambda *a: calls.append(a) or {"edge": 0.0, "se": 0.0, "modes": {}}
    assert p2.run_league() == theta_0 and calls == []
    assert os.path.exists(os.path.join(p.program_dir, "generations.csv"))


def test_handoff_waits_for_the_aux_heads(tmp_path, monkeypatch):
    """The marginal-value rule would hand off after gen 4; the aux heads
    read ready only from gen 5, so gen 4 defers (continue) and gen 5 hands
    off — from its own boundary (the step was at gen 3, so gen 5 is
    settled)."""
    monkeypatch.chdir(tmp_path)
    cfg = ProgramConfig(run_name="auxwait")
    p = Program(cfg)
    _Stub(
        p,
        {1: (0.08, 0.0), 2: (0.10, 0.0), 3: (0.0, 0.0), 4: (0.0, 0.0), 5: (0.0, 0.0)},
        aux_ready_from=5,
    )
    theta_0 = p.run_league()
    gens = p.state["league"]["generations"]
    assert gens["4"]["aux_ready"] is False and gens["4"]["aux_failures"]
    assert gens["4"]["decision"]["action"] == "continue"
    assert "deferred" in gens["4"]["decision"]["reason"]
    assert gens["5"]["aux_ready"] is True
    assert gens["5"]["decision"]["action"] == "handoff"
    assert theta_0 == p.paths.boundary_ckpt(5)
    with open(os.path.join(p.program_dir, "generations.csv")) as f:
        rows = list(csv.DictReader(f))
    assert [r["aux_ready"] for r in rows] == ["False"] * 4 + ["True"]


def test_handoff_reads_the_settled_generations_aux_heads(tmp_path, monkeypatch):
    """Gen 4 is trained right after the step at gen 3, so a handoff after it
    would take gen 3's checkpoint. Gen 3's aux heads are not ready (gen 4's
    are), so gen 4 defers and gen 5 hands off its own boundary."""
    monkeypatch.chdir(tmp_path)
    p = Program(ProgramConfig(run_name="auxsettled"))
    _Stub(
        p,
        {1: (0.08, 0.0), 2: (0.10, 0.0), 3: (0.0, 0.0), 4: (0.0, 0.0), 5: (0.0, 0.0)},
        aux_ready_from=4,
    )
    theta_0 = p.run_league()
    gens = p.state["league"]["generations"]
    assert p.state["league"]["step_generation"] == 3
    assert gens["3"]["aux_ready"] is False and gens["4"]["aux_ready"] is True
    assert gens["4"]["decision"]["action"] == "continue"
    assert "deferred" in gens["4"]["decision"]["reason"]
    assert theta_0 == p.paths.boundary_ckpt(5)


def test_aux_heads_not_ready_at_the_cap_is_a_review(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = ProgramConfig(run_name="auxcap")
    cfg.league.max_generations = 4
    p = Program(cfg)
    _Stub(p, {g: (0.08, 0.0) for g in range(1, 5)}, aux_ready_from=99)
    with pytest.raises(NeedsReview, match="aux heads not ready"):
        p.run_league()
    assert p.state["league"]["generations"]["4"]["decision"]["action"] == "review"
    # The relaunch is the operator's override: it hands off at the cap
    # instead of training a generation past it.
    assert p.run_league() == p.paths.boundary_ckpt(4)
    assert "5" not in p.state["league"]["generations"]


def test_a_convention_bound_halts_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = ProgramConfig(run_name="b2")
    cfg.league.max_generations = 3
    cfg.league.partner_trump_lead_min = 99.0  # the stub reads 97.0
    p = Program(cfg)
    _Stub(p, {g: (0.08, 0.0) for g in range(1, 4)})
    with pytest.raises(NeedsReview, match="B2 bound"):
        p.run_league()
    assert "gen1_partner_trump_lead" in p.state["halts"]
    with pytest.raises(NeedsReview, match="gen 2: partner trump lead"):
        p.run_league()  # past gen 1's halt, on to gen 2's


def test_confirmation_rescues_a_noise_miss(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = ProgramConfig(run_name="rescue")
    cfg.league.max_generations = 3
    p = Program(cfg)
    _Stub(p, {1: (0.08, 0.0), 2: (0.015, 0.05), 3: (0.0, 0.0)})
    p.run_league()
    gens = p.state["league"]["generations"]
    assert gens["2"]["improving"] is True and gens["2"]["h2h_confirm"]["edge"] == 0.05
    assert p.state["league"]["step_generation"] is None  # gen 3 = cap handoff


def test_iteration_panels_read_the_carried_iterate_as_one_checkpoint(
    tmp_path, monkeypatch
):
    """Phase 3 continues the panel series: after each iteration the iterate
    carried forward is scored on PANEL-A/B in the single-checkpoint form
    (the path in all three slots — distillation leaves no earlier
    snapshots to composite), cached as panel_iter<k> / panelB_iter<k>."""
    p = _program(tmp_path, monkeypatch)
    p.cfg.league.panel = ["a.pt", "b.pt", "c.pt", "d.pt"]
    p.cfg.league.panel_b = ["e.pt", "f.pt", "g.pt", "h.pt"]
    calls = []

    def fake_read(ckpts, members, label, npz_name):
        calls.append((tuple(ckpts), tuple(members), label, npz_name))
        return {"mean": 0.1, "lo": 0.0, "hi": 0.2, "se": 0.05, "modes": {}}

    p._panel_read = fake_read
    rec = {}
    p._iteration_panels(2, "theta2.pt", rec)
    assert rec["panel"]["mean"] == 0.1 and rec["panel_b"]["mean"] == 0.1
    assert calls == [
        (
            ("theta2.pt",) * 3,
            tuple(p.cfg.league.panel),
            "panel iter 2",
            "panel_iter2.npz",
        ),
        (
            ("theta2.pt",) * 3,
            tuple(p.cfg.league.panel_b),
            "panel-B iter 2",
            "panelB_iter2.npz",
        ),
    ]
    # Re-entry (resume) does not read again: the record is the cache key.
    p._iteration_panels(2, "theta2.pt", rec)
    assert len(calls) == 2
    # Without a PANEL-B list only PANEL-A is read.
    p.cfg.league.panel_b = []
    rec2 = {}
    p._iteration_panels(3, "theta3.pt", rec2)
    assert "panel_b" not in rec2 and calls[-1][3] == "panel_iter3.npz"


def test_stop_after_pauses_at_the_named_boundary(tmp_path, monkeypatch):
    """``--stop-after iter<k>.<stage>`` raises at that boundary only; the run
    loop records the pause (status "paused", exit 0) and a relaunch
    without the knob resumes through the ordinary skips."""
    cfg = ProgramConfig(run_name="t", stop_after="iter1.cert")
    p = _program(tmp_path, monkeypatch, cfg)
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
    p = _program(tmp_path, monkeypatch)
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
    p = _program(tmp_path, monkeypatch)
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
    p = _program(tmp_path, monkeypatch)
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


def test_a_partial_corpus_is_resumed_not_restarted(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch)
    _touch("theta.pt")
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
    # The 2.2 corpus searches the called-ace calls, and its training renames
    # the fail suits.
    assert "--search-calls" in cmds[0]
    assert "--rename-suits" in fake.of("distill")[0]
    # Its search weights worlds by plays, from pools sized by ESS, and lets
    # the policy choose the picker's bury.
    for flag in ("--play-weight-exponent", "--pool-ess-fraction"):
        assert cmds[0][cmds[0].index(flag) + 1] == "0.25"
    assert "--policy-discards" in cmds[0]


# --------------------------------------------------------------------------- #
# 2.0: oracle gates, tripwires, release reads (Sheepshead_2.0_Plan section 5)
# --------------------------------------------------------------------------- #
def test_the_default_program_is_the_registered_run():
    cfg = ProgramConfig(run_name="x")
    assert cfg.arch == "perceiver-recall-v2"
    assert cfg.oracle.control_arch == "perceiver-recall-v2-gru-oracle"
    assert cfg.oracle.gate_seeds == [42, 43] and cfg.oracle.shadow_until == 200_000
    pi = cfg.policy_iteration
    assert pi.search_leasters and pi.search_calls and pi.rename_suits
    assert pi.eta == 0.014
    assert list(cfg.final.references) == ["v1_1", "v1_0", "v2_release", "prod_30m"]
    assert cfg.final.release_reference == "v1_1"
    assert (
        cfg.gates.iter1_searched_only_min == 0.010 and cfg.gates.leaster_edge_se == 2.0
    )


def test_generation_one_carries_the_shadow_critic(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch)
    gen1 = stages.league_trainer(p.cfg, p.paths, 1, p.paths.bootstrap_final)
    gen2 = stages.league_trainer(p.cfg, p.paths, 2, p.paths.boundary_ckpt(1))
    assert gen1[gen1.index("--shadow-arch") + 1] == "perceiver-recall-v2-gru-oracle"
    assert gen1[gen1.index("--shadow-init") + 1].endswith(
        os.path.join("oracle", "gate", "control_s42.pt")
    )
    assert gen1[gen1.index("--shadow-until") + 1] == "200000"
    assert gen1[gen1.index("--shadow-window") + 1] == "100000"
    assert gen1[gen1.index("--shadow-ev-margin") + 1] == "0.01"
    assert gen1[gen1.index("--shadow-sigma-margin") + 1] == "0.02"
    assert "--shadow-arch" not in gen2
    p.cfg.oracle.control_arch = None
    assert "--shadow-arch" not in stages.league_trainer(
        p.cfg, p.paths, 1, p.paths.bootstrap_final
    )


def _gate_json(p, passed):
    os.makedirs(p.paths.oracle_gate_dir, exist_ok=True)
    for role in ("candidate", "control"):
        with open(p.paths.gate_fit(role), "w") as f:
            f.write(role)
    stratum = {"mean_dev": 0.009 if not passed else -0.001, "gated": True}
    with open(os.path.join(p.paths.oracle_gate_dir, "gate.json"), "w") as f:
        json.dump(
            {
                "passed": passed,
                "failed_strata": [] if passed else ["pick"],
                "strata": {"all": {"mean_dev": 0.0, "gated": True}, "pick": stratum},
            },
            f,
        )


def test_the_oracle_phase_is_the_offline_gate(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch)
    os.makedirs(os.path.join(p.run_dir, "oracle"))
    cmds = []

    def fake_run(label, cmd, log_name):
        cmds.append((label, cmd))
        if label == "oracle generate":
            open(cmd[cmd.index("--out") + 1], "w").close()
        if label == "oracle offline gate":
            _gate_json(p, passed=True)

    p._run = fake_run
    p.ensure_oracle()
    assert [label for label, _ in cmds] == ["oracle generate", "oracle offline gate"]
    gate_cmd = cmds[1][1]
    assert gate_cmd[gate_cmd.index("--arch") + 1] == "perceiver-recall-v2"
    assert gate_cmd[gate_cmd.index("--control-arch") + 1].endswith("gru-oracle")
    assert gate_cmd[gate_cmd.index("--seeds") + 1] == "42,43"
    # The run starts from the first seed's fit of its own layout.
    assert open(p.paths.oracle_init).read() == "candidate"
    assert p.state["oracle_gates"]["offline"]["passed"] is True
    # Relaunch: the oracle phase is complete.
    cmds.clear()
    p.ensure_oracle()
    assert cmds == []


def test_a_failed_offline_gate_halts_until_the_operator_chooses(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch)
    os.makedirs(os.path.join(p.run_dir, "oracle"))
    open(os.path.join(p.run_dir, "oracle", "dataset.pt"), "w").close()
    p._run = lambda label, cmd, log_name: _gate_json(p, passed=False)
    with pytest.raises(NeedsReview, match="adopt-control"):
        p.ensure_oracle()
    assert not os.path.exists(p.paths.oracle_init)
    assert p.state["oracle_gates"]["offline"]["failed_strata"] == ["pick"]
    # A relaunch alone does not pick an oracle: the gate is read again.
    with pytest.raises(NeedsReview):
        p.ensure_oracle()
    # The operator's choice is the file the league starts from.
    with open(p.paths.oracle_init, "w") as f:
        f.write("control")
    p.ensure_oracle()


def test_without_a_control_architecture_there_is_one_fit(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch)
    p.cfg.oracle.control_arch = None
    os.makedirs(os.path.join(p.run_dir, "oracle"))
    open(os.path.join(p.run_dir, "oracle", "dataset.pt"), "w").close()
    cmds = []
    p._run = lambda label, cmd, log_name: cmds.append((label, cmd))
    p.ensure_oracle()
    assert [label for label, _ in cmds] == ["oracle pretrain"]
    assert cmds[0][1][cmds[0][1].index("--arch") + 1] == p.cfg.arch


def test_a_failed_online_gate_names_the_way_on(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch)
    os.makedirs(p.paths.league_ckpt_dir)
    os.makedirs(p.paths.bootstrap_dir)
    open(p.paths.bootstrap_final, "w").close()
    gate = {
        "episode": 200_000,
        "evaluated": True,
        "passed": False,
        "failures": ["play advantage SD 3.1% above the shadow baseline's"],
        "ev_oracle": 0.55,
        "ev_shadow": 0.56,
        "heads": {"pick": {"ratio": 1.0}, "play": {"ratio": 1.031}},
    }

    def trainer_exits_3(label, cmd, log_name):
        with open(os.path.join(p.paths.league_ckpt_dir, "shadow_gate.json"), "w") as f:
            json.dump(gate, f)
        raise NeedsReview(f"{label} exited rc=3")

    p._run = trainer_exits_3
    with pytest.raises(NeedsReview, match="online oracle gate FAILED") as err:
        p.ensure_generation_trained(1)
    assert "checkpoint_200000.pt" in str(err.value) and "adopt-control" in str(
        err.value
    )
    assert p.state["oracle_gates"]["online"]["passed"] is False
    # Relaunch: the gate is on record, so the generation trains on. It
    # resumes the 200k checkpoint, whose trained oracle --oracle-init must
    # not overwrite (after adopt-control it would not even load).
    open(os.path.join(p.paths.league_ckpt_dir, "checkpoint_200000.pt"), "w").close()
    cmds = []

    def trainer_finishes(label, cmd, log_name):
        cmds.append(cmd)
        open(p.paths.boundary_ckpt(1), "w").close()

    p._run = trainer_finishes
    p.ensure_generation_trained(1)
    assert cmds[0][cmds[0].index("--resume") + 1].endswith("checkpoint_200000.pt")
    assert "--oracle-init" not in cmds[0] and "--seed-checkpoints" in cmds[0]


def test_a_failed_gate_left_by_an_orphaned_trainer_still_halts(tmp_path, monkeypatch):
    """The orchestrator died, its trainer lived on and failed the gate at
    200k. The relaunch reads the verdict before training any further."""
    p = _program(tmp_path, monkeypatch)
    os.makedirs(p.paths.league_ckpt_dir)
    os.makedirs(p.paths.bootstrap_dir)
    open(p.paths.bootstrap_final, "w").close()
    with open(os.path.join(p.paths.league_ckpt_dir, "shadow_gate.json"), "w") as f:
        json.dump(
            {
                "episode": 200_000,
                "evaluated": True,
                "passed": False,
                "failures": ["explained variance 0.50 is more than 0.01 below"],
                "ev_oracle": 0.50,
                "ev_shadow": 0.56,
                "heads": {"pick": {"ratio": 1.0}, "play": {"ratio": 1.0}},
            },
            f,
        )
    p._run = lambda *a: pytest.fail("the trainer must not start before the halt")
    with pytest.raises(NeedsReview, match="online oracle gate FAILED"):
        p.ensure_generation_trained(1)


def test_tripwires_halt_once_and_pass_on_a_relaunch(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch)
    p._tripwire("clear_one", 0.10, 0.04, "composite")
    assert p.state["tripwires"]["clear_one"]["tripped"] is False
    with pytest.raises(NeedsReview, match="handoff"):
        p._tripwire("handoff", 0.05, 0.075, "handoff composite")
    assert p.state["tripwires"]["handoff"]["tripped"] is True
    # The relaunch is the override: read once, never re-read.
    again = Program(ProgramConfig(run_name="t"))
    again._tripwire("handoff", 0.01, 0.075, "handoff composite")
    assert again.state["tripwires"]["handoff"]["value"] == 0.05
    # An instrument that did not run is not a trip and leaves no record.
    again._tripwire("bootstrap_end", None, -0.3, "bootstrap-end composite")
    assert "bootstrap_end" not in again.state["tripwires"]
    assert composite({"panel": {"mean": 0.2}, "panel_b": {"mean": -0.04}}) == (
        pytest.approx(0.08)
    )
    assert composite({"panel": {"mean": 0.2}, "panel_b": None}) is None


def test_generation_two_and_the_handoff_read_the_composite(tmp_path, monkeypatch):
    cfg = ProgramConfig(run_name="t")
    cfg.league.min_generations = 2
    p = _program(tmp_path, monkeypatch, cfg)
    stub = _Stub(p, {1: (0.25, None), 2: (0.0, 0.0), 3: (0.0, 0.0)})
    reads = {1: (0.21, -0.10), 2: (0.20, -0.14), 3: (0.20, -0.14)}
    p._panel = lambda g: {"mean": reads[g][0], "lo": 0.0, "hi": 0.0}
    p._panel_b = lambda g: {"mean": reads[g][1], "lo": 0.0, "hi": 0.0}
    # Generation 2's composite 0.03 is under 1.0's generation-1 level.
    with pytest.raises(NeedsReview, match="generation_2"):
        p.run_league()
    assert p.state["tripwires"]["generation_2"]["value"] == pytest.approx(0.03)
    # Relaunch: on to the handoff, whose composite trips its own wire once.
    with pytest.raises(NeedsReview, match="handoff"):
        p.run_league()
    assert p.state["league"]["handoff"] is not None
    assert p.run_league() == p.state["league"]["handoff"]["checkpoint"]
    assert stub.judged


def _cert_json(it_dir, leaster_edge, searched_only):
    os.makedirs(it_dir, exist_ok=True)
    cert = {
        "candidate": "cand.pt",
        "passed": True,
        "failures": [],
        "h2h": {
            "edge": 0.01,
            "se": 0.003,
            "leaster": {"edge": leaster_edge, "se": 0.01, "n": 600},
        },
        "probe_means": {"called_suit_lead_rate": 95.0},
        "compounding": {"edge": searched_only, "se": 0.003, "source": "searched_only"},
        "routed": {"searched_only": {"edge": searched_only, "se": 0.003}},
    }
    with open(os.path.join(it_dir, "cert.json"), "w") as f:
        json.dump(cert, f)


def _iteration_ready_for_cert(p, k):
    _touch("theta.pt")
    p._run = FakeStages(p, checkpoint=lambda k, j: "cand.pt")
    p.run_bidding_phase = lambda k, candidate, it_dir, rec: candidate
    _earlier_updates(p, k)
    return p.paths.iter_dir(k)


def _earlier_updates(p, k):
    """Run every update of the iterations before ``k`` through the fake
    stages, so ``k``'s window has its chunks."""
    iterations = p.state["policy_iteration"]["iterations"]
    for kk in range(1, k):
        for j in range(1, p.cfg.policy_iteration.updates_in(kk) + 1):
            p.run_update(kk, j, _touch("theta.pt"), iterations.setdefault(str(kk), {}))


def test_a_leaster_edge_two_se_negative_halts_the_iteration(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch)
    _cert_json(
        _iteration_ready_for_cert(p, 2), leaster_edge=-0.021, searched_only=0.004
    )
    with pytest.raises(NeedsReview, match="iter2_leaster"):
        p.run_iteration(2, "theta.pt")
    # -0.019 +- 0.010 is inside 2 SE: no halt, and iteration 2 has no
    # searched-only floor.
    (tmp_path / "ok").mkdir()
    p = _program(tmp_path / "ok", monkeypatch)
    _cert_json(
        _iteration_ready_for_cert(p, 2), leaster_edge=-0.019, searched_only=0.001
    )
    theta, _ = p.run_iteration(2, "theta.pt")
    assert theta == "cand.pt"
    assert p.state["tripwires"]["iter2_leaster"]["tripped"] is False
    assert "iter1_searched_only" not in p.state["tripwires"]


def test_iteration_one_reads_the_searched_only_floor(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch)
    _cert_json(_iteration_ready_for_cert(p, 1), leaster_edge=0.0, searched_only=0.009)
    with pytest.raises(NeedsReview, match="iter1_searched_only"):
        p.run_iteration(1, "theta.pt")
    theta, _ = p.run_iteration(1, "theta.pt")  # the relaunch
    assert theta == "cand.pt"


def test_stop_after_a_phase(tmp_path, monkeypatch):
    cfg = ProgramConfig(run_name="t", stop_after="oracle")
    p = _program(tmp_path, monkeypatch, cfg)
    p._check_phase_stop("bootstrap")
    with pytest.raises(StopAfter, match="oracle"):
        p._check_phase_stop("oracle")


def test_preflight_names_every_missing_file(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch)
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


def test_release_review_reads_strength_and_conventions(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch)
    rec = {
        "h2h_vs_v1_1": {"edge": -0.008, "se": 0.006},
        "conventions": {
            "t0_trump_lead_rate": 1.5,
            "partner_trump_lead_rate": 96.2,
            "called_suit_lead_rate": 92.0,
        },
    }
    review = p._release_review(rec, "runs/t/final/release.pt")
    # -0.008 +- 0.006 is not worse at 2 SE; 0.7 points of trump lead and of
    # partner lead are inside the probe's noise; 1.6 of called-suit is not.
    assert review["strength"]["clean"] is True
    assert review["conventions"]["t0_trump_lead_rate"]["clean"] is True
    assert review["conventions"]["partner_trump_lead_rate"]["clean"] is True
    assert review["conventions"]["called_suit_lead_rate"]["clean"] is False
    assert review["automated_reads_clean"] is False
    assert "--model runs/t/final/release.pt" in review["overtrump_scan"]
    rec["h2h_vs_v1_1"] = {"edge": -0.013, "se": 0.006}
    assert p._release_review(rec, "r.pt")["strength"]["clean"] is False


def test_the_final_phase_reads_the_release_under_the_reference_sampling(
    tmp_path, monkeypatch
):
    p = _program(tmp_path, monkeypatch)
    final_dir = os.path.join(p.run_dir, "final")
    os.makedirs(final_dir)
    ref = p.cfg.final.references["v1_1"]
    os.makedirs(os.path.dirname(ref))
    open(ref, "w").close()
    calls = []

    def fake_h2h(release, reference, **kwargs):
        calls.append((release, reference, kwargs))
        return {"edge": -0.004, "se": 0.006}

    monkeypatch.setattr(rtp, "h2h_duplicate", fake_h2h)
    rec = {"h2h_vs_v1_1": {"edge": 0.002, "se": 0.006}}
    p._sampled_release_read(rec, "release.pt", final_dir)
    assert rec["h2h_sampled_vs_reference"] == {"edge": -0.004, "se": 0.006}
    (release, reference, kwargs) = calls[0]
    assert (release, reference) == ("release.pt", ref)
    # 1.1's deployed settings, on both sides, each with its own sampler.
    hero, field = kwargs["hero_sampling"], kwargs["field_sampling"]
    assert hero is not field
    for sampler in (hero, field):
        assert sampler.temperature == {
            "pick": 0.5,
            "partner": 0.5,
            "bury": 0.0,
            "play": 0.5,
        }
        assert sampler.band == 1.0
    # Cached: a relaunch does not play it again. Informational in the review.
    p._sampled_release_read(rec, "release.pt", final_dir)
    assert len(calls) == 1
    review = p._release_review(rec, "release.pt")
    assert review["sampled_lower_bound"]["edge"] == -0.004
    assert review["strength"]["clean"] is True  # the criterion reads greedy
    # Not configured: not read.
    p.cfg.final.release_sampling = {}
    rec2: dict = {}
    p._sampled_release_read(rec2, "release.pt", final_dir)
    assert rec2 == {}


def test_a_config_file_must_be_for_this_recipe(tmp_path):
    good = json.loads(ProgramConfig(run_name="x").to_json())
    assert good["recipe"] == "2.2"
    # Fields left out take their defaults.
    partial = ProgramConfig.from_dict({"recipe": "2.2", "league": {"h2h_deals": 7}})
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
    with pytest.raises(ValueError, match="recipe '3.0'"):
        ProgramConfig.from_dict({**good, "recipe": "3.0"})
    # A knob this recipe dropped, or a typo, at any depth.
    with pytest.raises(ValueError, match="policy_iteration.committee_act_frac"):
        ProgramConfig.from_dict(
            {"recipe": "2.2", "policy_iteration": {"committee_act_frac": 1.0}}
        )
    with pytest.raises(ValueError, match="unknown config field.*leauge"):
        ProgramConfig.from_dict({"recipe": "2.2", "leauge": {}})
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"run_name": "old"}))
    with pytest.raises(SystemExit, match="pipeline-1.0"):
        rtp.build_config(rtp.parse_args(["--config", str(path)]))


def test_a_relaunch_reports_what_changed_in_the_config(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch)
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
    cmds = {
        "train_ppo": [
            stages.bootstrap_trainer(cfg, None),
            stages.league_trainer(cfg, paths, 1, paths.bootstrap_final),
            stages.bidding_trainer(cfg, paths, 1, "cand.pt"),
        ],
        "pretrain_oracle": [
            stages.oracle_generate(cfg, paths),
            stages.oracle_pretrain(cfg, paths),
        ],
        "oracle_gate": [stages.oracle_offline_gate(cfg, paths)],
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


def test_an_iteration_runs_its_updates_each_from_the_last(tmp_path, monkeypatch):
    """Iteration 2's four updates: each corpus is played and each update
    trained from the policy the previous update produced, under the
    update's run-wide seed (iteration 1 had one update), and the cert reads
    the last update's policy against theta_k."""
    p = _program(tmp_path, monkeypatch)
    pi = p.cfg.policy_iteration
    _touch("theta2.pt")
    p._run = FakeStages(p)
    _earlier_updates(p, 2)
    p._run = fake = FakeStages(p)
    with pytest.raises(StopAfter, match="u4.pt"):
        p.run_iteration(2, "theta2.pt")

    def flag(cmd, name):
        return cmd[cmd.index(name) + 1]

    corpora, distills = fake.of("corpus"), fake.of("distill")
    assert [flag(c, "--ckpt") for c in corpora] == [
        "theta2.pt",
        "u1.pt",
        "u2.pt",
        "u3.pt",
    ]
    assert [flag(c, "--ckpt") for c in distills] == [
        "theta2.pt",
        "u1.pt",
        "u2.pt",
        "u3.pt",
    ]
    assert [int(flag(c, "--seed")) for c in corpora] == [
        pi.corpus_seed_base + u for u in (2, 3, 4, 5)
    ]
    assert all(flag(c, "--holdout-frac") == "0.0" for c in distills)
    assert flag(distills[0], "--corpus-dir").endswith(
        os.path.join("iter2", "update1", "corpus")
    )
    rec = p.state["policy_iteration"]["iterations"]["2"]["updates"]
    assert [rec[str(j)]["u"] for j in (1, 2, 3, 4)] == [2, 3, 4, 5]
    assert rec["4"]["policy_in"] == "u3.pt" and rec["4"]["policy_out"] == "u4.pt"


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
    p = _program(tmp_path, monkeypatch)
    pi = p.cfg.policy_iteration
    iterations = p.state["policy_iteration"]["iterations"]
    iterations["1"] = {"updates": {"1": {"seed": pi.corpus_seed_base + 2}}}
    with pytest.raises(NeedsReview, match="already iter 1 update 1"):
        p.run_update(2, 1, "theta.pt", iterations.setdefault("2", {}))


def test_a_corpus_made_with_another_seed_is_refused(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch)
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
    p = _program(tmp_path, monkeypatch)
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


def test_a_substitute_stands_in_only_in_later_windows(tmp_path, monkeypatch):
    """The relabeled copy replaces iteration 1's chunk in the window, its
    held-out games still left out; a copy of other games is a review."""
    p = _program(tmp_path, monkeypatch)
    own = os.path.join(p.paths.update_dir(1, 1), "targeted")
    copy = str(tmp_path / "relabeled")
    made = {"ckpt_sha256_16": "abc", "config": {"seed": 7}, "kept_games": 100}
    for path in (own, copy):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "manifest.json"), "w") as f:
            json.dump(made, f)
    held = os.path.join(p.paths.update_dir(1, 1), "holdout_games.json")
    with open(held, "w") as f:
        json.dump({"games": [0]}, f)
    p.cfg.policy_iteration.window_substitutes = {"1.1": copy}
    window = p._window(2, 1)
    assert window.replay == [copy] and window.exclude == [held]
    assert p._window(1, 1).replay == []
    with open(os.path.join(copy, "manifest.json"), "w") as f:
        json.dump(made | {"config": {"seed": 8}}, f)
    with pytest.raises(NeedsReview, match="holds .*not the update's"):
        p._window(2, 1)


def test_the_smoke_window_covers_replay_and_leaving(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch, ProgramConfig.smoke_config("s"))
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
    p = _program(tmp_path, monkeypatch)
    _touch("theta.pt")
    p._run = FakeStages(p)
    # Iteration 1's update is on record, but its chunk is not on disk.
    iterations = p.state["policy_iteration"]["iterations"]
    iterations["1"] = {"updates": {"1": {"policy_in": "theta.pt"}}}
    with pytest.raises(NeedsReview, match="window's .*update1/targeted has no targets"):
        p.run_update(2, 1, "theta.pt", {})


def _one_update(tmp_path, monkeypatch, **fake):
    p = _program(tmp_path, monkeypatch)
    _touch("theta.pt")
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
    _touch("theta.pt", "another theta")
    with pytest.raises(
        NeedsReview, match="corpus was built from other inputs .*policy"
    ):
        p.run_update(1, 1, "theta.pt", {})
    _touch("theta.pt")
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
    p = _program(tmp_path, monkeypatch)
    _touch("theta.pt")
    p._run = FakeStages(p)
    _earlier_updates(p, 2)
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
    p = _program(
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
    _touch(os.path.join(up_dir, "distill_epoch2.pt"))
    _touch(os.path.join(up_dir, "distill_log.jsonl"))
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
    p = _program(tmp_path, monkeypatch)
    _touch("theta.pt")
    p._run = fake = FakeStages(p)
    _earlier_updates(p, 2)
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
    _touch("theta.pt")
    p._run = FakeStages(p)
    _earlier_updates(p, 3)
    return p.state["policy_iteration"]["iterations"]


def test_a_finished_update_is_checked_against_the_window_it_trained_on(
    tmp_path, monkeypatch, capsys
):
    """Cutting window_games after iteration 2: its finished updates keep
    their windows (their files still checked), and the change is logged."""
    p = _program(tmp_path, monkeypatch)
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
    _touch(
        os.path.join(p.paths.update_dir(2, 1), "targeted", "manifest.json"), "edited"
    )
    with pytest.raises(
        NeedsReview, match="distill was built from other inputs .*window"
    ):
        p.run_update(
            2, 3, iterations["2"]["updates"]["3"]["policy_in"], iterations["2"]
        )


def test_a_window_changed_inside_an_update_is_a_review(tmp_path, monkeypatch):
    p = _program(tmp_path, monkeypatch)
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
