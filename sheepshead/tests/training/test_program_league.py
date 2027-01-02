"""The program's league phase, driven without training: the generation
loop, the handoff and its aux-head readiness, convention bounds, the
confirmation read, and the composite tripwires."""

import csv
import json
import os

import pytest

from sheepshead.tests.program_test_helpers import (
    make_program,
)
from sheepshead.training.program_config import ProgramConfig
from sheepshead.training.program_reads import composite
from sheepshead.training.program_run import NeedsReview
from sheepshead.training.run_training_program import Program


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


def test_tripwires_halt_once_and_pass_on_a_relaunch(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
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
    p = make_program(tmp_path, monkeypatch, cfg)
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
