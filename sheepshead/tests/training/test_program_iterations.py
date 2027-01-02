"""The program's policy iterations: each runs its updates from the last,
reads its cert's leaster and searched-only floors, and scores the carried
iterate on the panels."""

import json
import os

import pytest

from sheepshead.tests.program_test_helpers import (
    FakeStages,
    earlier_updates,
    make_program,
    touch,
)
from sheepshead.training.program_run import NeedsReview, StopAfter


def test_iteration_panels_read_the_carried_iterate_as_one_checkpoint(
    tmp_path, monkeypatch
):
    """Phase 3 continues the panel series: after each iteration the iterate
    carried forward is scored on PANEL-A/B in the single-checkpoint form
    (the path in all three slots — distillation leaves no earlier
    snapshots to composite), cached as panel_iter<k> / panelB_iter<k>."""
    p = make_program(tmp_path, monkeypatch)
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
    touch("theta.pt")
    p._run = FakeStages(p, checkpoint=lambda k, j: "cand.pt")
    p.run_bidding_phase = lambda k, candidate, it_dir, rec: candidate
    earlier_updates(p, k)
    return p.paths.iter_dir(k)


def test_a_leaster_edge_two_se_negative_halts_the_iteration(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
    _cert_json(
        _iteration_ready_for_cert(p, 2), leaster_edge=-0.021, searched_only=0.004
    )
    with pytest.raises(NeedsReview, match="iter2_leaster"):
        p.run_iteration(2, "theta.pt")
    # -0.019 +- 0.010 is inside 2 SE: no halt, and iteration 2 has no
    # searched-only floor.
    (tmp_path / "ok").mkdir()
    p = make_program(tmp_path / "ok", monkeypatch)
    _cert_json(
        _iteration_ready_for_cert(p, 2), leaster_edge=-0.019, searched_only=0.001
    )
    theta, _ = p.run_iteration(2, "theta.pt")
    assert theta == "cand.pt"
    assert p.state["tripwires"]["iter2_leaster"]["tripped"] is False
    assert "iter1_searched_only" not in p.state["tripwires"]


def test_iteration_one_reads_the_searched_only_floor(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
    _cert_json(_iteration_ready_for_cert(p, 1), leaster_edge=0.0, searched_only=0.009)
    with pytest.raises(NeedsReview, match="iter1_searched_only"):
        p.run_iteration(1, "theta.pt")
    theta, _ = p.run_iteration(1, "theta.pt")  # the relaunch
    assert theta == "cand.pt"


def test_an_iteration_runs_its_updates_each_from_the_last(tmp_path, monkeypatch):
    """Iteration 2's four updates: each corpus is played and each update
    trained from the policy the previous update produced, under the
    update's run-wide seed (iteration 1 had one update), and the cert reads
    the last update's policy against theta_k."""
    p = make_program(tmp_path, monkeypatch)
    pi = p.cfg.policy_iteration
    touch("theta2.pt")
    p._run = FakeStages(p)
    earlier_updates(p, 2)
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
