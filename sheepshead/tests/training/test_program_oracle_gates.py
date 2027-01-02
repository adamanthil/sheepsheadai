"""The program's oracle gates (Sheepshead_2.0_Plan section 5): the
offline gate phase, the shadow critic generation one carries, and how a
failed gate halts."""

import json
import os

import pytest

from sheepshead.tests.program_test_helpers import (
    make_gated_program,
    make_program,
)
from sheepshead.training import program_stages as stages
from sheepshead.training.program_run import NeedsReview


def test_generation_one_carries_the_shadow_critic(tmp_path, monkeypatch):
    p = make_gated_program(tmp_path, monkeypatch)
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
    p = make_gated_program(tmp_path, monkeypatch)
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
    p = make_gated_program(tmp_path, monkeypatch)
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
    p = make_program(tmp_path, monkeypatch)
    p.cfg.oracle.control_arch = None
    os.makedirs(os.path.join(p.run_dir, "oracle"))
    open(os.path.join(p.run_dir, "oracle", "dataset.pt"), "w").close()
    cmds = []
    p._run = lambda label, cmd, log_name: cmds.append((label, cmd))
    p.ensure_oracle()
    assert [label for label, _ in cmds] == ["oracle pretrain"]
    assert cmds[0][1][cmds[0][1].index("--arch") + 1] == p.cfg.arch


def test_a_failed_online_gate_names_the_way_on(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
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
    p = make_program(tmp_path, monkeypatch)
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
