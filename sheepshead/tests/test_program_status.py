"""program_status reads a run directory without touching it."""

import csv
import fcntl
import json
import os

from sheepshead.training import program_status
from sheepshead.training.program_config import ProgramConfig
from sheepshead.training.run_training_program import Program
from sheepshead.training.train_ppo import PROGRESS_CSV_HEADER


def _run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = Program(ProgramConfig(run_name="t"))
    p.begin_phase("league")
    rec = p._gen_record(1)
    rec.update(
        h2h={"edge": 0.25, "se": 0.015},
        panel={"mean": 0.21},
        panel_b={"mean": -0.10},
        decision={"action": "continue", "reason": ""},
    )
    p._gen_record(2)
    p._tripwire("bootstrap_end", -0.23, -0.294, "bootstrap-end composite")
    os.makedirs(p.paths.league_ckpt_dir)
    row: dict[str, object] = dict.fromkeys(PROGRESS_CSV_HEADER, "")
    row.update(
        episode=1_500_000,
        eps_per_s="5.00",
        picker_avg="0.250",
        pick_rate="0.300",
        leaster_rate="0.080",
        ev_oracle="0.6000",
        ev_limited="0.4000",
    )
    with open(os.path.join(p.paths.league_ckpt_dir, "training_progress.csv"), "w") as f:
        writer = csv.DictWriter(f, fieldnames=PROGRESS_CSV_HEADER)
        writer.writeheader()
        writer.writerow(row)
    p._save_state()
    return p


def test_status_reports_progress_gates_and_a_dead_orchestrator(tmp_path, monkeypatch):
    p = _run(tmp_path, monkeypatch)
    text = "\n".join(program_status.status_lines("t"))
    assert "t: RUNNING, phase league (perceiver-recall-v2" in text
    assert "\n  recipe 2.1\n" in text
    assert "gen 1: h2h vs prev +0.2500±0.0150  composite +0.0550  -> continue" in text
    # 500k episodes to the generation-2 boundary at 5 eps/s is about 28 h.
    assert "league gen 2: episode 1,500,000 at 5.0 eps/s, about 27.8 h" in text
    assert "ev oracle/limited 0.60/0.40" in text
    assert "tripwire bootstrap_end: -0.2300 vs floor -0.2940 clear" in text
    # "running" with the lock free means the orchestrator is gone.
    assert "the orchestrator died" in text

    p._acquire_lock()
    try:
        text = "\n".join(program_status.status_lines("t"))
        assert f"orchestrator pid {os.getpid()}" in text
        assert "the orchestrator died" not in text
    finally:
        p._release_lock()
    # Reading the lock must not have taken it.
    fd = os.open(p._lock_path(), os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.close(fd)


def test_status_of_a_run_that_does_not_exist(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "no program state" in program_status.status_lines("nope")[0]


def test_status_and_report_show_each_updates_reads(tmp_path, monkeypatch):
    from sheepshead.training import run_training_program as rtp
    from sheepshead.training.program_report import update_table

    monkeypatch.chdir(tmp_path)
    p = Program(ProgramConfig(run_name="t"))
    stats = {"mean": 0.137, "se": 0.005, "rows": 3622, "games": 200}
    paired = {"mean": -0.025, "se": 0.002, "rows": 3622, "games": 200}
    check = {
        group: {"in": stats, "prev": stats | {"mean": 0.162}, "in_minus_prev": paired}
        for group in ("all", "called_trick")
    }
    group = {
        "rows": 9,
        "entropy_out": 0.563,
        "entropy_target": 0.487,
        "kl_out_in": 0.0635,
    }
    sharp = {
        "all": group,
        "called_trick": group,
        "bidding_kl_out_in": {
            h: {"rows": 3, "mean": 0.0002} for h in ("pick", "partner", "bury")
        },
        "fixed": {"all": {"rows": 4, "entropy_out": 0.41, "kl_out_theta0": 0.021}},
    }
    p.state["policy_iteration"]["iterations"]["2"] = {
        "updates": {
            "1": {
                "u": 2,
                "check": rtp._check_summary(check),
                "sharpness": rtp._sharpness_summary(sharp),
            }
        }
    }
    p.begin_phase("policy_iteration")
    p._save_state()
    text = "\n".join(program_status.status_lines("t"))
    assert (
        "iter 2 update 1: missed 0.1370 (-0.0250±0.0020 vs the policy before); "
        "entropy 0.563 (target 0.487), KL 0.0635; fixed KL to theta_0 0.0210"
    ) in text
    table = "\n".join(update_table(p.state["policy_iteration"]["iterations"]))
    assert "### Updates" in table
    assert "| 2.1 | 2 | 0.1370 / 0.1620 | -0.0250±0.0020 | -0.0250±0.0020 |" in table
    # A check.json from before the void-follow classes were read.
    assert "void follows" not in text and "### Void follows" not in table


def test_status_and_report_show_the_void_follow_classes(tmp_path, monkeypatch):
    from sheepshead.training import run_training_program as rtp
    from sheepshead.training import update_reads as ur
    from sheepshead.training.program_report import update_table

    monkeypatch.chdir(tmp_path)
    p = Program(ProgramConfig(run_name="t"))
    stats = {"mean": 0.137, "se": 0.005, "rows": 3622, "games": 200}

    def m(mean):
        return {"mean": mean, "se": 0.01, "rows": 665, "games": 400}

    empty = {"mean": None, "se": None, "rows": 0, "games": 0}
    check = {group: {"in": stats} for group in ("all", "called_trick")}
    check["void_follows"] = {
        cls: {
            "rows": 665,
            "games": 400,
            "fail_off": {"in": m(0.31), "prev": m(0.29), "target": m(0.12)},
            "in_minus_target": m(0.19),
            "miss": {"in": m(0.45), "prev": m(0.41)},
        }
        for cls in ur.VOID_FOLLOW_CLASSES
    }
    check["void_follows"]["other/picker_side/untrumped"] = {
        "rows": 0,
        "games": 0,
        "fail_off": {"in": empty, "prev": empty, "target": empty},
        "in_minus_target": empty,
        "miss": {"in": empty, "prev": empty},
    }
    group = {"rows": 9, "entropy_out": 0.5, "entropy_target": 0.4, "kl_out_in": 0.06}
    shift = {"rows": 665, "fail_off_in": 0.31, "fail_off_out": 0.27}
    sharp = {
        "all": group,
        "called_trick": group,
        "bidding_kl_out_in": {},
        "void_follows": {cls: shift for cls in ur.VOID_FOLLOW_CLASSES},
        "fixed": {
            "all": {"rows": 4, "entropy_out": 0.4, "kl_out_theta0": 0.02},
            "void_follows": {
                cls: shift | {"rows": 67} for cls in ur.VOID_FOLLOW_CLASSES
            },
        },
    }
    summary = rtp._check_summary(check)
    vf = summary["void_follows"]["called_trick/defender_behind"]
    assert vf["fail_off_target"] == 0.12 and vf["in_minus_target_se"] == 0.01
    p.state["policy_iteration"]["iterations"]["2"] = {
        "updates": {
            "1": {
                "u": 2,
                "check": summary,
                "sharpness": rtp._sharpness_summary(sharp),
            }
        }
    }
    p.begin_phase("policy_iteration")
    p._save_state()
    cell = "0.310/0.120 missed 0.450 n=665; chunk 0.310→0.270 n=665; fixed 0.310→0.270 n=67"
    text = "\n".join(program_status.status_lines("t"))
    assert f"called trick, defender behind: {cell}" in text
    assert "picker side holds, untrumped: —/— missed — n=0; chunk" in text
    table = "\n".join(update_table(p.state["policy_iteration"]["iterations"]))
    assert "### Void follows" in table
    assert f"| 2.1 | 2 | {cell} | {cell} | {cell} | —/— missed — n=0;" in table


def test_status_and_report_say_where_an_adopted_runs_phases_came_from(
    tmp_path, monkeypatch
):
    p = _run(tmp_path, monkeypatch)
    update = os.path.join("runs", "t", "pi", "iter1", "update1")
    os.makedirs(update)
    with open(os.path.join(update, "ADOPTED.json"), "w") as f:
        json.dump({"recipes": {"through_handoff": "2.0", "policy_iteration": "2.1"}}, f)
    want = (
        "recipe 2.1: bootstrap, oracle and league came from 2.0, policy "
        "iteration restarted under 2.1 (2.0's is in pi_archive_2.0/)"
    )
    assert f"  {want}" in program_status.status_lines("t")
    p.state["league"]["generations"]["1"]["improving"] = True  # the report reads it
    p._write_report()
    with open(os.path.join("runs", "t", "program", "report.md")) as f:
        assert f"*R{want[1:]}*" in f.read()
