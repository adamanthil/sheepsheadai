"""A directory's panel_reads.csv, and the cross-run table built from it."""

import json
from pathlib import Path

import numpy as np

from sheepshead.eval.bootstrap import IntervalStat
from sheepshead.eval.league_progress_eval import Endpoint, save_endpoint
from sheepshead.eval.panel_reads import (
    COMPOSITE,
    SINGLE,
    TABLE_NAME,
    read_panel_reads,
    write_panel_reads,
)
from sheepshead.research.build_panel_reference import RunTable, build_rows


def _save(path: Path, mean: float, ckpts: list[str], design: str) -> None:
    save_endpoint(
        Endpoint(
            score=IntervalStat(mean, mean - 0.03, mean + 0.03, 0.015, 0.0),
            per_deal=np.full(6, mean),
            mode_means={"called": mean - 0.01, "jd": mean + 0.01},
            trump_lead={},
            ckpts=ckpts,
            seed=42,
            hash=design * 40,
        ),
        path,
    )


def _composite(g: int) -> list[str]:
    return [f"run/checkpoint_{g * 1000 + d}.pt" for d in (0, 50, 100)]


def test_table_lists_a_directory_s_reads_in_run_order(tmp_path):
    _save(tmp_path / "panel_gen10.npz", 0.30, _composite(10), "a")
    _save(tmp_path / "panelB_gen2.npz", -0.05, _composite(2), "b")
    _save(tmp_path / "panel_gen2.npz", 0.20, _composite(2), "a")
    _save(tmp_path / "panel_iter1.npz", 0.25, ["it1.pt"] * 3, "a")
    _save(tmp_path / "panel_boot400000.npz", -0.04, _composite(0), "a")
    _save(tmp_path / "panelA_theta6.npz", 0.29, ["t6.pt"] * 3, "a")
    (tmp_path / "h2h_gen2.json").write_text("{}")  # not a panel read

    rows = read_panel_reads(write_panel_reads(tmp_path))

    assert [(r["point"], r["panel"]) for r in rows] == [
        ("boot400000", "PANEL-A"),
        ("gen2", "PANEL-A"),
        ("gen2", "PANEL-B"),
        ("gen10", "PANEL-A"),
        ("iter1", "PANEL-A"),
        ("theta6", "PANEL-A"),
    ]
    gen2 = rows[1]
    assert gen2["protocol"] == COMPOSITE and rows[4]["protocol"] == SINGLE
    assert gen2["mean"] == "0.2000" and gen2["called"] == "0.1900"
    assert gen2["deal_hash"] == "a" * 12 and gen2["source"] == "panel_gen2.npz"
    assert gen2["checkpoints"].split(";") == _composite(2)


def test_table_is_rebuilt_from_disk(tmp_path):
    _save(tmp_path / "panel_gen1.npz", 0.1, _composite(1), "a")
    write_panel_reads(tmp_path)
    _save(tmp_path / "panel_gen2.npz", 0.2, _composite(2), "a")
    (tmp_path / "panel_gen1.npz").unlink()
    rows = read_panel_reads(write_panel_reads(tmp_path))
    assert [r["point"] for r in rows] == ["gen2"]
    assert not (tmp_path / (TABLE_NAME + ".tmp")).exists()


def test_reference_rows_name_program_points_and_keep_both_seatings(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    _save(run / "panel_gen3.npz", 0.22, _composite(3), "a")
    _save(run / "panel_iter2.npz", 0.27, ["it2.pt"] * 3, "a")
    _save(run / "panel_boot400000.npz", -0.04, _composite(0), "a")
    write_panel_reads(run)
    old = tmp_path / "old"
    old.mkdir()
    _save(old / "panel_gen3.npz", 0.21, _composite(3), "z")  # earlier seat draw
    write_panel_reads(old)
    refs = tmp_path / "refs"
    refs.mkdir()
    _save(refs / "panel_sheepsheadai-1.1.npz", 0.30, ["m/1.1.pt"] * 3, "a")
    write_panel_reads(refs)

    rows, missing = build_rows(
        [],
        [
            RunTable(run, "r", "lineage-r"),
            RunTable(old, "r", "lineage-r"),
            RunTable(refs, "", "reference checkpoint"),
            RunTable(tmp_path / "absent", "x", "x"),
        ],
    )

    got = {(r["agent"], r["deal_hash"]): r for r in rows}
    assert got[("r league gen 3", "a" * 12)]["league_episodes"] == 3_000_000
    assert got[("r league gen 3", "z" * 12)]["mean"] == "0.2100"
    # No state.json to read the handoff from: unknown.
    assert got[("r iteration 2 (theta_2)", "a" * 12)]["league_episodes"] == ""
    assert got[("r bootstrap 400k", "a" * 12)]["league_episodes"] == 0
    ref = got[("sheepsheadai-1.1", "a" * 12)]
    assert ref["lineage"] == "reference checkpoint"
    assert ref["checkpoints"] == "1.1.pt;1.1.pt;1.1.pt"
    assert ref["source"] == str(refs / "panel_sheepsheadai-1.1.npz")
    assert missing == [tmp_path / "absent" / TABLE_NAME]


def test_two_recipes_theta_1_in_one_run_get_distinct_labels(tmp_path):
    """After adoption the run's program/ holds 2.1's reads and the archive
    2.0's, both with an iter1; the archive's copy of the table also lists
    the shared league reads, which come from program/ only."""
    run = tmp_path / "program"
    run.mkdir()
    _save(run / "panel_gen3.npz", 0.22, _composite(3), "a")
    _save(run / "panel_iter1.npz", 0.31, ["new.pt"] * 3, "a")
    (run / "config.json").write_text(json.dumps({"recipe": "2.1"}))
    (run / "state.json").write_text(
        json.dumps({"league": {"handoff": {"generation": 8}}})
    )
    write_panel_reads(run)
    archive = tmp_path / "pi_archive_2.0" / "program"
    archive.mkdir(parents=True)
    _save(archive / "panel_gen3.npz", 0.22, _composite(3), "a")
    _save(archive / "panel_iter1.npz", 0.27, ["old.pt"] * 3, "a")
    (archive / "config.json").write_text(json.dumps({"recipe": "2.0"}))
    write_panel_reads(archive)
    rows, _ = build_rows(
        [],
        [RunTable(run, "r", "l"), RunTable(archive, "r", "l", ("iter",))],
    )
    got = {str(r["agent"]): r for r in rows}
    assert got["r 2.1 iteration 1 (theta_1)"]["mean"] == "0.3100"
    assert got["r 2.0 iteration 1 (theta_1)"]["mean"] == "0.2700"
    assert sorted(got) == [
        "r 2.0 iteration 1 (theta_1)",
        "r 2.1 iteration 1 (theta_1)",
        "r league gen 3",
    ]
    assert got["r league gen 3"]["source"] == str(run / "panel_gen3.npz")
    # Iterates carry the league episodes behind them, from the handoff.
    assert got["r 2.1 iteration 1 (theta_1)"]["league_episodes"] == 8_000_000
    assert got["r 2.0 iteration 1 (theta_1)"]["league_episodes"] == ""  # no state
