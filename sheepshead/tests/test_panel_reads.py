"""A directory's panel_reads.csv."""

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
