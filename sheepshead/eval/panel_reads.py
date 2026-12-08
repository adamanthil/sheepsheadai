"""A directory's panel reads as one table: ``panel_reads.csv``.

Every panel read under the endpoint protocol
(``league_progress_eval.eval_endpoint``) is saved as ``panel_<point>.npz``
(PANEL-A) or ``panelB_<point>.npz`` (PANEL-B). ``write_panel_reads``
rebuilds the directory's table from those files, so it is idempotent and
always matches what is on disk. The training-program orchestrator calls it
after each panel read; one-off reads (``research/reference_panel_reads``,
``research/bootstrap_panel_reads``) call it for their own directories; and
``research/build_panel_reference`` assembles the committed cross-run table
from these per-directory tables.

Rows sharing a ``deal_hash`` were read on identical deals and seat draws and
pair per deal; rows with different hashes do not.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from sheepshead.eval.league_progress_eval import load_endpoint

TABLE_NAME = "panel_reads.csv"

COMPOSITE = "3-ckpt composite"
SINGLE = "single ckpt x3"

FIELDS = [
    "point",
    "panel",
    "protocol",
    "deals",
    "seed",
    "deal_hash",
    "mean",
    "lo",
    "hi",
    "se",
    "called",
    "jd",
    "checkpoints",
    "source",
]

_NAME = re.compile(r"^(panel|panelA|panelB)_(.+)\.npz$")
_ORDER = re.compile(r"^(seed|boot|gen|iter|final)(\d*)$")
_PHASES = ["seed", "boot", "gen", "iter", "final"]


def protocol(ckpts: list[str]) -> str:
    """Read the protocol off the endpoint itself: one path repeated three
    times is a single-checkpoint read, three distinct paths a composite."""
    return SINGLE if len(set(ckpts)) == 1 else COMPOSITE


def _sort_key(point: str, panel: str) -> tuple:
    """Program phases in run order, then any other point by name."""
    m = _ORDER.match(point)
    if m:
        return (0, _PHASES.index(m.group(1)), int(m.group(2) or 0), "", panel)
    return (1, 0, 0, point, panel)


def panel_read_rows(directory: Path) -> list[dict[str, object]]:
    """One row per ``panel_*.npz`` / ``panelA_*.npz`` / ``panelB_*.npz`` in
    ``directory``, in run order."""
    found = []
    for npz in directory.iterdir():
        m = _NAME.match(npz.name)
        if m is None:
            continue
        panel = "PANEL-B" if m.group(1) == "panelB" else "PANEL-A"
        found.append((_sort_key(m.group(2), panel), m.group(2), panel, npz))
    rows: list[dict[str, object]] = []
    for _, point, panel, npz in sorted(found):
        e = load_endpoint(npz)
        rows.append(
            {
                "point": point,
                "panel": panel,
                "protocol": protocol(e.ckpts),
                "deals": len(e.per_deal),
                "seed": e.seed,
                "deal_hash": e.hash[:12],
                "mean": f"{e.score.mean:.4f}",
                "lo": f"{e.score.lo:.4f}",
                "hi": f"{e.score.hi:.4f}",
                "se": f"{e.score.se:.4f}",
                "called": f"{e.mode_means['called']:.4f}",
                "jd": f"{e.mode_means['jd']:.4f}",
                "checkpoints": ";".join(e.ckpts),
                "source": npz.name,
            }
        )
    return rows


def write_panel_reads(directory: Path) -> Path:
    """Rewrite ``directory/panel_reads.csv`` from the directory's panel
    reads; returns its path."""
    out = directory / TABLE_NAME
    tmp = out.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(panel_read_rows(directory))
    tmp.replace(out)
    return out


def read_panel_reads(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))
