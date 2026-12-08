"""Panel reads of single reference checkpoints, on today's panels.

Reads each checkpoint on PANEL-A and PANEL-B under the orchestrator's
endpoint protocol in its single-checkpoint form (the path repeated three
times), with the members ``eval/panels`` lists, so the reads pair per deal
with a program run's own reads (same deal hash). Writes
``panel_<name>.npz`` / ``panelB_<name>.npz`` into ``--out-dir`` and
refreshes that directory's ``panel_reads.csv``, which
``build_panel_reference`` collects. Existing outputs are skipped, so the
run can be resumed.

    uv run python -m sheepshead.research.reference_panel_reads \\
        --read sheepsheadai-1.0-202610=models/sheepsheadai-1.0-202610.pt \\
        --read sheepsheadai-1.1-202611=models/sheepsheadai-1.1-202611.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from sheepshead.eval.league_progress_eval import PANEL_SEED, eval_endpoint
from sheepshead.eval.panel_reads import write_panel_reads
from sheepshead.eval.panels import panel_files

DEALS = 3996
PANELS = {"A": ("PANEL-A", "panel"), "B": ("PANEL-B", "panelB")}


def parse_read(spec: str) -> tuple[str, Path]:
    name, sep, path = spec.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got {spec!r}")
    return name, Path(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--read",
        type=parse_read,
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="a checkpoint to read and the point name its rows carry",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("runs/reference_panels"))
    ap.add_argument("--panels", nargs="+", default=["A", "B"], choices=list(PANELS))
    args = ap.parse_args(argv)
    missing = [str(p) for _, p in args.read if not p.exists()]
    if missing:
        raise SystemExit(f"missing checkpoints: {missing}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, path in args.read:
        for panel in args.panels:
            label, prefix = PANELS[panel]
            out = args.out_dir / f"{prefix}_{name}.npz"
            if out.exists():
                print(f"{out} exists, skipped", flush=True)
                continue
            t0 = time.time()
            print(f"{label} {name}: {DEALS} deals ...", flush=True)
            e = eval_endpoint(
                [str(path)] * 3,
                n_deals=DEALS,
                seed=PANEL_SEED,
                panel_paths=tuple(panel_files(label)),
                out_npz=out,
            )
            print(
                f"{label} {name}: {e.score.mean:+.4f} "
                f"[{e.score.lo:+.4f}, {e.score.hi:+.4f}] hash {e.hash[:8]} "
                f"in {(time.time() - t0) / 60:.0f} min",
                flush=True,
            )
            write_panel_reads(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
