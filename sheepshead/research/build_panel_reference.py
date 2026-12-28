"""Assemble the long-format panel reference table (notebooks/panel_reference.csv).

One row per (agent, panel) read taken under the orchestrator's endpoint
protocol (``league_progress_eval.eval_endpoint``: 3,996 deals, PANEL_SEED,
the frozen member list of ``eval/panels.py``). Every PANEL-A row shares
one deal hash and every PANEL-B row another, so rows within a panel are
paired reads on identical deals. Reference agents are single checkpoints
(the path repeated three times, the documented single-checkpoint form);
generation rows are the orchestrator's three-checkpoint composites;
policy-iteration rows (the iterate carried forward) and the release are
single checkpoints too, since distillation leaves nothing to composite.
The fresh run's bootstrap seed is read both ways: PANEL-A as the composite
of its last three bootstrap checkpoints, PANEL-B as ``bootstrap/final.pt``.

The table exists so write-ups can cite these numbers without recomputing
them. Two kinds of source feed it:

- ``Source`` entries, one endpoint ``.npz`` each: the reads taken before
  the panel members moved to ``models/`` (10-27), all on one seat draw.
- ``RunTable`` entries, one ``panel_reads.csv`` each (``eval/panel_reads``):
  a directory's reads, kept current by whatever writes them (the
  orchestrator for a program run, the read scripts for re-reads and
  reference reads). New reads in a registered directory need no change
  here; register a new directory and re-run:

    uv run python -m sheepshead.research.build_panel_reference

A program directory whose ``config.json`` names a recipe labels its
policy-iteration and release rows with it: 202611_recall_v2 has a theta_1
under 2.0 (archived in ``pi_archive_2.0/``) and another under 2.1, read
into the same run directory.

Rows are distinct per (agent, panel, deal hash), so the same agent read on
both seat draws appears twice; pair only rows that share a ``deal_hash``.
Missing sources are reported and skipped so the table can be rebuilt while
reads are still running.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from sheepshead.eval.league_progress_eval import load_endpoint
from sheepshead.eval.panel_reads import TABLE_NAME, protocol, read_panel_reads

RECALL_RC = Path("runs/202609_recall_rc/program")
RETENTION = Path("runs/league_retention_pg/orchestrator")
REFS = Path("runs/202609_recall_rc/recall_compare")


@dataclass(frozen=True)
class Source:
    agent: str
    lineage: str
    league_episodes: int | None
    panel: str
    npz: Path


def _fresh_run() -> list[Source]:
    lineage = "perceiver-recall (fresh run 202609_recall_rc)"
    out = [
        Source(
            "202609_recall_rc bootstrap seed",
            lineage,
            0,
            "PANEL-A",
            RECALL_RC / "panel_seed.npz",
        )
    ]
    # Bootstrap-phase composites (research/bootstrap_panel_reads), same
    # protocol as the league generations; the 400k PANEL-A composite is
    # the seed read above under another name.
    for n in range(150_000, 400_001, 50_000):
        for prefix, panel in (("panel", "PANEL-A"), ("panelB", "PANEL-B")):
            out.append(
                Source(
                    f"202609_recall_rc bootstrap {n // 1000}k",
                    lineage,
                    0,
                    panel,
                    RECALL_RC / f"{prefix}_boot{n}.npz",
                )
            )
    for g in range(1, 9):
        out.append(
            Source(
                f"202609_recall_rc league gen {g}",
                lineage,
                g * 1_000_000,
                "PANEL-A",
                RECALL_RC / f"panel_gen{g}.npz",
            )
        )
        out.append(
            Source(
                f"202609_recall_rc league gen {g}",
                lineage,
                g * 1_000_000,
                "PANEL-B",
                RECALL_RC / f"panelB_gen{g}.npz",
            )
        )
    # Phase 3: the iterate carried forward from each policy iteration
    # (orchestrator `_iteration_panels`), then the release. Single-checkpoint
    # form: distillation leaves no earlier snapshots to composite.
    for k in range(1, 7):
        for panel, prefix in (("PANEL-A", "panel"), ("PANEL-B", "panelB")):
            out.append(
                Source(
                    f"202609_recall_rc iteration {k} (theta_{k})",
                    lineage,
                    8_000_000,
                    panel,
                    RECALL_RC / f"{prefix}_iter{k}.npz",
                )
            )
    for panel, prefix in (("PANEL-A", "panel"), ("PANEL-B", "panelB")):
        out.append(
            Source(
                "202609_recall_rc release",
                lineage,
                8_000_000,
                panel,
                RECALL_RC / f"{prefix}_final.npz",
            )
        )
    return out


def _retention_run() -> list[Source]:
    lineage = "perceiver-shared-v2 (league_retention_pg)"
    out = [
        Source(
            "league_retention_pg gen 0 (v2 400k warm start)",
            lineage,
            0,
            "PANEL-A",
            RETENTION / "panel_gen0.npz",
        )
    ]
    for g in range(1, 9):
        out.append(
            Source(
                f"league_retention_pg gen {g}",
                lineage,
                g * 1_000_000,
                "PANEL-A",
                RETENTION / f"panel_gen{g}.npz",
            )
        )
    return out


def _references() -> list[Source]:
    refs = [
        (
            "30m",
            "production 30M (final_pfsp_swish_ppo.pt)",
            "legacy swish PFSP",
            30_000_000,
        ),
        (
            "release",
            "v2 release (rc_validate_v2/final/release.pt)",
            "perceiver-shared-v2 lineage (theta_3 + bidding phase)",
            None,
        ),
        (
            "iter11p1",
            "iteration-11 P1 (policy_iteration_202609/iter11/distill_epoch7.pt)",
            "perceiver-shared-v2 lineage (CE teacher)",
            None,
        ),
        (
            "v2_8m",
            "v2 8M (league_retention_pg checkpoint_8000000.pt)",
            "perceiver-shared-v2 (league_retention_pg)",
            8_000_000,
        ),
        (
            "v2_seed",
            "v2 400k warm start (warmstart_perceiver-shared-v2_400k.pt)",
            "perceiver-shared-v2 (league_retention_pg)",
            0,
        ),
        (
            "ours_seed",
            "202609_recall_rc bootstrap seed",
            "perceiver-recall (fresh run 202609_recall_rc)",
            0,
        ),
    ]
    out: list[Source] = []
    for tag, agent, lineage, episodes in refs:
        for panel, prefix in (("PANEL-A", "panelA"), ("PANEL-B", "panelB")):
            out.append(
                Source(
                    agent,
                    lineage,
                    episodes,
                    panel,
                    REFS / f"{prefix}_{tag}.npz",
                )
            )
    return out


def sources() -> list[Source]:
    return _fresh_run() + _retention_run() + _references()


@dataclass(frozen=True)
class RunTable:
    """A directory's ``panel_reads.csv``. Program points (``seed``,
    ``boot<N>``, ``gen<G>``, ``iter<K>``, ``final``) are named after
    ``agent_prefix``, with the recipe its ``config.json`` names on
    ``iter``/``final`` points; any other point is the agent name as it
    stands. ``phases``, when given, keeps only those program phases (an
    archive's copy of a table also lists the shared phases' reads)."""

    directory: Path
    agent_prefix: str
    lineage: str
    phases: tuple[str, ...] | None = None

    def recipe(self) -> str | None:
        config = self.directory / "config.json"
        if not config.exists():
            return None
        return json.loads(config.read_text()).get("recipe")

    def handoff_episodes(self) -> int | None:
        """The league episodes behind the run's policy iteration: its
        handoff generation's, as a league generation row counts them. The
        iteration and release rows carry it, as the fresh run's do."""
        state = self.directory / "state.json"
        if not state.exists():
            return None
        handoff = json.loads(state.read_text()).get("league", {}).get("handoff")
        return None if not handoff else int(handoff["generation"]) * 1_000_000


V2_RUN = Path("runs/202611_recall_v2/program")
V2_ARCHIVE = Path("runs/202611_recall_v2/pi_archive_2.0/program")
V2_LINEAGE = "perceiver-recall-v2 (202611_recall_v2)"
V3_RUN = Path("runs/202612_recall_v3/program")
V3_LINEAGE = "perceiver-recall-v3 (202612_recall_v3)"


def run_tables() -> list[RunTable]:
    tables = [
        RunTable(
            Path("runs/202609_recall_rc/panel_rereads_202611"),
            "202609_recall_rc",
            "perceiver-recall (fresh run 202609_recall_rc)",
        ),
        RunTable(V2_RUN, "202611_recall_v2", V2_LINEAGE),
    ]
    if V2_ARCHIVE.exists():  # 2.0's policy iteration, once 2.1 is adopted
        tables.append(RunTable(V2_ARCHIVE, "202611_recall_v2", V2_LINEAGE, ("iter",)))
    return [
        *tables,
        RunTable(V3_RUN, "202612_recall_v3", V3_LINEAGE),
        RunTable(Path("runs/reference_panels"), "", "reference checkpoint"),
    ]


def _phase(point: str) -> str | None:
    if point in ("seed", "final"):
        return point
    for phase in ("boot", "gen", "iter"):
        if point.startswith(phase) and point[len(phase) :].isdigit():
            return phase
    return None


def _describe(point: str, recipe: str | None = None) -> tuple[str | None, int | None]:
    """A program point's agent suffix and league episodes; (None, None) for
    a point that is not a program phase. ``recipe`` labels the points that
    are the recipe's own (policy iteration and the release)."""
    tag = f"{recipe} " if recipe else ""
    if point == "seed":
        return "bootstrap seed", 0
    if point == "final":
        return f"{tag}release", None
    for phase, fmt in (
        ("boot", lambda n: (f"bootstrap {n // 1000}k", 0)),
        ("gen", lambda n: (f"league gen {n}", n * 1_000_000)),
        ("iter", lambda n: (f"{tag}iteration {n} (theta_{n})", None)),
    ):
        if point.startswith(phase) and point[len(phase) :].isdigit():
            return fmt(int(point[len(phase) :]))
    return None, None


def table_rows(t: RunTable) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    recipe, handoff = t.recipe(), t.handoff_episodes()
    for r in read_panel_reads(t.directory / TABLE_NAME):
        if t.phases is not None and _phase(r["point"]) not in t.phases:
            continue
        suffix, episodes = _describe(r["point"], recipe)
        if _phase(r["point"]) in ("iter", "final"):
            episodes = handoff
        if suffix is None or not t.agent_prefix:
            agent, episodes = r["point"], None
        else:
            agent = f"{t.agent_prefix} {suffix}"
        rows.append(
            {
                "agent": agent,
                "lineage": t.lineage,
                "league_episodes": "" if episodes is None else episodes,
                "panel": r["panel"],
                "protocol": r["protocol"],
                "deals": r["deals"],
                "seed": r["seed"],
                "deal_hash": r["deal_hash"],
                "mean": r["mean"],
                "lo": r["lo"],
                "hi": r["hi"],
                "se": r["se"],
                "called": r["called"],
                "jd": r["jd"],
                "checkpoints": ";".join(
                    Path(c).name for c in r["checkpoints"].split(";")
                ),
                "source": str(t.directory / r["source"]),
            }
        )
    return rows


FIELDS = [
    "agent",
    "lineage",
    "league_episodes",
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


def build_rows(
    srcs: list[Source], tables: list[RunTable]
) -> tuple[list[dict[str, object]], list[Path]]:
    rows: list[dict[str, object]] = []
    missing: list[Path] = []
    seen: set[tuple[str, str, str]] = set()
    for s in srcs:
        if not s.npz.exists():
            missing.append(s.npz)
            continue
        e = load_endpoint(s.npz)
        key = (s.agent, s.panel, e.hash[:12])
        if key in seen:
            continue  # the same read registered under two source paths
        seen.add(key)
        rows.append(
            {
                "agent": s.agent,
                "lineage": s.lineage,
                "league_episodes": ""
                if s.league_episodes is None
                else s.league_episodes,
                "panel": s.panel,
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
                "checkpoints": ";".join(Path(c).name for c in e.ckpts),
                "source": str(s.npz),
            }
        )
    for t in tables:
        if not (t.directory / TABLE_NAME).exists():
            missing.append(t.directory / TABLE_NAME)
            continue
        for row in table_rows(t):
            key = (str(row["agent"]), str(row["panel"]), str(row["deal_hash"]))
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
    return rows, missing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="notebooks/panel_reference.csv")
    args = ap.parse_args(argv)
    rows, missing = build_rows(sources(), run_tables())
    out = Path(args.out)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}: {len(rows)} rows")
    for m in missing:
        print(f"  (no read yet) {m}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
