"""The reads a training program takes of its checkpoints, as functions of
the checkpoints and the config: the panel composite, the convention
battery, the leaster trend of a generation, and the release criterion.
The orchestrator caches them and decides what they mean.
"""

from __future__ import annotations

import csv

import numpy as np

from sheepshead.training.program_config import FinalConfig
from sheepshead.training.program_stages import overtrump_scan_command

CONVENTION_SEEDS = (98765, 98766, 98767, 98768)
CONVENTION_KEYS = (
    "pick_rate",
    "alone_rate",
    "leaster_rate",
    "t0_trump_lead_rate",
    "partner_trump_lead_rate",
    "called_suit_lead_rate",
    "play_logit_spread_med",
)
# The deterministic aux heads' greedy-probe keys the boundary battery
# averages (aux_readiness reads them; §5.4).
AUX_SCALAR_KEYS = (
    "seen_trump_acc",
    "seen_trump_recall",
    "seen_trump_false_seen",
    "aux_secret_acc",
    "aux_points_exact",
    "aux_points_mae",
    "aux_unseen_higher_acc",
)
AUX_TRICK_KEYS = ("seen_trump_recall_by_trick", "seen_trump_false_seen_by_trick")


def composite(rec: dict) -> float | None:
    """Per-deal PANEL-A and PANEL-B mean of a record holding both reads
    (the two are read on the same deals, so it is their plain mean)."""
    panel, panel_b = rec.get("panel"), rec.get("panel_b")
    if not panel or not panel_b:
        return None
    return (panel["mean"] + panel_b["mean"]) / 2.0


def convention_battery(ckpt: str, n_games: int, n_seeds: int) -> dict:
    """Greedy probes of ``ckpt`` on fixed seeds, as means across seeds
    (single reads are luck-of-phase): the convention and bidding rates, the
    deterministic aux heads' reads (§5.4; the per-trick series elementwise,
    what aux_readiness reads), and the probes themselves."""
    from sheepshead.agent.ppo import load_agent
    from sheepshead.eval.health_probe import greedy_health_probe

    agent = load_agent(ckpt)
    probes = [
        greedy_health_probe(agent, n_games=n_games, seed=s)
        for s in CONVENTION_SEEDS[:n_seeds]
    ]
    out: dict = {
        k: float(np.mean([p[k] for p in probes]))
        for k in CONVENTION_KEYS + AUX_SCALAR_KEYS
    }
    for k in AUX_TRICK_KEYS:
        out[k] = [float(np.mean([p[k][t] for p in probes])) for t in range(6)]
    out["probes"] = probes
    return out


def leaster_climb(progress_csv: str, lo: int, hi: int) -> tuple[float, float] | None:
    """The leaster rate at the start and end of the episodes in (lo, hi]
    (means of the first and last 20 progress rows) when it is climbing
    toward the PASS-collapse attractor: above 30% and up more than ten
    points. None otherwise."""
    leasters = []
    with open(progress_csv) as f:
        for row in csv.DictReader(f):
            if lo < int(row["episode"]) <= hi:
                leasters.append(float(row["leaster_rate"]))
    if len(leasters) < 40:
        return None
    start = float(np.mean(leasters[:20]))
    end = float(np.mean(leasters[-20:]))
    return (start, end) if end > 0.30 and end > start + 0.10 else None


def release_review(
    final: FinalConfig, rec: dict, release: str
) -> tuple[dict, list[tuple[str, bool]]]:
    """The release criterion's reads (operator, 2026-11-22), from the final
    phase's record ``rec``: strength against the release reference (clean
    when not statistically worse: edge above -2 SE) and the three
    convention probes against 1.0's final reads (clean within the probe's
    noise). The third read, the called-suit over-trump scan, is a research
    instrument the operator runs on the release; its command is recorded
    here. All three clean means release; anything else is the operator's
    call. Recorded, not enforced.

    Returns the review and the events to record, each (message, whether it
    is a decision line)."""
    events: list[tuple[str, bool]] = []
    review: dict = {"reference": final.release_reference}
    strength = rec.get(f"h2h_vs_{final.release_reference}")
    if strength:
        review["strength"] = {
            **strength,
            "clean": bool(strength["edge"] + 2.0 * strength["se"] >= 0.0),
        }
    conv = rec.get("conventions") or {}
    conventions = {}
    for key, ref in final.convention_references.items():
        if key not in conv:
            continue
        # Lower is better only for the defender's trump lead.
        worse_by = conv[key] - ref if key == "t0_trump_lead_rate" else ref - conv[key]
        conventions[key] = {
            "value": conv[key],
            "reference": ref,
            "clean": bool(worse_by <= final.convention_tolerance),
        }
    if conventions:
        review["conventions"] = conventions
    sampled = rec.get("h2h_sampled_vs_reference")
    if sampled:
        # Not part of the criterion: the deployed comparison awaits a
        # temperature sweep on the release.
        review["sampled_lower_bound"] = dict(sampled)
    review["overtrump_scan"] = overtrump_scan_command(release)
    reads = [review["strength"]["clean"]] if "strength" in review else []
    reads += [c["clean"] for c in conventions.values()]
    review["automated_reads_clean"] = bool(reads) and all(reads)
    if "strength" in review:
        s = review["strength"]
        events.append(
            (
                f"release read, strength vs {final.release_reference}: "
                f"{s['edge']:+.4f}±{s['se']:.4f} -> "
                + ("clean" if s["clean"] else "NOT clean (worse at 2 SE)"),
                True,
            )
        )
    for key, c in conventions.items():
        events.append(
            (
                f"release read, {key}: {c['value']:.2f} against 1.0's "
                f"{c['reference']:.2f} -> " + ("clean" if c["clean"] else "NOT clean"),
                True,
            )
        )
    events.append(
        (
            "release read, called-suit over-trump: run "
            f"`{review['overtrump_scan']}` (hoped no higher than 21.9% overall, "
            "9.5% at trick 0)",
            False,
        )
    )
    return review, events
