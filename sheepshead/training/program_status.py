#!/usr/bin/env python3
"""Where a training program stands, read off its run directory: status and
phase, whether an orchestrator holds the lock and which stage it is in, the
trainer's or corpus generator's latest progress with a time-to-boundary
estimate, the oracle gates and tripwires read so far, and the latest
decisions. Read-only: safe beside a live run.

Usage:
  uv run python -m sheepshead.training.program_status --run-name 202611_recall_v2
  uv run python -m sheepshead.training.program_status --run-name 202611_recall_v2 --watch 300
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import glob
import json
import os
import time

_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
PHASES = ("bootstrap", "oracle", "league", "policy_iteration", "final")


def _hours(h: float) -> str:
    if h < 1.0:
        return f"{h * 60:.0f} min"
    if h < 48.0:
        return f"{h:.1f} h"
    return f"{h / 24:.1f} d"


def _since(stamp: str) -> float:
    return (
        time.time() - time.mktime(time.strptime(stamp, "%Y-%m-%d %H:%M:%S"))
    ) / 3600.0


def lock_holder(program_dir: str) -> str | None:
    """The lock file's holder note while an orchestrator or one of its
    stages holds the lock; None when nothing is running."""
    path = os.path.join(program_dir, "orchestrator.lock")
    if not os.path.exists(path):
        return None
    fd = os.open(path, os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return os.read(fd, 4096).decode(errors="replace").strip() or "held"
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


def _last_row(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def _trainer_lines(ckpt_dir: str, until: int, label: str) -> list[str]:
    row = _last_row(os.path.join(ckpt_dir, "training_progress.csv"))
    if row is None:
        return [f"  {label}: no progress rows yet"]
    episode = int(row["episode"])
    rate = float(row.get("eps_per_s") or 0.0)
    eta = (
        f", about {_hours((until - episode) / rate / 3600.0)} to {until:,}"
        if rate > 0 and until > episode
        else ""
    )
    ev = (
        f"  ev oracle/limited {float(row['ev_oracle']):.2f}/"
        f"{float(row['ev_limited']):.2f}"
        if row.get("ev_oracle")
        else ""
    )
    lines = [
        f"  {label}: episode {episode:,} at {rate:.1f} eps/s{eta}",
        f"    picker avg {float(row['picker_avg']):+.2f}  pick "
        f"{100 * float(row['pick_rate']):.0f}%  leaster "
        f"{100 * float(row['leaster_rate']):.1f}%{ev}  Hn play "
        f"{row.get('ent_norm_play') or '-'}",
    ]
    greedy = _last_row(os.path.join(ckpt_dir, "greedy_health.csv"))
    if greedy:
        lines.append(
            f"    greedy @ {int(greedy['episode']):,}: PICK {greedy['pick_rate']}%  "
            f"leaster {greedy['leaster_rate']}%  t0 trump lead "
            f"{greedy['t0_trump_lead_rate']}%  partner trump lead "
            f"{greedy['partner_trump_lead_rate']}%  called-suit "
            f"{greedy['called_suit_lead_rate']}%  spread "
            f"{greedy['play_logit_spread_med']}"
        )
    return lines


def _iteration_lines(run_dir: str, cfg: dict, state: dict) -> list[str]:
    iterations = state["policy_iteration"]["iterations"]
    done = [int(k) for k, rec in iterations.items() if rec.get("theta_next")]
    lines = []
    for k in sorted(int(x) for x in iterations):
        rec = iterations[str(k)]
        cert = rec.get("cert")
        if not cert:
            continue
        comp = cert.get("compounding") or cert["h2h"]
        leaster = cert["h2h"].get("leaster") or {}
        lines.append(
            f"  iter {k}: searched-only {comp['edge']:+.4f}±{comp['se']:.4f}  full h2h "
            f"{cert['h2h']['edge']:+.4f}±{cert['h2h']['se']:.4f}"
            + (
                f"  leaster hands {leaster['edge']:+.4f}±{leaster['se']:.4f}"
                if leaster.get("n")
                else ""
            )
            + ("" if cert["passed"] else "  CERT FAILED")
        )
    recent = [
        (k, int(j), u)
        for k in sorted(int(x) for x in iterations)
        for j, u in sorted(iterations[str(k)].get("updates", {}).items())
        if u.get("sharpness")
    ][-4:]
    for k, j, u in recent:
        check, sharp = u["check"]["all"], u["sharpness"]
        fixed = (sharp.get("fixed") or {}).get("all") or {}
        paired = check.get("in_minus_prev")
        lines.append(
            f"  iter {k} update {j}: missed {check['in']:.4f}"
            + (
                f" ({paired:+.4f}±{check['in_minus_prev_se']:.4f} vs the policy before)"
                if paired is not None
                else ""
            )
            + f"; entropy {sharp['all']['entropy_out']:.3f} (target "
            f"{sharp['all']['entropy_target']:.3f}), KL {sharp['all']['kl_out_in']:.4f}"
            + (
                f"; fixed KL to theta_0 {fixed['kl_out_theta0']:.4f}"
                if fixed.get("kl_out_theta0") is not None
                else ""
            )
        )
        suit = u["check"].get("called_suit") or {}
        if suit.get("in") is not None:
            lines.append(
                f"    called suit: missed {suit['in']:.4f}"
                + (
                    f" ({suit['in_minus_prev']:+.4f}±{suit['in_minus_prev_se']:.4f} "
                    "vs the policy before)"
                    if suit.get("in_minus_prev") is not None
                    else ""
                )
            )
        cells = void_follow_cells(u["check"], sharp)
        if any(cells.values()):
            lines.append(
                "    void follows, fail-off at T=1 (P_in/target, then before→after): "
                + " | ".join(
                    f"{VOID_FOLLOW_NAMES[cls]}: {cell or '—'}"
                    for cls, cell in cells.items()
                )
            )
    current = max(done, default=0) + 1
    it_dir = os.path.join(run_dir, "pi", f"iter{current}")
    updates = iterations.get(str(current), {}).get("updates", {})
    if updates:
        j = max(int(x) for x in updates)
        up_dir = os.path.join(it_dir, f"update{j}")
        manifest = os.path.join(up_dir, "corpus", "manifest.json")
        games = int(cfg["policy_iteration"]["update_games"])
        kept = 0
        if os.path.exists(manifest):
            with open(manifest) as f:
                kept = int(json.load(f).get("kept_games", 0))
        stage = f"corpus {kept:,}/{games:,} games"
        if kept >= games:
            epochs = len(glob.glob(os.path.join(up_dir, "distill_epoch*.pt")))
            if os.path.exists(os.path.join(up_dir, "distill_best.json")):
                stage = "trained"
            elif os.path.exists(os.path.join(up_dir, "targeted", "manifest.json")):
                stage = f"distill, {epochs} passes saved"
            else:
                stage = "targets"
        lines.append(f"  iter {current} update {j} in progress: {stage}")
        bidding = os.path.join(it_dir, "bidding", "checkpoints")
        if os.path.isdir(bidding) and not os.path.exists(
            os.path.join(it_dir, "bidding", "final.pt")
        ):
            lines += _trainer_lines(
                bidding, int(cfg["policy_iteration"]["bidding_episodes"]), "bidding"
            )
    return lines


# Short names for the void-follow classes the update reads report.
VOID_FOLLOW_NAMES = {
    "called_trick/defender_behind": "called trick, defender behind",
    "called_trick/last_defender": "called trick, last defender",
    "other/teammate/untrumped": "teammate holds, untrumped",
    "other/picker_side/untrumped": "picker side holds, untrumped",
}


def _f(value, fmt: str = ".3f") -> str:
    return "—" if value is None else format(value, fmt)


def void_follow_cells(check: dict | None, sharp: dict | None) -> dict[str, str]:
    """Per void-follow class, one update's reads in a few characters: the
    check's fail-off (P_in / target, temperature 1) and P_in's score missed,
    then training's move on the chunk and on the fixed positions, with row
    counts. Empty where a read has no such class (an older update)."""
    vf = (check or {}).get("void_follows") or {}
    moved = (sharp or {}).get("void_follows") or {}
    fixed = ((sharp or {}).get("fixed") or {}).get("void_follows") or {}
    cells = {}
    for cls in VOID_FOLLOW_NAMES:
        parts = []
        if cls in vf:
            c = vf[cls]
            parts.append(
                f"{_f(c.get('fail_off_in'))}/{_f(c.get('fail_off_target'))} "
                f"missed {_f(c.get('miss_in'))} n={c['rows']}"
            )
        for label, read in (("chunk", moved), ("fixed", fixed)):
            if cls in read:
                r = read[cls]
                parts.append(
                    f"{label} {_f(r['fail_off_in'])}→{_f(r['fail_off_out'])} n={r['rows']}"
                )
        cells[cls] = "; ".join(parts)
    return cells


def recipe_line(recipe: str, run_dir: str) -> str:
    """The recipe a run's config names, and, when its policy iteration was
    restarted (on an adopted corpus or none), the recipe its earlier phases
    ran under (read from the adoption record)."""
    adopted = os.path.join(run_dir, "pi", "iter1", "update1", "ADOPTED.json")
    if not os.path.exists(adopted):
        return f"recipe {recipe}"
    with open(adopted) as f:
        recipes = json.load(f).get("recipes", {})
    before = recipes.get("through_handoff", "?")
    return (
        f"recipe {recipe}: bootstrap, oracle and league came from {before}, "
        f"policy iteration restarted under {recipes.get('policy_iteration', recipe)} "
        f"({before}'s is in pi_archive_{before}/)"
    )


def status_lines(run_name: str, events: int = 8) -> list[str]:
    run_dir = os.path.join("runs", run_name)
    program_dir = os.path.join(run_dir, "program")
    state_path = os.path.join(program_dir, "state.json")
    if not os.path.exists(state_path):
        return [f"{run_name}: no program state at {state_path}"]
    with open(state_path) as f:
        state = json.load(f)
    with open(os.path.join(program_dir, "config.json")) as f:
        cfg = json.load(f)
    holder = lock_holder(program_dir)
    lines = [
        f"{run_name}: {state['status'].upper()}, phase {state['phase']}"
        f" ({cfg['arch']}, started {state.get('started', '?')},"
        f" {_hours(_since(state['started']))} ago)"
        if state.get("started")
        else f"{run_name}: {state['status'].upper()}, phase {state['phase']}",
        f"  {recipe_line(cfg.get('recipe', '1.0'), run_dir)}",
        "  lock: "
        + (
            holder.replace("\n", "; ")
            if holder
            else "not held (no orchestrator or stage is running)"
        ),
    ]
    if state["status"] == "running" and not holder:
        lines.append(
            "  !! state says running but nothing holds the lock: the "
            "orchestrator died; relaunch the same command to resume"
        )
    for name in PHASES:
        times = state.get("phase_times", {}).get(name)
        if times and "started" in times:
            wall = times.get("wall_hours")
            lines.append(
                f"  {name:17s} "
                + (
                    f"done in {_hours(wall)}"
                    if wall is not None
                    else f"running {_hours(_since(times['started']))}"
                )
                + f" (stages {_hours(times.get('stage_hours', 0.0))})"
            )

    phase = state["phase"]
    if phase == "bootstrap":
        lines += _trainer_lines(
            os.path.join(run_dir, "bootstrap", "checkpoints"),
            int(cfg["bootstrap"]["episodes"]),
            "bootstrap",
        )
    if phase == "oracle":
        fits = sorted(glob.glob(os.path.join(run_dir, "oracle", "gate", "*_s*.json")))
        lines.append(
            f"  oracle: {len(fits)} of "
            f"{2 * len(cfg['oracle'].get('gate_seeds', []))} gate fits done"
        )
    gens = state["league"]["generations"]
    for g in sorted(int(k) for k in gens):
        rec = gens[str(g)]
        if "decision" not in rec:
            continue
        panel, panel_b = rec.get("panel"), rec.get("panel_b")
        composite = (
            f"  composite {(panel['mean'] + panel_b['mean']) / 2:+.4f}"
            if panel and panel_b
            else ""
        )
        lines.append(
            f"  gen {g}: h2h vs prev {rec['h2h']['edge']:+.4f}±{rec['h2h']['se']:.4f}"
            f"{composite}  -> {rec['decision']['action']}"
        )
    if phase == "league":
        g = max((int(k) for k in gens), default=1)
        lines += _trainer_lines(
            os.path.join(run_dir, "league", "checkpoints"),
            g * int(cfg["league"]["generation_episodes"]),
            f"league gen {g}",
        )
    if state["league"].get("handoff"):
        h = state["league"]["handoff"]
        lines.append(f"  handoff: generation {h['generation']} ({h['checkpoint']})")
    lines += _iteration_lines(run_dir, cfg, state)

    gates = state.get("oracle_gates") or {}
    offline, online = gates.get("offline"), gates.get("online")
    if offline:
        lines.append(
            "  offline oracle gate: "
            + ("PASS" if offline["passed"] else f"FAIL {offline['failed_strata']}")
        )
    if online:
        lines.append(
            "  online oracle gate: "
            + (
                (
                    ("PASS" if online["passed"] else "FAIL")
                    + f" (EV {online['ev_oracle']:.4f} vs shadow "
                    f"{online['ev_shadow']:.4f})"
                )
                if online.get("evaluated", True)
                else "not evaluated"
            )
        )
    elif cfg["oracle"].get("control_arch") and phase == "league":
        row = _last_row(
            os.path.join(run_dir, "league", "checkpoints", "shadow_gate.csv")
        )
        if row:
            n = float(row["rows"])
            lines.append(
                f"  shadow critic @ {int(row['episode']):,} (gate at "
                f"{int(cfg['oracle']['shadow_until']):,}): last update MSE "
                f"{float(row['se_oracle']) / n:.4f} vs shadow "
                f"{float(row['se_shadow']) / n:.4f}"
            )
    for name, t in (state.get("tripwires") or {}).items():
        lines.append(
            f"  tripwire {name}: {t['value']:+.4f} vs floor {t['floor']:+.4f} "
            + ("TRIPPED" if t["tripped"] else "clear")
        )
    for h in (state.get("halts") or {}).values():
        lines.append(f"  review halt: {h['message']}")
    if state["events"]:
        lines.append("  latest events:")
        lines += [
            f"    {e['time']}  {e['msg'][:160]}" for e in state["events"][-events:]
        ]
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--events", type=int, default=8, help="latest events to show")
    ap.add_argument(
        "--watch", type=int, default=0, metavar="SECONDS", help="repeat every N s"
    )
    args = ap.parse_args(argv)
    os.chdir(_REPO_ROOT)
    while True:
        print("\n".join(status_lines(args.run_name, args.events)), flush=True)
        if args.watch <= 0:
            return 0
        time.sleep(args.watch)
        print()


if __name__ == "__main__":
    raise SystemExit(main())
