"""What a training program writes for its operator: report.md and
generations.csv, rendered from the run's state alone.
"""

from __future__ import annotations

import csv
from typing import Callable

from sheepshead.training.program_run import now
from sheepshead.training.program_status import VOID_FOLLOW_NAMES, void_follow_cells


def write_generations_csv(
    path: str, gens: dict, boundary: Callable[[int], int]
) -> None:
    """One row per judged league generation; ``boundary(g)`` is the episode
    generation ``g`` ended at."""
    cols = [
        "generation",
        "boundary_episode",
        "h2h_edge",
        "h2h_se",
        "confirm_edge",
        "confirm_se",
        "improving",
        "panel_mean",
        "panel_lo",
        "panel_hi",
        "panel_b_mean",
        "panel_b_lo",
        "panel_b_hi",
        "partner_trump_lead",
        "t0_trump_lead",
        "called_suit_lead",
        "pick_rate",
        "leaster_rate",
        "seen_trump_acc",
        "seen_trump_false_seen",
        "aux_unseen_higher_acc",
        "aux_points_mae",
        "aux_points_exact",
        "aux_secret_acc",
        "aux_ready",
        "decision",
        "train_hours",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for g in sorted(int(k) for k in gens):
            rec = gens[str(g)]
            if "decision" not in rec:
                continue
            conv = rec.get("conventions") or {}
            panel = rec.get("panel") or {}
            panel_b = rec.get("panel_b") or {}
            confirm = rec.get("h2h_confirm") or {}
            w.writerow(
                {
                    "generation": g,
                    "boundary_episode": boundary(g),
                    "h2h_edge": f"{rec['h2h']['edge']:.4f}",
                    "h2h_se": f"{rec['h2h']['se']:.4f}",
                    "confirm_edge": f"{confirm['edge']:.4f}" if confirm else "",
                    "confirm_se": f"{confirm['se']:.4f}" if confirm else "",
                    "improving": rec["improving"],
                    "panel_mean": f"{panel['mean']:.4f}" if panel else "",
                    "panel_lo": f"{panel['lo']:.4f}" if panel else "",
                    "panel_hi": f"{panel['hi']:.4f}" if panel else "",
                    "panel_b_mean": f"{panel_b['mean']:.4f}" if panel_b else "",
                    "panel_b_lo": f"{panel_b['lo']:.4f}" if panel_b else "",
                    "panel_b_hi": f"{panel_b['hi']:.4f}" if panel_b else "",
                    "partner_trump_lead": f"{conv.get('partner_trump_lead_rate', 0):.1f}",
                    "t0_trump_lead": f"{conv.get('t0_trump_lead_rate', 0):.2f}",
                    "called_suit_lead": f"{conv.get('called_suit_lead_rate', 0):.1f}",
                    "pick_rate": f"{conv.get('pick_rate', 0):.1f}",
                    "leaster_rate": f"{conv.get('leaster_rate', 0):.1f}",
                    "seen_trump_acc": f"{conv.get('seen_trump_acc', 0):.2f}",
                    "seen_trump_false_seen": f"{conv.get('seen_trump_false_seen', 0):.2f}",
                    "aux_unseen_higher_acc": f"{conv.get('aux_unseen_higher_acc', 0):.2f}",
                    "aux_points_mae": f"{conv.get('aux_points_mae', 0):.3f}",
                    "aux_points_exact": f"{conv.get('aux_points_exact', 0):.2f}",
                    "aux_secret_acc": f"{conv.get('aux_secret_acc', 0):.2f}",
                    "aux_ready": rec.get("aux_ready", ""),
                    "decision": rec["decision"]["action"],
                    "train_hours": f"{rec.get('train_hours', 0.0):.2f}",
                }
            )


def _num(value, fmt: str = ".4f") -> str:
    return "—" if value is None else format(value, fmt)


def update_table(iterations: dict) -> list[str]:
    """Every update's two reads (update_reads), gating nothing. The check
    compares the chunk's player with the policy before it on positions the
    player reached; KL is KL(P_out || P_in); the fixed positions are the
    first update's held-out games."""
    rows = []
    for k in sorted(int(x) for x in iterations):
        for j, u in sorted(
            (int(x), v) for x, v in iterations[str(k)].get("updates", {}).items()
        ):
            check, sharp = u.get("check"), u.get("sharpness")
            if not check or not sharp:
                continue
            c_all, c_ct = check["all"], check["called_trick"]
            fixed = (sharp.get("fixed") or {}).get("all") or {}
            bidding = sharp["bidding_kl_out_in"]
            rows.append(
                f"| {k}.{j} | {u['u']} "
                f"| {_num(c_all.get('in'))} / {_num(c_all.get('prev'))} "
                f"| {_num(c_all.get('in_minus_prev'), '+.4f')}±{_num(c_all.get('in_minus_prev_se'))} "
                f"| {_num(c_ct.get('in_minus_prev'), '+.4f')}±{_num(c_ct.get('in_minus_prev_se'))} "
                f"| {_num(sharp['all']['entropy_out'], '.3f')} / {_num(sharp['all']['entropy_target'], '.3f')} "
                f"| {_num(sharp['all']['kl_out_in'])} | {_num(sharp['called_trick']['kl_out_in'])} "
                f"| {' / '.join(_num(bidding.get(h), '.5f') for h in ('pick', 'partner', 'bury'))} "
                f"| {_num(fixed.get('entropy_out'), '.3f')} / {_num(fixed.get('kl_out_theta0'))} |"
            )
    if not rows:
        return []
    return [*_updates_lines(rows), *_void_follow_lines(iterations)]


def _void_follow_lines(iterations: dict) -> list[str]:
    rows = []
    for k in sorted(int(x) for x in iterations):
        for j, u in sorted(
            (int(x), v) for x, v in iterations[str(k)].get("updates", {}).items()
        ):
            cells = void_follow_cells(u.get("check"), u.get("sharpness"))
            if any(cells.values()):
                rows.append(
                    f"| {k}.{j} | {u['u']} | "
                    + " | ".join(cells[cls] or "—" for cls in VOID_FOLLOW_NAMES)
                    + " |"
                )
    if not rows:
        return []
    return [
        "",
        "### Void follows",
        "",
        "A defender void in the led fail suit, holding trump and fail, by "
        "class. On the update's new chunk: the probability of throwing off a "
        "fail card at temperature 1 for P_in and for the target, and P_in's "
        "score missed; then that fail-off before → after training, on the chunk "
        "and on the first update's held-out games (few rows in some classes). "
        "The battery reports the deployed temperature, so its numbers differ. "
        "None of these gates anything.",
        "",
        "| update | u | " + " | ".join(VOID_FOLLOW_NAMES.values()) + " |",
        "|---|---|" + "---|" * len(VOID_FOLLOW_NAMES),
        *rows,
    ]


def _updates_lines(rows: list[str]) -> list[str]:
    return [
        "",
        "### Updates",
        "",
        "Score missed per searched decision on the update's new chunk, by the "
        "policy that played it and the one before (a paired read on the "
        "player's own positions, SE clustered by game), then how far training "
        "moved: entropy of the trained policy against its targets, KL(P_out || "
        "P_in) overall, on the called trick and on the bidding rows, and on the "
        "first update's held-out games the entropy and KL to theta_0. None of "
        "these gates anything.",
        "",
        "| update | u | missed P_in / P_prev | paired | called-trick paired "
        "| entropy out / target | KL | called-trick KL | bidding KL pick / partner / bury "
        "| fixed entropy / KL theta_0 |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *rows,
    ]


def report_lines(
    s: dict, run_name: str, phase_times: list[str], recipe: str
) -> list[str]:
    """report.md, a line per element, from the program state ``s``;
    ``recipe`` is the recipe line (``program_status.recipe_line``)."""
    lines = [
        f"# Training program report — {run_name}",
        "",
        f"*Regenerated {now()} — status: **{s['status']}***",
        "",
        f"*{recipe[0].upper()}{recipe[1:]}*",
        "",
        "## League generations",
        "",
        "| gen | h2h vs prev | confirm | improving | panel A | panel B | partner | t0 trump | called-suit | seen-trump acc / false-seen | aux ready | decision |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in sorted(int(k) for k in s["league"]["generations"]):
        rec = s["league"]["generations"][str(g)]
        if "decision" not in rec:
            continue
        conv = rec.get("conventions") or {}
        panel = rec.get("panel")
        panel_b = rec.get("panel_b")
        confirm = rec.get("h2h_confirm")
        lines.append(
            f"| {g} | {rec['h2h']['edge']:+.4f}±{rec['h2h']['se']:.4f} "
            f"| {(f'{confirm["edge"]:+.4f}±{confirm["se"]:.4f}') if confirm else '—'} "
            f"| {rec['improving']} "
            f"| {(f'{panel["mean"]:+.4f}') if panel else '—'} "
            f"| {(f'{panel_b["mean"]:+.4f}') if panel_b else '—'} "
            f"| {conv.get('partner_trump_lead_rate', 0):.1f} "
            f"| {conv.get('t0_trump_lead_rate', 0):.2f} "
            f"| {conv.get('called_suit_lead_rate', 0):.1f} "
            f"| {conv.get('seen_trump_acc', 0):.2f} / {conv.get('seen_trump_false_seen', 0):.2f} "
            f"| {rec.get('aux_ready', '—')} "
            f"| {rec['decision']['action']} |"
        )
    if s["league"].get("handoff"):
        lines += [
            "",
            f"Handoff: generation {s['league']['handoff']['generation']} "
            f"(`{s['league']['handoff']['checkpoint']}`)",
        ]
    lines += [
        "",
        "## Policy iteration",
        "",
        "| iter | cert h2h vs theta_k | called-suit | bidding phase | panel A | panel B | theta_next |",
        "|---|---|---|---|---|---|---|",
    ]
    for k in sorted(int(x) for x in s["policy_iteration"]["iterations"]):
        rec = s["policy_iteration"]["iterations"][str(k)]
        cert = rec.get("cert")
        if not cert:
            continue
        b = rec.get("bidding_cert")
        lines.append(
            f"| {k} | {cert['h2h']['edge']:+.4f}±{cert['h2h']['se']:.4f} "
            f"| {cert['probe_means']['called_suit_lead_rate']:.1f} "
            f"| {(f'{b["h2h"]["edge"]:+.4f}±{b["h2h"]["se"]:.4f} ' + ('adopted' if rec.get('bidding_adopted') else 'not adopted')) if b else '—'} "
            f"| {(f'{panel["mean"]:+.4f}') if (panel := rec.get('panel')) else '—'} "
            f"| {(f'{panel_b["mean"]:+.4f}') if (panel_b := rec.get('panel_b')) else '—'} "
            f"| `{rec.get('theta_next', '')}` |"
        )
    lines += update_table(s["policy_iteration"]["iterations"])
    gates = s.get("oracle_gates") or {}
    if gates:
        lines += ["", "## Oracle gates", ""]
        offline = gates.get("offline")
        if offline:
            lines.append(
                "- offline: "
                + ("PASS" if offline["passed"] else f"FAIL {offline['failed_strata']}")
                + "; dEV "
                + ", ".join(f"{k} {v:+.4f}" for k, v in offline["mean_dev"].items())
            )
        online = gates.get("online")
        if online and online.get("evaluated", True):
            lines.append(
                f"- online (episode {online['episode']:,}): "
                + ("PASS" if online["passed"] else "FAIL")
                + f"; EV {online['ev_oracle']:.4f} vs shadow "
                f"{online['ev_shadow']:.4f}; "
                + ", ".join(
                    f"{head} adv SD ratio {cell['ratio']:.3f}"
                    for head, cell in online["heads"].items()
                )
            )
        elif online:
            lines.append(f"- online: not evaluated ({online.get('why')})")
    if s.get("tripwires"):
        lines += [
            "",
            "## Tripwires",
            "",
            "| tripwire | value | floor | |",
            "|---|---|---|---|",
        ]
        for name, t in s["tripwires"].items():
            lines.append(
                f"| {name} | {t['value']:+.4f} | {t['floor']:+.4f} "
                f"| {'TRIPPED' if t['tripped'] else 'clear'} |"
            )
    if s.get("halts"):
        lines += ["", "## Review halts", ""]
        lines += [f"- {h['time']}  {h['message']}" for h in s["halts"].values()]
    lines += ["", "## Phase times", "", "```"]
    lines += phase_times
    lines += ["```", "", "## Final", ""]
    for key, val in s["final"].items():
        if key.startswith("h2h_vs_"):
            lines.append(f"- {key}: {val['edge']:+.4f}±{val['se']:.4f}")
    for key, label in (("panel", "PANEL-A"), ("panel_b", "PANEL-B")):
        val = s["final"].get(key)
        if val:
            lines.append(
                f"- {label}: {val['mean']:+.4f} [{val['lo']:+.4f}, {val['hi']:+.4f}]"
            )
    conv = s["final"].get("conventions")
    if conv:
        lines.append(
            "- conventions (4 x 1000 greedy games): "
            f"called-suit {conv.get('called_suit_lead_rate', 0):.1f}, "
            f"partner trump {conv.get('partner_trump_lead_rate', 0):.1f}, "
            f"t0 trump {conv.get('t0_trump_lead_rate', 0):.2f}, "
            f"pick {conv.get('pick_rate', 0):.1f}, "
            f"leaster {conv.get('leaster_rate', 0):.1f}"
        )
    review = s["final"].get("release_review")
    if review:
        strength = review.get("strength")
        if strength:
            lines.append(
                f"- release read, strength vs {review['reference']}: "
                f"{strength['edge']:+.4f}±{strength['se']:.4f} "
                f"({'clean' if strength['clean'] else 'NOT clean'})"
            )
        for key, c in (review.get("conventions") or {}).items():
            lines.append(
                f"- release read, {key}: {c['value']:.2f} vs 1.0's "
                f"{c['reference']:.2f} ({'clean' if c['clean'] else 'NOT clean'})"
            )
        lines.append(
            f"- release read, over-trump scan (operator): `{review['overtrump_scan']}`"
        )
        sampled = review.get("sampled_lower_bound")
        if sampled:
            lines.append(
                f"- sampled h2h vs {review['reference']}, both under its "
                f"deployed sampling (lower bound, informational): "
                f"{sampled['edge']:+.4f}±{sampled['se']:.4f}"
            )
    if s["final"].get("release"):
        lines.append(f"- release: `{s['final']['release']}`")
    if "exploit_audit" in s["final"]:
        a = s["final"]["exploit_audit"]
        lines.append(
            f"- exploitability audit: {a['edge']:+.4f}±{a['se']:.4f} "
            f"({'exploitable' if a['passed'] else 'gate not cleared'})"
        )
    if s["events"]:
        lines += ["", "## Event log", ""]
        lines += [f"- {e['time']}: {e['msg']}" for e in s["events"][-60:]]
    return lines
