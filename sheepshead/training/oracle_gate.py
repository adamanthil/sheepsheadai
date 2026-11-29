#!/usr/bin/env python3
"""The two oracle gates of a run whose architecture names a new oracle
layout (Sheepshead_2.0_Plan_202611 section 5), and the conversion that
carries a run on with the control layout when one of them fails.

  offline   During oracle pretraining, on the run's own bootstrap dataset.
            Fits the candidate layout (the run architecture's oracle) and
            the control layout (the control architecture's) at each seed
            with ``pretrain_oracle``'s recipe, and compares them row by row
            on the test split: for a stratum, dMSE = MSE(candidate) -
            MSE(control) is a difference of squared bias, because the
            return noise is common to both (the realized return is unbiased
            for U(h, s) under the data policy). dEV is dMSE over the
            stratum's own return variance. The gate FAILS only when, in a
            gated stratum, the mean over seed pairings exceeds the bar AND
            the candidate is worse in every pairing: small strata carry
            seed-to-seed spread of the bar's order, so this screens for a
            gross failure and leaves precision to the online gate. The
            seed fits are kept: the run starts from the first seed's.
  online    Over the first league episodes, with the control layout
            attached as a shadow critic (``PPOAgent.attach_shadow_critic``):
            trained on the same minibatches, never read by the policy. The
            trainer appends each update's paired sums to shadow_gate.csv;
            the verdict pools the last ``window`` episodes. PASSES when the
            candidate's explained variance is within ``ev_margin`` of the
            shadow's and the pick and play advantage SDs under the
            candidate baseline are no more than ``sigma_margin`` above
            those under the shadow's.
  adopt-control
            Rewrite a checkpoint under the control architecture, so the
            run continues on the control oracle after a failed gate: the
            policy tensors are untouched (the two architectures share every
            one), a shadow critic and its optimizer become the oracle, and
            an oracle of the candidate layout is dropped.

A failed gate halts the run for operator review; it is never an automatic
switch. The default outcome is to continue on the control (recurrent)
oracle, which neither gate leaves untrained.

Usage:
  uv run python -m sheepshead.training.oracle_gate offline \\
      --dataset runs/v2/oracle/dataset.pt --out-dir runs/v2/oracle/gate \\
      --arch perceiver-recall-v2 --control-arch perceiver-recall-v2-gru-oracle
  uv run python -m sheepshead.training.oracle_gate online \\
      --csv runs/v2/league/checkpoints/shadow_gate.csv --until 200000
  uv run python -m sheepshead.training.oracle_gate adopt-control \\
      --ckpt runs/v2/league/checkpoints/checkpoint_200000.pt \\
      --control-arch perceiver-recall-v2-gru-oracle

Literature: asymmetric / centralized critics (Pinto et al. 2017; Yu et al.
2021); the history-state value both layouts estimate (Baisero & Amato
2022); paired comparison on common random numbers (Law 2015, ch. 11).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from sheepshead.agent.checkpoint import save_atomically
from sheepshead.training.pretrain_oracle import (
    STRATA_ORDER,
    dataset_split,
    fit_oracle,
    predict_rows,
    stratum_report,
)
from sheepshead.training.stage_args import default_of

# Strata whose deficit can fail the offline gate; ``leaster`` is reported
# and not gated (both layouts sit at the limited critic's level there and
# leaster search does not read the oracle; plan section 7).
OFFLINE_GATED_STRATA = ("all", "pick", "play_lead_t02_defender", "play_t3plus")
OFFLINE_DEV_MAX = 0.005
ONLINE_EV_MARGIN = 0.01
ONLINE_SIGMA_MARGIN = 0.02
ONLINE_HEADS = ("pick", "play")

# shadow_gate.csv: one row per PPO update while the shadow is attached, the
# sums of ``PPOAgent._shadow_stats`` behind an episode column.
SHADOW_CSV_HEADER = [
    "episode",
    "rows",
    "g_sum",
    "g_sumsq",
    "se_oracle",
    "se_shadow",
    "diff_sum",
    "diff_sumsq",
    *(
        f"{head}_{field}"
        for head in ONLINE_HEADS
        for field in (
            "rows",
            "adv_sum_oracle",
            "adv_sumsq_oracle",
            "adv_sum_shadow",
            "adv_sumsq_shadow",
        )
    ),
]


# --------------------------------------------------------------------------- #
# Offline gate
# --------------------------------------------------------------------------- #
def paired_dmse(va, vb, g, ep_ids) -> dict:
    """Mean of per-row (va-g)^2 - (vb-g)^2 with an episode-clustered SE."""
    d = (va - g) ** 2 - (vb - g) ** 2
    n = len(d)
    mean = float(d.mean())
    cluster = np.bincount(ep_ids, weights=d - mean)
    se = float(np.sqrt((cluster**2).sum()) / n)
    return {"n": n, "dmse": mean, "se": se, "z": mean / se if se > 0 else 0.0}


def arm_report(v, g, strata) -> dict:
    """``stratum_report`` of one fit's test predictions, with the MSE."""
    rows = [{"g": gi, "v": vi, "strata": s} for gi, vi, s in zip(g, v, strata)]
    rep = stratum_report(rows)
    for stratum, cell in rep.items():
        idx = [i for i, ss in enumerate(strata) if stratum in ss]
        cell["mse"] = float(np.mean((v[idx] - g[idx]) ** 2))
    return rep


def decision_rows(test: list) -> tuple[np.ndarray, list, np.ndarray]:
    """(returns, strata, episode index) of the test split's decision rows,
    in ``predict_rows`` order."""
    g = np.asarray(
        [ep["g"][t] for ep in test for t, a in enumerate(ep["is_action"]) if a]
    )
    strata = [
        ep["strata"][t] for ep in test for t, a in enumerate(ep["is_action"]) if a
    ]
    ep_ids = np.asarray(
        [b for b, ep in enumerate(test) for a in ep["is_action"] if a], dtype=np.int64
    )
    return g, strata, ep_ids


def offline_verdict(
    pairings: dict[str, dict],
    stratum_var: dict[str, float],
    dev_max: float = OFFLINE_DEV_MAX,
) -> dict:
    """The gate's decision from every seed pairing's per-stratum dMSE
    (candidate - control). A gated stratum fails when its mean dEV over the
    pairings exceeds ``dev_max`` and the candidate is worse in all of
    them."""
    strata: dict[str, dict] = {}
    failed = []
    for stratum in STRATA_ORDER:
        cells = [p[stratum] for p in pairings.values() if stratum in p]
        if not cells or not stratum_var.get(stratum):
            continue
        mean_dmse = float(np.mean([c["dmse"] for c in cells]))
        dev = mean_dmse / stratum_var[stratum]
        worse_in_all = len(cells) == len(pairings) and all(c["dmse"] > 0 for c in cells)
        gated = stratum in OFFLINE_GATED_STRATA
        fails = gated and dev > dev_max and worse_in_all
        strata[stratum] = {
            "n": cells[0]["n"],
            "return_var": stratum_var[stratum],
            "mean_dmse": mean_dmse,
            "mean_dev": dev,
            "candidate_worse_in_all_pairings": worse_in_all,
            "gated": gated,
            "failed": fails,
        }
        if fails:
            failed.append(stratum)
    return {"passed": not failed, "failed_strata": failed, "strata": strata}


def run_offline_gate(
    dataset: str,
    out_dir: str,
    *,
    arch: str,
    control_arch: str,
    seeds: list[int],
    dev_max: float = OFFLINE_DEV_MAX,
    max_episodes: int | None = None,
    **recipe,
) -> dict:
    """Fit both layouts at every seed (finished fits are reused, so an
    interrupted gate resumes), compare them on the test split and write
    ``gate.json``. ``recipe`` is ``fit_oracle``'s keyword arguments."""
    from sheepshead.agent.architectures.registry import get_spec
    from sheepshead.agent.ppo import device

    data = torch.load(dataset, weights_only=False)
    episodes = data["episodes"]
    if max_episodes is not None:
        episodes = episodes[:max_episodes]
    train, val, test = dataset_split(episodes)
    g, strata, ep_ids = decision_rows(test)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(
        f"offline oracle gate: {len(episodes)} episodes (train {len(train)}, val "
        f"{len(val)}, test {len(test)} = {len(g)} rows); candidate {arch}, "
        f"control {control_arch}, seeds {seeds}",
        flush=True,
    )

    fits: dict[str, dict] = {}
    preds: dict[str, np.ndarray] = {}
    for role, arch_name in (("candidate", arch), ("control", control_arch)):
        for seed in seeds:
            key = f"{role}_s{seed}"
            weights, info_path = out / f"{key}.pt", out / f"{key}.json"
            preds_path = out / f"{key}.preds.npy"
            if weights.exists() and info_path.exists() and preds_path.exists():
                fits[key] = json.loads(info_path.read_text())
                preds[key] = np.load(preds_path)
                print(f"  {key}: reusing {weights}", flush=True)
                continue
            # The seeding of ``pretrain_oracle pretrain --seed``, so a seed's
            # fit here is the fit that command would have produced.
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)
            net = get_spec(arch_name).build_oracle(use_aux_heads=True).to(device)
            info = fit_oracle(
                net, train, val, seed=seed, device=device, label=key, **recipe
            )
            preds[key] = predict_rows(net, test, device, recipe.get("batch_size", 48))
            info.update(
                arch=arch_name,
                oracle=type(net).__name__,
                seed=seed,
                params=sum(p.numel() for p in net.parameters()),
                test=arm_report(preds[key], g, strata),
            )
            fits[key] = info
            np.save(preds_path, preds[key])
            save_atomically(net.state_dict(), weights)
            info_path.write_text(json.dumps(info, indent=2))

    stratum_idx = {
        s: np.asarray([i for i, ss in enumerate(strata) if s in ss], dtype=np.intp)
        for s in STRATA_ORDER
    }
    stratum_var = {
        s: float(np.var(g[idx])) for s, idx in stratum_idx.items() if len(idx) >= 20
    }
    pairings: dict[str, dict] = {}
    for cand_seed in seeds:
        for ctrl_seed in seeds:
            cell = {}
            for s, idx in stratum_idx.items():
                if len(idx) >= 20:
                    cell[s] = paired_dmse(
                        preds[f"candidate_s{cand_seed}"][idx],
                        preds[f"control_s{ctrl_seed}"][idx],
                        g[idx],
                        ep_ids[idx],
                    )
            pairings[f"candidate_s{cand_seed} - control_s{ctrl_seed}"] = cell
    verdict = offline_verdict(pairings, stratum_var, dev_max)
    report = {
        "dataset": dataset,
        "arch": arch,
        "control_arch": control_arch,
        "seeds": seeds,
        "dev_max": dev_max,
        "gated_strata": list(OFFLINE_GATED_STRATA),
        "recipe": recipe,
        "episodes": len(episodes),
        "test_rows": len(g),
        **verdict,
        "fits": fits,
        "pairings": pairings,
    }
    (out / "gate.json").write_text(json.dumps(report, indent=2))

    print(f"\n{'fit':<18}{'test EV':>9}{'test MSE':>10}{'rows/s':>9}{'params':>10}")
    for key, info in fits.items():
        ev = info["test"]["all"].get("ev")  # None on a test split under 20 rows
        print(
            f"{key:<18}{float('nan') if ev is None else ev:>9.4f}"
            f"{info['test']['all']['mse']:>10.5f}"
            f"{info['timing']['decision_rows_per_sec']:>9.0f}{info['params']:>10}"
        )
    print(
        "\ndEV = (MSE(candidate) - MSE(control)) / Var(G) in the stratum, mean "
        f"over {len(pairings)} seed pairings; positive favors the control"
    )
    for s, cell in verdict["strata"].items():
        flag = "FAIL" if cell["failed"] else ("gated" if cell["gated"] else "")
        print(
            f"  {s:<30} n={cell['n']:>6}  dEV {cell['mean_dev']:+.5f}  "
            f"worse in all {str(cell['candidate_worse_in_all_pairings']):<5} {flag}"
        )
    print(
        "\noffline oracle gate: "
        + ("PASS" if verdict["passed"] else f"FAIL in {verdict['failed_strata']}")
        + f" (bar dEV {dev_max}); wrote {out / 'gate.json'}"
    )
    return report


# --------------------------------------------------------------------------- #
# Online gate
# --------------------------------------------------------------------------- #
def shadow_csv_row(episode: int, shadow: dict) -> list:
    """One ``SHADOW_CSV_HEADER`` row from an update's ``stats["oracle"]
    ["shadow"]``."""
    return [episode, *(repr(shadow[key]) for key in SHADOW_CSV_HEADER[1:])]


def _sd(total: float, total_sq: float, n: float) -> float:
    if n <= 0:
        return 0.0
    mean = total / n
    return math.sqrt(max(total_sq / n - mean * mean, 0.0))


def online_verdict(
    csv_path: str,
    until: int,
    window: int,
    ev_margin: float = ONLINE_EV_MARGIN,
    sigma_margin: float = ONLINE_SIGMA_MARGIN,
) -> dict:
    """The online gate's decision from the updates in (until - window,
    until]. ``oracle`` is the run's own (candidate) oracle, ``shadow`` the
    control trained beside it."""
    sums = {key: 0.0 for key in SHADOW_CSV_HEADER[1:]}
    updates = 0
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if until - window < int(row["episode"]) <= until:
                updates += 1
                for key in sums:
                    sums[key] += float(row[key])
    n = sums["rows"]
    if not updates or n <= 0:
        raise ValueError(
            f"{csv_path} has no updates in episodes ({until - window}, {until}]"
        )
    var_g = max(sums["g_sumsq"] / n - (sums["g_sum"] / n) ** 2, 1e-12)
    mse_oracle, mse_shadow = sums["se_oracle"] / n, sums["se_shadow"] / n
    dmse = sums["diff_sum"] / n
    result = {
        "until": until,
        "window": window,
        "updates": updates,
        "rows": int(n),
        "return_var": var_g,
        "ev_oracle": 1.0 - mse_oracle / var_g,
        "ev_shadow": 1.0 - mse_shadow / var_g,
        "dmse": dmse,
        # Row-level SE (rows of one hand are correlated, so this understates
        # it; the verdict reads the margin, not a z-score).
        "dmse_se": math.sqrt(max(sums["diff_sumsq"] / n - dmse * dmse, 0.0) / n),
        "ev_margin": ev_margin,
        "sigma_margin": sigma_margin,
        "heads": {},
    }
    failures = []
    if result["ev_oracle"] < result["ev_shadow"] - ev_margin:
        failures.append(
            f"explained variance {result['ev_oracle']:.4f} is more than "
            f"{ev_margin} below the shadow's {result['ev_shadow']:.4f}"
        )
    for head in ONLINE_HEADS:
        rows = sums[f"{head}_rows"]
        sd_oracle = _sd(
            sums[f"{head}_adv_sum_oracle"], sums[f"{head}_adv_sumsq_oracle"], rows
        )
        sd_shadow = _sd(
            sums[f"{head}_adv_sum_shadow"], sums[f"{head}_adv_sumsq_shadow"], rows
        )
        ratio = sd_oracle / sd_shadow if sd_shadow > 0 else float("inf")
        result["heads"][head] = {
            "rows": int(rows),
            "adv_sd_oracle": sd_oracle,
            "adv_sd_shadow": sd_shadow,
            "ratio": ratio,
        }
        if ratio > 1.0 + sigma_margin:
            failures.append(
                f"{head} advantage SD {sd_oracle:.4f} is {100 * (ratio - 1):.1f}% "
                f"above the shadow baseline's {sd_shadow:.4f}"
            )
    result["passed"] = not failures
    result["failures"] = failures
    return result


# --------------------------------------------------------------------------- #
# Continue on the control oracle
# --------------------------------------------------------------------------- #
def adopt_control(ckpt: str, control_arch: str, out: str | None = None) -> str:
    """Re-save ``ckpt`` under ``control_arch``; returns the written path.
    In place by default, keeping the original beside it as
    ``<ckpt>.before-adopt-control``. The two architectures must share every
    policy tensor (verified by loading the result strictly)."""
    from sheepshead.agent.ppo import load_agent

    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    was = payload.get("arch", "full")
    if was == control_arch:
        raise SystemExit(f"{ckpt} is already {control_arch}")
    payload["arch"] = control_arch
    if "shadow_state_dict" in payload:
        payload["oracle_state_dict"] = payload.pop("shadow_state_dict")
        payload["oracle_optimizer"] = payload.pop("shadow_optimizer")
        payload["oracle_aux_heads"] = any(
            k.startswith("team_membership.") for k in payload["oracle_state_dict"]
        )
        payload["critic_mode"] = "oracle"
        note = "the shadow critic is now the oracle"
    else:
        dropped = [
            payload.pop(k, None)
            for k in ("oracle_state_dict", "oracle_optimizer", "oracle_aux_heads")
        ]
        payload.pop("critic_mode", None)
        note = (
            "its oracle was dropped (start the control from --oracle-init)"
            if any(d is not None for d in dropped)
            else "it carried no oracle"
        )
    target = out or ckpt
    if target == ckpt:
        shutil.copyfile(ckpt, ckpt + ".before-adopt-control")
    tmp = target + ".tmp"
    torch.save(payload, tmp)
    load_agent(tmp, load_optimizers=True)  # raises if anything does not fit
    Path(tmp).replace(target)
    print(f"{target}: {was} -> {control_arch}; {note}")
    return target


@dataclass
class OfflineGateArgs:
    """The ``offline`` subcommand's arguments, the one the orchestrator
    launches."""

    dataset: str
    out_dir: str
    arch: str
    control_arch: str
    cmd: str = "offline"
    seeds: str = "42,43"
    dev_max: float = OFFLINE_DEV_MAX
    max_episodes: int | None = None
    lr: float = 3e-4
    batch_size: int = 48
    max_epochs: int = 25
    patience: int = 3
    aux_partner_coeff: float = 0.1
    aux_points_coeff: float = 0.2


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    off = sub.add_parser("offline")
    off.add_argument("--dataset", required=True)
    off.add_argument("--out-dir", required=True)
    off.add_argument("--arch", required=True, help="the run's architecture")
    off.add_argument("--control-arch", required=True)
    off.add_argument("--seeds", default=default_of(OfflineGateArgs, "seeds"))
    off.add_argument(
        "--dev-max", type=float, default=default_of(OfflineGateArgs, "dev_max")
    )
    off.add_argument(
        "--max-episodes",
        type=int,
        default=default_of(OfflineGateArgs, "max_episodes"),
    )
    off.add_argument("--lr", type=float, default=default_of(OfflineGateArgs, "lr"))
    off.add_argument(
        "--batch-size", type=int, default=default_of(OfflineGateArgs, "batch_size")
    )
    off.add_argument(
        "--max-epochs", type=int, default=default_of(OfflineGateArgs, "max_epochs")
    )
    off.add_argument(
        "--patience", type=int, default=default_of(OfflineGateArgs, "patience")
    )
    off.add_argument(
        "--aux-partner-coeff",
        type=float,
        default=default_of(OfflineGateArgs, "aux_partner_coeff"),
    )
    off.add_argument(
        "--aux-points-coeff",
        type=float,
        default=default_of(OfflineGateArgs, "aux_points_coeff"),
    )
    on = sub.add_parser("online")
    on.add_argument("--csv", required=True)
    on.add_argument("--until", type=int, required=True)
    on.add_argument("--window", type=int, default=100_000)
    on.add_argument("--ev-margin", type=float, default=ONLINE_EV_MARGIN)
    on.add_argument("--sigma-margin", type=float, default=ONLINE_SIGMA_MARGIN)
    adopt = sub.add_parser("adopt-control")
    adopt.add_argument("--ckpt", required=True)
    adopt.add_argument("--control-arch", required=True)
    adopt.add_argument("--out", default=None)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "offline":
        off = OfflineGateArgs(**vars(args))
        report = run_offline_gate(
            off.dataset,
            off.out_dir,
            arch=off.arch,
            control_arch=off.control_arch,
            seeds=[int(s) for s in off.seeds.split(",") if s],
            dev_max=off.dev_max,
            max_episodes=off.max_episodes,
            lr=off.lr,
            batch_size=off.batch_size,
            max_epochs=off.max_epochs,
            patience=off.patience,
            aux_partner_coeff=off.aux_partner_coeff,
            aux_points_coeff=off.aux_points_coeff,
        )
        # The verdict is in gate.json; the exit code says only that the
        # gate ran, so the orchestrator can tell a failed gate from a crash.
        return 0 if report is not None else 1
    if args.cmd == "online":
        result = online_verdict(
            args.csv, args.until, args.window, args.ev_margin, args.sigma_margin
        )
        print(json.dumps(result, indent=2))
        return 0
    adopt_control(args.ckpt, args.control_arch, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
