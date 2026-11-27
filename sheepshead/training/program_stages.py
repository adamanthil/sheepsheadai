"""The command line of every stage a training program launches, built from
its ``ProgramConfig`` and run paths, and the commands the program tells its
operator to run. One function per stage; nothing here runs anything.
"""

from __future__ import annotations

import os
import sys

from sheepshead.training.program_config import ProgramConfig
from sheepshead.training.program_run import RunPaths
from sheepshead.training.train_ppo import episode_of


def py(module: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module, *args]


def worker_flags(
    cfg: ProgramConfig, device: str | None = None, compile_: str | None = None
) -> list[str]:
    """Worker-pool flags; a phase may override the program-level device and
    compile setting (the league generations run on MPS + compile)."""
    flags = ["--num-workers", str(cfg.num_workers), "--seed", str(cfg.seed)]
    device = device or cfg.worker_device
    compile_ = compile_ or cfg.worker_compile
    if device:
        flags += ["--worker-device", device]
    if compile_:
        flags += ["--worker-compile", compile_]
    return flags


def bootstrap_trainer(cfg: ProgramConfig, resume: str | None) -> list[str]:
    """Phase 0: shaped self-play, from scratch or from ``resume``."""
    cmd = py(
        "sheepshead.training.train_ppo",
        "--phase",
        "bootstrap",
        "--arch",
        cfg.arch,
        "--run-name",
        f"{cfg.run_name}/bootstrap",
        "--until",
        str(cfg.bootstrap.episodes),
        "--save-interval",
        str(cfg.bootstrap.save_interval),
        "--greedy-eval-interval",
        str(cfg.bootstrap.greedy_eval_interval),
        "--greedy-eval-games",
        str(cfg.bootstrap.greedy_eval_games),
        *worker_flags(cfg),
    )
    if cfg.bootstrap.update_interval:
        cmd += ["--update-interval", str(cfg.bootstrap.update_interval)]
    if resume:
        cmd += ["--resume", resume]
    return cmd


def oracle_generate(cfg: ProgramConfig, paths: RunPaths) -> list[str]:
    """Phase 1: the oracle's dataset, played by the bootstrap."""
    return py(
        "sheepshead.training.pretrain_oracle",
        "generate",
        "--ckpt",
        paths.bootstrap_final,
        "--episodes",
        str(cfg.oracle.episodes),
        "--workers",
        str(cfg.num_workers),
        "--gamma",
        str(cfg.oracle.gamma),
        "--seed",
        str(cfg.seed),
        "--out",
        paths.oracle_dataset,
    )


def oracle_pretrain(cfg: ProgramConfig, paths: RunPaths) -> list[str]:
    """Phase 1 without a control architecture: one fit, no gate."""
    return py(
        "sheepshead.training.pretrain_oracle",
        "pretrain",
        "--dataset",
        paths.oracle_dataset,
        "--arch",
        cfg.arch,
        "--max-epochs",
        str(cfg.oracle.max_epochs),
        "--patience",
        str(cfg.oracle.patience),
        "--seed",
        str(cfg.seed),
        "--out",
        paths.oracle_init,
    )


def oracle_offline_gate(cfg: ProgramConfig, paths: RunPaths) -> list[str]:
    """Phase 1 with a control architecture: both layouts fit at every
    seed, and the gate verdict."""
    ora = cfg.oracle
    assert ora.control_arch is not None
    return py(
        "sheepshead.training.oracle_gate",
        "offline",
        "--dataset",
        paths.oracle_dataset,
        "--out-dir",
        paths.oracle_gate_dir,
        "--arch",
        cfg.arch,
        "--control-arch",
        ora.control_arch,
        "--seeds",
        ",".join(str(s) for s in ora.gate_seeds),
        "--dev-max",
        str(ora.offline_dev_max),
        "--max-epochs",
        str(ora.max_epochs),
        "--patience",
        str(ora.patience),
    )


def league_trainer(
    cfg: ProgramConfig, paths: RunPaths, g: int, resume: str
) -> list[str]:
    """Phase 2: league generation ``g``, from ``resume`` to its boundary."""
    cmd = py(
        "sheepshead.training.train_ppo",
        "--phase",
        "league",
        "--resume",
        resume,
        "--run-name",
        f"{cfg.run_name}/league",
        "--league-dir",
        paths.league_members_dir,
        "--until",
        str(paths.boundary(g)),
        "--save-interval",
        str(cfg.league.save_interval),
        "--snapshot-interval",
        str(cfg.league.snapshot_interval),
        "--greedy-eval-interval",
        str(cfg.league.greedy_eval_interval),
        "--greedy-eval-games",
        str(cfg.league.greedy_eval_games),
        "--entropy-play-floor",
        str(cfg.league.entropy_play_floor),
        *worker_flags(cfg, cfg.league.worker_device, cfg.league.worker_compile),
    )
    if cfg.league.update_interval:
        cmd += ["--update-interval", str(cfg.league.update_interval)]
    if g == 1:
        # Generation 1: seeded population, fixed entropy coefficients (the
        # controller attaches at the boundary), and the pretrained oracle
        # when starting from the bootstrap. A relaunch from one of the
        # generation's own checkpoints carries a trained oracle, which
        # --oracle-init would overwrite with the pretrain fit (and could not
        # load at all after adopt-control changed the layout).
        cmd += ["--seed-checkpoints", paths.seeds_glob, "--no-entropy-controller"]
        if episode_of(resume) == 0:
            cmd += ["--oracle-init", paths.oracle_init]
        ora = cfg.oracle
        if ora.control_arch and ora.shadow_until > 0:
            # The online oracle gate: the control oracle as a shadow critic
            # from the offline gate's fit, dropped at its end episode (a
            # restart past it attaches none).
            cmd += [
                "--shadow-arch",
                ora.control_arch,
                "--shadow-init",
                paths.gate_fit("control"),
                "--shadow-until",
                str(ora.shadow_until),
                "--shadow-window",
                str(ora.shadow_window),
                "--shadow-ev-margin",
                str(ora.shadow_ev_margin),
                "--shadow-sigma-margin",
                str(ora.shadow_sigma_margin),
            ]
    return cmd


def corpus(cfg: ProgramConfig, k: int, theta_k: str, corpus_dir: str) -> list[str]:
    """Phase 3: iteration ``k``'s searched corpus, played by ``theta_k``.
    --resume continues a partial corpus (an interrupted run) at the games
    its flushed shards lack, and starts fresh without one."""
    pi = cfg.policy_iteration
    cmd = py(
        "sheepshead.training.distill_corpus",
        "--resume",
        "--ckpt",
        theta_k,
        "--out-dir",
        corpus_dir,
        "--games",
        str(pi.games),
        "--workers",
        str(cfg.num_workers),
        "--seed",
        str(pi.corpus_seed_base + k),
        "--p-base",
        str(pi.p_base),
        "--boost-lead",
        str(pi.boost_lead),
        "--boost-cs",
        str(pi.boost_cs),
        "--p-min",
        str(pi.p_min),
        "--p-max",
        str(pi.p_max),
        "--iters",
        str(pi.iters),
        "--replicates",
        str(pi.replicates),
        "--node-telemetry",
        os.path.join(corpus_dir, "nodes.jsonl"),
    )
    if pi.iters_schedule:
        cmd += ["--iters-schedule", pi.iters_schedule]
    if pi.search_leasters:
        cmd.append("--search-leasters")
    if pi.routed_encoder:
        cmd += ["--routed-encoder", pi.routed_encoder]
    return cmd


def distill(
    cfg: ProgramConfig, theta_k: str, corpus_dir: str, it_dir: str
) -> list[str]:
    """Phase 3: the targets from the corpus, then the distillation."""
    pi = cfg.policy_iteration
    cmd = py(
        "sheepshead.training.policy_iteration",
        "all",
        "--corpus-dir",
        corpus_dir,
        "--ckpt",
        theta_k,
        "--out-dir",
        it_dir,
        "--trunk-epochs",
        str(pi.trunk_epochs),
        "--lr",
        str(pi.lr),
        "--lambda-ret",
        str(pi.lambda_ret),
        "--head-epochs",
        str(pi.head_epochs if pi.head_epochs is not None else pi.head_epochs_default),
    )
    for name, val in (
        ("--holdout-frac", pi.holdout_frac),
        ("--buffer-episodes", pi.buffer_episodes),
        ("--batch-segments", pi.batch_segments),
        ("--probe-games", pi.probe_games),
        ("--eta", pi.eta),
    ):
        if val is not None:
            cmd += [name, str(val)]
    return cmd


def cert(
    cfg: ProgramConfig,
    baseline: str,
    out_dir: str,
    *,
    candidate: str | None = None,
    routed: bool,
) -> list[str]:
    """Phase 3: certify ``out_dir``'s distill candidate, or ``candidate``
    when given (the bidding phase's result), against ``baseline``. The
    head-routed reads run only for a distill candidate."""
    pi = cfg.policy_iteration
    cmd = py(
        "sheepshead.training.policy_iteration",
        "cert",
        "--ckpt",
        baseline,
        "--out-dir",
        out_dir,
    )
    if candidate:
        cmd += ["--candidate", candidate]
    cmd += [
        "--cert-games",
        str(pi.cert_games),
        "--cert-seeds",
        str(pi.cert_seeds),
        "--h2h-deals",
        str(pi.cert_h2h_deals),
    ]
    if not (routed and pi.routed_reads):
        cmd.append("--no-routed-reads")
    if cfg.smoke:
        cmd.append("--no-bars")
    return cmd


def bidding_trainer(
    cfg: ProgramConfig, paths: RunPaths, k: int, candidate: str
) -> list[str]:
    """Phase 3: the bidding-only policy-gradient phase (§4.4 step 6).
    Resume from ``candidate`` with the play path frozen, league cadence, one
    checkpoint at the end and no population snapshots. The league's greedy
    health probe runs here too (decision log 10-02): with fixed coefficients
    and no controller the bidding heads sharpen as far as reward pushes
    them, and the probe's PICK / ALONE / leaster rates and per-head entropy
    are the telemetry on that rate during the phase, not only at the
    certificate."""
    pi = cfg.policy_iteration
    cmd = py(
        "sheepshead.training.train_ppo",
        "--phase",
        "bidding",
        "--resume",
        candidate,
        "--run-name",
        f"{cfg.run_name}/pi/iter{k}/bidding",
        "--league-dir",
        pi.league_dir or paths.league_members_dir,
        "--until",
        str(pi.bidding_episodes),
        "--save-interval",
        str(max(pi.bidding_episodes, 1)),
        "--snapshot-interval",
        "0",
        "--greedy-eval-interval",
        str(cfg.league.greedy_eval_interval),
        "--greedy-eval-games",
        str(cfg.league.greedy_eval_games),
        *worker_flags(cfg),
    )
    if cfg.league.update_interval:
        cmd += ["--update-interval", str(cfg.league.update_interval)]
    return cmd


def exploit_audit(cfg: ProgramConfig, release: str) -> list[str]:
    """Phase 4: the one-time exploitability audit of the release."""
    return py(
        "sheepshead.training.exploitability_audit",
        "--main-ckpt",
        release,
        "--run-name",
        f"{cfg.run_name}/final/exploit",
        "--episodes",
        str(cfg.final.exploit_episodes),
        "--gate-deals",
        str(cfg.final.exploit_gate_deals),
        "--num-workers",
        str(cfg.num_workers),
        "--seed",
        str(cfg.seed),
    )


# Commands the program hands its operator.


def adopt_control_command(ckpt: str, control_arch: str | None) -> str:
    """Replace ``ckpt``'s oracle with the control layout (after a failed
    oracle gate, to continue the run on the control oracle)."""
    return (
        "python -m sheepshead.training.oracle_gate adopt-control "
        f"--ckpt {ckpt} --control-arch {control_arch}"
    )


def overtrump_scan_command(release: str) -> str:
    """The called-suit over-trump scan, the release criterion's third read."""
    return (
        "uv run python -m sheepshead.research.scan_called_suit_overtrumps "
        f"--model {release} --num-seeds 4000"
    )
