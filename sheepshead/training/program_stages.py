"""The command line of every stage a training program launches, built from
its ``ProgramConfig`` and run paths, and the commands the program tells its
operator to run. One function per stage; nothing here runs anything.
"""

from __future__ import annotations

import os
import sys
from typing import TypedDict

from sheepshead.training.program_config import ProgramConfig
from sheepshead.training.program_run import RunPaths
from sheepshead.training.stage_args import command
from sheepshead.training.train_ppo import TrainArgs, build_arg_parser, episode_of


def py(module: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module, *args]


class WorkerOptions(TypedDict):
    num_workers: int
    seed: int
    worker_device: str | None
    worker_compile: str | None


def worker_options(
    cfg: ProgramConfig, device: str | None = None, compile_: str | None = None
) -> WorkerOptions:
    """The trainer's worker-pool arguments; a phase may override the
    program-level device and compile setting (the league generations run on
    MPS + compile)."""
    return {
        "num_workers": cfg.num_workers,
        "seed": cfg.seed,
        "worker_device": device or cfg.worker_device,
        "worker_compile": compile_ or cfg.worker_compile,
    }


def train(args: TrainArgs) -> list[str]:
    return command("sheepshead.training.train_ppo", build_arg_parser(), args)


def bootstrap_trainer(cfg: ProgramConfig, resume: str | None) -> list[str]:
    """Phase 0: shaped self-play, from scratch or from ``resume``."""
    return train(
        TrainArgs(
            phase="bootstrap",
            arch=cfg.arch,
            run_name=f"{cfg.run_name}/bootstrap",
            until=cfg.bootstrap.episodes,
            resume=resume,
            save_interval=cfg.bootstrap.save_interval,
            greedy_eval_interval=cfg.bootstrap.greedy_eval_interval,
            greedy_eval_games=cfg.bootstrap.greedy_eval_games,
            update_interval=cfg.bootstrap.update_interval or None,
            **worker_options(cfg),
        )
    )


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
    args = TrainArgs(
        phase="league",
        arch=cfg.arch,  # read from the checkpoint; named for the record
        resume=resume,
        run_name=f"{cfg.run_name}/league",
        league_dir=paths.league_members_dir,
        until=paths.boundary(g),
        save_interval=cfg.league.save_interval,
        snapshot_interval=cfg.league.snapshot_interval,
        greedy_eval_interval=cfg.league.greedy_eval_interval,
        greedy_eval_games=cfg.league.greedy_eval_games,
        entropy_play_floor=cfg.league.entropy_play_floor,
        update_interval=cfg.league.update_interval or None,
        **worker_options(cfg, cfg.league.worker_device, cfg.league.worker_compile),
    )
    if g == 1:
        # Generation 1: seeded population, fixed entropy coefficients (the
        # controller attaches at the boundary), and the pretrained oracle
        # when starting from the bootstrap. A relaunch from one of the
        # generation's own checkpoints carries a trained oracle, which
        # --oracle-init would overwrite with the pretrain fit (and could not
        # load at all after adopt-control changed the layout).
        args.seed_checkpoints = paths.seeds_glob
        args.entropy_controller = False
        if episode_of(resume) == 0:
            args.oracle_init = paths.oracle_init
        ora = cfg.oracle
        if ora.control_arch and ora.shadow_until > 0:
            # The online oracle gate: the control oracle as a shadow critic
            # from the offline gate's fit, dropped at its end episode (a
            # restart past it attaches none).
            args.shadow_arch = ora.control_arch
            args.shadow_init = paths.gate_fit("control")
            args.shadow_until = ora.shadow_until
            args.shadow_window = ora.shadow_window
            args.shadow_ev_margin = ora.shadow_ev_margin
            args.shadow_sigma_margin = ora.shadow_sigma_margin
    return train(args)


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
    return train(
        TrainArgs(
            phase="bidding",
            arch=cfg.arch,  # read from the checkpoint; named for the record
            resume=candidate,
            run_name=f"{cfg.run_name}/pi/iter{k}/bidding",
            league_dir=pi.league_dir or paths.league_members_dir,
            until=pi.bidding_episodes,
            save_interval=max(pi.bidding_episodes, 1),
            snapshot_interval=0,
            greedy_eval_interval=cfg.league.greedy_eval_interval,
            greedy_eval_games=cfg.league.greedy_eval_games,
            update_interval=cfg.league.update_interval or None,
            **worker_options(cfg),
        )
    )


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
