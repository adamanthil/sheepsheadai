"""The command line of every stage a training program launches, built from
its ``ProgramConfig`` and run paths, and the commands the program tells its
operator to run. One function per stage; nothing here runs anything.
"""

from __future__ import annotations

import os
import sys
from typing import NamedTuple, TypedDict

from sheepshead.training.distill_corpus import CorpusArgs
from sheepshead.training.distill_corpus import build_parser as corpus_parser
from sheepshead.training.exploitability_audit import AuditArgs
from sheepshead.training.exploitability_audit import build_parser as audit_parser
from sheepshead.training.oracle_gate import OfflineGateArgs
from sheepshead.training.oracle_gate import build_parser as gate_parser
from sheepshead.training.policy_iteration import PolicyIterationArgs
from sheepshead.training.policy_iteration import build_parser as iteration_parser
from sheepshead.training.pretrain_oracle import GenerateArgs, PretrainArgs
from sheepshead.training.pretrain_oracle import build_parser as oracle_parser
from sheepshead.training.program_config import ProgramConfig
from sheepshead.training.program_run import RunPaths
from sheepshead.training.stage_args import command
from sheepshead.training.train_ppo import TrainArgs, build_arg_parser, episode_of


class WorkerOptions(TypedDict):
    num_workers: int
    seed: int
    worker_device: str | None
    worker_compile: str | None


def worker_options(
    cfg: ProgramConfig, device: str | None = None, compile_: str | None = None
) -> WorkerOptions:
    """The trainer's worker-pool arguments; a phase may override the
    program-level device and compile setting (``LeagueConfig`` can name
    its own)."""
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
    return command(
        "sheepshead.training.pretrain_oracle",
        oracle_parser(),
        GenerateArgs(
            ckpt=paths.bootstrap_final,
            episodes=cfg.oracle.episodes,
            workers=cfg.num_workers,
            gamma=cfg.oracle.gamma,
            seed=cfg.seed,
            out=paths.oracle_dataset,
        ),
    )


def oracle_pretrain(cfg: ProgramConfig, paths: RunPaths) -> list[str]:
    """Phase 1 without a control architecture: one fit, no gate."""
    return command(
        "sheepshead.training.pretrain_oracle",
        oracle_parser(),
        PretrainArgs(
            dataset=paths.oracle_dataset,
            arch=cfg.arch,
            max_epochs=cfg.oracle.max_epochs,
            patience=cfg.oracle.patience,
            seed=cfg.seed,
            out=paths.oracle_init,
        ),
    )


def oracle_offline_gate(cfg: ProgramConfig, paths: RunPaths) -> list[str]:
    """Phase 1 with a control architecture: both layouts fit at every
    seed, and the gate verdict."""
    ora = cfg.oracle
    assert ora.control_arch is not None
    return command(
        "sheepshead.training.oracle_gate",
        gate_parser(),
        OfflineGateArgs(
            dataset=paths.oracle_dataset,
            out_dir=paths.oracle_gate_dir,
            arch=cfg.arch,
            control_arch=ora.control_arch,
            seeds=",".join(str(s) for s in ora.gate_seeds),
            dev_max=ora.offline_dev_max,
            max_epochs=ora.max_epochs,
            patience=ora.patience,
        ),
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


class Window(NamedTuple):
    """An update's training window beyond its own chunk: the targeted
    corpora replayed (every row; their retention anchors refreshed from the
    update's starting network) and the held-out game lists to leave out of
    them."""

    replay: list[str]
    exclude: list[str]


def corpus(cfg: ProgramConfig, u: int, policy: str, corpus_dir: str) -> list[str]:
    """Phase 3: run-wide update ``u``'s searched corpus, played by
    ``policy``. Its seed is ``corpus_seed_base + u``, so every update deals
    games of its own. --resume continues a partial corpus (an interrupted
    run) at the games its flushed shards lack, and starts fresh without
    one."""
    pi = cfg.policy_iteration
    return command(
        "sheepshead.training.distill_corpus",
        corpus_parser(),
        CorpusArgs(
            resume=True,
            ckpt=policy,
            out_dir=corpus_dir,
            games=pi.update_games,
            workers=cfg.num_workers,
            seed=pi.corpus_seed_base + u,
            p_base=pi.p_base,
            boost_lead=pi.boost_lead,
            boost_cs=pi.boost_cs,
            p_min=pi.p_min,
            p_max=pi.p_max,
            iters=pi.iters,
            replicates=pi.replicates,
            node_telemetry=os.path.join(corpus_dir, "nodes.jsonl"),
            iters_schedule=pi.iters_schedule or None,
            search_leasters=pi.search_leasters,
            search_calls=pi.search_calls,
            play_weight_exponent=pi.play_weight_exponent,
            pool_ess_fraction=pi.pool_ess_fraction,
            pool_max_worlds=pi.pool_max_worlds,
            policy_discards=pi.policy_discards,
            routed_encoder=pi.routed_encoder or None,
        ),
    )


def targets(
    cfg: ProgramConfig, policy: str, corpus_dir: str, out_dir: str
) -> list[str]:
    """Phase 3: an update's targets, the tilt of the policy that played the
    chunk by each searched row's Q, written to ``out_dir``/targeted."""
    return command(
        "sheepshead.training.policy_iteration",
        iteration_parser(),
        PolicyIterationArgs(
            stage="target",
            corpus_dir=corpus_dir,
            ckpt=policy,
            out_dir=out_dir,
            eta=cfg.policy_iteration.eta,
        ),
    )


def distill(
    cfg: ProgramConfig,
    u: int,
    policy: str,
    corpus_dir: str,
    out_dir: str,
    window: "Window | None" = None,
) -> list[str]:
    """Phase 3: run-wide update ``u``'s training, from ``policy`` on the
    update's targeted chunk and the window of earlier ones: the whole
    network at --lr under one cosine, with the expected-Q term, for the
    update's passes per new game. Only the first update holds games out,
    and they stay out of every later window."""
    pi = cfg.policy_iteration
    args = PolicyIterationArgs(
        stage="distill",
        corpus_dir=corpus_dir,
        ckpt=policy,
        out_dir=out_dir,
        trunk_epochs=pi.update_passes(u),
        head_epochs=0,
        lr=pi.lr,
        lr_schedule=pi.lr_schedule,
        q_weight=pi.q_weight,
        rename_suits=pi.rename_suits,
        lambda_ret=pi.lambda_ret,
        eta=pi.eta,
        holdout_frac=pi.first_update_holdout if u == 1 else 0.0,
        seed=cfg.seed + u,
    )
    if window is not None:
        args.replay_dirs = os.pathsep.join(window.replay)
        args.exclude_games = os.pathsep.join(window.exclude)
    if pi.buffer_episodes is not None:
        args.buffer_episodes = pi.buffer_episodes
    if pi.batch_segments is not None:
        args.batch_segments = pi.batch_segments
    if pi.probe_games is not None:
        args.probe_games = pi.probe_games
    return command("sheepshead.training.policy_iteration", iteration_parser(), args)


def update_check(
    targeted: str, policy: str, previous: str | None, out: str
) -> list[str]:
    """Phase 3: before an update trains, its chunk read by the policy that
    played it and the one before (update_reads check). Gates nothing."""
    cmd = [sys.executable, "-m", "sheepshead.training.update_reads", "check"]
    cmd += ["--targeted", targeted, "--policy", policy, "--out", out]
    return cmd + (["--previous", previous] if previous else [])


def update_sharpness(
    targeted: str,
    policy_in: str,
    policy_out: str,
    theta0: str,
    fixed: str,
    fixed_games: str,
    out: str,
) -> list[str]:
    """Phase 3: after an update, how far it moved and how sharp it is
    (update_reads sharpness). Gates nothing."""
    return [
        sys.executable,
        "-m",
        "sheepshead.training.update_reads",
        "sharpness",
        "--targeted",
        targeted,
        "--policy-in",
        policy_in,
        "--policy-out",
        policy_out,
        "--theta0",
        theta0,
        "--fixed",
        fixed,
        "--fixed-games",
        fixed_games,
        "--out",
        out,
    ]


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
    return command(
        "sheepshead.training.policy_iteration",
        iteration_parser(),
        PolicyIterationArgs(
            stage="cert",
            ckpt=baseline,
            out_dir=out_dir,
            candidate=candidate or None,
            cert_games=pi.cert_games,
            cert_seeds=pi.cert_seeds,
            h2h_deals=pi.cert_h2h_deals,
            routed_reads=routed and pi.routed_reads,
            no_bars=cfg.smoke,
        ),
    )


def bidding_trainer(
    cfg: ProgramConfig, paths: RunPaths, k: int, candidate: str
) -> list[str]:
    """Phase 3: the bidding-only policy-gradient phase (§4.4 step 6).
    Resume from ``candidate`` training pick and bury only (search teaches
    the plays and the partner choice), league cadence, one checkpoint at the
    end and no population snapshots. The league's greedy health probe runs
    here too (decision log 10-02): with fixed coefficients
    and no controller the bidding heads sharpen as far as reward pushes
    them, and the probe's PICK / ALONE / leaster rates and per-head entropy
    are the telemetry on that rate during the phase, not only at the
    certificate."""
    pi = cfg.policy_iteration
    # Each iteration's phase starts at episode 0, so the seed is what gives
    # it deals of its own.
    workers = worker_options(cfg)
    workers["seed"] = cfg.seed + k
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
            **workers,
        )
    )


def exploit_audit(cfg: ProgramConfig, release: str) -> list[str]:
    """Phase 4: the one-time exploitability audit of the release."""
    return command(
        "sheepshead.training.exploitability_audit",
        audit_parser(),
        AuditArgs(
            main_ckpt=release,
            run_name=f"{cfg.run_name}/final/exploit",
            episodes=cfg.final.exploit_episodes,
            gate_deals=cfg.final.exploit_gate_deals,
            num_workers=cfg.num_workers,
            seed=cfg.seed,
        ),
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
