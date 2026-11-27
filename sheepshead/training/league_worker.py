"""Worker pool for train_ppo: versioned weights published by the main
process, opponents loaded from the league members dir, SELF_PLAY seats
played by the worker's own current-weights copy.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from sheepshead.agent.compiled_encoder import sync_routed_encoder
from sheepshead.agent.ppo import PPOAgent, load_agent
from sheepshead.game import ACTIONS
from sheepshead.rl.pfsp_runtime import (
    make_game_summary,
    play_population_game,
)
from sheepshead.training.league import SELF_PLAY


class OpponentAdapter:
    """Adapter giving a LeagueMember (or the training agent itself, for
    SELF_PLAY seats) the .agent / .metadata.agent_id surface that
    play_population_game expects of population opponents. The league keeps no
    strategic profiles, so this is the whole opponent surface it needs."""

    def __init__(self, agent: PPOAgent, agent_id: str):
        self.agent = agent
        self.metadata = SimpleNamespace(agent_id=agent_id)


@dataclass
class WorkerJob:
    episode: int
    partner_mode: int
    training_position: int
    opponent_ids: list  # member_id strings; SELF_PLAY for self seats
    weight_version: int
    collect_oracle: bool = False  # attach oracle_state to events (critic_mode=oracle)
    game_seed: int | None = None  # fixed deal for seat-rotated collection
    # Store post-trick oracle frames whatever the agent's oracle reads.
    oracle_event_frames: bool = False


# ----------------------------------------------------------------------------
# Worker pool (league flavor of the pfsp_runtime worker protocol: same
# versioned-weights scheme, opponents loaded from the league members dir,
# SELF_PLAY seats played by the worker's own current-weights copy).
# ----------------------------------------------------------------------------
WORKER_STATE: dict = {}


def _apply_inference_options(init_args: dict) -> None:
    """Apply the opt-in worker inference options, before anything builds a
    network or a teacher.

    Both are throughput-only and both change results in the last bits, so
    neither is ever on by default: compiled output differs from eager by
    ~2.6e-08 and ``capture_search_goldens`` cannot pass against it, and a
    non-CPU device brings its own numerics. Workers only generate episodes —
    the gates, greedy eval and boundary certs all run in the main process,
    which these never touch.

    Ordering is load-bearing. ``PPOAgent`` places its networks on the module
    global at construction, and the search teacher then follows the networks,
    so the device must be set here rather than anywhere later.

    Measured together (M1 Max, 8 workers, steady state): 1.36x on committee
    search. See notebooks/Distributed_Inference_202608.md §5.5-§5.6.
    """
    device = init_args.get("worker_device")
    if device:
        from sheepshead.agent import ppo as ppo_module

        ppo_module.device = torch.device(device)

    routed = init_args.get("worker_routed_encoder")
    compile_mode = init_args.get("worker_compile")
    if routed:
        # Routing keeps the process on CPU and ships only committee-scale
        # encode batches to a compiled shadow on the device — the measured
        # 1.50x (vs 1.09x for whole-agent MPS, §16.6). The shadow copies the
        # live weights lazily on first routed batch; league_worker_play
        # re-syncs it after every weight refresh.
        from sheepshead.agent.compiled_encoder import enable_routed_encoder

        enable_routed_encoder(
            int(init_args.get("worker_compile_granularity", 32)),
            compile_mode,
            device=routed,
        )
    elif compile_mode:
        from sheepshead.agent.compiled_encoder import enable_compiled_encoder

        enable_compiled_encoder(
            int(init_args.get("worker_compile_granularity", 32)), compile_mode
        )


def league_worker_init(init_args: dict) -> None:
    import torch as _torch

    _torch.set_num_threads(1)
    _apply_inference_options(init_args)
    # Workers only act: a limited-critic agent whatever the main process
    # trains with (the oracle observation is captured from the game, not
    # from a network).
    agent = PPOAgent(len(ACTIONS), arch=init_args.get("arch", "full"))
    seed = init_args["base_seed"] ^ (os.getpid() & 0xFFFFFFFF)
    random.seed(seed)
    WORKER_STATE.clear()
    WORKER_STATE.update(
        {
            "agent": agent,
            "members_dir": init_args["members_dir"],
            "weight_path_base": init_args["weight_path_base"],
            "reward_mode": init_args.get("reward_mode", "terminal"),
            "version": 0,
            "cache": {},
        }
    )


def _get_cached_member(member_id: str) -> OpponentAdapter:
    cache = WORKER_STATE["cache"]
    seat = cache.get(member_id)
    if seat is None:
        # Arch-aware: members carry their architecture in checkpoint metadata
        # (legacy members without the key are the full architecture).
        agent = load_agent(os.path.join(WORKER_STATE["members_dir"], f"{member_id}.pt"))
        seat = OpponentAdapter(agent, member_id)
        cache[member_id] = seat
    return seat


def league_worker_play(job: WorkerJob) -> dict:
    import torch as _torch

    worker = WORKER_STATE
    if job.weight_version > worker["version"]:
        checkpoint = _torch.load(
            f"{worker['weight_path_base']}_v{job.weight_version}.pt", map_location="cpu"
        )
        worker["agent"].load_network_states(
            checkpoint, source=f"weights v{job.weight_version}"
        )
        worker["version"] = job.weight_version
        # No-op unless the routed encoder is enabled: the refresh above
        # mutated the live encoder in place, so its compiled shadow must
        # follow or it keeps encoding with stale weights.
        sync_routed_encoder(worker["agent"].encoder)

    opponents = [
        OpponentAdapter(worker["agent"], SELF_PLAY)
        if member_id_or_self == SELF_PLAY
        else _get_cached_member(member_id_or_self)
        for member_id_or_self in job.opponent_ids
    ]
    game, episode_events, final_scores, training_data_single, pos_to_seat = (
        play_population_game(
            training_agent=worker["agent"],
            opponents=opponents,
            partner_mode=job.partner_mode,
            training_agent_position=job.training_position,
            reward_mode=worker.get("reward_mode", "terminal"),
            collect_oracle=job.collect_oracle,
            game_seed=job.game_seed,
            oracle_event_frames=job.oracle_event_frames,
        )
    )
    return {
        "episode": job.episode,
        "partner_mode": job.partner_mode,
        "training_position": job.training_position,
        "episode_events": episode_events,
        "final_scores": final_scores,
        "training_data_single": training_data_single,
        "game_summary": make_game_summary(game),
        "seat_to_member_id": {
            pos: seat.metadata.agent_id for pos, seat in pos_to_seat.items()
        },
    }


def publish_weights(context) -> None:
    """Atomically write the training agent's current networks as the next
    versioned worker payload (encoder/actor/critic [+ oracle] + gamma) and
    delete the version-minus-2 file (workers only ever lag one version)."""
    context.weight_sync["version"] += 1
    path = f"{context.weight_sync['base']}_v{context.weight_sync['version']}.pt"
    payload = {
        "encoder_state_dict": context.training_agent.encoder.state_dict(),
        "actor_state_dict": context.training_agent.actor.state_dict(),
        "critic_state_dict": context.training_agent.critic.state_dict(),
        # Worker-side search teachers read gamma from the agent; the oracle
        # head keeps their leaf evaluation calibrated (load_network_states
        # consumes both when the worker agent is oracle-mode).
        "gamma": context.training_agent.gamma,
    }
    if context.training_agent.oracle_critic is not None:
        payload["oracle_state_dict"] = context.training_agent.oracle_critic.state_dict()
    torch.save(payload, path + ".tmp")
    os.replace(path + ".tmp", path)
    stale_path = (
        f"{context.weight_sync['base']}_v{context.weight_sync['version'] - 2}.pt"
    )
    if os.path.exists(stale_path):
        try:
            os.remove(stale_path)
        except OSError:
            pass
