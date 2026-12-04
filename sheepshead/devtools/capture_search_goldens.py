#!/usr/bin/env python3
"""Golden fixtures for the ISMCTS teacher (search-behavior bit-identity gate).

Captures, on a fixed seeded panel of decision nodes (pick / partner / bury /
play / a defender's later play / leaster play), the complete search result
under a small matrix of config arms (PUCT vs RM root, oracle vs limited
leaves, batch size 1 vs 32, seat-policy grounding, terminal-depth rollout,
2.0's world recipe), a committee search, and the world pools themselves.
Only the teacher's public calls are used, so the fixture outlives changes to
its internals.

Every quantity is compared bit-exactly, so a refactor can be checked against
its pre-refactor commit after every step. RNG draw
order and torch op order are part of the pinned behavior, so any accidental
reorder fails the check even when the result is statistically equivalent.

Same-machine/same-torch only (like capture_arch_goldens), so nothing is
committed: ``sheepshead.devtools.check_goldens`` captures at a baseline commit
and at the working tree and compares the two. That driver runs this module's
CLI at *older* commits, so ``--fixture-dir DIR`` (writing
``search_golden.pt``) and the capture dict layout must stay stable.

Usage:
    uv run python -m sheepshead.devtools.capture_search_goldens --fixture-dir DIR
    uv run python -m sheepshead.devtools.check_goldens     # the bit-exact gate
"""

import argparse
import hashlib
import json
import os
import platform
import random
import sys
from typing import Any

import numpy as np
import torch

from sheepshead.agent import ppo
from sheepshead.agent.ppo import PPOAgent
from sheepshead.game import ACTIONS, PARTNER_BY_CALLED_ACE, Game, turns
from sheepshead.rl.training_utils import set_all_seeds
from sheepshead.search.decisions import infer_head, is_private_action
from sheepshead.search.ismcts import ISMCTSConfig, ISMCTSTeacher

SEED = 20260810
ARCH = "perceiver-shared-v2"
POOL_WORLDS = 16

# One search per (node, arm). Small iteration budgets keep a full run ~1-2 min
# while still exercising every code path the refactor touches.
# dict[str, Any]: the entries are heterogeneous (nested dicts, ints) and this
# is splatted into ISMCTSConfig(**...), so a narrower inferred value type makes
# every keyword argument look mistyped.
_BASE: dict[str, Any] = dict(
    iters={"pick": 8, "partner": 8, "bury": 8, "play": 8},
    det_max_tries=400,
    d_rollout=2,
)
ARMS = {
    # name: (config kwargs, search kwargs, all heads?)
    "puct_oracle_b32": (dict(_BASE, batch_size=32), {}, True),
    "puct_oracle_b1": (dict(_BASE, batch_size=1), {}, True),
    "puct_limited_b32": (
        dict(_BASE, batch_size=32, leaf_evaluator="limited"),
        {},
        True,
    ),
    "rm_oracle_b32": (dict(_BASE, batch_size=32, root_selection="rm"), {}, True),
    # Play-node-only arms: population grounding and the terminal-rollout path.
    "puct_oracle_seatpol": (dict(_BASE, batch_size=32), {"seat_policies": True}, False),
    "puct_terminal_d99": (dict(_BASE, batch_size=32), {"d_rollout": 99}, False),
}
# 2.0's worlds: weighted by plays, the bury chosen by the policy, and a pool
# that grows (the high target makes it grow at these small budgets).
RECIPE: dict[str, Any] = dict(
    _BASE,
    play_weight_exponent=0.25,
    policy_discards=True,
    pool_ess_fraction=0.9,
    pool_max_worlds=64,
)
PLAIN: dict[str, Any] = dict(_BASE, batch_size=32)
HEADS = ("pick", "partner", "bury", "play", "defend", "leaster")


def _drive_to_head(game, rng, want_head):
    """Random-legal play until the first decision of ``want_head``; returns
    (observer, forced_public) or None. Public actions only in forced_public
    (the teacher's replay contract). For "leaster" every seat passes and the
    node is seat 1's first leaster play; "defend" is the first play after the
    first trick by someone other than the picker."""
    pass_id = ACTIONS.index("PASS") + 1
    forced_public = []
    for player, valid in turns(game):
        if want_head == "leaster":
            if game.is_leaster and player.position == 1:
                return player.position, forced_public
        elif want_head == "defend":
            if (
                game.current_trick >= 1
                and not game.is_leaster
                and player.position != game.picker
            ):
                return player.position, forced_public
        elif not game.is_leaster and infer_head(valid) == want_head:
            return player.position, forced_public
        if want_head == "leaster" and pass_id in valid:
            action_id = pass_id
        else:
            action_id = rng.choice(sorted(valid))
        if not is_private_action(action_id):
            forced_public.append((player.position, action_id))
        player.act(action_id)
    return None


def collect_panel():
    """One deterministic decision node per head. Game seeds are scanned in a
    fixed order so the panel is stable regardless of how many seeds fail to
    produce a node for a given head."""
    panel = {}
    for head in HEADS:
        for game_seed in range(200):
            game = Game(partner_selection_mode=PARTNER_BY_CALLED_ACE, seed=game_seed)
            out = _drive_to_head(game, random.Random(SEED + game_seed), head)
            if out is not None:
                observer, forced_public = out
                panel[head] = (game, observer, forced_public, game_seed)
                break
        else:
            raise RuntimeError(f"no {head} node found in 200 seeds")
    return panel


def build_agents():
    """The searched agent (oracle critic) plus a distinct second agent used as
    a non-observer seat policy in the grounding arm."""
    set_all_seeds(SEED)
    agent = PPOAgent(len(ACTIONS), critic_mode="oracle", arch=ARCH)
    set_all_seeds(SEED + 1)
    other = PPOAgent(len(ACTIONS), critic_mode="oracle", arch=ARCH)
    return agent, other


def _sha(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _result_record(res) -> dict:
    """Split a search result into bit-comparable tensors + an exact scalar repr."""
    arrays = {}
    for key in ("pi", "pi_gumbel", "pi_rm"):
        value = res[key]
        arrays[key] = None if value is None else torch.from_numpy(value.copy())
    scalars = repr(
        {
            "ess": res["ess"],
            "ok": res["ok"],
            "head": res["head"],
            "n_iter": res["n_iter"],
            "valid": res["valid"],
            "root_n": res["root_n"],
            "root_q": res["root_q"],
            "root_prior": res["root_prior"],
        }
    )
    return {"arrays": arrays, "scalars": scalars}


def capture() -> dict:
    agent, other = build_agents()
    panel = collect_panel()
    out: dict = {"searches": {}, "committee": {}, "pools": {}}
    for head, (game, observer, forced_public, game_seed) in panel.items():
        for arm_name, (cfg_kwargs, search_kwargs, all_heads) in ARMS.items():
            if not all_heads and head not in ("play", "defend"):
                continue
            teacher = ISMCTSTeacher(agent, ISMCTSConfig(**cfg_kwargs))
            kwargs = {}
            if search_kwargs.get("seat_policies"):
                kwargs["seat_policies"] = {
                    seat: other for seat in range(1, 6) if seat != observer
                }
            if "d_rollout" in search_kwargs:
                kwargs["d_rollout"] = search_kwargs["d_rollout"]
            torch.manual_seed(SEED + game_seed)
            res = teacher.search(
                game,
                observer,
                list(forced_public),
                random.Random(SEED + game_seed),
                **kwargs,
            )
            out["searches"][f"{head}/{arm_name}"] = _result_record(res)

    # 2.0's recipe, searched by a committee of three, and the worlds it builds.
    for head in ("play", "defend", "leaster"):
        game, observer, forced_public, game_seed = panel[head]
        teacher = ISMCTSTeacher(agent, ISMCTSConfig(**RECIPE))
        torch.manual_seed(SEED + game_seed)
        rngs = [random.Random(SEED + game_seed + i) for i in range(3)]
        results = teacher.search_committee(game, observer, list(forced_public), rngs)
        out["committee"][head] = [_result_record(res) for res in results]
    for head, (game, observer, forced_public, game_seed) in panel.items():
        for name, cfg_kwargs in (("plain", PLAIN), ("recipe", RECIPE)):
            teacher = ISMCTSTeacher(agent, ISMCTSConfig(**cfg_kwargs))
            torch.manual_seed(SEED + game_seed)
            pool = teacher.build_belief_pool(
                game,
                observer,
                list(forced_public),
                POOL_WORLDS,
                random.Random(SEED + game_seed),
            )
            out["pools"][f"{head}/{name}"] = [_world_record(entry) for entry in pool]
    return out


def _world_record(pool_entry) -> dict:
    """Exact fingerprint of one built world: game state and weight as repr,
    per-seat memory tensor bytes as sha256."""
    world, memory_snapshot, log_weight = pool_entry[:3]
    return {
        "state": repr(
            {
                "history": world.history,
                "hands": {
                    seat: (
                        world.players[seat - 1].initial_hand,
                        world.players[seat - 1].hand,
                    )
                    for seat in range(1, 6)
                },
                "bury": world.bury,
                "under_card": world.under_card,
                "log_weight": log_weight,
            }
        ),
        "mem_sha": {
            seat: _sha(memory_snapshot[seat].detach().cpu().numpy())
            for seat in sorted(memory_snapshot)
        },
    }


def fixture_path(fixture_dir: str) -> str:
    return os.path.join(fixture_dir, "search_golden.pt")


def compare(golden, current, where="search") -> list[str]:
    """Where two captures differ (empty = bit-identical). Walks whatever was
    captured, so captures of older commits compare too."""
    if isinstance(golden, dict) and isinstance(current, dict):
        problems = []
        for key in sorted(golden.keys() | current.keys(), key=str):
            if key not in golden or key not in current:
                side = "current" if key in current else "golden"
                problems.append(f"{where}.{key}: in the {side} capture only")
            else:
                problems += compare(golden[key], current[key], f"{where}.{key}")
        return problems
    if isinstance(golden, list) and isinstance(current, list):
        if len(golden) != len(current):
            return [f"{where}: length {len(golden)} -> {len(current)}"]
        return [
            problem
            for i, (g, c) in enumerate(zip(golden, current))
            for problem in compare(g, c, f"{where}[{i}]")
        ]
    if isinstance(golden, torch.Tensor) and isinstance(current, torch.Tensor):
        same = torch.equal(golden, current)
    else:
        same = type(golden) is type(current) and golden == current
    return [] if same else [f"{where}: {golden} -> {current}"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--fixture-dir",
        required=True,
        help="capture the search fingerprint into this directory",
    )
    args = parser.parse_args()

    if ppo.device.type != "cpu":
        print(
            f"Goldens must be captured on CPU (ppo.device={ppo.device}); "
            'set CUDA_VISIBLE_DEVICES="".'
        )
        return 2
    torch.set_num_threads(1)

    os.makedirs(args.fixture_dir, exist_ok=True)
    torch.save(capture(), fixture_path(args.fixture_dir))
    with open(os.path.join(args.fixture_dir, "manifest.json"), "w") as f:
        json.dump(
            {
                "seed": SEED,
                "arch": ARCH,
                "torch": torch.__version__,
                "numpy": np.__version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
            },
            f,
            indent=2,
        )
        f.write("\n")
    print(f"wrote search goldens + manifest to {args.fixture_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
