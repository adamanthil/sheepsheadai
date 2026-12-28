#!/usr/bin/env python3
"""Search corpus generator for policy iteration (Training_Program_Redesign
§4.4 step 1; Sheepshead_2.0_Plan_202611 section 5).

Plays frozen-theta_k self-play games (all five seats collected, per-seat
episode streams) and searches a schedule of PLAY decisions with the ISMCTS
committee (``CommitteeConfig``). Every row carries a partition label the
projection reads (``policy_iteration.py``):

  searched   a play node, or with ``--search-calls`` a picker's partner
             choice, the committee searched and returned root statistics
             for. The row stores the pooled evidence; the target is built
             from it in the target stage.
  retention  search does not speak there: the other bidding decisions
             (pick and bury), and leaster play unless
             ``--search-leasters`` — anchored to theta_k's act-time policy. Alone-game PLAY is searched (the 1v4
             determinization has no hidden-partner uncertainty).
  none       eligible-but-unsearched play (the p-schedule passed it
             over), forced nodes, committee failures: no policy loss,
             still in the value-regression stream.

Offline phase purity (Expert Iteration — Anthony et al. 2017; AlphaGo
Zero / AlphaZero — Silver et al. 2017/2018): nothing updates during
generation, so the expert, the acting policy and the anchor are the SAME
frozen network. Every node is acted by sampling the policy (DAgger — Ross
et al. 2011); the search only labels (Acting_Mode_Twin_202611: playing the
committee's choice at searched nodes bought nothing measurable).

Anchors are theta_k's act-time probability vectors (the ``act()`` stash)
at the true recurrent state of the realized trajectory, stored on every
row with two or more legal actions. Every searched row stores the pooled
committee evidence (``search_q`` / ``search_q_var`` / ``search_n`` /
``search_prior`` / ``search_noise_var`` / ``search_spread``; see
``pfsp_runtime.CommitteeSummary``) and whether its between-card Q spread
beats the committee's own replicate noise (``search_w`` > 0: "resolved" in
the manifest's per-class counts, else "unresolved") — row schema 4.

Leaster search (``--search-leasters``; Sheepshead_2.0_Plan_202611 section
4): leaster play nodes are searched like any other, under the same
schedule and budget, with rollouts played to the end of the hand
(``LEASTER_D_ROLLOUT``) instead of stopping at an oracle leaf. In leasters
the oracle is no more accurate than the limited critic and a playout is
cheaper than evaluating it, so leaster labels do not depend on the oracle.
Without the flag a leaster row is held to theta_k and nothing rewards
improving it.

Call search (``--search-calls``; Suit_Bias_202612 section 7): every
partner choice with more than one option, a called ace, the jack of
diamonds or ALONE, is searched at ``--iters``, outside the play schedule
below. Both kinds of game are searched because the same weights score ALONE
in both, and the bidding phase leaves them to the search. Picks and buries
stay retention rows: search gained nothing on picks and chose worse buries
than the policy.

The search schedule (§20.10): leads at ``p_base * boost_lead`` (clipped
to ``p_max``), follows at ``p_base``; a nonzero floor keeps every eligible
class covered (annealed-bias rationale of prioritized sampling — Schaul
et al. 2016). Node telemetry (``--node-telemetry``) writes one JSONL row
per searched node (class, regime, w, gap, spread, per-replicate top-pair
Q diffs), the calibration instrument for the shrinkage noise model.

Usage:
  uv run python -m sheepshead.training.distill_corpus \\
      --ckpt runs/rc/league/final.pt --out-dir runs/rc/pi/iter1/corpus \\
      --games 2000 --workers 8 --p-base 0.5 --boost-lead 2 --p-max 1.0 \\
      --node-telemetry runs/rc/pi/iter1/corpus/nodes.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np

from sheepshead.agent.observation import (
    last_trick_observation_for,
    last_trick_oracle_observation_for,
    observation_for,
    oracle_observation_for,
)
from sheepshead.game import (
    ACTIONS,
    PARTNER_BY_CALLED_ACE,
    PARTNER_BY_JD,
    Game,
    turns,
)
from sheepshead.rewards import RETURN_SCALE
from sheepshead.rl.atomic_files import write_json_atomically
from sheepshead.rl.training_utils import results_within
from sheepshead.situations import (
    called_suit_lead_is_open,
    is_called_suit_fail,
    on_picking_side,
)
from sheepshead.training.config import CommitteeConfig
from sheepshead.training.stage_args import default_of, parse


@dataclass
class CorpusArgs:
    """The corpus generator's arguments; ``build_parser`` documents each."""

    ckpt: str
    out_dir: str
    games: int
    workers: int = 8
    torch_threads: int = 1
    seed: int = 42
    shard_games: int = 200
    collect_oracle: bool = True
    iters: int = CommitteeConfig.iters
    iters_schedule: str | None = None
    replicates: int = CommitteeConfig.replicates
    d_rollout: int = CommitteeConfig.d_rollout
    shrink_nu: float = CommitteeConfig.shrink_nu
    shrink_s2_global: float = CommitteeConfig.shrink_s2_global
    p_base: float = 0.10
    boost_lead: float = 1.25
    boost_cs: float = 1.5
    p_min: float = 0.05
    p_max: float = 0.25
    search_leasters: bool = False
    search_calls: bool = False
    node_telemetry: str | None = None
    resume: bool = False
    routed_encoder: str | None = None
    play_weight_exponent: float = 0.0
    pool_ess_fraction: float = 0.0
    pool_max_worlds: int = 2048
    policy_discards: bool = False


_W: dict = {}  # per-worker state (agent, teacher, config)

# Corpus row schema version written to the manifest (4 = the rows described
# in the module docstring; 3 labeled searched rows "resolved" / "unresolved"
# and carried a legacy act-time target on the resolved ones).
ROW_SCHEMA_VERSION = 4

# Rollout depth of a leaster search: past every observer play of a hand, so
# each simulation ends at the terminal score. Anything above the search's
# ORACLE_LEAF_MAX_BOOTSTRAP_DEPTH also disarms oracle leaf capture.
LEASTER_D_ROLLOUT = 99


# --------------------------------------------------------------------------- #
# p-schedule (§17.2)
# --------------------------------------------------------------------------- #
def lead_features(game, player) -> tuple[bool, bool]:
    """(is_lead, called_suit_eligible) for a standard-game play decision.

    called_suit_eligible is the calibrated-instrument definition (ceiling
    study / E9; ``situations.called_suit_lead_is_open``): a seat off the
    picking side leading while the called suit is unplayed, holding both a
    called-suit fail card and an alternative."""
    is_lead = all(c == "" for c in game.history[game.current_trick])
    if not is_lead:
        return False, False
    return True, not on_picking_side(player) and called_suit_lead_is_open(game, player)


def schedule_p(
    is_lead: bool,
    called_suit_eligible: bool,
    *,
    p_base: float,
    boost_lead: float,
    boost_cs: float,
    p_min: float,
    p_max: float,
) -> float:
    """§17.2: p = clip(p0 * b_lead^[lead] * b_cs^[cs], p_min, p_max). The
    nonzero floor keeps every eligible class covered (annealed-bias
    rationale of prioritized sampling — Schaul et al. 2016)."""
    p = p_base
    if is_lead:
        p *= boost_lead
    if called_suit_eligible:
        p *= boost_cs
    return min(max(p, p_min), p_max)


def node_class(game, player, head: str) -> str:
    """Manifest/telemetry class label: bidding head name, or
    ``{regime}|{play_cell}`` for play decisions."""
    if head != "play":
        return head
    from sheepshead.rl.pfsp_runtime import play_cell

    regime = "leaster" if game.is_leaster else ("alone" if game.alone_called else "std")
    return f"{regime}|{play_cell(game, player)}"


def _replicate_top_pair_diffs(replicates, valid_actions) -> tuple[list, list]:
    """(top2_actions, per-replicate Q diffs for that pair) — the paired-
    replicate statistic behind the §17.6 noise-floor calibration (the
    §12.8 instrument, re-emitted per corpus node)."""
    acts = sorted(valid_actions)
    usable = [r for r in replicates if r["ok"] and r.get("root_q") is not None]
    pooled = {}
    for a in acts:
        obs = [float(r["root_q"][a]) for r in usable if r["root_n"].get(a, 0.0) > 0.0]
        if obs:
            pooled[a] = float(np.mean(obs))
    if len(pooled) < 2:
        return [], []
    a1, a2 = sorted(pooled, key=lambda a: pooled[a], reverse=True)[:2]
    diffs = [
        float(r["root_q"][a1]) - float(r["root_q"][a2])
        for r in usable
        if r["root_n"].get(a1, 0.0) > 0.0 and r["root_n"].get(a2, 0.0) > 0.0
    ]
    return [a1, a2], diffs


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
def worker_init(init_args: dict) -> None:
    import torch

    torch.set_num_threads(int(init_args.get("torch_threads", 1)))
    routed = init_args.get("routed_encoder")
    if routed:
        # Throughput-only (§16.6: 1.50x on committee search); the shadow
        # never needs re-syncing here because the weights are frozen.
        from sheepshead.agent.compiled_encoder import enable_routed_encoder

        enable_routed_encoder(32, None, device=routed)

    from sheepshead.agent.ppo import load_agent
    from sheepshead.search.ismcts import ISMCTSConfig, ISMCTSTeacher

    agent = load_agent(init_args["ckpt"])
    if agent.oracle_critic is None:
        # The search would fall back to limited-critic leaves without a
        # word, and label two days of corpus with them.
        raise ValueError(
            f"{init_args['ckpt']} carries no oracle critic: the corpus "
            "search evaluates its leaves with it"
        )
    agent.stash_action_probs = True
    # Terminal-reward regime: undiscounted search backups (matches the
    # league teacher's teacher_gamma=1.0).
    agent.gamma = 1.0
    iters = int(init_args["iters"])
    # Trick-indexed committee budget (CE_Teacher_Design §20.13 addendum 29 +
    # operator amendment): lead nodes at listed tricks get their own budget
    # (t0 leads 1024, t1 leads 512 in the pinned recipe — the convention
    # cells plus the most branching / farthest-from-terminal decisions);
    # everything else runs at --iters. One teacher instance per distinct
    # budget; the trick-indexed rollout-depth schedule is the precedent.
    schedule = parse_iters_schedule(init_args.get("iters_schedule"))
    teachers = {
        budget: ISMCTSTeacher(
            agent,
            ISMCTSConfig(
                iters={h: budget for h in ("pick", "partner", "bury", "play")},
                play_weight_exponent=init_args.get("play_weight_exponent", 0.0),
                pool_ess_fraction=init_args.get("pool_ess_fraction", 0.0),
                pool_max_worlds=init_args.get("pool_max_worlds", 2048),
                policy_discards=init_args.get("policy_discards", False),
            ),
        )
        for budget in {iters, *schedule.values()}
    }
    set_worker_state(
        agent, teachers[iters], init_args, teachers=teachers, schedule=schedule
    )


def set_worker_state(agent, teacher, args: dict, teachers=None, schedule=None) -> None:
    """Install this process's corpus-generation state: the acting agent, the
    default search teacher (anything with ``search_committee`` and
    ``config``), the generation args, and optionally the per-budget teachers
    + trick-indexed schedule (``teacher_for_node``). ``worker_init`` builds
    these from a checkpoint; tests install stand-ins directly."""
    _W.clear()
    _W.update(
        {
            "agent": agent,
            "teacher": teacher,
            "teachers": teachers or {},
            "schedule": schedule or {},
            "args": args,
        }
    )


def clear_worker_state() -> None:
    _W.clear()


def parse_iters_schedule(spec) -> dict:
    """``"t0-lead:1024,t1-lead:512"`` -> ``{(0, True): 1024, (1, True): 512}``,
    keyed by (trick, is_lead). Empty/None -> {} (every node at --iters)."""
    out: dict = {}
    if not spec:
        return out
    for item in str(spec).split(","):
        item = item.strip()
        if not item:
            continue
        try:
            key, budget = item.split(":")
            trick_s, kind = key.strip().split("-")
            if not trick_s.startswith("t") or kind not in ("lead", "follow"):
                raise ValueError(item)
            out[(int(trick_s[1:]), kind == "lead")] = int(budget)
        except ValueError:
            raise SystemExit(
                f"bad --iters-schedule entry {item!r} (expected e.g. t0-lead:1024)"
            ) from None
    return out


def budget_for_node(trick: int, is_lead: bool) -> int | None:
    """The scheduled committee budget for a play node, or None for the
    default (--iters) budget."""
    return _W.get("schedule", {}).get((int(trick), bool(is_lead)))


def teacher_for_node(trick: int, is_lead: bool):
    """The committee teacher for a play node under the trick-indexed schedule."""
    budget = budget_for_node(trick, is_lead)
    teachers = _W.get("teachers") or {}
    if budget is not None and budget in teachers:
        return teachers[budget]
    return _W["teacher"]


def search_node(
    game,
    player,
    valid_actions,
    forced_public,
    det_rng,
    teacher=None,
    d_rollout=None,
):
    """Run the committee and pool it. Returns (``CommitteeSummary`` | None,
    telemetry extras); the summary is None when the committee produced no
    usable root statistics. ``d_rollout`` overrides the generation's
    rollout depth for this node."""
    from sheepshead.rl.pfsp_runtime import summarize_committee

    init_args = _W["args"]
    teacher = teacher if teacher is not None else _W["teacher"]
    rngs = [
        random.Random(det_rng.getrandbits(64))
        for _ in range(int(init_args["replicates"]))
    ]
    replicates = teacher.search_committee(
        game,
        player.position,
        list(forced_public),
        rngs,
        d_rollout=int(init_args["d_rollout"] if d_rollout is None else d_rollout),
    )
    summary = summarize_committee(
        replicates,
        valid_actions,
        shrink_nu=float(init_args["shrink_nu"]),
        shrink_s2_global=float(init_args["shrink_s2_global"]),
        # A one-replicate committee labels from its single search; a larger
        # one still needs two opinions, so its replicate variance exists.
        min_usable=min(2, int(init_args["replicates"])),
    )
    return summary, _replicate_top_pair_diffs(replicates, valid_actions)


def corpus_game(base_seed: int, game_idx: int, mode: int) -> tuple[Game, random.Random]:
    """Game ``game_idx`` of the corpus seeded ``base_seed``, dealt, and the
    stream its searches draw from. Everything a game draws is seeded by
    the pair, independent of pool scheduling, so a resumed run plays the
    same game for the same index, and corpora of different seeds deal
    different games. Seeds torch for the game's sampled actions too."""
    import torch

    game_rng = random.Random((base_seed << 20) ^ game_idx)
    torch.manual_seed((base_seed ^ (game_idx * 0x9E3779B1)) & 0x7FFFFFFF)
    det_rng = random.Random(game_rng.getrandbits(64))
    game = Game(partner_selection_mode=mode, seed=game_rng.randint(0, 2**31 - 1))
    return game, det_rng


def play_corpus_game(task: tuple) -> dict:
    """One self-play game, all five seats collected. Returns per-seat
    episode event lists (store_episode_events schema + distill keys),
    node-telemetry rows and per-class counters."""
    from sheepshead.rewards import (
        compute_any_unseen_trump_higher_than_hand,
        compute_known_points_rel,
        compute_seen_trump_mask,
    )
    from sheepshead.search.decisions import infer_head, is_private_action

    game_idx, mode = task
    init_args = _W["args"]
    agent = _W["agent"]
    game, det_rng = corpus_game(int(init_args["seed"]), game_idx, mode)
    collect_oracle = bool(init_args["collect_oracle"])
    search_leasters = bool(init_args.get("search_leasters", False))
    search_calls = bool(init_args.get("search_calls", False))
    agent.reset_recurrent_state()

    seat_transitions: dict[int, list] = {pos: [] for pos in range(1, 6)}
    forced_public: list[tuple[int, int]] = []
    telemetry_rows: list[dict] = []
    counts: dict[str, dict] = defaultdict(
        lambda: {"nodes": 0, "searched": 0, "resolved": 0, "unresolved": 0, "failed": 0}
    )
    gaps: list[float] = []

    for player, valid_actions in turns(game):
        state = observation_for(player, agent)
        action, log_prob, value = agent.act(state, valid_actions, player.position)
        anchor = None
        probs = agent.last_action_probs
        if probs is not None:
            acts = sorted(valid_actions)
            a = np.clip(
                np.array([float(probs[i - 1]) for i in acts], dtype=np.float64),
                1e-12,
                None,
            )
            anchor = a / a.sum()

        head = infer_head(valid_actions)
        cls = node_class(game, player, head)
        counts[cls]["nodes"] += 1
        dset = "none"
        summary = None
        cs_ids = None
        if len(valid_actions) >= 2:
            searchable_play = head == "play" and (
                search_leasters or not game.is_leaster
            )
            searchable_call = search_calls and head == "partner"
            if not (searchable_play or searchable_call):
                dset = "retention"
            else:
                if searchable_call or game.alone_called or game.is_leaster:
                    is_lead, cs_elig = (
                        searchable_play
                        and all(c == "" for c in game.history[game.current_trick]),
                        False,
                    )
                else:
                    is_lead, cs_elig = lead_features(game, player)
                called = game.called_card
                if cs_elig and called is not None:
                    # Adherent called-suit leads for the trainer's
                    # convention telemetry (§17.4 amendment): the
                    # called card / suit-played status exist only
                    # here at generation time — def-lead and
                    # partner-lead adherence are derivable from the
                    # stored mask, called-suit is not.
                    cs_ids = [
                        a
                        for a in sorted(valid_actions)
                        if ACTIONS[a - 1].startswith("PLAY ")
                        and is_called_suit_fail(ACTIONS[a - 1][5:], called)
                    ]
                if searchable_call:
                    p, teacher, budget = 1.0, _W["teacher"], None
                else:
                    p = schedule_p(
                        is_lead,
                        cs_elig,
                        p_base=float(init_args["p_base"]),
                        boost_lead=float(init_args["boost_lead"]),
                        boost_cs=float(init_args["boost_cs"]),
                        p_min=float(init_args["p_min"]),
                        p_max=float(init_args["p_max"]),
                    )
                    teacher = teacher_for_node(game.current_trick, is_lead)
                    budget = budget_for_node(game.current_trick, is_lead)
                if det_rng.random() < p:
                    counts[cls]["searched"] += 1
                    summary, (top_pair, pair_diffs) = search_node(
                        game,
                        player,
                        valid_actions,
                        forced_public,
                        det_rng,
                        teacher=teacher,
                        d_rollout=(LEASTER_D_ROLLOUT if game.is_leaster else None),
                    )
                    if summary is None:
                        counts[cls]["failed"] += 1
                    else:
                        dset = "searched"
                        resolved = summary.w > 0.0
                        counts[cls]["resolved" if resolved else "unresolved"] += 1
                        if resolved:
                            gaps.append(summary.gap)
                    telemetry_rows.append(
                        {
                            "game": game_idx,
                            "class": cls,
                            "iters": int(budget or init_args["iters"]),
                            "n_valid": len(valid_actions),
                            "w": summary.w if summary else None,
                            "gap": summary.gap if summary else None,
                            "spread": summary.spread if summary else None,
                            "top_pair": top_pair,
                            "pair_diffs": pair_diffs,
                        }
                    )

        transition = {
            "kind": "action",
            "state": state,
            "action": action,
            "log_prob": float(log_prob),
            "value": float(value),
            "valid_actions": set(valid_actions),
            "player_id": player.position,
            "secret_partner_label": 1.0 if player.is_secret_partner else 0.0,
            "points_label": compute_known_points_rel(player),
            "seen_trump_mask_label": compute_seen_trump_mask(player),
            "unseen_trump_higher_than_hand_label": (
                compute_any_unseen_trump_higher_than_hand(player)
            ),
            # Distill annotations (§17.3)
            "distill_set": dset,
            "node_class": cls,
            "conv_cs_ids": cs_ids,
            "search_gap": float(summary.gap) if summary else 0.0,
            "search_w": float(summary.w) if summary else 0.0,
            # The act-time stash on every multi-action row; forced
            # rows (one legal action) have nothing to anchor.
            "anchor_probs": (
                [float(x) for x in anchor]
                if anchor is not None and len(valid_actions) >= 2
                else None
            ),
        }
        if summary is not None:
            # The pooled committee evidence, w = 0 included: what
            # the target stage reads.
            transition.update(summary.as_row_fields())
        if collect_oracle:
            transition["oracle_state"] = oracle_observation_for(player, agent)
        seat_transitions[player.position].append(transition)

        if not is_private_action(action):
            forced_public.append((player.position, action))
        player.act(action)

        if game.was_trick_just_completed and not game.is_done():
            for seat in game.players:
                obs_state = last_trick_observation_for(seat, agent)
                agent.observe(obs_state, player_id=seat.position)
                obs = {"kind": "observation", "state": obs_state}
                if collect_oracle:
                    obs["oracle_state"] = last_trick_oracle_observation_for(seat, agent)
                seat_transitions[seat.position].append(obs)

    final_scores = [p.get_score() for p in game.players]
    episodes = []
    for pos in range(1, 6):
        events = seat_transitions[pos]
        score = float(final_scores[pos - 1])
        last_action = max(
            (i for i, e in enumerate(events) if e["kind"] == "action"), default=None
        )
        for i, ev in enumerate(events):
            if ev["kind"] == "action":
                # Terminal-only reward on the seat's last action (the
                # trainer's MC value target reads final_return directly).
                ev["reward"] = score / RETURN_SCALE if i == last_action else 0.0
                ev["win_label"] = 1.0 if score > 0 else 0.0
                ev["final_return_label"] = score
        episodes.append(events)

    return {
        "game": game_idx,
        "mode": "called" if mode == PARTNER_BY_CALLED_ACE else "jd",
        "is_leaster": bool(game.is_leaster),
        "alone_called": bool(game.alone_called),
        "episodes": episodes,
        "telemetry": telemetry_rows,
        "counts": dict(counts),
        "gaps": gaps,
    }


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def _git_rev() -> str:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                cwd=os.path.dirname(os.path.abspath(__file__)),
            ).stdout.strip()
            or "unknown"
        )
    except OSError:
        return "unknown"


def file_sha16(path: str) -> str:
    """The first 16 hex digits of the sha256 of the file at ``path``."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# Config keys that do not shape the rows, so a resume may change them.
# ``start_game`` is the retired index-boundary resume flag, still present in
# manifests written before ``--resume``.
RESUME_FREE_KEYS = frozenset({"workers", "torch_threads", "resume", "start_game"})


def flushed_games(out_dir: str, prior: dict) -> set[int]:
    """The game indices the prior invocation's flushed shards hold: what a
    resume must not replay. Shard entries list their games; manifests from
    before that are read from the shards' own ``games`` metadata."""
    from sheepshead.rl.corpus_rows import load_shard

    done: set[int] = set()
    for entry in prior["shards"]:
        if "games" in entry:
            done.update(entry["games"])
        else:
            shard = load_shard(os.path.join(out_dir, entry["path"]))
            done.update(int(g["game"]) for g in shard["games"])
    return done


def check_resumable(prior: dict, manifest: dict) -> None:
    """Refuse to extend the prior corpus with rows a different recipe or
    checkpoint would label: the two halves would mix silently."""
    if prior.get("row_schema", 1) != manifest["row_schema"]:
        raise SystemExit(
            f"cannot resume a row-schema {prior.get('row_schema', 1)} corpus "
            f"with schema {manifest['row_schema']} rows (labels would mix)"
        )
    if prior.get("ckpt_sha256_16") != manifest["ckpt_sha256_16"]:
        raise SystemExit(
            f"cannot resume: the corpus was generated from checkpoint "
            f"{prior.get('ckpt')} (sha {prior.get('ckpt_sha256_16')}), not "
            f"{manifest['ckpt']} (sha {manifest['ckpt_sha256_16']})"
        )
    old, new = prior.get("config", {}), manifest["config"]
    differ = sorted(
        k
        for k in (old.keys() | new.keys()) - RESUME_FREE_KEYS
        if old.get(k, "<absent>") != new.get(k, "<absent>")
    )
    if differ:
        raise SystemExit(
            "cannot resume: the generation config differs from the corpus's: "
            + ", ".join(
                f"{k} {old.get(k, '<absent>')!r} -> {new.get(k, '<absent>')!r}"
                for k in differ
            )
        )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True, help="frozen theta_k checkpoint")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--workers", type=int, default=default_of(CorpusArgs, "workers"))
    ap.add_argument(
        "--torch-threads", type=int, default=default_of(CorpusArgs, "torch_threads")
    )
    ap.add_argument("--seed", type=int, default=default_of(CorpusArgs, "seed"))
    ap.add_argument(
        "--shard-games", type=int, default=default_of(CorpusArgs, "shard_games")
    )
    ap.add_argument(
        "--no-oracle",
        dest="collect_oracle",
        action="store_false",
        default=default_of(CorpusArgs, "collect_oracle"),
    )
    ap.add_argument("--iters", type=int, default=default_of(CorpusArgs, "iters"))
    ap.add_argument(
        "--iters-schedule",
        default=default_of(CorpusArgs, "iters_schedule"),
        help="trick-indexed committee budget for LEAD/FOLLOW nodes, e.g. "
        "'t0-lead:1024,t1-lead:512' (§20.13 addendum 29 + amendment: 256 does "
        "not resolve the lead conventions; t0 leads want 1024, t1 leads 512; "
        "leads are ~5.5%% of searched nodes per trick, so this costs ~+22%%). "
        "Unlisted nodes run at --iters",
    )
    ap.add_argument(
        "--replicates", type=int, default=default_of(CorpusArgs, "replicates")
    )
    ap.add_argument(
        "--d-rollout", type=int, default=default_of(CorpusArgs, "d_rollout")
    )
    ap.add_argument(
        "--shrink-nu", type=float, default=default_of(CorpusArgs, "shrink_nu")
    )
    ap.add_argument(
        "--shrink-s2-global",
        type=float,
        default=default_of(CorpusArgs, "shrink_s2_global"),
    )
    # §17.2 schedule
    ap.add_argument("--p-base", type=float, default=default_of(CorpusArgs, "p_base"))
    ap.add_argument(
        "--boost-lead", type=float, default=default_of(CorpusArgs, "boost_lead")
    )
    ap.add_argument(
        "--boost-cs", type=float, default=default_of(CorpusArgs, "boost_cs")
    )
    ap.add_argument("--p-min", type=float, default=default_of(CorpusArgs, "p_min"))
    ap.add_argument("--p-max", type=float, default=default_of(CorpusArgs, "p_max"))
    ap.add_argument(
        "--search-leasters",
        action="store_true",
        default=default_of(CorpusArgs, "search_leasters"),
        help="search leaster play nodes too, with rollouts to the end of the "
        "hand; without it leaster play is a retention row (the recipe before "
        "Sheepshead_2.0_Plan_202611 section 4)",
    )
    ap.add_argument(
        "--search-calls",
        action="store_true",
        default=default_of(CorpusArgs, "search_calls"),
        help="search the picker's partner choice too, in both kinds of "
        "game; without it the choice is a retention row",
    )
    ap.add_argument(
        "--node-telemetry", default=default_of(CorpusArgs, "node_telemetry")
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        default=default_of(CorpusArgs, "resume"),
        help="continue an interrupted run in the same out-dir: play exactly "
        "the game indices its flushed shards lack, continuing its manifest "
        "and shard numbering (game-index seeding makes each index's deal "
        "and search draws independent of when it is played). Refuses "
        "a corpus from another checkpoint or generation config; without a "
        "manifest it starts fresh",
    )
    ap.add_argument(
        "--routed-encoder",
        nargs="?",
        const="mps",
        default=default_of(CorpusArgs, "routed_encoder"),
        help="route >=16-row encodes to a compiled shadow (§16.6 throughput)",
    )
    ap.add_argument(
        "--play-weight-exponent",
        type=float,
        default=default_of(CorpusArgs, "play_weight_exponent"),
        help="weight the search's worlds by each play's probability to this "
        "power (ISMCTSConfig.play_weight_exponent); 0 weights by bids alone",
    )
    ap.add_argument(
        "--pool-ess-fraction",
        type=float,
        default=default_of(CorpusArgs, "pool_ess_fraction"),
        help="grow each search's world pool until its effective sample size "
        "is this share of the iterations; 0 keeps one world per iteration",
    )
    ap.add_argument(
        "--pool-max-worlds",
        type=int,
        default=default_of(CorpusArgs, "pool_max_worlds"),
        help="the most worlds --pool-ess-fraction may grow a pool to",
    )
    ap.add_argument(
        "--policy-discards",
        action="store_true",
        default=default_of(CorpusArgs, "policy_discards"),
        help="let the policy choose the picker's bury in the search's worlds "
        "(ISMCTSConfig.policy_discards) instead of a random one",
    )
    return ap


def main(argv=None) -> int:
    args = parse(build_parser(), CorpusArgs, argv)

    os.makedirs(args.out_dir, exist_ok=True)
    init_args = {
        "ckpt": args.ckpt,
        "seed": args.seed,
        "torch_threads": args.torch_threads,
        "collect_oracle": args.collect_oracle,
        "iters": args.iters,
        "iters_schedule": args.iters_schedule,
        "replicates": args.replicates,
        "d_rollout": args.d_rollout,
        "shrink_nu": args.shrink_nu,
        "shrink_s2_global": args.shrink_s2_global,
        "p_base": args.p_base,
        "boost_lead": args.boost_lead,
        "boost_cs": args.boost_cs,
        "p_min": args.p_min,
        "p_max": args.p_max,
        "routed_encoder": args.routed_encoder,
        "search_leasters": args.search_leasters,
        "search_calls": args.search_calls,
        "play_weight_exponent": args.play_weight_exponent,
        "pool_ess_fraction": args.pool_ess_fraction,
        "pool_max_worlds": args.pool_max_worlds,
        "policy_discards": args.policy_discards,
    }

    import torch

    manifest = {
        "row_schema": ROW_SCHEMA_VERSION,
        "ckpt": args.ckpt,
        "ckpt_sha256_16": file_sha16(args.ckpt),
        "git_rev": _git_rev(),
        "config": {k: v for k, v in vars(args).items() if k != "out_dir"},
        "games": 0,
        "kept_games": 0,
        "episodes": 0,
        "classes": {},
        "gap_percentiles": None,
        "shards": [],
    }
    all_gaps: list[float] = []
    class_totals: dict[str, dict] = defaultdict(
        lambda: {"nodes": 0, "searched": 0, "resolved": 0, "unresolved": 0, "failed": 0}
    )
    shard_idx = 0
    kept = 0
    done_games: set[int] = set()
    prior_path = os.path.join(args.out_dir, "manifest.json")
    if args.resume and os.path.exists(prior_path):
        # Resume: continue the prior invocation's manifest, totals and shard
        # numbering. Only whole flushed shards survive a kill; games past
        # the last flush are replayed. A shard written after the manifest's
        # last update is overwritten in place (same index).
        with open(prior_path) as f:
            prior = json.load(f)
        check_resumable(prior, manifest)
        done_games = flushed_games(args.out_dir, prior)
        for key in ("games", "kept_games", "episodes"):
            manifest[key] = prior.get(key, 0)
        manifest["shards"] = prior["shards"]
        manifest["resumes"] = prior.get("resumes", []) + [
            {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "games_done": len(done_games),
                "git_rev": manifest["git_rev"],
            }
        ]
        for cls, c in prior.get("classes", {}).items():
            class_totals[cls].update(c)
        shard_idx = len(prior["shards"])
        kept = prior["kept_games"]
        if prior.get("git_rev") != manifest["git_rev"]:
            print(
                f"[resume] WARNING: corpus begun at git {prior.get('git_rev')}, "
                f"resuming at {manifest['git_rev']}",
                flush=True,
            )

    # Deterministic task schedule: modes alternate by game index, and
    # everything a game draws is seeded by that index, so a resumed run
    # plays the same game for the same index.
    tasks = [
        (g, PARTNER_BY_CALLED_ACE if g % 2 == 0 else PARTNER_BY_JD)
        for g in range(args.games)
        if g not in done_games
    ]
    if done_games:
        print(
            f"[resume] {len(done_games)} games in {shard_idx} flushed shards; "
            f"playing the {len(tasks)} missing",
            flush=True,
        )

    if args.node_telemetry and done_games and os.path.exists(args.node_telemetry):
        # Keep only the telemetry of flushed games (the rest belong to games
        # whose episodes died in the unflushed buffer, and are replayed),
        # then append.
        with open(args.node_telemetry) as f:
            keep_lines = [
                line for line in f if json.loads(line).get("game") in done_games
            ]
        with open(args.node_telemetry, "w") as f:
            f.writelines(keep_lines)
        all_gaps.extend(
            row["gap"]
            for row in map(json.loads, keep_lines)
            if row.get("w") is not None and row["w"] > 0.0 and row.get("gap")
        )
        telemetry_f = open(args.node_telemetry, "a", buffering=1 << 20)
    else:
        telemetry_f = (
            open(args.node_telemetry, "w", buffering=1 << 20)
            if args.node_telemetry
            else None
        )
    shard_episodes: list = []
    shard_meta: list = []
    done = 0
    t_start = time.time()

    def flush_shard():
        nonlocal shard_idx, shard_episodes, shard_meta
        if not shard_episodes:
            return
        path = os.path.join(args.out_dir, f"corpus_{shard_idx:04d}.pt")
        torch.save({"episodes": shard_episodes, "games": shard_meta}, path + ".tmp")
        os.replace(path + ".tmp", path)
        manifest["shards"].append(
            {
                "path": os.path.basename(path),
                "episodes": len(shard_episodes),
                "games": sorted(g["game"] for g in shard_meta),
            }
        )
        shard_idx += 1
        shard_episodes = []
        shard_meta = []
        if telemetry_f is not None:
            # Telemetry durability is shard-granular: resume drops the rows
            # of unflushed games, so flushing between shards buys nothing and costs
            # one fs event per game (fseventsd fan-out to every watcher).
            telemetry_f.flush()

    def write_manifest():
        for cls, c in class_totals.items():
            manifest["classes"][cls] = dict(c)
        if all_gaps:
            qs = np.percentile(all_gaps, [10, 25, 50, 75, 90, 99])
            manifest["gap_percentiles"] = {
                p: float(v) for p, v in zip([10, 25, 50, 75, 90, 99], qs)
            }
        write_json_atomically(os.path.join(args.out_dir, "manifest.json"), manifest)

    ctx = get_context("spawn")
    with ctx.Pool(
        processes=args.workers, initializer=worker_init, initargs=(init_args,)
    ) as pool:
        # A searched game takes a minute or two; an hour without one is a
        # lost worker. --resume then replays only the unflushed games.
        for res in results_within(
            pool.imap_unordered(play_corpus_game, tasks, chunksize=1),
            len(tasks),
            3600.0,
            "corpus game",
        ):
            done += 1
            manifest["games"] += 1
            kept += 1
            manifest["kept_games"] = kept
            manifest["episodes"] += len(res["episodes"])
            for cls, c in res["counts"].items():
                tot = class_totals[cls]
                for k in tot:
                    tot[k] += c[k]
            all_gaps.extend(res["gaps"])
            if telemetry_f is not None:
                for row in res["telemetry"]:
                    telemetry_f.write(json.dumps(row) + "\n")
            shard_episodes.extend(res["episodes"])
            shard_meta.append(
                {
                    "game": res["game"],
                    "mode": res["mode"],
                    "is_leaster": res["is_leaster"],
                    "alone_called": res["alone_called"],
                }
            )
            if len(shard_meta) >= args.shard_games:
                flush_shard()
                write_manifest()
            if done % 25 == 0 or done == len(tasks):
                searched = sum(c["searched"] for c in class_totals.values())
                resolved = sum(c["resolved"] for c in class_totals.values())
                rate = done / max(time.time() - t_start, 1e-9)
                print(
                    f"[{done}/{len(tasks)} games, {rate:.2f} g/s] "
                    f"searched {searched} resolved {resolved} "
                    f"unresolved {sum(c['unresolved'] for c in class_totals.values())} "
                    f"failed {sum(c['failed'] for c in class_totals.values())}",
                    flush=True,
                )
    flush_shard()
    write_manifest()
    if telemetry_f is not None:
        telemetry_f.close()
    print(
        f"DONE: {kept} games kept, {manifest['episodes']} episodes, "
        f"{shard_idx} shards -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
