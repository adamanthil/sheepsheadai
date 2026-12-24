"""The two reads around each policy-iteration update. Neither gates
anything: the iteration's cert and its head-to-head decide; these are
early warnings, shown in the program's status and report.

  check      Before an update trains on its new chunk, the policy that
             played the chunk (P_in) and the one before it (P_prev) read
             the chunk's searched rows: each one's expected score missed
             against the search's best play, sum_a pi(a) (Q_max - Q(a)).
             Neither has trained on these deals, so the paired difference
             says whether the last update helped. The rows are positions
             P_in's own play reached, so the comparison is on P_in's
             ground; its standard error is clustered by game, the unit the
             rows come in.
  sharpness  After the update, P_out against P_in on the same chunk: the
             entropy of P_out and of the targets on the searched rows and
             KL(P_out || P_in), overall and on the called trick, and
             KL(P_out || P_in) on the retention rows by bidding head. Then
             P_out on one fixed set of positions, the first update's
             held-out games: its entropy and KL(P_out || theta_0). The
             expected-Q term pushes past its target and each policy is the
             next prior, so sharpening could build up over updates; the
             fixed positions keep that trend apart from changes in the
             games played.

Score is game score (search Q x 12), per searched decision.

Usage:
  python -m sheepshead.training.update_reads check --targeted DIR \\
      --policy P_IN [--previous P_PREV] --out check.json
  python -m sheepshead.training.update_reads sharpness --targeted DIR \\
      --policy-in P_IN --policy-out P_OUT --theta0 THETA0 \\
      --fixed DIR --fixed-games holdout_games.json --out sharpness.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Callable

import numpy as np
import torch

from sheepshead.agent.ppo import load_agent
from sheepshead.rl.atomic_files import write_json_atomically
from sheepshead.search.decisions import infer_head
from sheepshead.training.policy_iteration import load_games, store_episodes
from sheepshead.training.void_follows import CALLED_TRICK, void_follow_class

SCORE_PER_Q = 12.0
BUFFER_EPISODES = 250
BATCH_SEGMENTS = 32

Key = tuple[int, int]  # (episode index, action ordinal)


def policy_rows(
    ckpt: str, episodes: list, keep: Callable[[dict], bool]
) -> dict[Key, np.ndarray]:
    """``ckpt``'s probabilities over each kept row's legal actions (sorted
    ids), each episode read from its start with the policy's own memory,
    batched as the distillation batches."""
    agent = load_agent(ckpt)
    out: dict[Key, np.ndarray] = {}
    with torch.no_grad():
        for start in range(0, len(episodes), BUFFER_EPISODES):
            chunk = episodes[start : start + BUFFER_EPISODES]
            agent.reset_storage()
            store_episodes(agent, chunk)
            keys, sources = [], []
            for e_off, ep in enumerate(chunk):
                actions = [ev for ev in ep if ev["kind"] == "action"]
                keys += [(start + e_off, n) for n in range(len(actions))]
                sources += actions
            records = iter(zip(keys, sources))
            row_of = {
                i: next(records)
                for i, rec in enumerate(agent.events)
                if rec["kind"] == "action"
            }
            states, masks_t, kinds = agent._prepare_training_views()
            segments = agent._segments_from_events(kinds)
            for b in range(0, len(segments), BATCH_SEGMENTS):
                batch = segments[b : b + BATCH_SEGMENTS]
                minibatch = agent._build_minibatch_tensors(
                    batch, states, masks_t, kinds
                )
                forward = agent._forward_vectorized(
                    minibatch.states_seqs, minibatch.masks_bt
                )
                flat = agent._flatten_action_steps(minibatch, forward)
                if flat is None:
                    continue
                probs = torch.softmax(flat.logits_flat, dim=-1).cpu().numpy()
                rows = [
                    i for s, e in batch for i in range(s, e + 1) if kinds[i] == "action"
                ]
                for row, i in enumerate(rows):
                    key, ev = row_of[i]
                    if keep(ev):
                        legal = sorted(ev["valid_actions"])
                        out[key] = probs[row, [a - 1 for a in legal]].astype(np.float64)
    agent.reset_storage()
    return out


def _searched(ev: dict) -> bool:
    return ev.get("distill_set") == "targeted"


def _retention(ev: dict) -> bool:
    return ev.get("distill_set") == "retention"


def _rows(episodes: list, games: list[int], keep: Callable[[dict], bool]):
    """(key, game, event) for every kept action row."""
    for e_idx, ep in enumerate(episodes):
        actions = [ev for ev in ep if ev["kind"] == "action"]
        for n, ev in enumerate(actions):
            if keep(ev):
                yield (e_idx, n), games[e_idx], ev


def _flatten(corpus_dir: str, only: set[int] | None = None) -> tuple[list, list[int]]:
    """A corpus's episodes and each one's game number, all of its games or
    ``only`` those."""
    episodes, games = [], []
    for number, eps in load_games(corpus_dir):
        if only is not None and number not in only:
            continue
        episodes += eps
        games += [number] * len(eps)
    return episodes, games


def _called(ev: dict) -> bool:
    cls = void_follow_class(ev)
    return bool(cls and cls.startswith(CALLED_TRICK))


def miss(probs: np.ndarray, q: np.ndarray) -> float:
    """Expected score missed against the best play, in game score."""
    return float(SCORE_PER_Q * (probs * (q.max() - q)).sum())


def entropy(p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, None)
    return float(-(p * np.log(p)).sum())


def kl(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) over the same legal actions."""
    p, q = np.clip(p, 1e-12, None), np.clip(q, 1e-12, None)
    return float((p * (np.log(p) - np.log(q))).sum())


def clustered_mean(values: list[float], clusters: list[int]) -> dict:
    """Mean of ``values`` with its standard error clustered by ``clusters``
    (the ratio estimator over cluster sums)."""
    n = len(values)
    if n == 0:
        return {"mean": None, "se": None, "rows": 0, "games": 0}
    sums: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for v, c in zip(values, clusters):
        sums[c][0] += v
        sums[c][1] += 1.0
    mean = sum(values) / n
    g = len(sums)
    resid = sum((s - mean * m) ** 2 for s, m in sums.values())
    se = math.sqrt(g / (g - 1) * resid) / n if g > 1 else None
    return {"mean": mean, "se": se, "rows": n, "games": g}


def check(targeted: str, policy: str, previous: str | None) -> dict:
    episodes, games = _flatten(targeted)
    rows = list(_rows(episodes, games, _searched))
    policies = {"in": policy} | ({"prev": previous} if previous else {})
    read = {
        name: policy_rows(ckpt, episodes, _searched) for name, ckpt in policies.items()
    }
    out: dict = {"policies": policies, "rows": len(rows)}
    for group, member in (("all", lambda ev: True), (CALLED_TRICK, _called)):
        chosen = [(key, game, ev) for key, game, ev in rows if member(ev)]
        stats = {}
        for name in policies:
            values = [
                miss(read[name][key], np.asarray(ev["search_q"]))
                for key, _, ev in chosen
            ]
            stats[name] = clustered_mean(values, [game for _, game, _ in chosen])
        if previous:
            diff = [
                miss(read["in"][key], np.asarray(ev["search_q"]))
                - miss(read["prev"][key], np.asarray(ev["search_q"]))
                for key, _, ev in chosen
            ]
            stats["in_minus_prev"] = clustered_mean(
                diff, [game for _, game, _ in chosen]
            )
        out[group] = stats
    return out


def sharpness(
    targeted: str,
    policy_in: str,
    policy_out: str,
    theta0: str,
    fixed: str | None,
    fixed_games: str | None,
) -> dict:
    episodes, games = _flatten(targeted)
    searched = list(_rows(episodes, games, _searched))
    retained = list(_rows(episodes, games, _retention))

    def either(ev: dict) -> bool:
        return _searched(ev) or _retention(ev)

    p_in = policy_rows(policy_in, episodes, either)
    p_out = policy_rows(policy_out, episodes, either)
    out: dict = {"policies": {"in": policy_in, "out": policy_out, "theta0": theta0}}
    for group, member in (("all", lambda ev: True), (CALLED_TRICK, _called)):
        chosen = [(key, game, ev) for key, game, ev in searched if member(ev)]
        out[group] = {
            "rows": len(chosen),
            "entropy_out": _mean(entropy(p_out[key]) for key, _, _ in chosen),
            "entropy_target": _mean(
                entropy(np.asarray(ev["search_target"])) for _, _, ev in chosen
            ),
            "kl_out_in": _mean(kl(p_out[key], p_in[key]) for key, _, _ in chosen),
        }
    by_head: dict[str, list[float]] = defaultdict(list)
    for key, _, ev in retained:
        by_head[infer_head(ev["valid_actions"])].append(kl(p_out[key], p_in[key]))
    out["bidding_kl_out_in"] = {
        head: {"rows": len(v), "mean": _mean(v)} for head, v in sorted(by_head.items())
    }
    if fixed and fixed_games:
        with open(fixed_games) as f:
            held = set(json.load(f)["games"])
        f_eps, f_games = _flatten(fixed, only=held)
        f_rows = list(_rows(f_eps, f_games, _searched))
        f_out = policy_rows(policy_out, f_eps, _searched)
        f_ref = policy_rows(theta0, f_eps, _searched)
        out["fixed"] = {}
        for group, member in (("all", lambda ev: True), (CALLED_TRICK, _called)):
            chosen = [key for key, _, ev in f_rows if member(ev)]
            out["fixed"][group] = {
                "rows": len(chosen),
                "entropy_out": _mean(entropy(f_out[key]) for key in chosen),
                "kl_out_theta0": _mean(kl(f_out[key], f_ref[key]) for key in chosen),
            }
    return out


def _mean(values) -> float | None:
    values = list(values)
    return float(np.mean(values)) if values else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="read", required=True)
    c = sub.add_parser("check")
    c.add_argument("--targeted", required=True)
    c.add_argument("--policy", required=True)
    c.add_argument("--previous", default=None)
    c.add_argument("--out", required=True)
    s = sub.add_parser("sharpness")
    s.add_argument("--targeted", required=True)
    s.add_argument("--policy-in", required=True)
    s.add_argument("--policy-out", required=True)
    s.add_argument("--theta0", required=True)
    s.add_argument("--fixed", default=None)
    s.add_argument("--fixed-games", default=None)
    s.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.read == "check":
        result = check(args.targeted, args.policy, args.previous)
    else:
        result = sharpness(
            args.targeted,
            args.policy_in,
            args.policy_out,
            args.theta0,
            args.fixed,
            args.fixed_games,
        )
    write_json_atomically(args.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "policies"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
