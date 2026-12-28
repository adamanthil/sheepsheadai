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
             rows come in. Searched partner choices are read as a group of
             their own (``calls``), and again for the called suit alone
             (``called_suit``: the miss among the calls once one is made,
             which going alone less cannot improve); every other group is plays.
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

Both also read the void follows (``void_follows``) by class, the called
trick's two and its untrumped neighbours: the probability of throwing off a
fail card at temperature 1 (the battery reports the deployed temperature, so
the two differ), against the chunk's target in the check, before and after
training in sharpness. Whether the neighbours settle near their targets
before the called trick's fail-off comes down is the question they answer.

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
from sheepshead.game import ACTIONS, TRUMP_SET
from sheepshead.rl.atomic_files import write_json_atomically
from sheepshead.search.decisions import infer_head
from sheepshead.training.policy_iteration import load_games, store_episodes
from sheepshead.training.void_follows import CALLED_TRICK, void_follow_class

SCORE_PER_Q = 12.0
BUFFER_EPISODES = 250
BATCH_SEGMENTS = 32

Key = tuple[int, int]  # (episode index, action ordinal)

# The void-follow classes read on their own; the others are rare or not in
# question.
VOID_FOLLOW_CLASSES = (
    f"{CALLED_TRICK}/defender_behind",
    f"{CALLED_TRICK}/last_defender",
    "other/teammate/untrumped",
    "other/picker_side/untrumped",
)
# Plays of a fail card (the under is one).
FAIL_PLAYS = frozenset(
    i + 1
    for i, name in enumerate(ACTIONS)
    if name.startswith("PLAY ") and name[5:] not in TRUMP_SET
)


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


def _targeted(ev: dict) -> bool:
    return ev.get("distill_set") == "targeted"


def _searched(ev: dict) -> bool:
    """A searched play."""
    return _targeted(ev) and infer_head(ev["valid_actions"]) == "play"


def _searched_call(ev: dict) -> bool:
    return _targeted(ev) and infer_head(ev["valid_actions"]) == "partner"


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


def fail_off(probs, legal: list[int]) -> float:
    """The probability, over the sorted legal ``legal``, of playing a fail
    card."""
    return float(sum(p for p, a in zip(probs, sorted(legal)) if a in FAIL_PLAYS))


def _by_class(rows: list) -> dict[str, list]:
    out: dict[str, list] = {cls: [] for cls in VOID_FOLLOW_CLASSES}
    for row in rows:
        cls = void_follow_class(row[2])
        if cls in out:
            out[cls].append(row)
    return out


def void_follow_check(rows: list, read: dict[str, dict]) -> dict:
    """Each class's fail-off for every read policy and for the target,
    the first policy's gap to the target and each policy's score missed,
    all clustered by game. An empty class has rows 0 and no means."""
    out = {}
    for cls, chosen in _by_class(rows).items():
        games = [game for _, game, _ in chosen]

        def mean(value) -> dict:
            return clustered_mean([value(key, ev) for key, _, ev in chosen], games)

        stats: dict = {"rows": len(chosen), "games": len(set(games))}
        stats["fail_off"] = {
            name: mean(lambda key, ev, r=r: fail_off(r[key], ev["valid_actions"]))
            for name, r in read.items()
        } | {
            "target": mean(
                lambda key, ev: fail_off(ev["search_target"], ev["valid_actions"])
            )
        }
        stats["in_minus_target"] = mean(
            lambda key, ev: (
                fail_off(read["in"][key], ev["valid_actions"])
                - fail_off(ev["search_target"], ev["valid_actions"])
            )
        )
        stats["miss"] = {
            name: mean(lambda key, ev, r=r: miss(r[key], np.asarray(ev["search_q"])))
            for name, r in read.items()
        }
        out[cls] = stats
    return out


def void_follow_shift(rows: list, before: dict, after: dict) -> dict:
    """Each class's mean fail-off before and after an update."""
    out = {}
    for cls, chosen in _by_class(rows).items():
        out[cls] = {
            "rows": len(chosen),
            "fail_off_in": _mean(
                fail_off(before[key], ev["valid_actions"]) for key, _, ev in chosen
            ),
            "fail_off_out": _mean(
                fail_off(after[key], ev["valid_actions"]) for key, _, ev in chosen
            ),
        }
    return out


def miss(probs: np.ndarray, q: np.ndarray) -> float:
    """Expected score missed against the best play, in game score."""
    return float(SCORE_PER_Q * (probs * (q.max() - q)).sum())


def _call_options(ev: dict) -> list[int]:
    """Where the row's calls sit among its legal actions, ALONE left out."""
    return [
        i
        for i, a in enumerate(sorted(ev["valid_actions"]))
        if ACTIONS[a - 1].startswith("CALL ")
    ]


def _row_miss(probs: np.ndarray, ev: dict) -> float:
    return miss(probs, np.asarray(ev["search_q"]))


def called_suit_miss(probs: np.ndarray, ev: dict) -> float:
    """The score missed among the calls alone, given that one is made."""
    calls = _call_options(ev)
    p = np.clip(probs[calls], 1e-12, None)
    return miss(p / p.sum(), np.asarray(ev["search_q"])[calls])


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
    calls = list(_rows(episodes, games, _searched_call))
    policies = {"in": policy} | ({"prev": previous} if previous else {})
    read = {
        name: policy_rows(ckpt, episodes, _targeted) for name, ckpt in policies.items()
    }
    out: dict = {"policies": policies, "rows": len(rows)}
    called_trick = [row for row in rows if _called(row[2])]
    called_suit = [row for row in calls if len(_call_options(row[2])) > 1]
    for group, chosen, missed in (
        ("all", rows, _row_miss),
        (CALLED_TRICK, called_trick, _row_miss),
        ("calls", calls, _row_miss),
        ("called_suit", called_suit, called_suit_miss),
    ):
        stats = {}
        for name in policies:
            values = [missed(read[name][key], ev) for key, _, ev in chosen]
            stats[name] = clustered_mean(values, [game for _, game, _ in chosen])
        if previous:
            diff = [
                missed(read["in"][key], ev) - missed(read["prev"][key], ev)
                for key, _, ev in chosen
            ]
            stats["in_minus_prev"] = clustered_mean(
                diff, [game for _, game, _ in chosen]
            )
        out[group] = stats
    out["void_follows"] = void_follow_check(rows, read)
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
    calls = list(_rows(episodes, games, _searched_call))
    retained = list(_rows(episodes, games, _retention))

    def either(ev: dict) -> bool:
        return _targeted(ev) or _retention(ev)

    p_in = policy_rows(policy_in, episodes, either)
    p_out = policy_rows(policy_out, episodes, either)
    out: dict = {"policies": {"in": policy_in, "out": policy_out, "theta0": theta0}}
    called_trick = [row for row in searched if _called(row[2])]
    for group, chosen in (
        ("all", searched),
        (CALLED_TRICK, called_trick),
        ("calls", calls),
    ):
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
    out["void_follows"] = void_follow_shift(searched, p_in, p_out)
    if fixed and fixed_games:
        with open(fixed_games) as f:
            held = set(json.load(f)["games"])
        f_eps, f_games = _flatten(fixed, only=held)
        f_rows = list(_rows(f_eps, f_games, _searched))
        f_out = policy_rows(policy_out, f_eps, _searched)
        f_ref = policy_rows(theta0, f_eps, _searched)
        f_in = policy_rows(policy_in, f_eps, _searched)
        out["fixed"] = {}
        for group, member in (("all", lambda ev: True), (CALLED_TRICK, _called)):
            chosen = [key for key, _, ev in f_rows if member(ev)]
            out["fixed"][group] = {
                "rows": len(chosen),
                "entropy_out": _mean(entropy(f_out[key]) for key in chosen),
                "kl_out_theta0": _mean(kl(f_out[key], f_ref[key]) for key in chosen),
            }
        out["fixed"]["void_follows"] = void_follow_shift(f_rows, f_in, f_out)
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
