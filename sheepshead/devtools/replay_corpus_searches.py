#!/usr/bin/env python3
"""Search a stored corpus's games again and compare every searched node.

Each game is replayed along its stored actions: the corpus generator runs
as it did (same seed, the same per-game random streams), but at every
decision the agent's sampled action is replaced by the stored one. The
policy at each decision must match the stored anchor, which catches a
replay that drifted. Then each row's search fields (search_n, search_q,
search_gap, search_prior) and partition (searched or not) are compared.

The search's own draws depend only on the sequence of decisions, so on
unchanged code every node reproduces exactly. The agent's sampled actions
do not take part: a wider action table draws differently from torch's
sampler, but the stored actions are replayed.

Usage:
    python -m sheepshead.devtools.replay_corpus_searches \\
        --corpus-dir runs/.../corpus --games 60 --skip 58,242 --workers 4 \\
        --out report.json
"""

import argparse
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

from sheepshead.game import PARTNER_BY_CALLED_ACE, PARTNER_BY_JD
from sheepshead.rl.corpus_rows import load_shard, shard_paths
from sheepshead.training import distill_corpus

FIELDS = ("search_n", "search_q", "search_gap", "search_prior")


def stored_games(corpus_dir: str, wanted: set[int]) -> dict[int, dict]:
    """The stored record of each wanted game: its mode and, per seat, the
    action rows in order. Shards hold games in completion order."""
    found = {}
    for path in shard_paths(corpus_dir):
        shard = load_shard(path)
        episodes, games = shard["episodes"], shard["games"]
        if len(episodes) != 5 * len(games):
            raise ValueError(f"{path}: {len(episodes)} episodes for {len(games)} games")
        for i, meta in enumerate(games):
            if meta["game"] not in wanted:
                continue
            seats = [
                [_row(ev) for ev in episodes[5 * i + s] if ev["kind"] == "action"]
                for s in range(5)
            ]
            found[meta["game"]] = {
                "mode": meta["mode"],
                "is_leaster": meta["is_leaster"],
                "seats": seats,
            }
        if len(found) == len(wanted):
            break
    return found


def _row(ev: dict) -> dict:
    keep = ("action", "anchor_probs", "distill_set", *FIELDS)
    return {k: ev.get(k) for k in keep}


def _replay(task: tuple) -> dict:
    game_idx, record = task
    agent = distill_corpus._W["agent"]
    queues = [iter(rows) for rows in record["seats"]]
    act = type(agent).act
    anchor_gap = [0.0]

    def replayed_act(state, valid_actions, player_id: int, deterministic=False):
        _, log_prob, value = act(agent, state, valid_actions, player_id, deterministic)
        stored = next(queues[player_id - 1])
        if stored["action"] not in valid_actions:
            raise RuntimeError(f"game {game_idx}: stored action is not legal")
        anchor = stored["anchor_probs"]
        if anchor is not None:
            probs = agent.last_action_probs
            acts = sorted(valid_actions)
            a = np.clip([float(probs[i - 1]) for i in acts], 1e-12, None)
            gap = float(np.abs(a / a.sum() - np.asarray(anchor)).max())
            anchor_gap[0] = max(anchor_gap[0], gap)
        return stored["action"], log_prob, value

    agent.act = replayed_act
    try:
        mode = PARTNER_BY_CALLED_ACE if record["mode"] == "called" else PARTNER_BY_JD
        res = distill_corpus.play_corpus_game((game_idx, mode))
    finally:
        del agent.act
    nodes = []
    for seat, (old_rows, new_ep) in enumerate(zip(record["seats"], res["episodes"])):
        new_rows = [_row(ev) for ev in new_ep if ev["kind"] == "action"]
        if len(new_rows) != len(old_rows):
            raise RuntimeError(f"game {game_idx} seat {seat + 1}: row counts differ")
        for k, (old, new) in enumerate(zip(old_rows, new_rows)):
            if old["distill_set"] != "searched" and new["distill_set"] != "searched":
                continue
            node = {"game": game_idx, "seat": seat + 1, "row": k}
            node["set"] = [old["distill_set"], new["distill_set"]]
            if old["distill_set"] == new["distill_set"] == "searched":
                node["n_equal"] = old["search_n"] == new["search_n"]
                for f in ("search_q", "search_gap", "search_prior"):
                    node[f] = float(np.abs(np.subtract(old[f], new[f])).max())
                node["q"] = [old["search_q"], new["search_q"]]
            nodes.append(node)
    return {"game": game_idx, "anchor_gap": anchor_gap[0], "nodes": nodes}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--games", type=int, required=True, help="the first N game numbers")
    ap.add_argument(
        "--skip", default="", help="game numbers to leave out, comma-separated"
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    with open(os.path.join(args.corpus_dir, "manifest.json")) as f:
        config = json.load(f)["config"]
    skip = {int(g) for g in args.skip.split(",") if g}
    wanted = set(range(args.games)) - skip
    records = stored_games(args.corpus_dir, wanted)
    if set(records) != wanted:
        raise SystemExit(f"games not in the corpus: {sorted(wanted - set(records))}")
    init_args = {**config, "node_telemetry": None}
    tasks = sorted(records.items())
    with get_context("spawn").Pool(
        args.workers, initializer=distill_corpus.worker_init, initargs=(init_args,)
    ) as pool:
        results = list(pool.imap_unordered(_replay, tasks, chunksize=1))

    nodes = [n for r in results for n in r["nodes"]]
    both = [n for n in nodes if n["set"] == ["searched", "searched"]]
    report = {
        "games": len(results),
        "leasters": sum(records[g]["is_leaster"] for g in records),
        "modes": {
            m: sum(r["mode"] == m for r in records.values()) for m in ("called", "jd")
        },
        "max_anchor_gap": max(r["anchor_gap"] for r in results),
        "nodes": len(nodes),
        "searched_in_both": len(both),
        "set_differs": [n for n in nodes if n["set"][0] != n["set"][1]],
        "search_n_differs": sum(not n["n_equal"] for n in both),
        "max_diff": {
            f: max((n[f] for n in both), default=0.0)
            for f in ("search_q", "search_gap", "search_prior")
        },
        "differing_nodes": [
            n for n in both if not n["n_equal"] or n["search_q"] or n["search_gap"]
        ],
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    summary = {
        k: v for k, v in report.items() if k not in ("differing_nodes", "set_differs")
    }
    summary["set_differs"] = len(report["set_differs"])
    summary["differing_nodes"] = len(report["differing_nodes"])
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
