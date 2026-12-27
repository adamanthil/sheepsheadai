#!/usr/bin/env python3
"""Search labels for the picker's partner call (Sheepshead_3.0_Plan_202612
section 10).

Policy iteration's corpus searches plays and holds every bidding decision
to the policy that played it, so nothing there teaches the call. This
stage does: it deals called-ace hands, lets the frozen policy bid, searches
the picker's call as the corpus searches a play, and stops the hand there.

Each line of ``labels.jsonl`` is one searched call: the deal (its index
under the run's seed), the public actions before the call, the legal calls,
theta_k's act-time policy over them (``anchor_probs``) and the committee's
pooled evidence (``CommitteeSummary.as_row_fields``). The hand itself is
not stored. ``replay_to_call`` deals it again, under any renaming of the
fail suits.

The fail suits are interchangeable under the rules, so a searched call
holds for the same deal under all six ways of naming clubs, spades and
hearts (``FAIL_SUIT_RENAMINGS``), with its calls renamed to match. One
search is then six examples that agree on everything but the names.

Usage:
  uv run python -m sheepshead.training.call_labels \\
      --ckpt runs/rc/pi/iter1/final.pt --out-dir runs/rc/pi/iter2/calls \\
      --deals 40000 --workers 8 --iters 256
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from multiprocessing import get_context

import numpy as np

from sheepshead.agent.observation import observation_for
from sheepshead.game import ACTION_IDS, ACTIONS, PARTNER_BY_CALLED_ACE, TRUMP, turns
from sheepshead.rl.atomic_files import write_json_atomically
from sheepshead.rl.training_utils import results_within
from sheepshead.search.decisions import infer_head
from sheepshead.training.distill_corpus import (
    CorpusArgs,
    acting_agent,
    corpus_game,
    file_sha16,
    search_node,
    worker_init,
)
from sheepshead.training.stage_args import default_of, parse

LABELS_FILE = "labels.jsonl"

# Every way of naming the fail suits, the identity first.
FAIL_SUIT_RENAMINGS = tuple(
    dict(zip("CSH", names)) for names in itertools.permutations("CSH")
)

_TRUMP = frozenset(TRUMP)


@dataclass
class CallLabelArgs:
    """The stage's arguments; ``build_parser`` documents each."""

    ckpt: str
    out_dir: str
    deals: int
    workers: int = CorpusArgs.workers
    seed: int = CorpusArgs.seed
    iters: int = CorpusArgs.iters
    d_rollout: int = CorpusArgs.d_rollout
    play_weight_exponent: float = CorpusArgs.play_weight_exponent
    pool_ess_fraction: float = CorpusArgs.pool_ess_fraction
    pool_max_worlds: int = CorpusArgs.pool_max_worlds
    policy_discards: bool = CorpusArgs.policy_discards


# --------------------------------------------------------------------------- #
# Renaming the fail suits
# --------------------------------------------------------------------------- #
def rename_card(card: str, renaming: dict[str, str]) -> str:
    """``card`` with its fail suit renamed; trump keeps its name."""
    return card if card in _TRUMP else card[:-1] + renaming[card[-1]]


def rename_action(action_id: int, renaming: dict[str, str]) -> int:
    """The same action once the fail suits are renamed."""
    words = ACTIONS[action_id - 1].split()
    if words[0] in ("CALL", "BURY", "UNDER", "PLAY") and words[1] != "UNDER":
        words[1] = rename_card(words[1], renaming)
    return ACTION_IDS[" ".join(words)]


def _rename_deal(game, renaming: dict[str, str]) -> None:
    """Rename the fail suits of a deal nobody has acted on yet, in place."""

    def renamed(cards):
        return [rename_card(card, renaming) for card in cards]

    game.deck = renamed(game.deck)
    game.blind = renamed(game.blind)
    for player in game.players:
        player.initial_hand = renamed(player.initial_hand)
        player.hand = renamed(player.hand)


def replay_to_call(
    base_seed: int, label: dict, agent, renaming: dict[str, str] | None = None
) -> list[tuple[dict, list[int]]]:
    """The picker's decisions of a labeled deal up to and including the
    call, as (observation, sorted legal actions), with the fail suits
    renamed throughout. The seat has nothing to remember before its first
    decision, so the list is a whole episode opening."""
    game, _ = corpus_game(base_seed, label["deal"], PARTNER_BY_CALLED_ACE)
    if renaming is not None:
        _rename_deal(game, renaming)
    steps = []
    for seat, action in label["public"]:
        player = game.players[seat - 1]
        if seat == label["picker"]:
            steps.append(
                (observation_for(player, agent), sorted(player.get_valid_action_ids()))
            )
        player.act(action)
    picker = game.players[label["picker"] - 1]
    steps.append(
        (observation_for(picker, agent), sorted(picker.get_valid_action_ids()))
    )
    return steps


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
def label_deal(task: tuple[int, int]) -> dict | None:
    """Bid deal ``task[1]`` of seed ``task[0]`` with the worker's policy and
    search its call. None when nobody picks, the call is forced, or the
    search returns nothing usable."""
    base_seed, deal = task
    agent = acting_agent()
    game, det_rng = corpus_game(base_seed, deal, PARTNER_BY_CALLED_ACE)
    agent.reset_recurrent_state()
    public: list[tuple[int, int]] = []
    for player, valid_actions in turns(game):
        head = infer_head(valid_actions)
        if head not in ("pick", "partner"):
            return None  # a leaster, or a hand with a single way to call
        state = observation_for(player, agent)
        action, _, _ = agent.act(state, valid_actions, player.position)
        if head == "partner":
            if len(valid_actions) < 2:
                return None
            legal = sorted(valid_actions)
            stash = agent.last_action_probs
            assert stash is not None  # worker_init turns the stash on
            anchor = np.clip([float(stash[a - 1]) for a in legal], 1e-12, None)
            summary, _ = search_node(game, player, valid_actions, public, det_rng)
            if summary is None:
                return None
            return {
                "deal": deal,
                "picker": player.position,
                "public": public,
                "valid_actions": legal,
                "anchor_probs": [float(p) for p in anchor / anchor.sum()],
                **summary.as_row_fields(),
            }
        public.append((player.position, action))
        player.act(action)
    return None


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def read_labels(out_dir: str) -> tuple[dict, list[dict]]:
    """(manifest, labels) of a finished stage."""
    with open(os.path.join(out_dir, "manifest.json")) as f:
        manifest = json.load(f)
    with open(os.path.join(out_dir, LABELS_FILE)) as f:
        return manifest, [json.loads(line) for line in f]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])

    def option(name: str, kind: type, text: str) -> None:
        dest = name.strip("-").replace("-", "_")
        ap.add_argument(
            name, type=kind, default=default_of(CallLabelArgs, dest), help=text
        )

    ap.add_argument("--ckpt", required=True, help="frozen theta_k checkpoint")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--deals",
        type=int,
        required=True,
        help="hands to deal; those nobody picks give no label",
    )
    option("--workers", int, "worker processes")
    option("--seed", int, "seed of the deals and the searches")
    option("--iters", int, "search iterations per call")
    option("--d-rollout", int, "the picker's own plays rolled out before a leaf")
    option("--play-weight-exponent", float, "as in distill_corpus")
    option("--pool-ess-fraction", float, "as in distill_corpus")
    option("--pool-max-worlds", int, "as in distill_corpus")
    ap.add_argument(
        "--policy-discards",
        action="store_true",
        default=default_of(CallLabelArgs, "policy_discards"),
        help="as in distill_corpus",
    )
    return ap


def main(argv=None) -> int:
    args = parse(build_parser(), CallLabelArgs, argv)
    os.makedirs(args.out_dir, exist_ok=True)
    labels_path = os.path.join(args.out_dir, LABELS_FILE)
    if os.path.exists(labels_path):
        raise SystemExit(f"{labels_path} exists: give a new --out-dir")
    # The search is the corpus's; everything not listed here is its default.
    search = asdict(
        CorpusArgs(
            ckpt=args.ckpt,
            out_dir=args.out_dir,
            games=args.deals,
            seed=args.seed,
            iters=args.iters,
            replicates=1,
            d_rollout=args.d_rollout,
            play_weight_exponent=args.play_weight_exponent,
            pool_ess_fraction=args.pool_ess_fraction,
            pool_max_worlds=args.pool_max_worlds,
            policy_discards=args.policy_discards,
        )
    )
    labels = 0
    start = time.time()
    with (
        open(labels_path + ".tmp", "w") as out,
        get_context("spawn").Pool(
            processes=args.workers, initializer=worker_init, initargs=(search,)
        ) as pool,
    ):
        tasks = [(args.seed, deal) for deal in range(args.deals)]
        results = pool.imap_unordered(label_deal, tasks, chunksize=1)
        for done, label in enumerate(
            results_within(results, len(tasks), 600.0, "searched call"), start=1
        ):
            if label is not None:
                out.write(json.dumps(label) + "\n")
                labels += 1
            if done % 500 == 0 or done == len(tasks):
                out.flush()
                rate = done / max(time.time() - start, 1e-9)
                print(
                    f"[{done}/{len(tasks)} deals, {rate:.1f}/s] {labels} calls",
                    flush=True,
                )
    write_json_atomically(
        os.path.join(args.out_dir, "manifest.json"),
        {
            "ckpt_sha256_16": file_sha16(args.ckpt),
            "labels": labels,
            "config": asdict(args),
        },
    )
    os.replace(labels_path + ".tmp", labels_path)
    print(f"DONE: {labels} searched calls -> {labels_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
