#!/usr/bin/env python3
"""Do people defending throw an ace or ten on a hope more than the model
does, and does it pay? (notebooks/Human_Pair_Defense_202611.md §8)

Reads the finished hands that ``app/scripts/pair_defense.py export`` wrote
and finds every decision the blunder battery's ``speculative_schmear`` rule
names: the picker's side is winning, the defender cannot win the trick, and
a seat that may be a defender is still to act. At each one, with the model's
memory built over the hand as it was really played:

- the model's probability of the throw with the same cards, as deployed;
- for a person's decision, the hand played out twice from the cards as
  dealt, once from a throw and once from keeping the points, the model in
  every seat (argmax). The person's own card stands on the side they chose
  and the model's likeliest card on the other.

The playouts price a throw against AI-like play. They cannot see value that
exists only because the seat behind is a person.

Writes one JSON line per hand, with an empty list where no decision came up,
so the summary can also count hands without one.

Usage (from repo root):

    uv run python -m sheepshead.research.speculative_schmears \\
        --hands runs/human_pair_defense_202611/hands_20261226.jsonl \\
        --out runs/human_pair_defense_202611/schmears_1.1.jsonl
    uv run python -m sheepshead.research.speculative_schmears \\
        --summary runs/human_pair_defense_202611/schmears_1.1.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from sheepshead.agent.observation import observe_trick_end
from sheepshead.agent.ppo import PPOAgent
from sheepshead.agent.traced_game import StepInference, run_inference_step
from sheepshead.eval.blunder_battery.families import Hit, classify
from sheepshead.eval.blunder_battery.game_walk import cached_agent, map_chunks
from sheepshead.eval.blunder_battery.policy_read import named_play_probability
from sheepshead.eval.blunder_battery.trick_context import trick_context
from sheepshead.eval.fetch_models import load_manifest, verify
from sheepshead.game import ACTION_IDS, ACTION_LOOKUP, Game, Player, turns

FAMILY = "speculative_schmear"
DEFAULT_MODEL = "sheepsheadai-1.1-202611"
CPU = torch.device("cpu")

Row = dict[str, Any]


def dealt_game(hand: Row) -> Game:
    """The exported hand as it stood after the deal."""
    game = Game(
        double_on_the_bump=hand["double_on_the_bump"],
        partner_selection_mode=hand["mode"],
    )
    game.blind = list(hand["blind"])
    for player in game.players:
        cards = list(hand["hands"][str(player.position)])
        player.initial_hand = cards
        player.hand = cards[:]
    return game


def speculative_hit(game: Game, player: Player) -> Hit | None:
    ctx = trick_context(game, player)
    if ctx is None:
        return None
    return next((hit for f, hit in classify(ctx) if f.name == FAMILY), None)


def find_decisions(hand: Row) -> dict[int, Hit]:
    """Position in the hand's actions -> the rule's hit, for every
    speculative-schmear decision a seat made for itself."""
    game = dealt_game(hand)
    found = {}
    for k, (seat, action) in enumerate(hand["actions"]):
        player = game.players[seat - 1]
        hit = speculative_hit(game, player)
        if hit and k not in hand["by_ai"]:
            found[k] = hit
        player.act(action)
    return found


def play_out(agent: PPOAgent, game: Game, seat: int, card: str) -> float:
    """``seat``'s final score when it plays ``card`` and the model plays the
    rest. Leaves ``game`` and the agent's memories as they were."""
    memories = agent.snapshot_player_memories()
    branch = copy.deepcopy(game)
    branch.players[seat - 1].act(ACTION_IDS[f"PLAY {card}"])
    observe_trick_end(branch, agent)
    for player, _ in turns(branch):
        inference = run_inference_step(agent, player, CPU)
        player.act(int(torch.argmax(inference.action_probs, dim=1).item()) + 1)
        observe_trick_end(branch, agent)
    agent.restore_player_memories(memories)
    return float(branch.players[seat - 1].get_score())


def two_choices(
    inference: StepInference, named: tuple[str, ...], played: str
) -> tuple[str, str]:
    """(card thrown, card kept to): the seat's own card on the side it
    chose, the model's likeliest card on the other."""
    ranked = [p.action.removeprefix("PLAY ") for p in inference.probabilities()]
    throw = next(c for c in ranked if c in named)
    keep = next(c for c in ranked if c not in named)
    return (played, keep) if played in named else (throw, played)


def read_hand(agent: PPOAgent, hand: Row) -> Row:
    decisions = []
    if hits := find_decisions(hand):
        agent.reset_recurrent_state()
        game = dealt_game(hand)
        for k, (seat, action) in enumerate(hand["actions"]):
            player = game.players[seat - 1]
            inference = run_inference_step(agent, player, CPU)
            if hit := hits.get(k):
                played = ACTION_LOOKUP[action].removeprefix("PLAY ")
                deployed, _, argmax = named_play_probability(inference, hit.named)
                person = hand["people"].get(str(seat))
                row = {
                    "seat": seat,
                    "person": person,
                    "ai_model": hand["ai_models"][str(seat)],
                    "threw": played in hit.named,
                    "model_throws": deployed,
                    "model_first_choice": argmax,
                    "beater_behind": hit.cell == "beater_behind",
                }
                if person is not None:
                    throw, keep = two_choices(inference, hit.named, played)
                    row["score_throw"] = play_out(agent, game, seat, throw)
                    row["score_keep"] = play_out(agent, game, seat, keep)
                decisions.append(row)
            player.act(action)
            observe_trick_end(game, agent)
    return {
        "game_id": hand["game_id"],
        "closed": hand["closed"],
        "cohort": hand["cohort"],
        "strength": hand["strength"],
        "defense_won": any(
            score > 0
            for seat, score in hand["scores"].items()
            if int(seat) not in hand["offense"]
        ),
        "decisions": decisions,
    }


def _read_chunk(jobs: list[tuple[str, Row]]) -> list[Row]:
    with torch.no_grad():
        return [read_hand(cached_agent(path), hand) for path, hand in jobs]


def run(args: argparse.Namespace) -> None:
    manifest = load_manifest()
    path = (
        str(verify(args.model, manifest))
        if args.model in manifest["artifacts"]
        else args.model
    )
    with open(args.hands) as f:
        hands = [json.loads(line) for line in f]
    rows = map_chunks(_read_chunk, [(path, hand) for hand in hands], args.workers)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"{len(rows)} hands, {sum(len(r['decisions']) for r in rows)} decisions")


# ------------------------------------------------------------------- summary


def mean_ci(rows: list[Row], value: Callable[[Row], float]) -> str:
    """The mean over decisions and its 95% half-width, clustered by hand."""
    if not rows:
        return "-"
    by_hand: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_hand[r["game_id"]].append(float(value(r)))
    n = len(rows)
    mean = sum(sum(v) for v in by_hand.values()) / n
    var = sum((sum(v) - mean * len(v)) ** 2 for v in by_hand.values())
    return f"{mean:+.3f}±{1.96 * math.sqrt(var) / n:.3f}"


def share(hits: Iterable[bool]) -> str:
    xs = list(hits)
    if not xs:
        return "-"
    p = sum(xs) / len(xs)
    return f"{p:.3f}±{1.96 * math.sqrt(p * (1 - p) / len(xs)):.3f} of {len(xs)}"


def summary(args: argparse.Namespace) -> None:
    with open(args.summary) as f:
        hands = [json.loads(line) for line in f]
    decisions = [
        {
            **d,
            "game_id": h["game_id"],
            "cohort": h["cohort"],
            "strength": h["strength"].get(str(d["seat"])),
        }
        for h in hands
        for d in h["decisions"]
    ]
    people = [d for d in decisions if d["person"] is not None]
    cohorts = ("solo", "pair")

    print("AI picker + AI partner. Decisions: share thrown, the model's chance")
    print("of throwing the same cards, and the difference")
    groups = {
        f"AI seats ({args.label})": [
            d for d in decisions if d["ai_model"] == args.label
        ],
        **{f"people, {c}": [d for d in people if d["cohort"] == c] for c in cohorts},
    }
    for name, rows in groups.items():
        print(
            f"  {name:36} n={len(rows):5}  thrown {mean_ci(rows, _threw)}  "
            f"model {mean_ci(rows, _model)}  "
            f"difference {mean_ci(rows, lambda r: _threw(r) - _model(r))}"
        )

    print("\nPlayed out by the model: throwing minus keeping")
    extra = [d for d in people if d["threw"] and not d["model_first_choice"]]
    for name, rows in {
        "every decision": people,
        "every decision, pair": [d for d in people if d["cohort"] == "pair"],
        "throws the model would not make": extra,
        "  a defender behind can take it": [d for d in extra if d["beater_behind"]],
        "  none can": [d for d in extra if not d["beater_behind"]],
    }.items():
        print(
            f"  {name:36} n={len(rows):5}  score {mean_ci(rows, _score_gain)}  "
            f"win {mean_ci(rows, _win_gain)}"
        )

    print("\nDefense won, by hand")
    for cohort in cohorts:
        rows = [h for h in hands if h["cohort"] == cohort]
        free = [h for h in rows if all(d["person"] is None for d in h["decisions"])]
        mine = [d for d in people if d["cohort"] == cohort]
        spare = sum(_threw(d) - _model(d) for d in mine) / len(rows)
        print(f"  {cohort}: all {share(h['defense_won'] for h in rows)}")
        print(f"    no person had the decision {share(h['defense_won'] for h in free)}")
        print(f"    throws beyond the model's, per hand {spare:.3f}")
        if split := args.split:
            for name, late in (("up to", False), ("after", True)):
                part = [
                    h["defense_won"]
                    for h in rows
                    if (datetime.fromisoformat(h["closed"]) > split) == late
                ]
                print(f"    {name} {split:%Y-%m-%d %H:%M} {share(part)}")

    print("\nBy the people's strength (their score in other hands, alone with the")
    print("AI), cut where the pair hands fall into thirds")
    pairs = sorted(_strength(h) for h in hands if h["cohort"] == "pair")
    cuts = [pairs[len(pairs) // 3], pairs[2 * len(pairs) // 3]]
    for third, name in enumerate(("weakest", "middle", "strongest")):

        def here(strength: float) -> bool:
            return sum(strength >= c for c in cuts) == third

        won = {
            c: share(
                h["defense_won"]
                for h in hands
                if h["cohort"] == c and here(_strength(h))
            )
            for c in cohorts
        }
        mine = [d for d in people if here(d["strength"])]
        print(f"  {name}: defense won, pair {won['pair']}, solo {won['solo']}")
        print(
            f"    n={len(mine)}  thrown {mean_ci(mine, _threw)}  "
            f"model {mean_ci(mine, _model)}; playing out the throws the model "
            f"would not make {mean_ci([d for d in extra if here(d['strength'])], _score_gain)}"
        )


def _strength(hand: Row) -> float:
    """The mean over the people defending."""
    return sum(hand["strength"].values()) / len(hand["strength"])


def _threw(d: Row) -> float:
    return float(d["threw"])


def _model(d: Row) -> float:
    return d["model_throws"]


def _score_gain(d: Row) -> float:
    return d["score_throw"] - d["score_keep"]


def _win_gain(d: Row) -> float:
    return float(d["score_throw"] > 0) - float(d["score_keep"] > 0)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hands", help="hands from pair_defense.py export")
    ap.add_argument("--out", help="JSON lines to write (overwritten)")
    ap.add_argument("--summary", metavar="JSONL", help="summarize a finished read")
    ap.add_argument(
        "--model", default=DEFAULT_MODEL, help="a manifest key or checkpoint path"
    )
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--label",
        default=DEFAULT_MODEL,
        help="summary: the ai_model label of the AI seats to compare",
    )
    ap.add_argument(
        "--split",
        type=datetime.fromisoformat,
        help="summary: also give win rates up to and after this time, as stored (UTC)",
    )
    args = ap.parse_args(argv)
    if args.summary:
        summary(args)
        return
    if not args.hands or not args.out:
        ap.error("--hands and --out, or --summary, are required")
    run(args)


if __name__ == "__main__":
    main()
