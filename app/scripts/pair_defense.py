#!/usr/bin/env python
"""Live-data reads for notebooks/Human_Pair_Defense_202611.md: how the AI
does when two people defend together, against when one person sits with
the AI.

Read-only against a database of finished hands (a prod dump restored
locally). Five steps:

  splits     score splits by how many people were at the table, the
             offense's make-up, and defense win rates (§2, §3)
  defenders  the people's own reviewed plays as defenders, from the stored
             AI reviews, against the model's choices (§3)
  replay     replays the AI offense (picker and partner) of AI-picked hands
             through server.services.hand_review, one JSON line per hand
  report     reads a replay file: the offense's own estimate, the
             full-information critic's and the result, stage by stage (§4)
  export     writes the people's hands defending against an AI picker and
             partner as lines the engine can replay, for
             sheepshead.research.speculative_schmears, which reads the
             battery's rules and may not import the app (§8)

Hands are those closed within --days of the newest hand in the database
(default: every hand). Nothing printed names a player.

Run from the repo root:
    uv run python app/scripts/pair_defense.py splits --dsn postgres://...
    uv run python app/scripts/pair_defense.py replay --dsn postgres://... \\
        --out runs/human_pair_defense_202611/offense_1.1.jsonl
    uv run python app/scripts/pair_defense.py report \\
        runs/human_pair_defense_202611/offense_1.1.jsonl
    uv run python app/scripts/pair_defense.py export --dsn postgres://... \\
        --out runs/human_pair_defense_202611/hands_20261226.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import asyncpg

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP_DIR)

from server.services.hand_review import (  # noqa: E402
    Readout,
    ReplayError,
    recorded_actions,
    review_hand,
)
from server.services.persistence.hand_records import (  # noqa: E402
    load_hands,
    skipped_positions,
)
from server.services.persistence.stats import (  # noqa: E402
    COUNTED_SCORE_SQL,
    PERSON_SEAT_SQL,
)
from sheepshead.agent import ppo  # noqa: E402
from sheepshead.game import (  # noqa: E402
    DECK,
    get_card_points,
    get_card_suit,
    get_trick_winner,
)

DEFAULT_DSN = "postgres://sheepshead:sheepshead@localhost:5433/sheepshead_prod"
DEFAULT_MODEL = "models/sheepsheadai-1.1-202611.pt"
DEFAULT_LABEL = "sheepsheadai-1.1-202611"

Row = dict[str, Any]

# One row per scored seat in the window, with its hand's make-up. A person's
# seat is the leaderboard's test (PERSON_SEAT_SQL, over alias o); the score
# is the counted one (COUNTED_SCORE_SQL, over alias gp: an abandoned win
# counts 0). {window} is filled in by connect().
SEATS_SQL = f"""
CREATE TEMP TABLE seat AS
WITH base AS (
    SELECT gp.game_id, gp.game_player_id, gp.player_id, gp.position, gp.score,
           {COUNTED_SCORE_SQL} AS counted,
           {PERSON_SEAT_SQL} AS person,
           (gp.is_picker IS TRUE OR gp.is_partner IS TRUE) AS offense,
           (gp.is_picker IS TRUE) AS picker,
           (g.is_leaster IS TRUE) AS leaster,
           g.is_called_partner,
           g.game_table_id,
           m.label AS ai_model
    FROM game g
    JOIN game_player gp ON gp.game_id = g.game_id
    JOIN game_player o ON o.game_player_id = gp.game_player_id
    LEFT JOIN ai_player ap ON ap.ai_player_id = gp.ai_player_id
    LEFT JOIN ai_model m ON m.ai_model_id = ap.ai_model_id
    WHERE g.time_closed IS NOT NULL
      AND gp.score IS NOT NULL
      {{window}}
)
SELECT base.*,
       count(*) FILTER (WHERE person) OVER w AS people,
       count(*) OVER w AS seats,
       bool_or(picker AND person) OVER w AS picker_person,
       bool_or(offense AND NOT picker) OVER w AS has_partner,
       bool_or(offense AND NOT picker AND person) OVER w AS partner_person,
       count(*) FILTER (WHERE NOT offense AND person) OVER w AS def_people,
       max(ai_model) FILTER (WHERE picker) OVER w AS picker_model
FROM base
WINDOW w AS (PARTITION BY game_id)
"""

# The people's seats defending against an AI picker with an AI partner, not
# a leaster, alone with the AI ('solo') or beside one other person ('pair').
DEFENDERS_SQL = """
CREATE TEMP TABLE defender AS
SELECT seat.*, CASE WHEN people = 1 THEN 'solo' ELSE 'pair' END AS cohort
FROM seat
WHERE NOT leaster AND NOT offense AND player_id IS NOT NULL
  AND NOT picker_person AND has_partner AND NOT partner_person
  AND people IN (1, 2) AND def_people = people
"""


async def connect(dsn: str, days: int | None) -> asyncpg.Connection:
    # CREATE TABLE AS takes no bind parameters; days is an int.
    window = (
        ""
        if days is None
        else "AND g.time_closed >= (SELECT max(time_closed) FROM game)"
        f" - interval '{int(days)} days'"
    )
    conn = await asyncpg.connect(dsn)
    await conn.execute(SEATS_SQL.format(window=window))
    await conn.execute(DEFENDERS_SQL)
    return conn


def mean_ci(xs: list[float]) -> tuple[float, float]:
    """Mean and its 95% half-width (nan below two values)."""
    n = len(xs)
    if n < 2:
        return (xs[0] if xs else math.nan), math.nan
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, 1.96 * sd / math.sqrt(n)


def table(rows: list[Row]) -> None:
    if not rows:
        print("  (none)")
        return
    cols = list(rows[0])
    cells = [[_fmt(r[c]) for c in cols] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(cols)]
    print("  " + "  ".join(c.rjust(w) for c, w in zip(cols, widths)))
    for row in cells:
        print("  " + "  ".join(v.rjust(w) for v, w in zip(row, widths)))


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:+.3f}"
    return str(v)


# --------------------------------------------------------------------- splits


async def splits(args: argparse.Namespace) -> None:
    conn = await connect(args.dsn, args.days)
    try:
        seats = [dict(r) for r in await conn.fetch("SELECT * FROM seat")]
        defenders = [dict(r) for r in await conn.fetch("SELECT * FROM defender")]
    finally:
        await conn.close()
    hands: dict[Any, list[Row]] = defaultdict(list)
    for s in seats:
        hands[s["game_id"]].append(s)

    print("By people at the table: person seats' counted score, and the AI's")
    print("winnings per AI seat (minus the people's raw total / AI seats)")
    out = []
    for people in sorted({h[0]["people"] for h in hands.values()}):
        group = [h for h in hands.values() if h[0]["people"] == people]
        person = [s["counted"] for h in group for s in h if s["player_id"]]
        ai = [
            -sum(s["score"] for s in h if s["person"]) / (h[0]["seats"] - people)
            for h in group
            if h[0]["seats"] > people
        ]
        pm, _ = mean_ci([float(x) for x in person])
        am, ae = mean_ci(ai) if ai else (math.nan, math.nan)
        out.append(
            {
                "people": people,
                "hands": len(group),
                "person seats": len(person),
                "person score": pm,
                "AI per seat": am,
                "±": f"{ae:.3f}",
            }
        )
    table(out)

    print("\nPicked hands (not leasters) by the offense's make-up; picker score")
    print("is the offense's result. 'solo' = one person, 'multi' = 2-4 people.")
    groups: dict[tuple[str, str, str, int], list[float]] = defaultdict(list)
    for h in hands.values():
        first = h[0]
        if first["leaster"] or not 1 <= first["people"] <= 4:
            continue
        picker = next(s for s in h if s["picker"])
        partner = (
            "alone"
            if not first["has_partner"]
            else "person"
            if first["partner_person"]
            else "AI"
        )
        key = (
            "solo" if first["people"] == 1 else "multi",
            "person" if first["picker_person"] else "AI",
            partner,
            first["def_people"],
        )
        groups[key].append(float(picker["score"]))
    out = []
    for key in sorted(groups, key=lambda k: (k[0] != "solo", k[1], k[2], k[3])):
        xs = groups[key]
        if len(xs) < args.min_hands:
            continue
        m, e = mean_ci(xs)
        out.append(
            {
                "table": key[0],
                "picker": key[1],
                "partner": key[2],
                "people defending": key[3],
                "hands": len(xs),
                "picker score": m,
                "±": f"{e:.3f}",
                "won": f"{sum(x > 0 for x in xs) / len(xs):.2f}",
            }
        )
    table(out)

    print("\nPeople defending against an AI picker + AI partner: defense won")
    pair_players = {d["player_id"] for d in defenders if d["cohort"] == "pair"}

    def won(rows: list[Row]) -> Row:
        p = sum(r["score"] > 0 for r in rows) / len(rows) if rows else math.nan
        e = 1.96 * math.sqrt(p * (1 - p) / len(rows)) if rows else math.nan
        return {"seats": len(rows), "won": f"{p:.3f}", "±": f"{e:.3f}"}

    solo = [d for d in defenders if d["cohort"] == "solo"]
    pair = [d for d in defenders if d["cohort"] == "pair"]
    table(
        [
            {
                "defense": "1 person + 2 AI: everyone else",
                **won([d for d in solo if d["player_id"] not in pair_players]),
            },
            {
                "defense": "1 person + 2 AI: people who also defended in pairs",
                **won([d for d in solo if d["player_id"] in pair_players]),
            },
            {"defense": "2 people + 1 AI", **won(pair)},
        ]
    )

    print("\nPairs of people defending together, most hands first (unnamed)")
    by_pair: dict[tuple[Any, ...], list[Row]] = defaultdict(list)
    for gid in {d["game_id"] for d in pair}:
        two = [d for d in pair if d["game_id"] == gid]
        by_pair[tuple(sorted(str(d["player_id"]) for d in two))].append(two[0])
    ranked = sorted(by_pair.values(), key=len, reverse=True)
    table(
        [{"pair": f"#{i + 1}", **won(rows)} for i, rows in enumerate(ranked[:5])]
        + [
            {
                "pair": "all but #1",
                **won([r for rows in ranked[1:] for r in rows]),
            }
        ]
    )


# ----------------------------------------------------------------- defenders

DECISIONS_SQL = """
SELECT d.cohort, d.player_id, d.game_id, d.score, d.position AS me,
       (SELECT position FROM seat s WHERE s.game_id = d.game_id AND s.picker)
           AS picker_pos,
       (SELECT position FROM seat s
         WHERE s.game_id = d.game_id AND s.offense AND NOT s.picker) AS partner_pos,
       (SELECT position FROM seat s
         WHERE s.game_id = d.game_id AND s.person AND NOT s.offense
           AND s.game_player_id <> d.game_player_id) AS mate_pos,
       r.kind, r.trick_index, r.table_cards, r.action, r.model_action,
       r.is_forced, r.win_prob, r.expected_score, r.difference
FROM defender d
JOIN decision_review r USING (game_player_id)
ORDER BY d.game_player_id, r.index
"""


def trick_winner(cards: list[str], suit: str) -> int:
    """1-based winner of ``cards``; the hidden UNDER card cannot win."""
    real = [i for i, c in enumerate(cards) if c in DECK]
    return real[get_trick_winner([cards[i] for i in real], suit) - 1] + 1


def classify(row: Row, card: str) -> Row:
    """What playing ``card`` does in this trick, from the defender's seat."""
    played = json.loads(row["table_cards"])
    if not played:
        return {
            "lead": True,
            "trump": get_card_suit(card) == "T",
            "points": get_card_points(card),
        }
    suit = get_card_suit(played[0][1])
    cards = [c for _, c in played]
    before = played[trick_winner(cards, suit) - 1][0]
    if before in (row["picker_pos"], row["partner_pos"]):
        holder = "offense"
    elif before == row["mate_pos"]:
        holder = "person"
    else:
        holder = "AI defender"
    return {
        "lead": False,
        "holder": holder,
        "last": len(played) == 4,
        "takes": trick_winner([*cards, card], suit) == len(cards) + 1,
        "trump_in": get_card_suit(card) == "T" and suit != "T",
        "points": get_card_points(card),
    }


async def defenders(args: argparse.Namespace) -> None:
    conn = await connect(args.dsn, args.days)
    try:
        rows = [dict(r) for r in await conn.fetch(DECISIONS_SQL)]
    finally:
        await conn.close()
    if args.both:
        cohorts: dict[Any, set[str]] = defaultdict(set)
        for r in rows:
            cohorts[r["player_id"]].add(r["cohort"])
        rows = [r for r in rows if len(cohorts[r["player_id"]]) == 2]

    first: dict[tuple[str, Any], Row] = {}
    plays: dict[str, list[Row]] = defaultdict(list)
    situations: dict[tuple[str, str], list[tuple[Row, Row, Row]]] = defaultdict(list)
    for r in rows:
        if r["kind"] != "play":
            continue
        first.setdefault((r["cohort"], (r["game_id"], r["me"])), r)
        if r["is_forced"] or "UNDER" in r["table_cards"]:
            continue
        plays[r["cohort"]].append(r)
        mine = classify(r, r["action"].split()[-1])
        model = classify(r, r["model_action"].split()[-1])
        where = (
            f"lead, trick {min(r['trick_index'], 2)}{'+' if r['trick_index'] >= 2 else ''}"
            if mine["lead"]
            else f"follow, {mine['holder']} winning"
            + (", last to play" if mine["last"] else "")
        )
        situations[(where, r["cohort"])].append((r, mine, model))

    def cost(r: Row) -> float:
        return (r["difference"] or 0.0) if r["action"] != r["model_action"] else 0.0

    print("Model's estimate at the defender's first card, against the result")
    out = []
    for cohort in ("solo", "pair"):
        firsts = [r for (c, _), r in first.items() if c == cohort]
        if firsts:
            out.append(
                {
                    "cohort": cohort,
                    "seats": len(firsts),
                    "est. win": f"{sum(r['win_prob'] for r in firsts) / len(firsts):.3f}",
                    "won": f"{sum(r['score'] > 0 for r in firsts) / len(firsts):.3f}",
                }
            )
    table(out)

    print("\nUnforced plays: how often the person differs from the model, and")
    print("the model's own estimate of what that costs per play")
    table(
        [
            {
                "cohort": c,
                "plays": len(ps),
                "differ": f"{sum(p['action'] != p['model_action'] for p in ps) / len(ps):.3f}",
                "cost/play": sum(cost(p) for p in ps) / len(ps),
            }
            for c, ps in sorted(plays.items())
        ]
    )

    print("\nBy situation, person / model")
    out = []
    for (where, cohort), xs in sorted(situations.items()):
        if len(xs) < args.min_plays:
            continue

        def share(side: int, key: str) -> str:
            return f"{sum(bool(x[side][key]) for x in xs) / len(xs):.2f}"

        def pts(side: int) -> str:
            return f"{sum(x[side]['points'] for x in xs) / len(xs):.1f}"

        row: Row = {"situation": where, "cohort": cohort, "n": len(xs)}
        if where.startswith("lead"):
            row["trump"] = f"{share(1, 'trump')}/{share(2, 'trump')}"
        else:
            row["takes"] = f"{share(1, 'takes')}/{share(2, 'takes')}"
            row["points"] = f"{pts(1)}/{pts(2)}"
            row["trump-in"] = f"{share(1, 'trump_in')}/{share(2, 'trump_in')}"
        row["cost/play"] = sum(cost(x[0]) for x in xs) / len(xs)
        out.append(row)
    for kind in ("lead", "follow"):
        table([r for r in out if r["situation"].startswith(kind)])


# -------------------------------------------------------------------- replay

REPLAY_HANDS_SQL = """
SELECT game_id, CASE WHEN people = 1 THEN 'solo' ELSE 'pair' END AS cohort
FROM seat
WHERE picker AND NOT leaster AND NOT picker_person
  AND has_partner AND NOT partner_person
  AND people IN (1, 2) AND def_people = people
  AND picker_model = $1
ORDER BY game_id
"""


def readout(r: Readout | None) -> Row | None:
    if r is None:
        return None
    return {"win": r.win_prob, "score": r.score, "terminal": r.terminal}


async def replay(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out.exists():
        with out.open() as f:
            done = {json.loads(line)["game_id"] for line in f}

    conn = await connect(args.dsn, args.days)
    try:
        rows = await conn.fetch(REPLAY_HANDS_SQL, args.label)
        pair = [r for r in rows if r["cohort"] == "pair"]
        solo = [r for r in rows if r["cohort"] == "solo"]
        random.Random(args.seed).shuffle(solo)
        if args.solo_sample is not None:
            solo = solo[: args.solo_sample]
        todo = [r for r in pair + solo if str(r["game_id"]) not in done]
        print(f"pair={len(pair)} solo={len(solo)} to replay={len(todo)}", flush=True)

        agent = ppo.load_agent(args.model)
        started = time.time()
        with out.open("a") as f:
            for n, r in enumerate(todo, 1):
                (hand,) = await load_hands(conn, [r["game_id"]])
                seats = await conn.fetch(
                    "SELECT position, is_partner, score FROM game_player "
                    "WHERE game_id = $1",
                    r["game_id"],
                )
                picker = hand.record.picker
                partner = next((s["position"] for s in seats if s["is_partner"]), None)
                assert picker is not None
                result = review_hand(
                    agent, hand.record, [picker] + ([partner] if partner else [])
                )
                line = {
                    "game_id": str(r["game_id"]),
                    "cohort": r["cohort"],
                    "picker": picker,
                    "partner": partner,
                    "scores": {s["position"]: s["score"] for s in seats},
                    "decisions": [
                        {
                            "seat": d.seat,
                            "kind": d.kind,
                            "trick": d.trick,
                            "action": d.action,
                            "model_action": d.model_action,
                            "forced": d.forced,
                            "state": readout(d.state),
                            "oracle": d.oracle_score,
                            "chosen": readout(d.chosen),
                            "model": readout(d.model),
                        }
                        for d in result.decisions
                    ],
                }
                f.write(json.dumps(line) + "\n")
                f.flush()
                if n % 100 == 0 or n == len(todo):
                    rate = (time.time() - started) / n
                    print(
                        f"{n}/{len(todo)}  {rate:.2f}s/hand  "
                        f"eta {rate * (len(todo) - n) / 60:.0f} min",
                        flush=True,
                    )
    finally:
        await conn.close()


# -------------------------------------------------------------------- report

STAGES = ["pick", "call", "under", "bury"] + [f"trick {i}" for i in range(6)]


def stage(d: Row) -> str:
    return d["kind"] if d["kind"] != "play" else f"trick {d['trick']}"


def first_by_stage(hand: Row, seat: int) -> dict[str, Row]:
    """The seat's first decision of each stage that has an oracle reading."""
    out: dict[str, Row] = {}
    for d in hand["decisions"]:
        if d["seat"] == seat and d["oracle"] is not None:
            out.setdefault(stage(d), d)
    return out


def report(args: argparse.Namespace) -> None:
    hands = [json.loads(line) for line in open(args.file)]
    cohorts = ("solo", "pair")

    for role in ("picker", "partner"):
        print(f"\n{role}: first decision of each stage. belief = the model's")
        print("expected score; oracle = the full-information critic's.")
        by: dict[tuple[str, str], list[tuple[float, bool, float, float, float]]] = (
            defaultdict(list)
        )
        for h in hands:
            seat = h[role]
            if seat is None:
                continue
            final = h["scores"][str(seat)]
            for st, d in first_by_stage(h, seat).items():
                by[(st, h["cohort"])].append(
                    (
                        d["state"]["win"],
                        final > 0,
                        d["state"]["score"],
                        d["oracle"],
                        final,
                    )
                )
        out = []
        for st in STAGES:
            for cohort in cohorts:
                xs = by.get((st, cohort), [])
                if len(xs) < 10:
                    continue
                n = len(xs)
                bo, bo_e = mean_ci([x[2] - x[3] for x in xs])
                of, of_e = mean_ci([x[3] - x[4] for x in xs])
                out.append(
                    {
                        "stage": st,
                        "cohort": cohort,
                        "n": n,
                        "est. win": f"{sum(x[0] for x in xs) / n:.3f}",
                        "won": f"{sum(x[1] for x in xs) / n:.3f}",
                        "belief": sum(x[2] for x in xs) / n,
                        "oracle": sum(x[3] for x in xs) / n,
                        "final": sum(x[4] for x in xs) / n,
                        "belief-oracle": f"{bo:+.2f}±{bo_e:.2f}",
                        "oracle-final": f"{of:+.2f}±{of_e:.2f}",
                    }
                )
        table(out)

    print("\nPicker: change in the oracle across each trick (the value that")
    print("trick's plays moved), to the final score after trick 5")
    steps: dict[tuple[int, str], list[float]] = defaultdict(list)
    bands: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for h in hands:
        seat = h["picker"]
        final = h["scores"][str(seat)]
        first = {
            int(st.split()[1]): d["oracle"]
            for st, d in first_by_stage(h, seat).items()
            if st.startswith("trick")
        }
        for k in range(6):
            nxt = first.get(k + 1, final if k == 5 else None)
            if k in first and nxt is not None:
                steps[(k, h["cohort"])].append(nxt - first[k])
        if 0 in first:
            band = (
                "winning (>= +1.5)"
                if first[0] >= 1.5
                else "close (0 to +1.5)"
                if first[0] >= 0
                else "behind (< 0)"
            )
            bands[(band, h["cohort"])].append(final < 0)
    out = []
    for k in range(6):
        row: Row = {"trick": k}
        for cohort in cohorts:
            m, e = mean_ci(steps[(k, cohort)])
            row[cohort] = f"{m:+.2f}±{e:.2f}"
        out.append(row)
    table(out)

    print("\nOffense lost, by the oracle's reading at the picker's first card")
    table(
        [
            {
                "oracle after trick 0": band,
                **{
                    f"{c} lost": (
                        f"{sum(xs) / len(xs):.2f} of {len(xs)}"
                        if (xs := bands[(band, c)])
                        else "-"
                    )
                    for c in cohorts
                },
            }
            for band in ("winning (>= +1.5)", "close (0 to +1.5)", "behind (< 0)")
        ]
    )

    print("\nOffense decisions played off the model's first choice (deploy")
    print("sampling) and the model's estimate of their cost per decision")
    off: dict[tuple[str, str], list[float]] = defaultdict(list)
    for h in hands:
        for d in h["decisions"]:
            if d["seat"] not in (h["picker"], h["partner"]) or d["forced"]:
                continue
            sampled = d["action"] != d["model_action"] and d["chosen"] and d["model"]
            off[(d["kind"], h["cohort"])].append(
                d["chosen"]["score"] - d["model"]["score"] if sampled else math.nan
            )
    table(
        [
            {
                "kind": kind,
                "cohort": cohort,
                "decisions": len(xs),
                "off first choice": f"{sum(not math.isnan(x) for x in xs) / len(xs):.3f}",
                "cost/decision": sum(x for x in xs if not math.isnan(x)) / len(xs),
            }
            for (kind, cohort), xs in sorted(off.items())
        ]
    )


# -------------------------------------------------------------------- export


# A person's score in the hands they played alone with the AI, leaving out the
# defenses the export carries, so a ranking by it is independent of them.
STRENGTH_SQL = """
SELECT player_id, sum(score) AS total, count(*) AS hands
FROM seat
WHERE person AND people = 1 AND game_id NOT IN (SELECT game_id FROM defender)
GROUP BY player_id
"""
# Hands of the average person's play mixed into each person's mean.
STRENGTH_PRIOR_HANDS = 100


async def export(args: argparse.Namespace) -> None:
    conn = await connect(args.dsn, args.days)
    try:
        seats: dict[Any, dict[int, Row]] = defaultdict(dict)
        for r in await conn.fetch(
            "SELECT * FROM seat WHERE game_id IN (SELECT game_id FROM defender)"
        ):
            seats[r["game_id"]][r["position"]] = dict(r)
        cohorts = {
            r["game_id"]: r["cohort"]
            for r in await conn.fetch("SELECT DISTINCT game_id, cohort FROM defender")
        }
        records = [dict(r) for r in await conn.fetch(STRENGTH_SQL)]
        hands = await load_hands(conn, list(seats))
    finally:
        await conn.close()
    average = float(sum(r["total"] for r in records)) / sum(r["hands"] for r in records)
    strength = {
        r["player_id"]: (float(r["total"]) + STRENGTH_PRIOR_HANDS * average)
        / (r["hands"] + STRENGTH_PRIOR_HANDS)
        for r in records
    }

    # People are numbered in order of appearance: no name or id is written.
    numbers: dict[Any, int] = {}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    with out.open("w") as f:
        for hand in hands:
            rows = seats[hand.game_id]
            try:
                actions = recorded_actions(hand.record)
                by_ai = skipped_positions(hand)
            except ReplayError as e:
                skipped += 1
                print(f"skipped {hand.game_id}: {e}")
                continue
            line = {
                "game_id": str(hand.game_id),
                "closed": hand.time_closed.isoformat(),
                "cohort": cohorts[hand.game_id],
                "mode": hand.record.partner_mode,
                "double_on_the_bump": hand.record.double_on_the_bump,
                "hands": hand.record.hands,
                "blind": hand.record.blind,
                "actions": actions,
                # positions in ``actions`` the AI played for a person's seat
                "by_ai": sorted(k for _, k in by_ai),
                "offense": sorted(p for p, r in rows.items() if r["offense"]),
                "people": {
                    p: numbers.setdefault(r["player_id"], len(numbers))
                    for p, r in rows.items()
                    if r["person"]
                },
                "strength": {
                    p: strength.get(r["player_id"], average)
                    for p, r in rows.items()
                    if r["person"]
                },
                "ai_models": {p: r["ai_model"] for p, r in rows.items()},
                "scores": {p: r["score"] for p, r in rows.items()},
            }
            f.write(json.dumps(line) + "\n")
            written += 1
    print(f"wrote {written} hands to {out}, skipped {skipped}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)

    def db(p: argparse.ArgumentParser) -> None:
        p.add_argument("--dsn", default=DEFAULT_DSN)
        p.add_argument(
            "--days",
            type=int,
            help="only hands closed within this many days of the newest hand",
        )

    p = sub.add_parser("splits", help="score splits and defense win rates")
    db(p)
    p.add_argument("--min-hands", type=int, default=15)
    p = sub.add_parser("defenders", help="the people's reviewed defender plays")
    db(p)
    p.add_argument("--min-plays", type=int, default=15)
    p.add_argument(
        "--both",
        action="store_true",
        help="only people who defended both alone and in a pair",
    )
    p = sub.add_parser("replay", help="replay the AI offense of AI-picked hands")
    db(p)
    p.add_argument("--out", required=True, help="JSON lines (resumes if present)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument(
        "--label",
        default=DEFAULT_LABEL,
        help="ai_model label the AI picker must have played under",
    )
    p.add_argument("--solo-sample", type=int, help="replay at most N solo hands")
    p.add_argument("--seed", type=int, default=20261130)
    p = sub.add_parser("export", help="write the hands for the package to replay")
    db(p)
    p.add_argument("--out", required=True, help="JSON lines (overwritten)")
    p = sub.add_parser("report", help="read a replay file")
    p.add_argument("file")

    args = ap.parse_args()
    if args.step == "report":
        report(args)
    else:
        asyncio.run(
            {
                "splits": splits,
                "defenders": defenders,
                "replay": replay,
                "export": export,
            }[args.step](args)
        )


if __name__ == "__main__":
    main()
