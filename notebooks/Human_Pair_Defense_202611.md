# Two People Defending Together Against the AI — November 2026

**Status (2026-11-30): OPEN, paused for data. Against an AI picker with an
AI partner, two people defending together win far more often than one
person defending with two AI seats (40% vs 26%), well beyond what either
person adds alone. The AI's offense makes no localized blunder; it loses
the comebacks it gets against one person. An offline cross-play test
finds no reliance on its own copies defending (vs v2-release and 30M).
The working reading: a skill gap specific to coordinated human defense,
carried in part by one regular pair. Resume when there is more
multi-person data and when the 2.0 run finishes (§7).**

**Update (2026-12-26, §8): with twice the pair hands the gap is smaller,
37% vs 27%, and in the new hands alone it is within noise (34% vs 28%).
People do throw aces and tens speculatively far more than 1.1, but that
does not explain the gap, for the stronger players either. Whether a
strong subset of pairs carries the gap is still open.**

Operator observation from the admin dashboard (7 days to 2026-11-30):
score per hand vs the AI was −0.35 ± 0.09 over 3,414 hands alone with the
AI, but +0.04 over 1,061 seats "with people". Is the AI overfit to itself,
strong when it holds four of five seats and weaker otherwise?

Data: prod dump of 2026-11-30 (newest hand 18:43), restored locally. Prod
data begins 2026-11-04, so "all hands" ≈ the last 30 days. Model 1.0 ran
until 2026-11-10, then 1.1 (deploy sampling: pick/partner/play T 0.5,
bury argmax, band 1). Scores are game points; "picker score" is the
picker's own (2× the stake when it has a partner). Ranges are 95%.

Tools:

- `app/scripts/pair_defense.py`: live-data steps `splits`, `defenders`,
  `replay`, `report`. It only reads the database and prints no player names.
- `sheepshead/research/crossplay_offense.py`: the offline test (§5).
- `sheepshead/research/speculative_schmears.py`: speculative schmears in the
  hands that `pair_defense.py export` writes (§8).

Run directory: `runs/human_pair_defense_202611/` (git-ignored):
`offense_1.1.jsonl` (replay), `crossplay_1.1.jsonl` (cross-play),
`hands_20261226.jsonl` (export), `schmears_1.1.jsonl` (§8).

## 1. The dashboard metric

"With people" averaged every person-seat not alone with the AI. That
includes hands of five people, whose scores sum to zero. It now counts
only hands with two or more people and at least one AI seat (78beb345).
The change is small here: five-person hands were 70 of the 1,061 seats
(+0.037 → +0.039).

A per-person-seat average is not comparable across table sizes: with one
person their loss spreads over four AI seats, with two over three. The
AI-side number, the AI's winnings per AI seat, is the comparable one.

## 2. The gap

7 days, `splits --days 7`:

| people at the table | hands | person score | AI winnings per AI seat |
|---|---|---|---|
| 1 | 3,414 | −0.349 | +0.084 ± 0.022 |
| 2 | 368 | +0.040 | −0.029 ± 0.109 |
| 3 | 83 | +0.016 | −0.054 ± 0.368 |
| 2–4 | 458 | — | −0.046 ± 0.113 |

About 2.2σ in favor of the people at multi-person tables. On the prod
dump of 2026-11-24 (fewer multi-person hands) the per-AI-seat numbers were
equal (+0.112 vs +0.113 ± 0.18); the gap grew with the November 24–30
data.

Picked hands by the offense's make-up (all hands, `splits`):

| table | picker | partner | people defending | hands | picker score | won |
|---|---|---|---|---|---|---|
| 1 person | AI | AI | 1 | 1,862 | **+1.29** ± 0.16 | 74% |
| 2+ people | AI | AI | 2 | 103 | **+0.23** ± 0.75 | 60% |
| 1 person | AI | person | 0 | 615 | +0.57 | 66% |
| 2+ people | AI | person | 1 | 96 | +0.77 | 73% |
| 1 person | person | AI | 0 | 607 | +0.56 | 68% |
| 2+ people | person | AI | 1 | 90 | +0.56 | 68% |
| 1 person | AI | alone | 1 | 520 | +5.03 | 86% |
| 2+ people | AI | alone | 2 | 37 | +6.27 | 95% |

Every make-up matches across table sizes except one: an AI picker with an
AI partner against two people defending (−1.06, about 2.7σ). The rest of
this notebook is about that cell.

## 3. Is it the people?

**Not selection.** The people who played at multi-person tables score the
same as everyone else when alone with the AI (−0.351 vs −0.345 per hand,
7 days).

**Not superior individual defense.** Defense win rate against an AI
picker + AI partner (`splits`):

| defense | seats | defense won |
|---|---|---|
| all AI (offline, release copies, §5) | — | 25% |
| 1 person + 2 AI: everyone else | 577 | 24% ± 4 |
| 1 person + 2 AI: people who also defended in pairs | 1,285 | 27% ± 2 |
| 2 people + 1 AI | 202 seats (103 hands) | **40% ± 7** |

One of these people in place of one AI defender adds 1–2 points. Additive
skill would put two of them near 28%. The jump appears only when two
defend together.

**Their own play looks the same.** The stored AI reviews cover account
holders' seats: 112 pair seats and 1,040 solo seats in this cell, with
every pair-seat player also in the solo set (`defenders`):

- Unforced plays differ from the model's first choice equally often (35%
  pair, 38% solo), at a model-estimated cost of about zero in both.
- Lead-trump, take-the-trick and trump-in rates are alike in both cohorts,
  and alike between person and model.
- With the other person winning the trick, they schmear *less* than the
  model would (2.3 vs 3.1 points). Collusion would look the other way.
- At their first card the model gives the defense the same chance in both
  cohorts (31–32%). The defense then wins 26% solo and 40% in pairs. The
  difference arises during play.

Caveat: the review prices a choice by letting the model play every other
seat to the end. It cannot see value that exists only against non-AI
opponents, so "equal by the model" does not mean equal at the table.

**Concentration.** The most frequent pair defended together in 23 hands
and won 52% (± 20). The other 80 pair hands win 36.5% ± 11. That is still
above 24–27%, but only about 2σ. The three most frequent people account
for 73 of the 202 pair seats, and each has 20 or fewer solo defense seats,
so their individual skill is poorly measured.

## 4. The AI offense, replayed

Every 1.1 hand in the cell, picker and partner seats replayed through the
hand-review engine (`replay`, `report`): 102 pair hands and all 1,771
solo hands. At each decision we have the model's own estimate, the
full-information critic's ("oracle": every card known, future play
assumed AI-like) and the result.

**No misread, no blunder.**

- The picker's belief sits as far from the oracle in pairs as in solo at
  every stage, within noise. The partner leans optimistic against pairs
  (about +0.2, borderline).
- Offense plays off the model's first choice (deploy sampling): 9.5% pair
  vs 9.2% solo, at about zero estimated cost.
- At the pick the picker's win estimate is 68% in both cohorts.

**The value goes where even the oracle does not expect it.** Oracle at
the pick vs the final picker score: solo +1.30 → +1.29 (calibrated), pair
+1.05 → +0.20. The 0.86 ± 0.55 shortfall is spread over all six tricks
(per-trick oracle changes, pair minus solo, are each within noise; the
largest is trick 4, −0.33).

**The loss is all in close and losing hands:**

| oracle at the picker's first card | 1 person: offense lost | 2 people: offense lost |
|---|---|---|
| winning (≥ +1.5) | 5% of 1,022 | 2% of 50 |
| close (0 to +1.5) | 30% of 254 | 62% of 16 |
| behind (< 0) | 67% of 495 | 83% of 36 |

Close or behind, the AI offense comes back to win 46% of hands against
one person and 23% against two (about 4σ). It never gives away a won
hand. What it loses against two people is the comebacks.

## 5. Offline cross-play: does the offense lean on its own copies?

`crossplay_offense`: on 6,000 seeded deals, model 1.1 (R, deploy sampling)
makes every bid in all five seats. From the same post-bid position the
card play runs in seven arms:

- offense: R, or a reference Y
- defense: R R R, or X X R (one R defender, chosen by the deal seed)
- X and Y: v2-release and 30M, both ways round, argmax

Self-reliance I = [R offense: XXR − RRR] − [Y offense: XXR − RRR]. Y's
change measures X's defense against R's. R's change adds any reliance on
its own copies. Every agent observes every seat throughout, so whoever
plays a seat after the bid holds its full memory.

Partnered hands (n = 4,570):

| X (foreign defenders) | Y (reference offense) | R offense change | Y offense change | I |
|---|---|---|---|---|
| v2-release | 30M | +0.070 ± 0.075 | +0.074 ± 0.076 | **−0.004 ± 0.090** |
| 30M | v2-release | +0.064 ± 0.078 | +0.095 ± 0.078 | **−0.031 ± 0.086** |

Alone hands (n = 985): +0.13 ± 0.29 and −0.24 ± 0.31.

Both offenses gain slightly against the weaker foreign defenders, by the
same amount. Against the live effect (−1.06 picker score) the
self-reliance is zero within ±0.09. **The release's offense does not
depend on its own copies' habits.**

What this does not rule out: v2 and 30M share the release's engine,
observation and broadly its conventions, so as defenders they still play
"like an AI". A gap specific to how people defend is invisible to any
AI stand-in.

## 6. Reading so far

1. Not self-play overfitting in the narrow sense (§5).
2. Not "these people are better" in the additive sense (§3): individually
   they add 1–2 points of defense; together, about 15.
3. Consistent with a skill gap specific to coordinated human defense. Two
   people read each other's leads and discards, share habits, or know
   each other's play. The AI offense does not counter it, and the AI
   defender beside them cannot join in.
4. Not excluded: a few strong regular pairs (§3, concentration), or table
   talk (the schmear pattern argues against it).

## 7. Resuming

**With more data** (a fresh prod dump; deploy 78beb345 first so the
dashboard split is clean):

1. `splits`: does the AI-picker + AI-partner cell still separate? Watch
   *all but #1* in the pairs table: the question is whether the gap holds
   across many different pairs or stays with the most frequent one.
   Roughly 300 pair hands outside the top pair would put that line near
   ±6%.
2. `replay` + `report` on the new hands: re-check the comeback table
   (§4). It is the sharpest signal.
3. If the gap holds across pairs: read the human defenders' plays in the
   comeback-denied hands (close/behind at trick 0, offense lost), and
   compare with what the oracle expected at each of their cards.

**When the 2.0 run finishes:**

1. `crossplay_offense --model <2.0 checkpoint>`. Keep v2-release and 30M
   as foreign agents, and add 1.1 (`--foreign v2-release pfsp-swish-30m
   sheepsheadai-1.1-202611`). 2.0 is a different lineage step, so 1.1 is
   a closer-but-distinct outsider.
2. Once 2.0 is deployed and has live pair hands: `replay --model <2.0>
   --label <2.0 label>` and `splits` restricted to its hands. Does the
   comeback gap persist in the new model?

## 8. Is it speculative schmearing? (2026-12-26)

Operator hypothesis: two people do better because people are better at the
speculative schmear, throwing an ace or ten on a trick the picker's side is
winning in the hope that a defender still to play takes it.

Data: prod dump of 2026-12-26, 8,737 hands from November 4. The cell (AI
picker + AI partner) now has 213 pair hands and 3,375 solo hands, against
103 and 1,862 before. Decisions are those the blunder battery's
`speculative_schmear` rule names. Plays the AI made for a person's seat are
left out. Ranges are 95%, clustered by hand for decisions.

### The gap now

| defense won | 2 people + 1 AI | 1 person + 2 AI |
|---|---|---|
| up to 2026-11-30 (§3) | 39.8% ± 9.5 of 103 | 26.0% ± 2.0 of 1,862 |
| after | 33.6% ± 8.8 of 110 | 27.8% ± 2.3 of 1,513 |
| all | 36.6% ± 6.5 of 213 | 26.8% ± 1.5 of 3,375 |

The earlier hands raised the question, so the later ones are the fairer
test: 6 points ± 9. The most frequent pair won 39% of 46 hands; all the
others together won 36% ± 7.

### People do throw more

Share of decisions where an ace or ten was thrown, against 1.1's chance of
throwing with the same cards and history (deploy sampling):

| defender | decisions | thrown | 1.1, same cards | difference |
|---|---|---|---|---|
| AI seats (1.1) | 1,156 | 24.8% | 25.5% | −0.7 ± 1.0 |
| person, solo | 498 | 45.0% | 26.8% | **+18 ± 5** |
| person, in a pair | 67 | 37.3% | 12.7% | **+25 ± 14** |

The AI row checks the method: 1.1's seats throw as often as the replayed
model says they should. The excess in pairs is not distinguishable from the
excess alone.

### It does not explain the gap

1. **Too rare.** People throw beyond the model's rate 0.077 times per pair
   hand and 0.027 per solo hand. If every one of those turned a loss into a
   win, the difference would cover 5 of the 10 points.
2. **No average gain.** Each person's decision was played out twice from
   the real deal, throwing and keeping, with 1.1 in every seat:

   | decisions | n | score, throw − keep | win rate |
   |---|---|---|---|
   | all | 565 | +0.02 ± 0.06 | 0 ± 2 points |
   | in a pair | 67 | +0.08 ± 0.20 | +3 ± 6 |
   | throws 1.1 would not make | 158 | +0.04 ± 0.11 | 0 ± 3 |
   | … a defender behind can take it | 82 | +0.20 ± 0.15 | +4 ± 4 |
   | … none can | 76 | −0.13 ± 0.14 | −4 ± 4 |

3. **The gap is there without them.** In hands where no person had such a
   decision, pairs won 39.6% ± 7.5 (164) and solo defenders 28.0% ± 1.6
   (2,938).

Nor is it ordinary schmearing: with the other person winning the trick,
people still play fewer points than the model would (2.7 vs 3.4,
`defenders`; 2.3 vs 3.1 in §3).

Limit: the playouts are AI-like, so point 2 cannot see value that exists
only because the seat behind is a person. Points 1 and 3 do not use them.

### Is it only the stronger players?

Operator's assumption: most people are not better than the AI in pairs,
only a stronger subset is. An average over everyone could then hide throws
that pay. To test it without choosing pairs by their results, people were
ranked by their score in *other* hands, alone with the AI (shrunk toward the
average by 100 hands), and cut where the pair hands fall into thirds:

| people's strength | defense won, pair | solo | people throw / 1.1 | score from throws 1.1 would not make |
|---|---|---|---|---|
| weakest third | 34% ± 11 of 71 | 26% ± 2 | 39% / 24% | +0.08 ± 0.16 |
| middle | 37% ± 12 of 68 | 27% ± 5 | 45% / 24% | −0.20 ± 0.42 |
| strongest third | 39% ± 11 of 74 | 27% ± 2 | 49% / 26% | +0.05 ± 0.14 |

- **On the schmear, the reading holds.** Stronger people throw more often,
  but their extra throws show no more value than anyone else's. The
  strongest third could still gain up to about 0.2 per extra throw.
- **On who carries the gap, the data cannot say.** The order runs the way
  the assumption predicts, 34% to 39%, but well within noise. Ranking is
  blunt too: the median pair player has only 40 other hands.
- **The 55 pairs' results are spread as chance alone would spread them**
  (p = 0.48), but that is weak evidence. In simulations where a third of the
  pairs win 55% and the rest 28%, which would produce the 37% average, the
  same test notices only 36% of the time. Most pairs have a handful of hands.

So a strong subset fits the data as well as a small edge shared by all. If
it is a subset, its own edge is larger than the 10-point average.

### Next

What pairs lead and when they trump in are the remaining candidates, on the
comeback hands of §4. Settling who carries the gap needs more hands from the
same regular pairs, not only more pairs.

## Reproduce

```
DSN=postgres://sheepshead:sheepshead@localhost:5433/sheepshead_prod3
uv run python app/scripts/pair_defense.py splits --dsn $DSN [--days 7]
uv run python app/scripts/pair_defense.py defenders --dsn $DSN
uv run python app/scripts/pair_defense.py replay --dsn $DSN \
    --out runs/human_pair_defense_202611/offense_1.1.jsonl      # ~6 min
uv run python app/scripts/pair_defense.py report \
    runs/human_pair_defense_202611/offense_1.1.jsonl
uv run python -m sheepshead.research.crossplay_offense \
    --out runs/human_pair_defense_202611/crossplay_1.1.jsonl    # ~2 h, 1 core
uv run python -m sheepshead.research.crossplay_offense \
    --summary runs/human_pair_defense_202611/crossplay_1.1.jsonl

# §8, on the 2026-12-26 dump
DSN=postgres://sheepshead:sheepshead@localhost:5433/sheepshead_prod4
uv run python app/scripts/pair_defense.py export --dsn $DSN \
    --out runs/human_pair_defense_202611/hands_20261226.jsonl
uv run python -m sheepshead.research.speculative_schmears \
    --hands runs/human_pair_defense_202611/hands_20261226.jsonl \
    --out runs/human_pair_defense_202611/schmears_1.1.jsonl     # ~3 min
uv run python -m sheepshead.research.speculative_schmears \
    --summary runs/human_pair_defense_202611/schmears_1.1.jsonl \
    --split 2026-11-30T18:43:16
```

The spread-between-pairs test and its simulation in §8 were one-off.
