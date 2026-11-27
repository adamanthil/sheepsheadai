# When Does the Picker Lead Fail? — November 2026

**Status (2026-11-27): COMPLETE. The picker leads fail on 30% (JD) and 16% (called ace) of leads where it could lead trump, by a trump-count threshold; forcing trump costs 0.03–0.06 a deal. Conclusion in §8.**

The textbook picker leads trump: the picker's side holds most of it,
and drawing the defenders' trump protects the picker's fail. This
notebook measures how often the deployed model (1.1) leads a fail card
as picker instead, in which situations, and whether those leads cost
or earn points against the current agents. It is unrelated to the JD
concealment study and shares only the method (seeded duplicate with an
action mask).

Run directory: `runs/picker_fail_lead_202611/` (git-ignored; engine
`lead_engine.py`). Tricks are numbered from 0 throughout.

## 1. Questions

1. **How often.** Of picker leads where trump and fail are both legal
   ("choice leads"), what share is fail, by partner mode?
2. **Pattern.** By trick; by how much trump the picker holds and how
   much is still unseen; by whether the picker holds the highest
   unseen-or-held trump; by whether the partner is known; by the kind
   of fail led (called suit, an ace, a ten, a low card).
3. **Value.** Does making the picker lead trump at those nodes change
   the score? And in the other direction, does leading fail where the
   policy narrowly prefers trump?

## 2. Design

Model 1.1 (`models/sheepsheadai-1.1-202611.pt`) in every seat, greedy,
100,000 seeded deals per arm in each partner mode (JD and called ace),
the same deals across arms within a mode. The deployed sampler is not
run; in the JD study it changed no read.

At every picker lead the engine records the hand, trump held, trump
unseen by the picker (not played, not held, not in the bury), the
policy's total probability on fail, the margin between the best fail
and the best trump, the card led and who won the trick.

| arm | mask on picker choice leads |
|---|---|
| base | none |
| T_all | must lead trump |
| T_out | must lead trump while any trump is unseen |
| T_d1 | must lead trump where fail is preferred by under 1 nat (or trump already is) |
| F_d1 | must lead fail where trump is preferred by under 1 nat (or fail already is) |

Outcome: the picker team's multiplier m per non-leaster deal, paired
with base deal by deal, bucketed by the first node the mask changed.

A fail lead in the called suit is its own category in called-ace mode:
it brings out the partner's ace and is a standard play, not a
departure from leading trump.

Live hands (prod dump of 2026-11-24, local restore): the same
trump-or-fail tally for picker choice leads, AI and human, reported
for context only.

## 3. Predictions (written before the arms were read)

A 400-deal pilot per mode ran while the engine was being written: fail
on 124 of 405 choice leads in JD mode (85 low cards, 38 aces) and 67
of 362 in called-ace mode (31 called suit, 19 aces, 17 low). With no
trump unseen, 46 of 60 choice leads were fail. Predictions were
written after seeing it.

- **Rate.** JD mode about 30% of choice leads; called ace about 18%,
  of which nearly half are the called suit.
- **Pattern.** The fail share rises with the trick number and is above
  75% once no trump is unseen. At trick 0 it is under 10% in JD mode.
  It is higher when the picker holds three or fewer trump, and higher
  in JD mode before the partner is known than after.
- **Value.** T_all costs 0.02–0.05 per deal in each mode, most of it
  from nodes with no trump unseen. T_out, which exempts those, costs
  under 0.02. T_d1 and F_d1 land within ±0.005 of zero.

## 4. Readings fixed in advance

- **T_out at +0.01 or better, 2 SE clear of zero, in either mode:** the
  picker leads fail too often while defenders may still hold trump;
  the policy is not at a best response there. Follow with the search
  teacher's read of those nodes.
- **T_out at −0.01 or worse:** the fail leads earn their place against
  these agents.
- **Between:** no measurable value either way at the level of the
  whole class; look at the buckets (trick, trump held, kind of fail)
  for a subclass that reads differently, treating any single bucket at
  under 3 SE as noise given their number.
- **F_d1 at +0.01 or better:** the picker leads fail too rarely at its
  close calls.

Limits: self-play opponents, one model, and a mask that changes one
lead without the rest of the hand's plan adapting.

## 5. How often and where

100,000 deals per mode. "Choice lead": a picker lead with trump and
fail both in hand.

| | JD | called ace |
|---|---|---|
| picked deals | 96,140 | 90,205 |
| picker leads / choice leads | 238,248 / 104,075 | 226,619 / 89,563 |
| fail share of choice leads | **30.4%** | **15.6%** |
| deals with at least one fail lead at a choice | 27.5% | 14.4% |
| fail led: low card / ace / ten / called suit | 73% / 26% / 1% / — | 34% / 17% / 1% / 48% |

**By trick** (fail share of choice leads):

| trick | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| JD | 17.7% | 11.9% | 21.6% | 43.5% | 69.4% |
| called ace | 4.5% | 2.4% | 6.5% | 20.5% | 54.3% |

**By trump the picker has not seen** (not played, held or buried):

| unseen trump | none | 1–2 | 3–5 | 6+ |
|---|---|---|---|---|
| JD | 79.7% | 41.3% | 24.1% | 23.7% |
| called ace | 58.6% | 19.3% | 10.1% | 8.8% |

Only 5–9% of choice leads come with no trump unseen, so drawn trump
explains little of the total. While trump is unseen the fail share is
27.6% (JD) and 11.5% (called ace).

**By trump held, the dominant variable.** Fail share of choice leads:

| trick | mode | 1 trump | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| 0 | JD | — | 100% (n=334) | 81.7% | 7.0% | 0.0% |
| 0 | called ace | — | 91.5% (n=71) | 43.8% | 0.0% | 0.0% |
| 1 | JD | 83.2% | 72.6% | 7.3% | 0.0% | — |
| 1 | called ace | 44.3% | 31.5% | 0.6% | 0.0% | — |
| 2 | JD | 76.3% | 40.4% | 3.7% | — | — |
| 2 | called ace | 30.5% | 15.2% | 0.9% | — | — |

The policy is close to a threshold rule. With four or more trump at
trick 0 the picker leads trump (93–100%). With three or fewer it leads
fail, almost always in JD mode and about half the time in called ace.
The threshold drops by one trump per trick. Across all tricks with
trump unseen: 68.8% fail holding one trump, 36.2% two, 14.3% three,
2.9% four in JD mode; 44.3%, 12.8%, 4.4%, 0.0% in called ace.

**Other splits, trump unseen:**

| | JD | called ace |
|---|---|---|
| holds the top trump / does not | 26.3% / 28.7% | 8.2% / 15.1% |
| partner known / unknown | 36.6% / 25.9% | 29.6% / 7.6% |
| alone, or picker is own partner | 12.3% | 4.1% |

Holding the boss trump barely matters in JD mode. The partner-known
rows are later tricks with fewer trump, so that contrast is mostly the
trump-count effect again. At trick 0 in JD mode a picker with no fail
ace leads fail 26.6% of the time against 7.8% with one; a led fail ace
wins the trick about a third of the time, a led low card under 1%.

The policy is decided at these nodes: fail and trump are within 1 nat
at 8% of choice leads in both modes.

Prediction check: rates 30% and 18% predicted, 30.4% and 15.6%
observed, the called suit 48% of called-ace fail leads. "Above 75%
with no trump unseen": 79.7% in JD, 58.6% in called ace (wrong there).
"Under 10% at trick 0 in JD": 17.7%, wrong; I missed the weak-hand
fail lead from the first seat. "Higher with three or fewer trump":
yes, and far more sharply than I expected. "Higher before the partner
is known": wrong sign (25.9% unknown, 36.6% known).

## 6. Value

Paired with base, Δm per picked deal.

| arm | JD: Δm | JD: leads changed | JD: per changed deal | called ace: Δm | leads changed | per changed deal |
|---|---|---|---|---|---|---|
| T_all (must lead trump) | −0.0673 ± 0.0023 | 27.5% | −0.245 | −0.0325 ± 0.0016 | 14.4% | −0.226 |
| T_out (while trump unseen) | −0.0618 ± 0.0023 | 23.2% | −0.266 | −0.0300 ± 0.0015 | 9.4% | −0.318 |
| T_d1 (trump where fail leads by < 1 nat) | −0.0036 ± 0.0008 | 4.6% | −0.078 | −0.0039 ± 0.0007 | 3.9% | −0.100 |
| F_d1 (fail where trump leads by < 1 nat) | −0.0005 ± 0.0008 | 4.2% | −0.011 | −0.0001 ± 0.0007 | 3.7% | −0.002 |

T_out, by the first lead the mask changed (Δm on those deals):

| bucket | JD | called ace |
|---|---|---|
| trick 0 | −0.340 ± 0.031 | −0.119 ± 0.060 |
| trick 1 | −0.133 ± 0.030 | −0.234 ± 0.086 |
| trick 2 | −0.306 ± 0.023 | −0.239 ± 0.043 |
| trick 3 | −0.256 ± 0.016 | −0.357 ± 0.030 |
| trick 4 | −0.260 ± 0.015 | −0.380 ± 0.022 |
| base led a low card | −0.231 ± 0.011 | −0.210 ± 0.023 |
| base led an ace | −0.366 ± 0.019 | −0.289 ± 0.037 |
| base led the called suit | — | −0.466 ± 0.028 |
| 1–2 trump unseen | −0.338 ± 0.015 | −0.550 ± 0.026 |
| 3–5 unseen | −0.260 ± 0.019 | −0.137 ± 0.030 |
| 6+ unseen | −0.218 ± 0.016 | −0.182 ± 0.027 |
| holds 1 trump | −0.303 ± 0.012 | −0.388 ± 0.019 |
| holds 2 | −0.202 ± 0.017 | −0.246 ± 0.033 |
| holds 3 | −0.271 ± 0.030 | −0.097 ± 0.056 |
| policy margin for fail under 1 nat | −0.117 ± 0.022 | −0.134 ± 0.030 |
| 1–3 nats | −0.221 ± 0.016 | −0.330 ± 0.024 |
| over 3 nats | −0.334 ± 0.014 | −0.452 ± 0.031 |

Reading:

- **The second reading of §4 applies in both modes: the fail leads
  earn their place.** Forcing a trump lead while trump is unseen costs
  0.062 a deal in JD mode and 0.030 in called ace, 20–27 SE, and a
  quarter to a third of a multiplier on each deal it changes.
- **No bucket reads positive.** Every trick, trump count, kind of fail
  and margin bucket is negative, the weak-hand trick-0 lead in JD mode
  among the most costly to override (−0.34).
- **The cost follows the policy's margin** (−0.12, −0.22, −0.33 in JD;
  −0.13, −0.33, −0.45 in called ace), as in the JD study: the policy's
  confidence tracks value at these nodes.
- **The close calls are balanced.** Forcing fail where the policy
  narrowly prefers trump changes nothing (−0.0005 and −0.0001). Forcing
  trump where it narrowly prefers fail costs 0.004. The picker is not
  leading fail too rarely either. Sub-buckets of F_d1 reach 2–4 SE in
  both directions (1–2 trump unseen −0.16 ± 0.04, 3–5 unseen +0.10 ±
  0.04 in called ace); with some forty buckets per arm these are at
  the edge of noise and were not pre-specified.
- **Predictions.** T_all 0.02–0.05: JD −0.067 (larger), called ace
  −0.033. "Most of the cost from nodes with no trump unseen" and
  "T_out under 0.02": both wrong; exempting those nodes removed under
  a tenth of the cost. T_d1 and F_d1 within ±0.005: yes.

## 7. Live hands

Picker choice leads in the prod dump, substituted plays excluded:

| picker | mode | choice leads | fail | by trick 0–4 | while trump unseen |
|---|---|---|---|---|---|
| AI | JD | 192 | 62 (32%) | 10/36, 8/45, 12/48, 13/34, 19/29 | 53 / 181 |
| human | JD | 58 | 11 (19%) | 4/14, 2/13, 3/13, 2/14, 0/4 | 11 / 54 |
| AI | called ace | 978 | 167 (17%) | 9/208, 6/170, 16/235, 40/210, 96/155 | 107 / 884 |
| human | called ace | 293 | 40 (14%) | 3/44, 6/64, 5/87, 12/61, 14/37 | 35 / 278 |

The live AI matches self-play (32% and 17% against 30.4% and 15.6%).
Humans lead fail somewhat less in JD mode (19%, n = 58) and about as
often in called ace. In called ace the AI's fail leads are 40% called
suit (67 of 167) and the humans' 55% (22 of 40). Not controlled for
hand strength, and the human counts are small.

## 8. Conclusion

The 1.1 picker leads fail on 30% of its choice leads in JD mode and
16% in called ace. The pattern is a trump-count threshold: lead trump
with four or more at trick 0 (one fewer each trick after), fail below
it, more readily in JD mode. In called ace about half the fail leads
are the called suit. Against the current agents these leads are worth
0.03–0.06 a deal over leading trump, no subclass reads as a mistake,
and the close calls are balanced in both directions.

Limits: self-play opponents and one model. The mask changes one lead
and the rest of the hand is played by a policy that did not plan for
it, which overstates the cost of a forced trump lead somewhat. Whether
the weak-hand picks behind most of these leads should be picks at all
is a separate question about the pick head.
