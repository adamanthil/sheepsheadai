# Does the Picker Over-Take Its Partner's Trump Lead? — November 2026

**Status (2026-11-27): COMPLETE. The 1.1 picker over-takes a partner's
winning trump lead on two thirds of its chances, and mostly that is right.
The exception is early tricks when nothing unseen can beat the led card
(the QS-led, picker-holds-QC case): there it over-takes about half the time,
and ducking is worth +0.42 (JD) / +0.62 (called ace) per changed deal. Over
all deals that is +0.003 / +0.006. Conclusion in §6.**

Operator observation from live play: as picker, 1.1 plays QC (sometimes
QS) over a partner who led a lower queen, even when the led card is QS and
nothing lies between it and the QC. Usually the partner is not yet revealed,
but a trump lead points strongly at the partner. A human saves the QC.

Run directory: `runs/picker_overtake_202611/` (git-ignored). Engine:
`overtake_engine.py`. Tables: `analyze.py`, `results.out`. Live tally:
`live_overtakes.py`. Tricks are numbered from 0.

## 1. Node and arms

**Node.** A picker FOLLOW where a non-picker led trump and the led card is
still winning. The picker holds a trump that beats it (the over-take) and a
legal card that does not (always a lower trump, since trump must be
followed). The node is **eligible** unless the picker knows the leader is a
defender: an alone call, the picker holds or buried the partner card, or the
partner is revealed as someone else. A node is **safe** when no trump the
picker has not seen (not played, not in hand, not buried) beats the led
card. QS led with the QC in hand is always safe.

Model 1.1 in every seat, greedy, 100,000 seeded deals per arm and mode, the
same deals across arms. Masked arms play the policy's best non-over-taking
card at eligible nodes:

| arm | duck when |
|---|---|
| base | never |
| D_hid | every eligible node |
| D_safe | eligible and safe |
| D_true | the leader really is the partner (hidden information, not a policy; a bound) |

Outcome: Δm, the picker team's multiplier, paired with base by deal over
picked deals, bucketed by the first node the mask changed. Picker points
are also given.

## 2. How often

| | JD | called ace |
|---|---|---|
| picked deals with an eligible node | 17.6% | 13.9% |
| over-take rate, greedy (deploy sampler) | 67.7% (67.7%) | 66.5% (66.4%) |
| leader really is the partner | 95.3% | 97.5% |
| over-take rate when leader is a defender | 64.4% | 85.0% |
| safe nodes: over-take rate | 67.7% | 58.9% |
| **QS led, picker holds QC: over-take rate** | **59.6%** | **49.0%** |
| … at tricks 0–1, per 100k deals | 944 nodes, 55.7% | 1,226 nodes, 52.8% |
| QH/QD led, safe, tricks 0–1 | 92.6% | 95.2% |
| partner revealed = leader: over-take rate | 71.2% | 63.4% |

The deploy sampler (play T = 0.5, band 1) changes the rate by under half a
point: the policy is decided here (over-take preferred by more than 3 nats
at about half the nodes; within 1 nat at 10%).

Live hands (prod dump of 2026-11-24, 1.1 picker, sampled; humans for
context). Over-takes / eligible:

| | all | safe | safe & partner | QS led |
|---|---|---|---|---|
| AI, JD | 20/34 | 5/7 | 4/6 | 1/2 |
| AI, called ace | 66/117 | 14/27 | 13/26 | 4/14 |
| human, JD | 1/3 | 0/1 | 0/1 | 0/1 |
| human, called ace | 22/42 | 2/13 | 2/13 | 1/4 |

Live 1.1 over-takes a little less than greedy self-play (57%). On safe nodes
the AI over-takes 19 of 34 and humans 2 of 14. The counts are small.

## 3. Value of ducking

Δm per picked deal, ± SE:

| arm | JD Δm | changed | per changed deal | CA Δm | changed | per changed deal |
|---|---|---|---|---|---|---|
| D_hid | −0.0172 ± 0.0014 | 12.5% | −0.138 | −0.0116 ± 0.0014 | 9.7% | −0.120 |
| D_safe | **+0.0022 ± 0.0005** | 2.4% | +0.094 | **+0.0032 ± 0.0006** | 2.0% | +0.161 |
| D_true (bound) | −0.0145 ± 0.0014 | 11.9% | −0.122 | −0.0084 ± 0.0013 | 9.4% | −0.090 |

Over-taking is right as a rule. Ducking every eligible node costs 0.012–0.017
a deal, and ducking only when the leader really is the partner still loses.
So the policy is not failing to recognize its partner. Covering the partner
is correct when a higher trump is still out and seats remain to play
(unsafe: −0.18 per changed deal in both modes) and when a jack or diamond
was led (−0.16 to −0.34).

D_safe by led card × trick × partner state (per changed deal):

| first change | JD n | JD Δm | CA n | CA Δm |
|---|---|---|---|---|
| **QS led, tricks 0–1, partner hidden** | 521 | **+0.415 ± 0.047** | 645 | **+0.616 ± 0.048** |
| QH/QD led, tricks 0–1, hidden | 255 | +0.310 ± 0.064 | 408 | +0.397 ± 0.061 |
| J/diamond led, tricks 0–1, hidden | 52 | +0.250 ± 0.091 | 27 | −0.333 ± 0.141 |
| QS led, tricks 2+, hidden | 313 | +0.045 ± 0.066 | 54 | −0.148 ± 0.190 |
| QH/QD led, tricks 2+, hidden | 436 | −0.135 ± 0.044 | 161 | −0.547 ± 0.112 |
| J/diamond led, tricks 2+, hidden | 372 | −0.159 ± 0.044 | 207 | −0.778 ± 0.095 |
| any, partner revealed | 309 | +0.026 ± 0.027 | 288 | −0.017 ± 0.030 |

In picker points, the early QS duck is worth +5 to +12 points a hand.

## 4. Reading

- **The operator's case is a real, costly mistake.** On tricks 0–1, with QS
  (or QH/QD) led by a hidden partner and nothing unseen that beats it, the
  picker over-takes 53–95% of the time. Ducking gains 0.3–0.6 of a
  multiplier on each deal it changes, at 7–13 SE. The leader is the partner
  98–100% of the time there, so the risk of letting a defender's trump
  stand is small.
- **It is narrow.** These nodes occur on about 1–1.7% of picked deals, so
  the whole class is worth +0.003 (JD) to +0.006 (called ace) a deal. That
  is a tenth or less of a release step (1.0 was +0.046 over the v2
  release).
- **Late, the same play reads the other way.** On tricks 2+, a hidden
  "partner" leading trump is a defender 20–50% of the time (defenders lead
  trump once they are short of fail). There, over-taking a safe queen or
  jack is correct: −0.14 to −0.78 per changed deal for ducking. With the
  partner revealed, ducking and over-taking come out even (±0.03), which
  fits the choice being only about who leads next.
- **What the policy seems to miss** is the early-trick prior that a trump
  lead is the partner's. It treats a QS lead at trick 0 much as it treats
  one at trick 3. Its ordering across led cards does follow the value: it
  over-takes QH/QD at tricks 0–1 more often (93–95%) than QS (53–56%), and
  ducking gains less on QH/QD (+0.31/+0.40) than on QS (+0.42/+0.62). The
  error is in the level: ducking gains in both cells, yet the policy
  over-takes in most of them.

Limits: self-play opponents and one model. The mask changes one card and
the rest of the hand is played by a policy that did not plan for it, which
if anything understates the value of the duck. The cell table was cut after
seeing D_safe's buckets; the QS-early cell is large enough (8.8 SE and
12.8 SE) not to rest on that.

## 5. Possible follow-ups (not run)

- A search-teacher read of the QS/QH/QD early nodes, to see whether the
  committee already labels the duck (if so, the policy-iteration targets
  carry it and it is a distillation gap; if not, the teacher has the same
  blind spot).
- A probe of whether the encoder represents "led card is unbeatable by
  unseen trump": a linear probe at these nodes.

## 6. Conclusion

1.1 over-takes a partner's winning trump on two thirds of its chances, and
as a rule that is right. Covering protects the trick while higher trump is
out, and late in the hand a trump leader is often a defender. The
exception is the case the operator saw. On tricks 0–1, when the led queen
cannot be beaten by anything unseen (above all QS led with QC in hand), the
picker over-takes about half the time (QS) to nineteen times in twenty
(QH/QD), where ducking is worth +0.3 to +0.6 multiplier units per
occurrence. It is a real blunder class, but a rare one: about +0.003 (JD)
and +0.006 (called ace) a deal in total.
