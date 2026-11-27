# When Does the Picker Lead Fail? — November 2026

**Status (2026-11-26): pre-registered, arms RUNNING. Results (§5–§7) PENDING.**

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

Pending.

## 6. Value

Pending.

## 7. Live hands

Pending.
