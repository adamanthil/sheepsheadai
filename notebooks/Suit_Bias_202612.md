# Fail-Suit Bias in Calls and Buries (December 2026)

**Status (2026-12-26): findings recorded; the plan in §5 is a draft, nothing in it is
approved or scheduled.** The live 2.1 run is not affected.

**1.1 and 2.1 choose which suit to call almost entirely by the suit's name, not by what
the picker holds in it.** This is predictable, and it costs score. The likely cause is
that the call scorer cannot see the holding. More entropy alone should not fix it.

"Score" is game score, never card points. ± is one standard error.

## 1. The test

The rules treat clubs, spades and hearts identically as fail suits, and every diamond,
queen and jack is trump. So relabeling the fail suits in a deal and leaving the trump
alone gives an equivalent deal. An unbiased policy's choices relabel with it. Each
picker hand was read under all six relabelings: 1,400 hands per network, using those the
network would pick itself. Half of them hold a lone 7, 8 or 9 in at least two suits.

## 2. What the models do

**Calls: a lone 7, 8 or 9 in each of two suits** (table sampling; unbiased is 50%). 2.1
has no deployed settings, so 1.1's are used:

| Choice | 1.1 | 2.1 θ₁ | 2.1 θ₀ |
|---|---|---|---|
| Spades over clubs | 97% | 89% | 0% |
| Hearts over clubs | 90% | 100% | 0% |
| Hearts over spades | 1% | 62% | 0% |

- **The order is arbitrary.** θ₀ calls clubs first. One bidding phase later, θ₁ calls
  hearts and spades.
- **Real games agree.** In the 2026-12-26 production dump, 1.1 called spades in 1,349 of
  the 1,373 hands where it had a choice of suits and spades was one (98%).
- **Rank does not matter** among 7, 8 and 9: 47–50% with suits averaged out.
- **Buries lean too**, between identical cards: 1.1 buries clubs over spades nearly
  always, and 2.1 θ₁ usually buries hearts first and clubs last. 1.1 is deployed with a
  bury temperature of 0, so any lean becomes the same bury almost every time.
- **It leaks information.** When 1.1 had a choice and called hearts or clubs, spades was
  not callable 95% of the time.

## 3. What it costs

Random deals where the network picks, each call played out by that network in every seat.
Score for the picker, per hand, when a lone 10 or King and a lone 7, 8 or 9 are both
callable:

| | Low card's suit minus the 10 or King's suit | Hands |
|---|---|---|
| 1.1 | +0.63 ± 0.20 | 485 |
| 2.1 θ₁ | +0.73 ± 0.19 | 537 |

- **Why:** calling the low suit frees the 10 or King to be buried. The models then bury
  it 95–96% of the time. After calling its own suit they must keep it.
- **How often:** 515 of 1.1's 2,802 called-ace hands in the production dump. It called the
  wrong suit in 223 (43%). That is roughly 5 score per 100 hands it picks and calls.
- **Limit:** the price comes from the models playing themselves on their top choices.

## 4. Why

| Possible cause | Evidence | Verdict |
|---|---|---|
| The call scorer cannot see the holding | A linear readout of its input names the low suit 59–65% of the time (chance is 50%; about 3,000 training hands, so a lower bound) | **Main cause, probably** |
| Too little exploration | Typical probability on every other suit: 1.1 3e-8, 2.1 θ₁ 2%, θ₀ 1% | Real, and total in 1.1, but not enough alone |
| Dependent actions (call, then bury) | The bury after each call is already right. But the critic values the two calls the same (+0.005 and 0.000), so the call must learn from the final score | Makes learning slower |

- **The logits barely respond to the holding.** With suits averaged out, the preference for
  the low suit over the 10 or King's is −0.00 (1.1), +0.01 (θ₁) and −0.05 (θ₀) nats, with
  almost no spread between hands.
- **The structure explains it.** Bury and play score each card in the hand directly. A call
  scores the *ace being called*, which the picker does not hold, against one summary of the
  whole hand. Nothing links that ace to the cards held in its suit.
- **The bidding phase cannot repair this.** It freezes the encoder and the adapter that make
  the summary, so the call scorer can only reweight what is already there.
- **Not tested:** the oracle critic used in training, and a nonlinear readout.

## 5. Draft plan

**The change to test: a call scorer that sees the suit's cards.** Score each callable ace
from the hand summary plus the tokens of the cards held in that suit, with the same weights
for all three suits. It names no situation. Start its output at zero so the network plays
identically at first. The bidding phase can train it with the encoder frozen.

1. **Gate, about an hour of work and little compute.** Check that the held cards' tokens
   reveal the low suit almost perfectly. If they don't, stop.
2. **Four small bidding phases from the same 2.1 checkpoint:**

   | Arm | Call scorer | Call entropy |
   |---|---|---|
   | A | Current | Current (0.05) |
   | B | Current | Higher |
   | C | New | Current |
   | D | New | Higher |

   B tests entropy alone. D against C tests whether the new scorer also needs it.
3. **Reads:** the low suit called over the 10 or King (now about half), the suit order under
   relabeling, and head to head against A.
4. **Then, if needed,** swap suits at random in training deals to remove the leftover habit
   of naming one suit.

**Compute:** iteration 1's full 200,000-episode bidding phase took 3.2 hours on 8 workers.
Running arms beside the live run would slow it, so they should be short or wait for a gap.

Scripts and data: `runs/suit_bias_202612/` (git-ignored).
