# Is There Point Value in Hiding the Jack of Diamonds? — November 2026

**Status (2026-11-26): pre-registered, steps 1–3 RUNNING. Results (§5–§7) PENDING.**

Live players report that the deployed model (1.1) in jack-of-diamonds
partner mode plays the JD, and so reveals the partnership, earlier than
human players do. Nothing in training values hidden information
explicitly, and the reward stays terminal-only. This notebook asks
whether holding the JD longer has measurable point value, and whether
the policy sits at a local optimum that reveals early.

Run directory: `runs/jd_concealment_202611/` (git-ignored; engine
`jd_engine.py`).

## 1. Three different quantities

"Value of hiding" can mean three things, and they need different
experiments:

1. **Against the current agents.** Does holding the JD score better
   when every other seat plays as it does now?
2. **Against opponents who exploit the reveal.** If today's defenders
   barely use the information, hiding is worth nothing in self-play
   even if it would be against other opponents.
3. **Under a different convention.** Revealing also tells the picker
   who the partner is. "Reveal to coordinate" and "hide from the
   defenders" can both be stable; self-play finds one.

Steps 1–3 below need no training and address quantity 1, plus how much
information the JD actually hides. Quantities 2 and 3 need training
(defender best responses; a population seeded with concealing
partners) and are deferred until these read.

## 2. Live data (prod dump of 2026-11-24)

The dump holds 1,630 hands, 203 of them JD-mode with a partner. Trick
at which the JD was played, non-picker holders:

| holder | n | t0 | t1 | t2 | t3 | t4 | t5 | mean trick |
|---|---|---|---|---|---|---|---|---|
| AI | 155 | 7 | 31 | 33 | 37 | 22 | 25 | 2.72 |
| human | 34 | 7 | 7 | 5 | 7 | 2 | 6 | 2.24 |

On raw timing the humans in this sample reveal no later than the AI.
Thirty-four hands cannot support a comparison, and raw timing mixes
forced plays with choices. §5 adds the rate of playing the JD when a
choice existed, reconstructed from the stored hands.

## 3. Design

All self-play is JD mode, model 1.1 (`models/sheepsheadai-1.1-202611.pt`)
in every seat, 100,000 seeded deals per arm, the same deals in every
arm. "Greedy" is the argmax policy used by every certification read;
"deployed" is the live sampler (play temperature 0.5, band 1.0).

**Step 1: describe.** At every play node where the unrevealed JD holder
has the JD legal, record the legal alternatives, the policy's
probability of the JD, and the context (trick, lead or follow, what
else could be played). Report when the JD comes out, how often the
reveal was forced (JD the only legal card), and the JD rate when a
choice existed, by context. Greedy and deployed.

**Step 2: what is hidden.** A probe on the encoder output of the other
seats (defenders and picker), at their own play nodes while the partner
is unrevealed, predicts the JD holder's seat relative to the observer.
Logistic regression, held out by game, one read per trick, against the
best guess available from the picker's seat alone. If the defenders'
trunk already locates the partner before the JD appears, the JD hides
little. The same probe is read on games where the holder is made to
hold the JD (step 3's H_all), both as trained on normal games and
retrained on those games.

**Step 3: constrained-holder duplicate.** The JD holder gets an action
mask: where the JD and another card are both legal, the JD is removed
and the same policy chooses among the rest. Everything else is
unchanged. Each arm is paired with the unmasked baseline deal by deal.

| arm | mask applies | sampler |
|---|---|---|
| H_all | always (the JD comes out only when forced) | greedy, deployed |
| H_t1, H_t2, H_t3 | through tricks 0, 0–1, 0–2 | greedy |
| H_lead | when leading | greedy |
| H_follow | when not leading | greedy |
| H_d1, H_d2 | only when the JD is within 1 or 2 nats of the best alternative (the policy sees it as close) | greedy; H_d1 also deployed |

The outcome is the picker team's score multiplier m per eligible deal
(a picker, not alone, JD not buried): the partner scores m, the picker
2m, each defender −m. Reported separately for a non-picker holder and
for a picker who holds the JD (playing alone in secret). Deals are
also bucketed by the first node where the arms diverge.

The mask is a blunt instrument: H_all holds the JD even where playing
it is plainly right, so it bounds the cost of indiscriminate hiding.
H_d1 and H_d2 hold only where the policy itself is nearly indifferent,
which is where free concealment would be found.

## 4. Predictions and readings (written before the runs)

A 200-deal pilot ran while the engine was being written: 75 of 175
greedy reveals were forced, and H_all read −0.14 ± 0.07. The predictions
below were written after seeing it.

- **Step 1.** About 40% of reveals are forced. Voluntary reveals
  concentrate in leading the JD and in following trump.
- **Step 2.** Defenders locate the partner at 70% or better by their
  trick-1 nodes and 85% by trick 2, against roughly one in three by
  guessing. Under H_all the normal-game probe degrades, and the
  retrained probe still exceeds 60% by trick 2: the rest of the
  partner's play gives it away.
- **Step 3.** H_all costs about 0.10 per eligible deal. H_lead and the
  early-trick arms cost less. H_d1 and H_d2 land within ±0.01 of zero.

Readings:

- **Any arm at +0.01 or better, 2 SE clear of zero:** hiding has value
  against the current agents and the policy is not at a best response
  there. Follow with the search teacher's read of those nodes.
- **All arms at or below zero, and the probe shows defenders already
  know:** no self-play value to hide. What remains is quantities 2
  and 3, which need the trained experiments.
- **H_d arms within ±0.005:** holding is free where the policy is
  indifferent. A deployment-side tie-break toward holding would then
  change how the model feels to play against at no measured cost and
  with no retraining.

### 4.1 Added after the probe read (2026-11-26, not pre-registered)

The first probe read contradicted the step 2 prediction: the other
seats locate the holder only about 56% of the time while the JD is
unplayed (§6). The JD therefore does carry information, and the hold
mask cannot say whether its cost comes from withholding that
information from the picker or from not using the card. Four arms
separate the two. In each, the named seats' observations show the JD
holder as the revealed partner from the first play on, with no change
to anyone's cards or legal moves:

| arm | who is shown the partner | mask |
|---|---|---|
| O_all | every seat | none |
| O_picker | the picker only | none |
| O_def | the defenders only | none |
| O_all_H_all | every seat | H_all, read against O_all |

O_picker and O_def measure what the information is worth to each side
when the other does not have it. O_all_H_all measures the cost of
holding the card when holding hides nothing. A state with the partner
known and the JD unplayed never occurs in training, so these reads are
off-distribution for the network and are indicative only.

Predictions, written before the arms ran (a 300-deal smoke test of
O_all read −0.008 ± 0.077): O_picker +0.03, O_def −0.03, O_all within
±0.02 of zero, and O_all_H_all about −0.12, most of H_all's cost.

## 5. Step 1 results

Pending.

## 6. Step 2 results

Pending.

## 7. Step 3 results

Pending.
