# Is There Point Value in Hiding the Jack of Diamonds? — November 2026

**Status (2026-11-26): COMPLETE (steps 1–3 and the open-information arms). The hidden partner is worth about 0.06 a deal to the picker team, but every way of holding the JD longer loses points; conclusion in §8.**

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
choice existed, reconstructed from the stored hands (446 AI and 73
human nodes with the JD legal).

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

## 5. Step 1 results: when the JD comes out

100,000 greedy deals, 86,918 eligible. The JD holder is a non-picker
partner in 79,821 and the picker in 7,097. The deployed sampler reads
the same to the first decimal everywhere (mean reveal trick 2.57 in
both), so sampling temperature adds no early reveals. Greedy below.

**Reveal trick, partner holder.** Mean 2.57; 39.8% of reveals are
forced (the JD is the only legal card).

| trick | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| share of reveals | 11.5% | 18.3% | 20.8% | 17.2% | 15.8% | 16.4% |

**JD rate when a choice existed** (180,864 nodes, 26.6% overall):

| context | nodes | JD played | share of voluntary reveals |
|---|---|---|---|
| leading | 60,599 | 24.1% | 30.5% |
| following trump, holds a lower trump | 34,261 | 14.1% | 10.1% |
| following trump, only higher trump | 24,091 | 34.8% | 17.5% |
| void in the fail suit led | 61,913 | 32.6% | 42.0% |

| trick | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| JD rate, all choice nodes | 16.6% | 24.5% | 30.0% | 32.4% | 41.8% |
| JD rate when leading | 11.7% | 25.5% | 30.8% | 29.1% | 32.6% |

The largest single source of voluntary reveals is trumping in on a
fail suit with the JD (42%), then leading it (30%). The policy is
rarely close: the JD is within 1 nat of the best alternative at 6–17%
of choice nodes, depending on context.

**Picker holding the JD.** Mean reveal trick 3.03, 20.6% forced, JD
rate at choice nodes 23.8%, and 0.7% when leading at trick 0. The
picker already hides its own JD longer than a partner does.

**Live hands, same reconstruction** (non-picker holders, prod dump):

| holder | choice nodes | JD played | leading | follow trump, lower held | follow trump, higher only | void in fail |
|---|---|---|---|---|---|---|
| AI | 378 | 23% (87) | 27 / 137 | 2 / 67 | 17 / 46 | 41 / 128 |
| human | 60 | 32% (19) | 9 / 18 | 3 / 13 | 1 / 7 | 6 / 22 |

At trick 0 the AI played the JD at 6 of 103 choice nodes and humans at
6 of 22. In this sample humans reveal at least as readily as the AI
when they have a choice, and lead the JD more often (9 of 18). Sixty
human nodes from a handful of players cannot settle it, but the data
on hand do not show the AI revealing earlier than the humans it plays
with. The feedback may come from stronger players than this sample
holds, or from particular spots (trumping in with the JD) and not from
timing overall.

Prediction check: forced share 40% predicted, 39.8% observed. The
prediction that voluntary reveals concentrate in leads and trump
follows was half right: leads are 30%, trump follows 28%, and the
void-in-fail case, which I did not name, is the largest at 42%.

## 6. Step 2 results: what the other seats know

Probe: multinomial logistic regression on the 576-dimensional encoder
output (features, context token, memory) of an observer at its own
play node while the JD is unplayed; target is the holder's seat
relative to the observer. 12,000 base games and 12,000 H_all games
sampled, split by game. "Guess" is the best rule using the picker's
seat alone.

| observer's trick | defender: guess | defender: probe | picker: guess | picker: probe | defender probe on H_all games, retrained |
|---|---|---|---|---|---|
| 0 | 31% | 48% | 27% | 44% | 48% |
| 1 | 31% | 56% | 25% | 53% | 54% |
| 2 | 31% | 56% | 28% | 59% | 54% |
| 3 | 32% | 58% | 32% | 57% | 54% |
| 4 | 35% | 58% | 36% | 58% | 55% |
| 5 | 47% | 60% | 47% | 58% | 66% |

A small MLP probe reads 59% and 57% at defender tricks 1 and 3, so the
linear probe is not leaving much behind. The probe puts over 0.9 on
the true seat at 1–5% of nodes through trick 4. Cross-entropy falls
from 1.93 bits (guess) to about 1.5 bits and stays there from trick 1.

- **The partner is substantially hidden until the JD appears,** from
  the defenders and from the picker alike. The other seats' trunks
  locate the holder a little over half the time and almost never with
  confidence. Most of what they have is there by trick 1 and it does
  not sharpen with further play.
- **The prediction was wrong.** I predicted 70% by trick 1 and 85% by
  trick 2 for defenders; observed 56% at both.
- **Holding keeps the secret.** On H_all games the probe reads 54–55%
  through trick 4 retrained, 49–53% as trained on normal games. A
  partner made to hold the JD is no easier to find than one who has
  not yet played it.

A probe reads what is linearly present in the trunk, which bounds what
the policy can be using; it does not bound what a better inference
from the public cards could recover.

## 7. Step 3 results: the cost of holding

Paired with the baseline deal by deal; Δm is the change in the picker
team's multiplier per eligible deal with a non-picker JD holder
(n = 79,821 greedy, 79,832 deployed).

### 7.1 Hold arms

| arm | mask applies | Δm | picker-team points | picker-team win rate | mean reveal trick | deals with a changed score |
|---|---|---|---|---|---|---|
| H_all | always | −0.1580 ± 0.0035 | −2.48 | −3.15 pts | 2.57 → 3.87 | 18.4% |
| H_follow | when not leading | −0.1053 ± 0.0028 | −1.56 | −2.20 pts | → 3.42 | 11.8% |
| H_lead | when leading | −0.0244 ± 0.0019 | −0.49 | −0.37 pts | → 2.86 | 5.9% |
| H_t3 | tricks 0–2 | −0.0850 ± 0.0030 | −1.36 | −1.66 pts | → 3.43 | 13.6% |
| H_t2 | tricks 0–1 | −0.0456 ± 0.0025 | −0.70 | −0.93 pts | → 3.10 | 9.0% |
| H_t1 | trick 0 | −0.0148 ± 0.0017 | −0.22 | −0.32 pts | → 2.79 | 3.7% |
| H_d2 | JD within 2 nats of the best alternative | −0.0178 ± 0.0019 | −0.29 | −0.30 pts | → 3.03 | 5.6% |
| H_d1 | JD within 1 nat | −0.0073 ± 0.0013 | −0.13 | −0.10 pts | → 2.81 | 2.9% |
| H_all, deployed sampler | always | −0.1561 ± 0.0036 | −2.43 | −3.15 pts | 2.57 → 3.87 | 19.2% |
| H_d1, deployed sampler | JD within 1 nat | −0.0072 ± 0.0016 | −0.11 | −0.13 pts | → 2.81 | 4.2% |

Picker holding the JD (n = 7,097): H_all −0.298 ± 0.015, H_follow
−0.179 ± 0.012, H_lead −0.042 ± 0.007, H_d2 −0.017 ± 0.010, H_d1
−0.001 ± 0.007.

By the policy's own margin at the first node where the mask bound
(H_all, partner holder; gap = log p(JD) − log p(best alternative)):

| gap, nats | ≤ −3 | −3 to −1 | −1 to 0 | 0 to 1 | 1 to 3 | > 3 |
|---|---|---|---|---|---|---|
| Δm | −0.138 | −0.112 | −0.118 | −0.160 | −0.234 | −0.376 |

(For the non-positive bins the first masked node changed nothing under
greedy play; the cost comes from later nodes in the same deal.)

Reading:

- **Every hold arm loses,** each by more than 5 SE. No arm, context,
  trick or margin bucket with a non-picker holder reads positive at
  2 SE. The first reading of §4 (an arm at +0.01 or better) does not
  apply.
- **The cost is ordered by how much the mask overrides.** It grows
  with the number of tricks held (−0.015, −0.046, −0.085, −0.158) and
  with the policy's margin for the JD (−0.16 where the JD led by under
  1 nat, −0.38 where it led by more than 3). The policy's confidence
  tracks real value at these nodes.
- **Most of the cost is in following, not leading.** Holding the JD
  off the lead costs 0.024; holding it when following costs 0.105.
  The expensive holds are the ones that give up a trick the JD would
  have taken.
- **Near-ties are not free.** H_d1 reads −0.0073 ± 0.0013, outside the
  ±0.005 band of the third reading, and the deployed sampler agrees
  (−0.0072 ± 0.0016). It is the cheapest way to delay the reveal
  measured here (a quarter of a trick for 0.007), but it is a cost.
- **Predictions.** H_all −0.10 predicted, −0.158 observed. H_lead and
  the early-trick arms cheaper: yes. H_d1 and H_d2 within ±0.01: H_d1
  yes (−0.007), H_d2 no (−0.018).

The second reading of §4 required that defenders already know the
partner. They do not (§6), so these arms leave open why holding loses:
the card may simply be worth more played, or the picker may need the
information more than the defenders can use it. §7.2 separates these.

### 7.2 Open-information arms

The named seats see the JD holder as the revealed partner from the
first card; nobody's cards or legal moves change. Non-picker holder,
n = 79,821, paired with the greedy baseline (m = 0.739 there).

| arm | who is told | Δm | picker-team points | picker-team win rate |
|---|---|---|---|---|
| O_picker | the picker | +0.0400 ± 0.0024 | +0.64 | +0.67 pts |
| O_def | the defenders | −0.0846 ± 0.0038 | −1.42 | −1.93 pts |
| O_all | everyone | −0.0566 ± 0.0042 | −0.97 | −1.38 pts |
| O_all_H_all, against O_all | everyone, holder made to hold | −0.1644 ± 0.0034 | −2.52 | −3.46 pts |

Picker holding the JD (n = 7,097): defenders told −0.131 ± 0.015,
everyone told −0.098 ± 0.017.

By the trick at which the baseline deal revealed the JD (the
information arrives that many tricks early):

| baseline reveal trick | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| O_def Δm | −0.018 | −0.079 | −0.124 | −0.081 | −0.083 | −0.094 |
| O_picker Δm | +0.004 | +0.024 | +0.032 | +0.056 | +0.067 | +0.051 |

(SE 0.006–0.011 for O_def, 0.002–0.007 for O_picker. Deals that reveal
at different tricks are different deals, so the row is not a clean
dose-response.)

Reading:

- **The secret is worth points, and worth more to the defenders.**
  Telling the defenders costs the picker team 0.085 a deal; telling
  the picker gains it 0.040; telling everyone nets −0.057. The current
  defenders do use the information when they have it, which answers
  much of quantity 2 of §1 without training. The policy's reveal is a
  net transfer to the defenders in information terms.
- **Holding still loses, and for the card, not the information.** With
  everyone already told, holding the JD costs 0.164. In the normal
  game, where holding also hides the partner for 1.3 more tricks, it
  costs 0.158. The paired difference, +0.006 ± 0.004, is all the
  information those extra tricks bought.
- **The information value is early.** Defenders gain about 0.08–0.12
  from knowing before trick 1 or 2 and nothing further from knowing
  through tricks 3–5. A reveal is expensive at tricks 0–1 and close to
  free in information terms after trick 2. The policy already plays
  the JD at 17% of trick-0 choice nodes against 42% at trick 4, and
  holding it through trick 0 where it wanted to play still cost 0.015
  (H_t1).
- **Off-distribution caveat.** A known partner with the JD unplayed
  never occurs in training. Seats handed that state may misplay it,
  which would understate what the information is worth to them; the
  signs and the O_all_H_all comparison do not depend on it. Told the
  partner, the picker-holder's own play also shifts (mean reveal 3.03
  to 2.47), so the picker-holder rows mix two effects.
- **Predictions (§4.1).** O_picker +0.03 predicted, +0.040 observed.
  O_def −0.03 predicted, −0.085 observed. O_all within ±0.02
  predicted, −0.057 observed: wrong, I underrated the defenders' use
  of the information. O_all_H_all −0.12 predicted, −0.164 observed.

## 8. Conclusion

1. **Hidden partner identity has measurable point value:** about 0.06
   a deal net to the picker team, 0.085 gross, if the defenders never
   learned it early. The premise behind the player feedback is sound.
2. **Holding the JD longer does not collect that value.** Every
   constrained arm loses, from 0.007 (holding only where the policy is
   nearly indifferent) to 0.158 (always), with the cost ordered by the
   policy's own margin. The card played is worth roughly ten times
   what the extra concealment buys, and the concealment that matters
   (tricks 0–1) is where the policy already holds most.
3. **No sign of a nearby better optimum.** A local optimum that
   reveals too early would show holds near the policy's ties reading
   zero or positive. They read −0.007 ± 0.001. This does not exclude a
   distant convention in which the picker and partner both play
   differently; the masks change only the holder.
4. **The live sample does not show the AI revealing earlier than
   humans** (§5), at 60 human choice nodes.

Limits: one model (1.1), self-play opponents, greedy and deployed
samplers only. Human defenders may use an early reveal more or less
than the model's defenders do. The masks hold the JD without the rest
of the hand's play adapting to a plan of holding.

**Steps 4 and 5.** Step 4 (training defenders to exploit the reveal)
is largely answered by O_def: the current defenders already take
0.085 when told. Step 5 (a population seeded with concealing partners)
has little to find on these numbers: the whole information prize is
0.06, most of it sits in the first two tricks, and each trick of
holding costs 0.015–0.05. Recommendation: do not run either, and do
not change the 2.0 plan. 2.0's search labels re-examine these nodes
every iteration; the reveal-trick distribution and the JD rate at
trick-0 choice nodes are cheap to add to the per-iteration probes if
drift there is worth watching.

If the feel of the reveal matters apart from points, the cheapest
measured lever is a deployment-side rule that holds the JD where the
policy has it within 1 nat of its next choice: a quarter-trick later
reveal for 0.007 a deal on hands with a JD partner.
