# Fail-Suit Bias in Calls and Buries (December 2026)

**Status (2026-12-26, night): fixed on a test copy of 2.1 θ₁ by letting search teach the
call (§7).** In real play-outs the new calls score +5.8 to +7.8 per 100 called-ace hands
picked. Both versions tested pass certification. 2.1 is paused.

**Update (2026-12-27): not yet shown to work in the normal recipe.** One real update left the
choice of suit at 50% (§7.9). The plan is [`Sheepshead_2.2_Plan_202612.md`](Sheepshead_2.2_Plan_202612.md).

**1.1 and 2.1 choose which suit to call almost entirely by the suit's name, not by what
the picker holds in it.** This is predictable, and it costs score. The likely cause is
that the call scorer cannot see the holding. More entropy alone should not fix it.

**Correction (§6, §7).** The main cause is the training signal. The hand summary barely shows
the holding because noisy game scores never taught it to. The same network learns it from
search's comparisons, provided the whole network trains.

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

## 5. First plan: a new call scorer (replaced by §7)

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

## 6. What the call scorer tests showed

Three of these arms ran, for 50,000 games each: the current scorer stayed at 50%, one with
attention to the hand ended at 50.1% (it could not have worked), and one that sees each suit's
cards and starts without a favorite reached 51.6%, under the bar of 53% set in advance.
Tables and the scratch tests that moved the diagnosis are in
[the 3.0 plan](Sheepshead_3.0_Plan_202612.md), §2 and §6.

## 7. Search teaches the call

### 7.1 Where search has something to teach

Policy iteration searches plays and holds every bidding decision to the policy. To see where
that leaves score behind, each decision of 2.1 θ₁ was searched twice at 256 iterations. One
search picks, the other scores that pick against the policy, so luck earns nothing.

| Decision | Decisions | Gain from search's choice, score per decision |
|---|---|---|
| Pick or pass | 872 | +0.014 ± 0.008 |
| **Call or alone, called ace** | 276 | **+0.065 ± 0.022** |
| Partner or alone, jack of diamonds | 290 | −0.001 ± 0.006 |
| First bury card | 566 | −0.33 ± 0.04 |
| Second bury card | 566 | −0.26 ± 0.03 |

- **Only the called-ace call has something to learn from search.** Picks and jack of diamonds
  decisions can stay with PPO.
- **Search picks worse buries than θ₁ does,** so bury labels would do harm at this budget.
- **Limit:** the judge is θ₁'s own search, so errors shared by its policy and critic don't show.

The blunder battery takes this read with `run --search`.

### 7.2 Method

- **Labels.** θ₁ bids 27,000 called-ace deals, search reads each call at 256 iterations, and the
  hand stops there: 23,927 labels in 49 minutes on 8 workers. 1,902 of them are the hands of §3,
  where search puts the low suit +0.32 ± 0.02 ahead and prefers it 69% of the time.
- **Six namings.** Each label trains under all six namings of the fail suits. The prior in the
  target is θ₁'s policy averaged over them, so the target has no favorite suit.
- **Loss.** Policy iteration's: cross-entropy to the target plus the expected miss, learning
  rate 1e-4 on a cosine, 512 calls a step, 4,000 steps (23 minutes).
- **Everything else is held** to what θ₁ did in 2,000 of its own games: picks, buries, plays and
  jack of diamonds decisions, at the usual weight of 10.

**A flaw in the target, found on the way.** The target pushes each action by its search value
relative to the *average* action, capped at 8 on either side. Going alone is usually so much
worse that both calls hit the upper cap in about 40% of the hands of §3, which erases the
difference between them: the target preferred the low suit 57% of the time instead of 67%.
Measuring from the *best* action with a cap of 16 fixes it. Among searched plays only 1.0% have
two cards at the cap, so 2.1's play training is barely affected. The first runs used the flawed
target and are not reported below.

### 7.3 Results

One training seed each. "With the head" adds a layer, used only in training, that predicts from
the hand summary how many fail cards and card points the picker holds in each suit.

| | θ₁ | Call head only | Whole network | Whole network, with the head |
|---|---|---|---|---|
| Low suit is the top choice, 206 held-out hands | 50% | 53% | 91% | **98%** |
| Low suit, average probability | 50% | 50% | 70% | **80%** |
| Low suit, battery's 400 hands, table sampling | 49.9% | – | 83.4% | **96.5%** |
| Score missed per call, by search | 0.207 | 0.188 | 0.161 | **0.148** |
| Alone, called ace (the labels ask for 13.9%) | 11.6% | 14.5% | 14.3% | 14.4% |
| Called suit by name: H over C, H over S, S over C (want 50) | 97, 43, 92 | – | 54, 50, 62 | 51, 49, 51 |
| Battery, wrong suit called, score per 100 called-ace deals | 2.29 | – | 0.76 | **0.16** |
| Battery, play mistakes, score per 100 deals | 4.65 | – | 4.67 | 4.63 |

**Real play-outs, without search.** New called-ace deals, 68,688 hands θ₁ picked. Where a version
calls differently from θ₁, the hand is played both ways on the same deal, θ₁ in every seat on its
top choices:

| Version | Calls changed | Per changed call | Per 100 hands picked |
|---|---|---|---|
| Call head only | 33% | +0.06 ± 0.03 | +1.9 ± 1.0 |
| Whole network | 31% | +0.19 ± 0.03 | **+5.8 ± 1.0** |
| Whole network, with the head | 32% | +0.24 ± 0.03 | **+7.8 ± 1.0** |

- **It works, and the whole network has to train.** Training the call head alone never learns
  which suit to call: changing one ace for another gains it +0.04 ± 0.03. Its small gain is
  mostly from going alone more.
- **The head helps but isn't needed:** +2.0 ± 0.6 per 100 hands over the plain version, and it
  starts learning sooner (64% against 51% at step 1,000).
- **Nothing else moved much.** Divergence from θ₁ ended at 0.004 or less on picks, buries and
  plays, and 0.008 or less on jack of diamonds decisions. The battery's play mistakes are flat.

**Limits.** One seed per version. The gain is for the picker's side on called-ace hands, so
overall strength moves less. Whether it lasts through later iterations is untested.

### 7.4 Certification

Both versions pass against θ₁, over 8,000 deals each. Edge in score per deal:

| Version | Overall | Called ace | Jack of diamonds | Leasters |
|---|---|---|---|---|
| Whole network | **+0.0083 ± 0.0032** | +0.0135 | +0.0031 | −0.0194 ± 0.0079 |
| Whole network, with the head | **+0.0086 ± 0.0033** | +0.0177 | −0.0004 | −0.0008 ± 0.0084 |

- **Head to head cannot tell the two versions apart.** The play-outs of 7.3 can: they compare
  only the changed calls, on many more hands.
- **The gain is mostly in called-ace games,** where it should be.
- **One thing to watch:** the plain version lost ground in leasters, 2.5 standard errors. The
  version with the head did not. It may be chance, as one of several reads.
- The convention, pick and leaster rates hold. Going alone rises from 10.2% to 11.5% and 11.6%.
- For scale, all of iteration 1's play training gained +0.043.

### 7.5 What search still gains, model by model

The read of 7.1 as the blunder battery now takes it: 600 fixed deals, score per decision from
taking the search's choice.

| Decision | 1.1 | θ₀ | 2.1 θ₁ | Whole network | With the head |
|---|---|---|---|---|---|
| Pick or pass | −0.002 ± 0.008 | +0.009 ± 0.009 | +0.006 ± 0.011 | +0.021 ± 0.012 | +0.011 ± 0.012 |
| **Call or alone, called ace** | +0.036 ± 0.026 | **+0.186 ± 0.038** | **+0.098 ± 0.022** | +0.030 ± 0.011 | +0.011 ± 0.014 |
| Partner or alone, jack of diamonds | +0.021 ± 0.015 | +0.035 ± 0.016 | +0.009 ± 0.012 | +0.007 ± 0.012 | −0.002 ± 0.010 |
| First bury | −0.276 ± 0.036 | −0.265 ± 0.038 | −0.314 ± 0.038 | −0.409 ± 0.041 | −0.268 ± 0.036 |
| Second bury | −0.282 ± 0.033 | −0.220 ± 0.032 | −0.293 ± 0.032 | −0.241 ± 0.031 | −0.311 ± 0.032 |

- **Training used up most of what search had to offer on calls.** 7.1 read θ₁ at +0.065 ± 0.022
  on other deals; the two agree within error.
- **Each model is its own judge,** so this does not rank models. 1.1 reads low on calls and
  still calls the low suit half the time.

### 7.6 Other decisions lean on suit names too

2.1 θ₁'s saved games were replayed under all six relabelings along the same actions (9,493
decisions with a choice). A policy without suit habits would not change at all.

| Decision, with cards or calls of two or more fail suits to choose from | Decisions | Probability moved by names | Top choice changes |
|---|---|---|---|
| Call | 99 | 42% | 94% |
| Bury | 499 | 13% | 41% |
| Play, leading | 935 | 9% | 53% |
| Play, following | 1,445 | 4% | 44% |

- **Plays and buries lean far less than calls.** The top choice changes often because many of
  these choices are close to even, and a small push flips them.
- **What it costs is not known.** Where two cards are worth the same, a habit costs nothing.
- **This is a reason to relabel whole games in training,** not only calls.

### 7.7 Decisions for 2.2 (operator, 2026-12-26)

- Policy iteration continues as **2.2**; 3.0 stays the name for a run from scratch.
- **The network is unchanged and there is no auxiliary head.**
- **No separate phase for calls.** They are searched inside the normal games, and taking 2–3
  iterations to catch up is fine.
- **Relabel the fail suits of each saved game at random every time it is drawn for training,** a
  general rule, if it teaches calls fast enough. Training on all six every time would add about
  7 hours to an update, and a game drawn about 20 times sees 5.8 of the 6 anyway. The fallback is
  all six for searched calls only. 7.8 tests both.

2.2 starts from θ₀ (operator, 2026-12-27). Its plan is
[`Sheepshead_2.2_Plan_202612.md`](Sheepshead_2.2_Plan_202612.md).

### 7.8 Can calls be learned inside the normal updates?

2.1's normal update searches 7,000 games. Half are called ace and about 90% of those reach a
call, so it would label about 3,150 calls. Simulated with the labels of 7.2: 3,140 more calls
arrive at each update, which trains on all so far for 740 steps with everything else held. Low
suit as the top choice on the 206 held-out hands:

| After update | Falls in | All six names, own average | One random name per draw, own average, two seeds | All six names, mixed in with plays |
|---|---|---|---|---|
| Start | | 50% | 50, 50% | 50% |
| 1 | Iteration 1 | 52% | 52, 52% | 51% |
| 2 | Iteration 2 | 55% | 53, 54% | 51% |
| 3 | Iteration 2 | 68% | 54, 57% | 51% |
| 4 | Iteration 2 | 81% | 59, 64% | 51% |
| 5 | Iteration 2 | 84% | 70, 76% | 52% |
| 6 | Iteration 3 | **93%** | **77, 80%** | 51% |

- **Searched calls need their own average in the loss.** Mixed in with plays they carry 2.4% of
  the weight and the call is never learned.
- **One random name per draw works, one to two updates behind.** It sees about 63,000 call
  examples an update, against 380,000 with all six.
- **The suit favorite goes in the first update** in every version. Learning to read the hand is
  what takes time.

**The recorded choices can simply be relabeled with the hand.** The runs above average θ₁'s policy
over all six names to build each target, which means replaying every game six times. Using its
recorded choice as dealt and renaming that instead, with one random name per draw, reached 67% at
update 5 and 75% and 74% at update 6 (two seeds), against 70–76% and 77–80%. The small loss comes
from θ₁'s strong favorites in the targets: they prefer the low suit 58% of the time instead of 67%.
Later updates are labeled by a network that has lost those favorites, so it should shrink.

**Limits.** The labels are all θ₁'s, and plays do not improve alongside. The simulated updates also
took 740 large steps, where a real later update takes about 21,900 small ones with about 3 searched
calls in each. So neither the pace here nor "never learned" for mixed averaging is settled for the
real trainer. 7.9 is its first update.

### 7.9 One update in the real trainer

Branch `call-labels` (`e466abec`) makes four changes to 2.1: called-ace calls are searched, targets
are measured from the best option (cap 16), searched bidding has its own average, and each game is
drawn under a random suit naming. Three versions each repeated 2.1's first update: θ₀, iteration 1's
saved games, 10 passes, one seed each. The games' 3,084 called-ace deals had their calls searched
afterwards.

| | Relabeling only | All four | All four, calls averaged with plays |
|---|---|---|---|
| Head-to-head against 2.1's update, score per 100 deals | −0.1 ± 0.4 | **+1.4 ± 0.4** | **+1.9 ± 0.4** |
| Only its bidding | −0.1 ± 0.3 | +1.8 ± 0.4 | +1.7 ± 0.4 |
| Only its plays | −0.2 ± 0.3 | −0.6 ± 0.3 | −0.0 ± 0.3 |
| Goes alone, % of picks (2.1's update 18.4) | 18.3 | 15.4 | 15.6 |
| Battery total (2.1's update 4.65) | 4.54 | 4.61 | 4.51 |
| Low card's suit over the 10 or King's, % (2.1's update 50.2) | 50.0 | 50.3 | 50.1 |

Head-to-heads are 8,000 deals per partner mode, ± one standard error. The runs differ only by seed
noise and the listed change, but one seed each cannot separate small differences.

**The gain is going alone less, not choosing the suit better.** On all 319 held-out searched calls,
averaged over the six suit names, by the search's own scores:

| | θ₀ | Relabeling only | All four | Calls averaged with plays |
|---|---|---|---|---|
| Score missed per call | 0.395 | 0.394 | 0.207 | 0.212 |
| From alone or call (319) | 0.206 | 0.207 | **0.021** | **0.025** |
| From which suit, once calling (185) | 0.381 | 0.377 | 0.377 | 0.377 |
| Goes alone where search would call, % (272) | 14.5 | 14.5 | 2.8 | 3.0 |
| Goes alone where search would too, % (47) | 96.7 | 96.9 | 91.3 | 90.2 |
| Low suit over the lone 10 or King's, % (43) | 50.3 | 49.7 | 49.6 | 49.8 |

- **Which suit to call has not started to move.** 7.8 expected about 52% after the first update, so
  this neither confirms nor rules out that later updates teach it.
- **The labels do carry the lesson.** Search scores the low suit +0.54 ± 0.17 above the 10 or
  King's on those 43 hands.
- **Whether calls need their own average is still open.** Alone or call is learned equally well
  either way; 7.8's difference was in the suit choice, which neither version has learned yet.

**Relabeling removes most of the suit habit in one update and costs plays nothing measurable.**
Probability moved by suit names on 250 held-out games:

| Decision | θ₀ | 2.1's update | Relabeling only | All four |
|---|---|---|---|---|
| Call | 23.3% | 23.4% | 1.6% | 3.1% |
| Bury | 12.8% | 12.7% | 1.5% | 1.5% |
| Play | 3.2% | 3.1% | 1.9% | 2.0% |

Averaged over names, picks, buries and the jack of diamonds choice stayed close to θ₀ in every
version.

### 7.10 Five updates at the real call weight: the suit is not learned

2026-12-27, the test in the [2.2 plan](Sheepshead_2.2_Plan_202612.md), §4.1. 2.2's iteration 1
training from θ₀, then four updates of real length. Each added 7,000 new games in which only the
partner choice was searched, with calls weighted to the 5% of the searched loss a real update gives
them. The hands: 1,902 with a lone 7, 8 or 9 in one callable suit and a lone 10 or King in the other,
never trained on, each read under all six suit names. One seed.

| | Low suit on top, % | Its probability against the other suit, % | Preferred once averaged over names, % | Goes alone, % |
|---|---|---|---|---|
| θ₀ | 47.5 ± 0.2 | 49.7 | 25 | 42.2 |
| Iteration 1's training | 48.6 ± 0.2 | 50.0 | 61 | 32.3 |
| Later update 1 | 48.9 ± 0.2 | 50.1 | 91 | 31.0 |
| Later update 2 | 49.6 ± 0.2 | 50.1 | 96 | 30.5 |
| Later update 3 | 49.4 ± 0.2 | 50.2 | 96 | 30.2 |
| Later update 4 | **48.7 ± 0.3** | 50.2 | 95 | 30.3 |

**It misses the bar set beforehand, 58% and rising.** Search prefers the low suit on 68.5% of the
same hands.

- **On new games, before training on them,** the score missed per decision:

| Read before training on | All partner choices | Which suit |
|---|---|---|
| Later update 1's games (θ₀ read 0.190 and 0.235) | 0.096 | 0.246 |
| Later update 2's | 0.095 | 0.257 |
| Later update 3's | 0.083 | 0.247 |
| Later update 4's | 0.092 | 0.249 |

  Each row is a different set of about 6,300 choices, so small differences between rows mean little.
- **The lean is right but tiny.** Averaged over names, nearly every hand prefers the low suit, by a
  fraction of a point. The suit's name still decides.
- **Iteration 1 taught when to go alone;** the later updates added little.
- **The weight is the likely cause.** In 7.8's simulation a call weight of 0.024 also stayed at 51%
  through six updates, and a weight of 1 reached 93%. Nothing between was tried.
- **Not measured:** head-to-head strength of these networks, and the effect of new searched plays.

Scripts and results: `runs/call_labels/pretest.py`, `suit_read.py`, `weighted_distill.py` and
`pretest/` in the `call-labels` worktree (git-ignored).

Code: branch `call-labels` (`2c0a7113`, the labeling stage and its tests). The training and
play-out scripts are scratch in that worktree's `runs/call_labels/` (git-ignored).
