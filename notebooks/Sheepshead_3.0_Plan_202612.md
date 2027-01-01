# Sheepshead AI 3.0 Plan (December 2026)

**Status (2026-12-28): the bootstrap is done and clears both bars (§15).** It calls the right suit
81.6% of the time, against 2.0's 49.5%, and its panel composite is −0.146 against −0.223. The run,
`202612_recall_v3`, continues into the league with a faster suit bias, then into policy iteration
without another pause. **§14 and §15 are the current record:** what was built,
the review, the launch and the results. §13 is the specification, §12 the reason and the evidence.

| Section | Still holds? |
|---|---|
| §1, §2, §6, §8 | Yes, as the record of the problem and the tests |
| §3 The network | Call tokens (§3.1–3.3) carry over. **§13 replaces the rest** |
| §4 Training changes | Yes, except relabeling, which is not used: see §14.2 |
| §5 Plan, §7 bootstrap stop | §7's bars hold. §13.8 replaces §5's steps, §14.4 its times |
| §9 Decisions 1–3 | Yes. 4 and 5 are superseded by §14.5 |
| §13 Build specification | Built as written, † proposals included, except §13.6 |
| §10, §11 | History: search teaching calls became 2.2, whose test missed its bar ([suit bias notebook](Suit_Bias_202612.md), §7.10) |

**3.0 is a full training run from scratch with a network that cannot tell the fail suits apart by
name.** It also makes the cards a picker can call into tokens, scored the way buries and plays are.
The rules and the training phases carry over from 2.0, and policy iteration uses 2.2's recipe less
its two suit-name workarounds (§14.2).

It builds on:

- [`Sheepshead_2.1_Plan_202612.md`](Sheepshead_2.1_Plan_202612.md) ("2.1 §n"): the policy
  iteration recipe 3.0 would use, and the numbers to beat.
- [`Sheepshead_2.0_Plan_202611.md`](Sheepshead_2.0_Plan_202611.md) ("2.0 §n"): the
  bootstrap, oracle and league phases, their gates, and the launch runbook.
- [`Suit_Bias_202612.md`](Suit_Bias_202612.md) ("SB §n"): the problem.
- [`Blunder_Battery_202612.md`](Blunder_Battery_202612.md) ("BB §n"): individual mistakes.

**Units.** "Score per 100 deals" is game score, never card points. ± is one standard error.

## 1. Why start over

**The network picks which suit to call by the suit's name and ignores what it holds.**
With a lone 7, 8 or 9 in one suit and a lone 10 or King in another, calling the low card's
suit scores +0.63 ± 0.20 (1.1) or +0.73 ± 0.19 (2.1 θ₁) more per hand, because the 10 or
King can then be buried (SB §3). The models call it half the time, as a coin would.

**It has never been otherwise.** The same read on 2.0's own checkpoints:

| Checkpoint | Calls the low suit |
|---|---|
| Bootstrap 100k / 200k / 300k / 400k | 50.5 / 50.0 / 49.5 / 49.5% |
| League 1M / 2M / 4M / 6M | 49.6 / 49.1 / 49.7 / 49.7% |
| 2.1 θ₁ | 50.1% |

So eight million league games did not teach it. The call scorer matches the called ace
against one summary of the hand, and that summary barely says which suit holds the low
card (SB §4). Bury and play score the cards in the hand directly and don't have this
problem.

**Correction (same day, §6).** The scratch tests changed the reading of this section. 2.0's
scorer can learn the call when the training signal is clear.

**Patching a trained network is slow.** Its preferences between suit names differ by
several nats. A new scorer added on top, told the right answer every time, needed this
many training steps with the rest of the network frozen (share right on new hands):

| New scorer | Old suit scores | 250 steps | 500 | 1,000 |
|---|---|---|---|---|
| Attention over the hand | Kept | 52% | 58% | 74% |
| Attention over the hand | Removed | 85% | 86% | 100% |
| Fixed by suit | Kept | 80% | 91% | 98% |
| Fixed by suit | Removed | 100% | 100% | 100% |

A 50,000-game bidding phase is about 250 steps.

**The cost of restarting is modest now.** 2.0 took 152.7 hours (6.4 days) from its first
game to the end of the league. Later policy iterations take 3.5–4 days each. Stopping 2.1
here gives up about 1.2 days of its policy iteration.

## 2. What must be settled first

**Can game results teach this call at all?** Better architecture doesn't help if the signal
is lost in the noise of a hand's score. Tests on 2.1 θ₁, all bidding phases with the
encoder and card play frozen:

| Test | Call scorer | Games | Calls the low suit |
|---|---|---|---|
| A | Current | 50,000 | 50% at every checkpoint read |
| D | Attention, old scores kept, call entropy 0.20 | 50,000 | 50.1% (it could not have worked: 252 steps, see §1) |
| F | Fixed by suit, old suit preference removed | 50,000 | **51.6%**; 50.1, 50.3, 50.5 and 51.0% at the checkpoints before |
| G | Attention, old suit preference removed | 200,000 | Skipped: F missed the bar of 53% set in advance |

**Result: F learned the right call, slowly.** It rose at every checkpoint and faster toward the
end, and its top choice was the low suit in every hand from 30,000 games on. So game results
do carry the signal when the scorer sees the suit's cards directly and starts without a
favorite. It still missed the bar, and that scorer is a suit-specific rule. How it would do
over a full 200,000-game phase was not tested.

The plan before the result was:

- **F and G work:** build 3.0.
- **F works and G doesn't:** the signal is there but learned attention is slow on it. 3.0
  has far more training than G, so this doesn't rule it out. The scratch test in §6 decides.
- **F fails:** the design alone won't fix calls. 3.0 would also need a stronger teacher,
  such as playing out each legal call on the same deal and training on the comparison. 2.1's
  search labels plays only.

## 3. The network

*Written for the call-token design. Build from §13, which keeps §3.1–3.3.*

Everything not listed is 2.0's `perceiver-recall-v2`.

| | 2.0 / 2.1 | 3.0 |
|---|---|---|
| Tokens | Context, memory, 8 hand, 5 trick | **The same, plus 3 call slots** |
| Call scorer | Two-tower: hand summary × called card | **Pointer over the call tokens** |
| Bury and under scorer | Own pointer over hand tokens | Same |
| Play scorer | Pointer over hand tokens | Same |
| Going alone, JD partner, pick, pass, play under | One output each from the summary | Same |
| Called card after the call | 16 numbers blended into the context token | **A call token** (§3.2) |

### 3.1 Call tokens

- **Three slots are always enough.** A picker chooses among fail aces, or 10s holding all
  three aces, or Kings holding all three 10s too. The kinds never mix.
- **Each is a card token like any other:** the shared card embedding plus a role, passed
  through a small input layer, with its own token type. The roles are "can be called" and
  "is the called card".
- **Filled only when the picker is choosing.** The rest of the time they are masked, as
  empty hand slots are. Search and play can leave them out of the batch.
- **Under calls need no extra mark.** They are open only when the picker is void in every
  callable suit, so all the calls on offer are of one type.
- **What it buys:** four attention layers in which "ace of spades, can be called" meets the
  lone spade 7 and the club 10 the picker wants to bury. No suit rule is written into the
  network.

### 3.2 The called card stays a token

After the call, one slot holds the called card for the rest of the hand, and its embedding
leaves the context token's input. Every card the player can see then enters the network
the same way.

This is for simplicity. **It is not expected to fix the called-suit throw-off**: training
the network to tell those tricks apart worked and did not improve its play (BB §12.15–17).
The risk is that the summary and memory now have to fetch the called card by attention.

### 3.3 Going alone stays as it is

**Recommendation: keep it as a single output from the hand summary, beside the calls.**

- **It names no card**, so there is no token for it to point at. It depends on the strength
  of the whole hand, which is what the summary holds.
- **Play already mixes the two kinds.** Playing the face-down under card is a single output
  beside a pointer over cards.
- **Alternatives considered.** Choosing "alone or partner" first and the card second adds a
  decision to every picked hand. A token for going alone adds an input that says nothing.
- **One thing to watch.** All choices share one softmax, so before training a hand with
  three legal calls goes alone less often than a hand with one. Training corrects this. The
  alone rate is already tracked.

### 3.4 What does not change

- **The oracle critic.** It already has one token per card in the deck and sees every hand.
- **The rules, action numbering and observation.** Legal calls can be derived from the hand
  and phase; whether they are passed explicitly is a build detail.
- **Cost.** One more token than now at a play decision and three at a call. Call decisions
  are 2.6% of all decisions. The search slowdown must be measured before launch.

## 4. Training changes

**Suit swapping in self-play is dropped.** An earlier suggestion was to swap fail suits at
random in training deals. That does nothing: a shuffled deck already treats the suits
alike, so a relabeled random deal is just another random deal.

**Where relabeling does help: reusing the same game.** Search labels are expensive, and a
relabeled position with relabeled targets is an equally correct example. Each searched game
can therefore be trained on under all six namings. That is a small change to policy
iteration's training step. It is not needed for the bootstrap or league and can be decided
at the handoff.

**The entropy bonus stays as it is.** Each head's entropy is averaged over every decision
in the batch, while the policy loss gives each head equal weight. That looked like a
mistake while this plan was drafted. It is a recorded choice:

| Date | What happened | Where |
|---|---|---|
| 2025-08-18 | Equal head weights were added to the policy loss only, so that rare picks are not drowned out and the policy does not fall into always passing | commit `1b6830f7` |
| 2026-07-21 | Averaging entropy over fewer rows raised its pressure about 1.5 times. The run collapsed into leasters within 50,000 games. It was put back, with a regression test | commit `2ceb7780`, Learning_System_Redesign §3.1 |
| 2026-10-02 | A per-head averaging mode was built and dropped as needless complexity. **The operator kept the loss and chose to set coefficients by each head's share of decisions** | Training_Program_Redesign §0 |

- **In size:** a head's effective temperature is its coefficient × 4 heads × its share of
  decisions. Calls are 2.6% of decisions, so a call coefficient of 0.05 acts as 0.005.
- **In the league the coefficient sets itself.** From generation 2 a controller raises it
  until the head's entropy reaches a floor, up to a cap of 0.25. In 2.0 the call
  coefficient swung between 0 and 0.25 and was at or near the cap at the start of several
  generations, including the end of the league.
- **What is left for 3.0 is a number, not code.** If one suit still wins every tie after
  the bootstrap or generation 1, raise the call coefficient or the call's cap. Nothing
  changes before that. Test D's 0.20 did not change the suit called, but that test could
  not have worked for other reasons (§1).

Everything else is 2.0's bootstrap, oracle and league, then 2.1's recipe (2.1 §3–§4).

## 5. Plan and cost

*Replaced by §13.8.*

| Step | Time | Go on if |
|---|---|---|
| 1. Finish tests F and G | Tonight | §2 |
| 2. Prototype and scratch test (§6) | The training runs take minutes | 3.0 learns the call clearly faster than 2.0's network |
| 3. Build, review, small end-to-end run | – | All tests pass; search slowdown accepted |
| 4. Bootstrap, then stop | About 9 h | §7 |
| 5. Oracle and league | About 6 days | 2.0's gates, plus the call reads each generation |
| 6. Policy iteration, 2.1's recipe | 1 day, then 3.5–4 days per iteration | 2.1 §4 |

## 6. Scratch tests

Untrained networks, 2.0's (`perceiver-recall-v2`) and 3.0's (`perceiver-recall-v3`), learn one
thing: with a lone 7, 8 or 9 in one callable suit and a lone 10 or King in the other, call the
low card's suit. The whole network trains at a learning rate of 1e-4 on batches of 256, from
6,000 hands, and is read on 800 others. No games are played: the score of a call is simulated.
Two seeds each. Scripts: `runs/scratch_202612/` in the `call-tokens` worktree (git-ignored).

**What is simulated.** The low suit is worth 0.63 more (SB §3). One call's score has noise of
4.0, an assumed size. Two calls compared on the same deal have noise of 4.4, the size measured
in SB §3.

### 6.1 Given the right answers, both learn it, and 2.0's network is faster

| Share right after | 200 steps | 300 | 400 | 600 |
|---|---|---|---|---|
| 2.0 | 61, 65% | 80, 77% | 88, 97% | 100, 100% |
| 3.0 | 50, 50% | 55, 55% | 50, 58% | 83, 100% |

**So 2.0's design can represent this call.** That the trained summary barely shows it (SB §4)
is something training failed to produce, not a limit of the network.

### 6.2 From noisy scores, neither learns it

Average probability of calling the low suit at the end of each run, seeds in order:

| Training | Decisions | 2.0 | 3.0 |
|---|---|---|---|
| Policy gradient, one score per hand | 307,000 | 50, 49% | 49, 50% |
| The same, each hand under all six suit namings | 63,000 | 50, 50% | 50, 50% |
| Policy gradient, both calls on the same deal | 307,000 | 50, 51% | 51, 50% |
| Six namings and both calls | 63,000 | 50, 47% | 49, 48% |
| Target from 16 same-deal comparisons averaged | 256,000 | 59, 62% | 50, 50% |
| Target from 4, or from 1 | 256,000 | 50% (all) | 50% (all) |

Three of the four plain policy gradient runs locked onto favorite suits at some point,
**which reproduces the real models' habit with no game at all.** Once a policy is sure of a
call by luck, its gradient nearly vanishes and the luck stays. The six namings do not prevent
this: a favorite suit is right as often as it is wrong, so it costs nothing.

### 6.3 With an auxiliary head, comparisons teach it to both networks

The head predicts, from the shared summary, how many fail cards and how many card points the
seat holds in each suit. It is read off the seat's own hand, so it has no noise, and it is
used only in training.

| Training, with the head | Decisions | 2.0 | 3.0 | Limit |
|---|---|---|---|---|
| Target from 16 comparisons | 256,000 | 61, 61% | 61, 61% | about 63% |
| Target from 4 comparisons | 256,000 | 57, 57% | 58, 57% | about 59% |
| Policy gradient, one score | 307,000 | 53, 57% | 58, 61% | 100% |
| Policy gradient, six namings, seeds 0 and 1 | 63,000 | 50, 53% | 64, 63% | 100% |
| Policy gradient, six namings, seeds 2 and 3 | 126,000 | 50, 56% | 54, 51% | 100% |

- **Comparisons and the head: all eight runs rose steadily and settled near their limit.** The
  limit is below 100% because the target is a soft one; what matters is that the low suit is
  preferred in nearly every hand.
- **Policy gradient and the head is not reliable.** The first two seeds looked good for 3.0.
  Two longer ones swung between 50% and 72% and ended at 54% and 51%.
- **The two networks end level** where the training works.

### 6.4 What this says

1. **The training signal is the problem, not the call scorer.** Single hands are too noisy for
   policy gradient to learn a 0.63 difference, on either network.
2. **3.0's design alone would not have fixed calls.** It remains a simplification.
3. **Bootstrap and league are policy gradient.** A restart would reach policy iteration with
   the same habit. The fix has to act where calls are compared, which is search.

### 6.5 2.1's search already prefers the right call

Search as 2.1 runs it (one replicate, the same world weighting), pointed at 2.1 θ₁'s call
decisions on the battery's hands. Policy iteration labels plays this way and leaves calls out.

| Iterations | Play-out | Hands | Low suit minus the other, score | Prefers the low suit | Time per hand |
|---|---|---|---|---|---|
| 256 | One further play, then the oracle | 312 | +0.42 ± 0.04 | 72% | 1 s |
| 1,024 | One further play, then the oracle | 79 | +0.44 ± 0.07 | 82% | 4 s |
| 256 | To the end of the hand | 103 | +0.50 ± 0.08 | 75% | 3 s |

- **The policy being searched calls the low suit 50% of the time.** Search finds the
  difference by comparing calls over many sampled deals.
- **One search is about as clear as 30 same-deal comparisons:** hands differ from each other by
  about 0.7 score, against 4.4 for a single comparison. In §6.2, 16 were enough for 2.0's
  network without an auxiliary head, though only after about 130,000 decisions.
- **Labels are cheap.** A call needs one search a hand, and hands need not be played out.

**Limits.** One simulated decision and two seeds in §6.1–6.3. There the gap is the same in every hand, the
baseline is perfect, and nothing else is being learned. The aux head's size and weight were
not tuned. A real test on a trained network is needed.

## 7. Stopping after the bootstrap

**Recommended. 2.0 already provides the comparison.** `--stop-after bootstrap` pauses there.

| Read at 400k games | 2.0 | 3.0 should |
|---|---|---|
| Calls the low suit | 49.5% | Be clearly above 50%; bar 55% |
| One suit name over another | Far from even | Move toward 50% |
| Panel composite | −0.223 | Stay above −0.294, the floor 2.0 used |
| Leaster rate, pick and alone rates | 2.0's log | Look normal |

**A pass is strong evidence, a miss is weak evidence.** The bootstrap has a twentieth of the
league's games, trains on shaped rewards, and sees this choice in roughly 7% of called-ace
deals. If the panel is healthy and calls are still near 50%, the next look is league
generation 1 (about 19 hours more), where 2.0 read 49.6%. If calls are at 50% there too,
stop.

## 8. Measuring it

**The blunder battery now covers everything in one command**, for any checkpoint: the
original families, the called trick, and which suit is called.

```
python -m sheepshead.eval.blunder_battery run --battery runs/blunder_battery LABEL=CKPT ...
```

**Score missed per 100 deals, lower is better.** Rows marked † are per 100 called-ace deals
and are not in the total.

| Family | 1.1 | θ₀ | 2.0 θ₁ | 2.0 θ₂ | 2.0 θ₃ | 2.0 θ₄ | 2.1 θ₁ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| over_trump | 1.09 | 1.93 | 1.63 | 1.50 | 1.36 | 1.31 | 1.59 |
| schmear | 0.06 | 0.39 | 0.35 | 0.34 | 0.31 | 0.29 | 0.36 |
| speculative_schmear | 2.17 | 1.22 | 1.17 | 0.99 | 0.88 | 0.77 | 0.82 |
| over_take | 1.68 | 1.17 | 1.15 | 1.14 | 1.13 | 1.13 | 1.21 |
| trump_lead | 0.63 | 0.50 | 0.35 | 0.22 | 0.15 | 0.13 | 0.22 |
| called_suit_lead | 0.00 | 0.69 | 0.54 | 0.33 | 0.20 | 0.15 | 0.44 |
| **total** | **5.64** | **5.89** | **5.19** | **4.53** | **4.04** | **3.79** | **4.65** |
| called_trick_fail † | 1.06 | 0.96 | 1.58 | 1.51 | 1.58 | 1.65 | 1.28 |
| called_trick_point_fail † | 0.19 | 0.22 | 0.57 | 0.67 | 0.67 | 0.61 | 0.44 |
| wrong_suit_call † | 2.29 | 2.28 | 2.29 | 2.28 | 2.28 | 2.28 | 2.29 |

- **`wrong_suit_call` has not moved in any training so far.** It is 7.3 such hands per 100
  called-ace deals (counted with 1.0 picking) times 1.1's price of 0.63, times how often the
  wrong suit is called. Over an even mix of partner modes, the unit of the other families, it
  is about 1.15: smaller than 1.1's two largest misses and level with 2.0 θ₄'s.
- 2.1 θ₁ was read twice, once carried over from the older node sets and once from scratch.
  All 170,247 decisions matched exactly.

**Which suit is called, %.** The first row should be 100. The others compare two suit names
over the same hands with the suits renamed, so an unbiased policy gives 50.

| Call | 1.1 | θ₀ | 2.0 θ₁ | 2.0 θ₂ | 2.0 θ₃ | 2.0 θ₄ | 2.1 θ₁ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| low card's suit over the 10 or King's (want 100) | 49.9 ± 0.0 | 50.2 ± 0.0 | 50.0 ± 0.0 | 50.1 ± 0.0 | 50.2 ± 0.0 | 50.3 ± 0.1 | 49.9 ± 0.0 |
| H over C (want 50) | 93 | 0 | 0 | 0 | 2 | 8 | 97 |
| H over S (want 50) | 1 | 1 | 0 | 6 | 2 | 0 | 43 |
| S over C (want 50) | 98 | 9 | 0 | 38 | 38 | 64 | 92 |

The favorite changes from model to model, which fits a habit settled by chance.

## 9. Decisions

Settled by the operator on 2026-12-26:

1. **The called card stays a token after the call, and its embedding leaves the context
   token's input** (§3.2).
2. **Entropy averaging is not changed.** The operator asked for the history to be checked
   first and for a change only if there was no good reason behind it. There was (§4).
3. **The bootstrap bar is 55%** (§7).

Open:

4. **Whether to go ahead**, after tests F and G and the scratch test. *Settled: yes, with the
   suit-symmetric network (§14.5).*
5. **What happens to 2.1.** It stays paused with 2,000 of its 7,000 games saved. If 3.0 goes
   ahead, 2.1 θ₁ is its last network and a reference for 3.0.

## 10. Proposal: let search teach calls

**Done on 2026-12-26 through step 3's battery reads, and it worked:** results in the
[suit bias notebook](Suit_Bias_202612.md), §7. Step 4 is not approved.

1. **Label calls with search on 2.1 θ₁.** Deal hands, let the policy bid, search each call,
   and stop there. About 25,000 searches at 256 iterations is roughly an hour on 8 workers,
   plus the bidding. Every kind of call decision is included, not only the case studied here.
2. **Train on them with policy iteration's existing loss,** holding pick, bury and play in
   place. Train each label under all six suit namings: unlike in self-play, the target is
   already known, so this is six correct examples from one search.
3. **Read** the share calling the low suit, the suit order, the blunder battery, and head to
   head against θ₁.
4. **If it works,** add calls to what search labels in every iteration, and resume 2.1.
   If the call is learned poorly, add the auxiliary head of §6.3 and repeat.

**What this means for 3.0.** Its network stays on the `call-tokens` branch as a cleaner design
that is no better at this so far. A restart would need reasons of its own, and it would need
search-taught calls as well.

## 11. If 3.0 is picked up again

Written 2026-12-26, when the restart was set aside. Policy iteration continues as 2.2 with
2.0's network, no auxiliary head, and calls searched inside the normal games (operator). 3.0
means a run from scratch, and it now needs reasons beyond calls.

**What is known about calls:**

- **The design was not the cause.** 2.0's network learned the call from search labels in one
  evening, with its whole network training. Training the call head alone did not work.
- **Bootstrap and league are where the habit forms.** PPO gets one noisy result per hand. A
  call that gets lucky becomes near certain, its gradient vanishes, and the favorite stays.
  Policy iteration then has to undo it. A less biased PPO phase would leave it less to undo.
- **Relabeling suits cannot fix that phase.** Fresh deals are already balanced across suits. It
  helps only where one searched result is used again.

**Two call designs, not to be confused:**

| | 3.0's network (§3) | Test F's scorer (§2) |
|---|---|---|
| How a call is scored | Callable cards are tokens in the main attention layers, scored by a pointer | The call scorer pools the held cards of each suit, matched by a fixed rule |
| Starts without a favorite | Not by design | Yes, set that way |
| Learning from game results | Not tested in real games; no better than chance in the scratch test (§6.2) | **51.6% after 50,000 games from θ₁, rising at every checkpoint** |
| Learning from search-style targets | Failed alone, level with 2.0's with the auxiliary head (§6.3) | Not tested |
| Suit-specific rule | No | Yes |

F is the only arm that learned the call from game results. Which part did it, seeing the cards
directly or starting without a favorite, was not separated.

**To try before a fresh run:**

1. **Start calls without a favorite** in 3.0's network, and run it on real games as F was.
   Together these would show whether tokens can do what F's fixed rule did.
2. **Compare calls on the same deal during PPO.** Averaged comparisons were the only signal that
   taught the scratch networks reliably (§6.3). The cost in a full league run is not known.
3. **The auxiliary head of §6.3,** kept with the critic's other heads. It helped both networks
   and is not used in play, but it is one more piece, and it was left out of 2.2 for that reason.
4. **Read the suit order early,** at each bootstrap and league checkpoint, with the blunder
   battery. 2.0's calls already ignored the holding during its bootstrap.

**Carry over from 2.2 whatever it proves:** the target measured from the best action instead of
the average ([suit bias notebook](Suit_Bias_202612.md), §7.2), calls searched in policy
iteration, and relabeling the suits of saved games.

## 12. A suit-symmetric network (2026-12-27)

**The idea: the network is never told a fail suit's name, only which cards share a suit.** The rules
treat the three fail suits alike. A favorite suit name costs nothing on average, so nothing in PPO
corrects it. If names cannot be expressed, that habit cannot form. The operator prefers this
to sorting suits by the hand dealt, as the more general solution.

### 12.1 Sketch

The full specification is §13.

| Part | 2.0's network | Symmetric |
|---|---|---|
| Card embedding | A row for each card | 14 trump rows and **6 fail ranks shared by the suits** |
| Suit | Inside the embedding | A group number per token, seen only by attention |
| Attention | Plain | Each head in each layer adds one learned number for *same fail suit* pairs and one for *different fail suit* pairs (32 numbers; pairs with a trump, the context or the memory get none) |
| Calls | Hand summary × card embedding | Pointer over call tokens (§3.1). Needed: the aces share a row, so the old scorer would tie them |
| Memory | One GRU state | One general state and **one per fail suit, updated by the same GRU weights** |
| Suit tokens | None | Three copies of one learned vector: how each suit's GRU state enters and leaves attention, as the memory token does for the general state |

One GRU state is not enough: to hold "seat 3 is out of clubs", some of its numbers would have to
mean clubs, which gives the suits names again.

### 12.2 Test

The network above without the per-suit memory, built in scratch on `perceiver-recall-v3`.

**Check before training:** renaming the suits changes the call preference by at most 4e-7 (2.0's
network 1.3, 3.0's 0.04).

**The task of §6.2,** one noisy score a hand, six seeds: every run put at least 97% on the low suit
from 29,000 decisions on and ended at 99–100%. The other networks were at 49–50% after 307,000.

**A harder task.** There, one rule is right for every hand, which could flatter a symmetric network.
So: all hands with two or three callable aces, each suit worth
0.6 − 0.05 × card points held in it − 0.2 × (cards held − 1), and every draw under a random suit
naming for every network. The table gives the score won between a random call (0) and the best one
(100), on 800 new hands, two seeds.

| Training | Decisions | 2.0 | 3.0 (§3) | Symmetric | Symmetric, no suit tokens |
|---|---|---|---|---|---|
| One noisy score, policy gradient | 38,000 | 0, 0 | 0, 0 | **89, 77** | 89, 79 |
| | 307,000 | 0, 0 | 0, 0 | **94, 94** | 94, 94 |
| Search-like targets (limit about 53) | 19,000 | 0, 1 | 0, 0 | **33, 44** | 38, 45 |
| | 38,000 | 2, 6 | 0, 0 | **59, 47** | 59, 48 |
| | 153,000 | 41, 43 | 40, 0 | **48, 53** | 48, 54 |

- **Symmetry is what helps, not the call tokens.** 3.0's network has the same tokens and pointer.
- **It also learns faster from search,** reaching the limit in a fraction of the decisions.
- **The suit tokens add nothing to a call.** Their purpose is memory across tricks, which this
  does not test.
- **2.0's network settles on favorite names,** as the real models do: renaming the suits moves
  over half of its probability.

**Speed.** The encoder took 1.25 times as long on the CPU and 1.8 times on MPS, on batches of 512.
This is unoptimized scratch code, and search was not timed.

### 12.3 What it does not show

- The simulated noise (4.0 a hand) is assumed, the baseline is perfect, and nothing else is being
  learned. In the league a call is 2.6% of decisions and its worth depends on later play.
- The per-suit memory and a symmetric oracle are not built. Pick, bury and play were not tested.
- A symmetric network can still learn a wrong rule about holdings. That would cost score, so
  training has something to correct.

Scripts: `sym.py`, `sym_nosuit.py`, `hard.py`, `speed.py` and their logs in
`runs/scratch_202612/` of the `call-tokens` worktree (git-ignored).

### 12.4 Prior art

Added 2026-12-29, after the build. These are the closest published matches to each part, found
afterwards. They are not a record of where the design came from. Each part has a precedent. No
published network with this combination turned up, but the search was brief.

The general name for the property is *equivariance*: rename the input and the output is renamed the
same way.

**A learned number added to attention scores (§13.3)**

- C. Ying et al., "Do Transformers Really Perform Bad for Graph Representation?" (Graphormer), 2021,
  [arXiv:2106.05234](https://arxiv.org/abs/2106.05234). **The closest match.** Each attention score
  gets a learned scalar looked up by the distance between two graph nodes. Ours is looked up by
  same suit, different suit or no suit. Theirs is shared across layers; ours is not.
- C. Raffel et al., "Exploring the Limits of Transfer Learning with a Unified Text-to-Text
  Transformer" (T5), 2019, [arXiv:1910.10683](https://arxiv.org/abs/1910.10683). The same for the
  offset between two words, with separate scalars for each head, shared across layers.

**Only two numbers, *same* and *different***

- M. Zaheer et al., "Deep Sets," 2017, [arXiv:1703.06114](https://arxiv.org/abs/1703.06114). A
  linear layer over interchangeable items treats them alike only if its weight matrix has one value
  on the diagonal and one off it (Lemma 3). `same` and `diff` follow that pattern over suits.
- J. Hartford et al., "Deep Models of Interactions Across Sets," 2018,
  [arXiv:1803.02879](https://arxiv.org/abs/1803.02879). Extends this to tables whose rows and
  columns can each be reordered.

**A memory per suit, updated by shared weights (§13.4)**

- F. Locatello et al., "Object-Centric Learning with Slot Attention," 2020,
  [arXiv:2006.15055](https://arxiv.org/abs/2006.15055). Slots read the input by attention and are
  updated by one shared GRU. Their slots compete for the input and have no fixed meaning; ours do
  not compete, and each belongs to a suit.
- M. Henaff et al., "Tracking the World State with Recurrent Entity Networks," 2016,
  [arXiv:1612.03969](https://arxiv.org/abs/1612.03969). Memory slots that follow entities through a
  story, with gates and updates that share weights across slots.

**Scoring cards to choose an action (§3.1)**

- O. Vinyals et al., "Pointer Networks," 2015,
  [arXiv:1506.03134](https://arxiv.org/abs/1506.03134). Attention selects one of the inputs as the
  output, so the choice moves with the inputs.

**Interchangeable suits in card games**

- D. Muglich et al., "Equivariant Networks for Zero-Shot Coordination," 2022,
  [arXiv:2210.12124](https://arxiv.org/abs/2210.12124). **The closest card game.** Hanabi's five
  colors are interchangeable, and the network is built to respect that.
- A. Gilpin, T. Sandholm, "Lossless Abstraction of Imperfect Information Games," Journal of the ACM,
  2007, [doi:10.1145/1284320.1284324](https://doi.org/10.1145/1284320.1284324). Poker solvers merge
  hands that differ only by suit names. The symmetry is used before solving, not inside a network.

Carrying the bias in extra query and key entries (§15.4) is algebra, not a different model: entries
added to two vectors add to their dot product.

## 13. Build specification

**One rule decides every question here: rename the fail suits throughout a game and the network must
do the same thing under the new names.** Values, pick, alone and the auxiliary heads must not move.
Calls, buries and plays must move with their cards. §13.7 tests this on whole games.

Sizes and details marked † are proposals by this plan's author, not tested or decided.

### 13.1 Where to build

- **Branch from `call-labels` and cherry-pick `1390b5c5`** (`call-tokens`: call slots and call
  pointer).† The two combine without conflicts. `call-labels` has 2.2's policy iteration and
  `training/suit_renaming.py`, which the tests need. Branching from it does not merge it to `main`.
- **Replace `perceiver-recall-v3`** with this network rather than registering a fourth name.† No
  checkpoint of it exists outside scratch.
- `perceiver-recall-v2` and older must stay bit-identical (the architecture goldens).

### 13.2 Embeddings and suit groups

- **Card embedding: 22 rows of 16:** empty, 14 trump, 6 fail ranks, the under. A fixed table maps the
  34 card ids to rows. The informed start (`_build_informed_card_init`) has a flag and a rank channel
  for each fail suit; these become one "fail" flag and one fail-rank channel.
- **The actor and critic read `encoder.card` directly.** `seen_trump_mask_logits` indexes it by card
  id and needs the row map. The two-tower call scorer goes away.
- **Every token gets a group:** 0, 1 or 2 for a fail suit, −1 for none. Groups are used only in
  §13.3. **They must never be embedded, concatenated or used as an index into learned weights.**

| Token | Group |
|---|---|
| Context, memory, empty slots, trump | −1 |
| Hand, trick and call cards | The card's fail suit |
| The under (id 33) in a trick | **The called card's suit**, public and the suit it plays as† |
| Suit tokens | 0, 1, 2 |

### 13.3 Attention

- In each of the 4 layers, each of the 4 heads adds one learned number to the score of
  same-group pairs and another to different-group pairs. Pairs with a −1 get nothing. 32 numbers.
- Start them from a normal distribution with standard deviation 1, as in the test. A token is in
  the same group as itself.
- **`TransformerCardReasoning` is shared with the oracle and the older architectures.** Add the bias
  as an option that is off by default.
- The readout and the pointers need no bias. No layer may add a position or slot embedding.

### 13.4 Tokens and memory

**21 tokens:** context, memory, 8 hand, 5 trick, 3 call, 3 suit. The called card's embedding stays out
of the context token (§3.2).

| | General | Per fail suit |
|---|---|---|
| State carried between decisions | 256 | 64 each† |
| Into attention | `memory_in_proj`, as now | One shared projection of the state + **one** learned vector |
| Out of attention | The memory token drives the GRU, as now | Each suit token drives **one shared** `GRUCell(64, 64)` |

- **The carried state becomes one row of 256 + 3 × 64 = 448 numbers,** so callers keep passing a
  single tensor. `ppo.py` sets `state_size` from `encoder.d_model`; it must come from the encoder's
  own state size. Search, the world pool and policy iteration size memory from `agent.state_size`.
  `bench_inference_device.py` and `device_op_audit.py` use `d_model` and need changing.
- The shared readout covers all 21 tokens. The 256-wide summary then cannot name a suit.

### 13.5 Heads and the oracle

- **Calls:** the pointer over call tokens. **Its parameters must join `PARTNER_HEAD_PREFIXES`**
  (now `partner_basic_head`, `tw_`), or the bidding phase would train the call against search.
- **Pick, alone, jack of diamonds, play under, limited critic, auxiliary heads:** unchanged. They read
  the summary, and the auxiliary heads predict only trump, points, the partner and the result.
- **The history oracle must be symmetric too.** It supplies PPO's baseline and scores search's
  positions, so a suit preference there would be taught back to the policy.
  - Shared fail ranks and the attention bias, as above. A card's group is its own suit; the oracle
    sees the under's real card.
  - Its context takes the called and under cards' embeddings, which would lose their suits. Mark the
    called card on its own token instead (one flag). The under already has one.
  - It needs no suit tokens: it has no memory, and all 32 cards are always present.
- **No oracle gate:**† `control_arch` is `perceiver-recall-v2-gru-oracle`, a different network. Set it
  to `None` for this run.

### 13.6 What symmetry makes unnecessary

*Superseded: both were removed before launch (§14.2).*

Random suit naming in policy iteration (`rename_suits`) and 2.2's name-free targets do nothing for a
symmetric network. Leave both on:† they are harmless, and the trainer keeps one path.

### 13.7 Acceptance

1. **Exact renaming, on whole games** in both partner modes, including leasters, going alone and
   under calls, under all six namings, with memory carried through. Policy, value, auxiliary heads,
   carried state (its suit rows permuted) and oracle value agree to 1e-5. Run it on an untrained
   network and on one after a few training steps.
2. **The check can fail:** embedding the group number anywhere makes it fail.
3. **Two suits alike in every respect** get equal probability.
4. **The bidding phase** leaves the call pointer, alone and jack of diamonds weights untouched.
5. **Older architectures** are bit-identical; the full suites, type check and lint pass.
6. **The compiled encoder** matches eager to its usual tolerance, and falls back to eager no more
   often than for `perceiver-recall-v2`.
7. **`hard.py` rerun on the real architecture** still wins about 94% from single noisy scores.
8. **Speed:** time per searched game and per training step against `perceiver-recall-v2`, same games and
   settings, machine idle. The scratch encoder took 1.25 times as long (CPU) and 1.8 (MPS). 2.1's
   first corpus of 7,000 games took 17.7 hours, so this decides what a policy iteration costs.
9. **A small end-to-end run** through every phase, and a resume.

### 13.8 Steps

| Step | Time | Go on if |
|---|---|---|
| 1. Build, in commits of one idea each | – | |
| 2. Review by the other session | – | §13.7 |
| 3. Speed read to the operator | – | The operator accepts the cost |
| 4. Bootstrap, then stop (`--stop-after bootstrap`) | About 9 h at 2.0's speed | §7: the low suit called in at least 55%, panel above −0.294 |
| 5. Oracle and league | 3 h and about 6 days at 2.0's speed | 2.0's gates, plus the call reads each generation |
| 6. Policy iteration | 2.2's recipe or close to it | 2.1 §4 |

Steps 4, 5 and 6 each need the operator's word.

### 13.9 Open for the operator

*Item 1 is settled and item 2 partly: see §14.5.*

1. **What slowdown is acceptable,** once measured.
2. **What happens to 2.1 and 2.2.** 2.1 stays paused, and 2.2 is built but missed its test. Neither
   blocks this build.
3. **Whether the call gets more weight in 3.0's policy iteration.** The operator declined it for 2.2,
   because it could cost other lessons. A symmetric network may not need it.

## 14. Build, review and launch (2026-12-27)

### 14.1 What was built

Branch `suit-symmetric`, from `call-labels`, following §13. `perceiver-recall-v3` is now the
suit-symmetric network with a suit-symmetric history oracle. Merging it to `main` also brought in
2.2's policy iteration, which had not been merged.

**§13.7's checks.** "Both" means the building session and the reviewer each ran it.

| Check | Result | Run by |
|---|---|---|
| 1. Renaming on whole games | Largest difference 8.6e-7 untrained, 8.3e-7 after three PPO updates (bar 1e-5) | Both |
| 2. The check can fail | Embedding the group number: 0.97. A weight per suit on the memory: 0.40 | Both |
| 3. Two suits alike | Equal to 1.3e-7. The suit that differs is 4e-4 or more away | Both |
| 4. Bidding phase | Call pointer, alone and jack of diamonds weights unchanged | Both |
| 5. Older architectures, search, program | Bit-identical. Suites, types and lint pass | Both |
| 6. Compiled encoder | Matches eager to 3.6e-6 (v2: 3.3e-6), no fallbacks | Builder |
| 7. `hard.py`, single noisy scores | 93% and 94% after 307,000 decisions, two seeds. Scratch: 94% and 94% | Builder |
| 8. Speed | §14.3 | Builder |
| 9. End-to-end run and a resume | Passed, the interrupted step rebuilt byte for byte | Both, separately |

**The reviewer's own checks:**

- **180 random games, hand order shuffled as well as suits renamed.** At normal weights the largest
  difference was 5e-7. With every weight shaken at random it was 6e-6 on the policy and 8e-5 on the
  value, and shuffling alone, with no renaming, gave the same. So that is rounding, not a leak.
- **Every legal call had the right card in its call slot,** under calls included.
- **The blunder battery reads the network.** Untrained, on part of the battery, all three suit pairs
  (§8) come out at 50%, and so does the low suit.

No fault was found in the network.

### 14.2 Changes made after the review

- **3.0 is the program's default,** as recipe 3.0: `perceiver-recall-v3`, run `202612_recall_v3`, no
  oracle gate. A relaunch by run name rebuilds the configuration from the defaults, so with 2.0's
  defaults it would have gone back to 2.0's network settings.
- **2.2's two suit-name workarounds are gone:** training on each saved game under random suit names,
  and starting call targets from the policy averaged over all six namings. Neither does anything for
  a network that cannot see suit names. §13.6 had said to leave them on. 2.2 as built is on the
  branch `call-labels`.
- **Each training stage now runs the code of the program that launched it.** Before, a stage started
  in the wrong folder could silently run whatever code the Python environment pointed at.

2.2's other changes stay: search teaches the partner choice in both game types, targets are measured
from the best action, and the bidding phase trains only pick and bury.

### 14.3 Speed

Fresh networks, same games and settings, each timed twice in the order v2, v3, v3, v2. Repeats
agreed within about 2%. The machine was not idle.

| | v2 | v3 | Ratio |
|---|---|---|---|
| Searched game, 8 workers | 6.7 s | 9.2 s | **1.37** |
| Policy iteration training, 1,000 games, one pass | 43 s | 65 s | **1.52** |
| League PPO update | 48 s | 71 s | **1.48** |
| Self-play | 45 s | 53 s | 1.18 |

### 14.4 Expected times

Estimates from 2.0's and 2.1's times and the ratios above.

| Phase | 2.0 / 2.1 | 3.0 |
|---|---|---|
| Bootstrap and its panel reads | 9 h | 11–13 h |
| League | 5.9 days, 8 generations | 7–9 days for as many generations |
| First search of 7,000 games | 17.7 h | About 24 h |

**Will it need fewer games?** Probably for fail-suit decisions: a lesson learned in one suit holds in
all three, and in the scratch test it learned calls within 29,000 decisions where v2 had not after
307,000 (§12.2). Trump, points and most of bidding were never split by suit and should gain less. The
limits on generations and iterations stay as they are, because both phases already stop when gains
flatten. Generation 1 against 2.0's is the first fair comparison.

### 14.5 Decisions

By the operator, 2026-12-27:

1. **The slowdown is accepted.**
2. **Merge to `main`, create the run's own worktree and launch the bootstrap,** stopping when it ends.
3. **Make §14.2's changes first,** to keep the code clean before a long run.
4. **Pause after the bootstrap, but not between the league and policy iteration.** This replaces
   §13.8's rule that steps 5 and 6 each need the operator's word.

Still open:

- **Whether to go on after the bootstrap** (§14.6).
- **2.1 and 2.2.** 2.1 stays paused. 2.2 can still be run from the branch `call-labels`,
  but nothing plans to.
- **Whether calls get more weight in policy iteration** (§13.9, item 3). Unless the operator decides
  otherwise, they don't: they are averaged in with plays.

### 14.6 Launch

From a worktree of its own, `../sheepsheadai-3.0-run` on the branch `sheepsheadai-3.0-run`, with its
own Python environment and model files and the shared `runs/`:

```
training-program --run-name 202612_recall_v3 --stop-after bootstrap
```

**Launched 2026-12-27 22:54** from `18a4aa5f`, the merge to `main`. It runs detached and does not
need any session open. It has 1,214,527 parameters.

**Do not sync, switch or remove that worktree while the run is live.** To go on after a pause, run the
same command there without `--stop-after`, or with the next stop.

**When the bootstrap ends,** the program reads the panels and pauses. Then:

1. Read the blunder battery on `bootstrap/final.pt` for the suit called, against §7's table.
2. **Go on if** the low suit is called at least 55% of the time and the panel composite is above
   −0.294. 2.0 read 49.5% and −0.223. The pairs of suit names must read 50%; anything else is a bug.
3. Ask the operator before going on. The relaunch, without `--stop-after`, then runs the oracle,
   league and policy iteration in one go, halting only if a gate fails.

**Later cleanup, on `main`, which cannot disturb the run:** split `agent/ppo.py` and
`run_training_program.py`, review which `research/` scripts to keep, and check the builder's report
that the compiled encoder, off by default, skips the seat input of 1.1's network.

## 15. Bootstrap results (2026-12-28)

**Both bars are cleared.** 400,000 games in 11.7 hours, panel reads done and paused at 11:58, 13.1
hours after launch.

| Read at 400k games | 2.0 | 3.0 | Bar |
|---|---|---|---|
| Calls the low suit | 49.5% | **81.6 ± 1.5%** | 55% |
| Each pair of suit names | 3 / 40 / 1% | 50 / 50 / 50% | Must be 50% |
| Panel composite, score per deal | −0.223 | **−0.146** | −0.294 |

### 15.1 Panels

Mean score per deal over the checkpoints at 300k, 350k and 400k, with 95% intervals.

| Panel | 2.0 | 3.0 |
|---|---|---|
| Panel A | −0.045 (−0.082, −0.010) | +0.011 (−0.023, +0.045) |
| Panel A, called ace / jack of diamonds | −0.102 / +0.011 | −0.040 / +0.062 |
| Panel B | −0.400 (−0.437, −0.361) | −0.303 (−0.340, −0.266) |
| Panel B, called ace / jack of diamonds | −0.397 / −0.403 | −0.306 / −0.300 |

The intervals cover the deals, not the luck of a training run, and there is one run of each. Reads
are in `runs/202612_recall_v3/program/panel_reads.csv` and `notebooks/panel_reference.csv`.

### 15.2 Blunder battery

`bootstrap/final.pt` of each run, on the full battery (§8). Score missed per 100 deals, lower is
better. Rows marked † are per 100 called-ace deals and are not in the total.

| Family | 2.0 bootstrap | 3.0 bootstrap |
| --- | --- | --- |
| over_trump | 2.26 | 2.56 |
| schmear | 1.57 | 1.07 |
| speculative_schmear | 2.62 | 2.63 |
| over_take | 1.32 | 1.39 |
| trump_lead | 1.41 | 0.30 |
| called_suit_lead | 1.28 | 0.11 |
| **total** | **10.46** | **8.07** |
| called_trick_fail † | 1.46 | 1.43 |
| called_trick_point_fail † | 0.26 | 0.41 |
| wrong_suit_call † | 2.31 | 0.84 |

Which suit is called, %:

| Call | 2.0 bootstrap | 3.0 bootstrap |
| --- | --- | --- |
| low card's suit over the 10 or King's (want 100) | 49.5 ± 0.1 | 81.6 ± 1.5 |
| H over C (want 50) | 3 | 50 |
| H over S (want 50) | 40 | 50 |
| S over C (want 50) | 1 | 50 |

Probability of the named play, %:

| Family | Cell | Kind | Decisions | 2.0 bootstrap | 3.0 bootstrap |
| --- | --- | --- | --- | --- | --- |
| over_trump | defender_winning | wrong | 1,634 | 67.2 | 67.5 |
| over_trump | picker_winning_rich | control | 2,428 | 93.1 | 89.6 |
| over_trump | picker_winning_cheap | recorded | 1,813 | 78.3 | 74.4 |
| over_trump | defender_winning_point_trump | recorded | 39 | 92.9 | 86.6 |
| over_trump | defender_winning_trump_only | recorded | 142 | 77.1 | 68.2 |
| schmear | partner_wins | wrong | 151 | 49.2 | 34.3 |
| schmear | defenders_winning | control | 63 | 49.2 | 44.1 |
| schmear | defender_to_act | recorded | 754 | 46.5 | 31.3 |
| schmear | visible_loss | recorded | 10,936 | 36.6 | 24.8 |
| speculative_schmear | beater_behind | recorded | 15,625 | 40.3 | 37.9 |
| speculative_schmear | no_beater_behind | recorded | 12,283 | 40.6 | 35.4 |
| over_take | early_safe_queen | wrong | 595 | 48.7 | 52.3 |
| over_take | late_safe | control | 267 | 88.5 | 96.4 |
| over_take | late_safe_queen | recorded | 195 | 85.1 | 95.0 |
| over_take | early_safe_low | recorded | 56 | 96.4 | 98.5 |
| over_take | unsafe | recorded | 3,478 | 68.0 | 78.1 |
| over_take | partner_revealed | recorded | 3,292 | 75.3 | 73.9 |
| trump_lead | defender_first_lead | wrong | 23,971 | 0.7 | 1.5 |
| trump_lead | partner_early_lead | control | 23,173 | 88.8 | 99.9 |
| called_suit_lead | defender_first_lead | recorded | 7,020 | 58.6 | 96.4 |
| called_trick_fail | last_defender | wrong | 15,623 | 2.0 | 2.1 |
| called_trick_fail | defender_behind | wrong | 22,493 | 4.3 | 4.1 |
| called_trick_point_fail | last_defender | wrong | 9,948 | 0.8 | 1.2 |
| called_trick_point_fail | defender_behind | wrong | 14,268 | 0.9 | 1.4 |

- **The wrong-suit call fell by almost two thirds, before any league or search.** It had not moved in
  any 2.x network's main training (§8), which had 8 million league games and policy iteration.
- **Most of the lower total is leads.** Partners lead trump and defenders lead the called suit nearly
  always. 2.0 learned the same habits more slowly.
- **A few plays are a little worse:** over_trump, over_take and putting point fail on the called
  trick. Defenders also lead trump first 1.5% of the time against 0.7%. All are
  small, on one run of each.

### 15.3 Bidding and leads over training

Greedy play, 200 games per read, so each rate is rough. Leads are the share leading the called suit
as a defender and trump as the partner.

| Games | Pick, 2.0 / 3.0 | Alone | Leaster | Called-suit lead | Partner trump lead |
|---|---|---|---|---|---|
| 50,000 | 50 / 50 | 38 / 0 | 0.0 / 1.0 | 65 / 99 | 0 / 62 |
| 100,000 | 42 / 47 | 20 / 24 | 0.5 / 0.0 | 55 / 100 | 48 / 89 |
| 150,000 | 55 / 54 | 26 / 26 | 0.0 / 0.0 | 66 / 98 | 72 / 100 |
| 200,000 | 52 / 49 | 24 / 25 | 0.0 / 0.5 | 37 / 100 | 89 / 100 |
| 250,000 | 48 / 47 | 19 / 22 | 0.5 / 0.5 | 39 / 100 | 84 / 98 |
| 300,000 | 56 / 49 | 24 / 21 | 0.0 / 0.5 | 80 / 98 | 87 / 100 |
| 350,000 | 46 / 52 | 20 / 27 | 1.0 / 0.0 | 88 / 100 | 90 / 86 |
| 400,000 | 54 / 49 | 37 / 20 | 0.0 / 1.0 | 92 / 98 | 90 / 100 |

### 15.4 Speed, and a faster suit bias

The bootstrap ran at 9.5 games a second against 2.0's 14.3. The network is no wider; it is longer (21
tokens against 15), and learning the suit bias was the larger cost. Attention took the bias as a mask
of learned numbers, and PyTorch's fast CPU attention cannot learn through a mask, so training fell
back to a slower routine.

The faster version (`d17b3b26`, merged to `main` on 2026-12-28) carries the bias in the queries and keys
instead. Each key gains a one-hot of its suit group and each query the bias it gives each group, so
their product adds the same number to the score. Weights keep their names and shapes.

| | v2 | v3 in the bootstrap | v3 from the league on | Saved |
|---|---|---|---|---|
| League update, ms per decision | 4.15 | 6.19 | 4.97 | 20% |
| Searched game, 8 workers | 6.7 s † | 9.79 s | 8.73 s | 11% |
| Policy iteration training, 1,000 games, one pass | 43 s † | 64.3 s | 53.4 s | 17% |

Each v3 figure is two runs in alternating order, agreeing within about 2.5%. † From §14.3, on another
day; its searched games were 80, here 16 of them. Playing and updating together, the league should
take about 7 days for 2.0's eight generations rather than 8.

**Checks:** on the 250,000-game checkpoint and 413 decisions, outputs agree within 4e-6 and gradients
within 3 parts in a million. All 965 training tests pass, 4 skipped. The other six networks, search
and the toy training program are bit for bit the same as `main`.

### 15.5 On to the league

The operator approved both on 2026-12-28: merging the faster bias, and going on. The bootstrap ran on
the old code and everything after it runs on the new, from the same checkpoint. The league runs on
into policy iteration without a pause, halting only if a gate fails.

## 16. League results

### 16.1 Generation 1 (2026-12-29)

**Slightly ahead of 2.0 at the same point, and the call is now right 99% of the time.** The league
carried on into generation 2 at 07:48. Training took 15.7 hours (2.0: 18.7, while also training a
second critic), then 2 hours of head-to-head and panel reads.

Mean score per deal over the checkpoints at 900k, 950k and 1M games, with 95% intervals. Differences
are deal by deal on the same 3,996 deals.

| | 2.0 gen 1 | 3.0 gen 1 | Difference | 2.0 gen 2 |
|---|---|---|---|---|
| Panel A | +0.171 | +0.185 | +0.014 ± 0.029 | +0.219 |
| Panel A, called ace / jack of diamonds | +0.111 / +0.231 | +0.153 / +0.216 | | +0.169 / +0.269 |
| Panel B | −0.125 | −0.091 | +0.034 ± 0.030 | −0.078 |
| Panel B, called ace / jack of diamonds | −0.144 / −0.106 | −0.075 / −0.107 | | −0.089 / −0.067 |
| **Composite** | **+0.023** | **+0.047** | **+0.024 ± 0.021** | **+0.071** |

- The lead was 0.077 after the bootstrap. The intervals cover the deals, not training luck, and there
  is one run of each.
- 3.0 is 0.024 ± 0.021 behind 2.0's generation 2, so it is less than a generation ahead.
- Against its own bootstrap 3.0 gained 0.122 ± 0.005 a deal; 2.0 gained 0.203 ± 0.015 from a weaker one.

| Greedy play, % | 2.0 gen 1 | 3.0 gen 1 |
|---|---|---|
| Pick / alone / leaster | 37.4 / 23.9 / 4.7 | 38.9 / 23.0 / 3.5 |
| Called-suit lead by defenders | 78.4 | 93.6 |
| Trump lead by the partner | 87.2 | 97.1 |

The trainer flagged a high alone rate 10 times, against 14 in 2.0's first generation, and defenders'
first trump leads once (12.2% of 82 at 950k, back to 0% of 103 at 1M).

### 16.2 Blunder battery, generation 1

The 1M checkpoint of each run. Score missed per 100 deals, lower is better († per 100 called-ace deals,
not in the total).

| Family | 2.0 gen 1 | 3.0 gen 1 |
| --- | --- | --- |
| over_trump | 2.15 | 2.41 |
| schmear | 0.99 | 1.25 |
| speculative_schmear | 1.69 | 1.53 |
| over_take | 1.14 | 1.47 |
| trump_lead | 2.02 | 0.76 |
| called_suit_lead | 1.26 | 0.59 |
| **total** | **9.26** | **8.01** |
| called_trick_fail † | 2.97 | 1.49 |
| called_trick_point_fail † | 0.77 | 0.66 |
| wrong_suit_call † | 2.29 | 0.04 |

Which suit is called, %:

| Call | 2.0 gen 1 | 3.0 gen 1 |
| --- | --- | --- |
| low card's suit over the 10 or King's (want 100) | 49.9 ± 0.1 | 99.2 ± 0.3 |
| H over C (want 50) | 77 | 50 |
| H over S (want 50) | 52 | 50 |
| S over C (want 50) | 100 | 50 |

Probability of the named play, %:

| Family | Cell | Kind | Decisions | 2.0 gen 1 | 3.0 gen 1 |
| --- | --- | --- | --- | --- | --- |
| over_trump | defender_winning | wrong | 1,634 | 66.4 | 58.8 |
| over_trump | picker_winning_rich | control | 2,428 | 94.1 | 90.3 |
| over_trump | picker_winning_cheap | recorded | 1,813 | 80.0 | 70.5 |
| over_trump | defender_winning_point_trump | recorded | 39 | 90.0 | 95.4 |
| over_trump | defender_winning_trump_only | recorded | 142 | 75.9 | 59.0 |
| schmear | partner_wins | wrong | 151 | 43.6 | 45.9 |
| schmear | defenders_winning | control | 63 | 60.5 | 66.5 |
| schmear | defender_to_act | recorded | 754 | 60.0 | 48.2 |
| schmear | visible_loss | recorded | 10,936 | 22.5 | 29.0 |
| speculative_schmear | beater_behind | recorded | 15,625 | 54.5 | 60.6 |
| speculative_schmear | no_beater_behind | recorded | 12,283 | 45.4 | 54.9 |
| over_take | early_safe_queen | wrong | 595 | 36.3 | 33.1 |
| over_take | late_safe | control | 267 | 97.0 | 95.1 |
| over_take | late_safe_queen | recorded | 195 | 82.2 | 86.3 |
| over_take | early_safe_low | recorded | 56 | 99.1 | 96.2 |
| over_take | unsafe | recorded | 3,478 | 58.2 | 49.0 |
| over_take | partner_revealed | recorded | 3,292 | 72.2 | 47.1 |
| trump_lead | defender_first_lead | wrong | 23,971 | 0.5 | 0.2 |
| trump_lead | partner_early_lead | control | 23,173 | 83.2 | 93.7 |
| called_suit_lead | defender_first_lead | recorded | 7,020 | 59.2 | 80.9 |
| called_trick_fail | last_defender | wrong | 15,623 | 3.0 | 2.1 |
| called_trick_fail | defender_behind | wrong | 22,493 | 10.0 | 4.4 |
| called_trick_point_fail | last_defender | wrong | 9,948 | 0.9 | 1.7 |
| called_trick_point_fail | defender_behind | wrong | 14,268 | 4.0 | 2.5 |

- **League play finished the lesson the bootstrap started:** 81.6% to 99.2%, and the wrong-suit cost from
  0.84 to 0.04. 2.0 stayed at 50%. There was no search and nothing specific to calls. So nothing here
  asks for a heavier call weight in policy iteration.
- **The total has barely moved since 3.0's bootstrap (8.07 to 8.01),** though it is below 2.0's 9.26.
- **Better than 2.0 on leads and on the called trick;** worse on over_trump, schmear and over_take.
- **Since the bootstrap, some leads slipped:** called_suit_lead cost 0.11 to 0.59 (96.4% to 80.9% led)
  and trump_lead 0.30 to 0.76 (partner's early lead 99.9% to 93.7%). Worth watching.

### 16.3 Memory and auxiliary heads, generation 1

Means of the last five health reads of each generation, 200 games each. The bars are the handoff's.

| | 2.0 gen 1 | 3.0 gen 1 | 2.0 gen 2 | 2.0 gen 8 | Bar |
|---|---|---|---|---|---|
| Seen-trump accuracy, % | 96.45 | 98.16 | 98.31 | 99.91 | 99.5 |
| Trump from earlier tricks recalled, trick 1 / 2 / 3, % | 89.8 / 93.3 / 96.6 | 95.5 / 97.2 / 98.3 | 95.8 / 96.6 / 98.1 | 99.9 / 99.9 / 100.0 | 99 † |
| Unseen trump taken for seen, % | 5.62 | 2.79 | 2.55 | 0.14 | 0.5 |
| Known points, mean error | 0.89 | 0.83 | 0.89 | 0.65 | 1.0 |
| Secret partner, % | 99.99 | 100.00 | 99.98 | 100.00 | 99.5 |
| Higher trump unseen, % | 99.95 | 99.56 | 99.93 | 99.97 | 99 |

Tricks count from 0. † The bar is on all trump out of sight, bury included. Trump memory is about a
generation ahead of 2.0's; the two were level at the end of the bootstrap. The seen-trump bars are
not met yet; 2.0 first met them at generation 5.

**Fail suits.** No head tracks fail cards, so a linear probe was fitted to each network's memory: of the
cards out of sight, which were played in earlier tricks? All networks saw the same 900 games, each
playing a third, split by game (630 to fit, 90 to choose the penalty, 180 to test: 4,500 decisions).
Accuracy, %, by trick:

| Memory | All | 1 | 2 | 3 | 4 | Recall at trick 1 |
|---|---|---|---|---|---|---|
| 2.0 gen 1, fail | 73.9 | 82.7 | 73.1 | 66.2 | 67.1 | 17.8 |
| 2.0 gen 8, fail | 73.9 | 82.0 | 73.0 | 66.0 | 67.4 | 12.2 |
| **3.0 gen 1, fail** | **82.7** | 91.9 | 85.3 | 79.1 | 76.2 | **76.1** |
| 3.0 gen 1, fail, general 256 only | 73.6 | 82.2 | 72.4 | 64.9 | 67.3 | 11.3 |
| 3.0 gen 1, fail, three suit memories only | 82.2 | 91.6 | 84.8 | 78.4 | 75.3 | 78.6 |
| 3.0 gen 1, fail, the card's own suit memory only | 77.7 | 88.9 | 79.6 | 71.2 | 70.2 | 56.3 |
| 3.0 gen 1, fail, another suit's memory only | 72.8 | 82.4 | 72.2 | 63.6 | 65.2 | 10.4 |
| 2.0 gen 1, trump | 90.6 | 92.0 | 85.9 | 87.1 | 90.4 | 79.3 |
| 2.0 gen 8, trump | 94.3 | 95.5 | 92.1 | 92.0 | 93.6 | 88.3 |
| 3.0 gen 1, trump | 94.1 | 95.5 | 90.9 | 91.8 | 94.1 | 88.4 |

- **The suit memories hold fail history that 2.0's memory shows almost none of,** even after 8 million
  games. Reading another suit's memory, about 73%, is what no memory of the cards themselves gives.
- **It was learned with no loss of its own,** and trump did not pay for it.
- **It fades,** from 92% at trick 1 to 76% at trick 4. To be read again in later generations.
- **Limits:** a linear probe finds what is easy to read out. It does not show that play uses it, and 2.0
  could hold fail cards in a form it misses. The script is `runs/202612_recall_v3/fail_memory_probe.py`.

### 16.4 Generation 2 (2026-12-30)

**Better than its generation 1; the lead over 2.0 is now inside the noise.** Trained in 15.9 hours (2.0:
13.5), and generation 3 started at 01:42. Checkpoints at 1.9M, 1.95M and 2M, 95% intervals, same deals.

| | 2.0 gen 2 | 3.0 gen 2 | 3.0 − 2.0 | 3.0 gen 2 − gen 1 | 3.0 gen 2 − 2.0 gen 8 |
|---|---|---|---|---|---|
| Panel A | +0.219 | +0.232 | +0.013 ± 0.029 | +0.047 ± 0.026 | −0.052 ± 0.029 |
| Panel A, called ace / jack of diamonds | +0.169 / +0.269 | +0.197 / +0.266 | | | |
| Panel B | −0.078 | −0.066 | +0.012 ± 0.031 | +0.025 ± 0.028 | −0.075 ± 0.032 |
| Panel B, called ace / jack of diamonds | −0.089 / −0.067 | −0.060 / −0.073 | | | |
| **Composite** | **+0.071** | **+0.083** | **+0.012 ± 0.021** | **+0.036 ± 0.019** | **−0.064 ± 0.021** |

- Head-to-head against generation 1: +0.034 ± 0.004, against a bar of +0.010.
- The lead over 2.0 was 0.077 after the bootstrap, 0.024 at generation 1 and 0.012 here. The network
  learned faster early; these reads do not show that it is stronger at this stage.

| Greedy play, % | 2.0 gen 2 | 3.0 gen 1 | 3.0 gen 2 |
|---|---|---|---|
| Pick / alone / leaster | 39.4 / 20.6 / 3.7 | 38.9 / 23.0 / 3.5 | 43.1 / 18.3 / 1.7 |
| Called-suit lead by defenders | 81.4 | 93.6 | 97.1 |
| Trump lead by the partner | 96.8 | 97.1 | 88.7 |

### 16.5 Blunder battery, generation 2

As in §16.2, at 2M games. Score missed per 100 deals († per 100 called-ace deals, not in the total).

| Family | 2.0 gen 2 | 3.0 gen 1 | 3.0 gen 2 |
| --- | --- | --- | --- |
| over_trump | 2.14 | 2.41 | 1.96 |
| schmear | 0.71 | 1.25 | 1.26 |
| speculative_schmear | 2.06 | 1.53 | 0.96 |
| over_take | 1.07 | 1.47 | 1.30 |
| trump_lead | 1.02 | 0.76 | 1.66 |
| called_suit_lead | 0.79 | 0.59 | 0.36 |
| **total** | **7.79** | **8.01** | **7.50** |
| called_trick_fail † | 1.77 | 1.49 | 0.79 |
| called_trick_point_fail † | 0.30 | 0.66 | 0.33 |
| wrong_suit_call † | 2.30 | 0.04 | 0.01 |

Which suit is called, %:

| Call | 2.0 gen 2 | 3.0 gen 1 | 3.0 gen 2 |
| --- | --- | --- | --- |
| low card's suit over the 10 or King's (want 100) | 49.8 ± 0.1 | 99.2 ± 0.3 | 99.9 ± 0.1 |
| H over C (want 50) | 61 | 50 | 50 |
| H over S (want 50) | 4 | 50 | 50 |
| S over C (want 50) | 100 | 50 | 50 |

Probability of the named play, %:

| Family | Cell | Kind | Decisions | 2.0 gen 2 | 3.0 gen 1 | 3.0 gen 2 |
| --- | --- | --- | --- | --- | --- | --- |
| over_trump | defender_winning | wrong | 1,634 | 64.0 | 58.8 | 61.0 |
| over_trump | picker_winning_rich | control | 2,428 | 93.7 | 90.3 | 95.0 |
| over_trump | picker_winning_cheap | recorded | 1,813 | 79.4 | 70.5 | 80.4 |
| over_trump | defender_winning_point_trump | recorded | 39 | 92.5 | 95.4 | 100.0 |
| over_trump | defender_winning_trump_only | recorded | 142 | 76.8 | 59.0 | 59.6 |
| schmear | partner_wins | wrong | 151 | 28.5 | 45.9 | 61.7 |
| schmear | defenders_winning | control | 63 | 62.7 | 66.5 | 80.0 |
| schmear | defender_to_act | recorded | 754 | 52.4 | 48.2 | 70.3 |
| schmear | visible_loss | recorded | 10,936 | 16.0 | 29.0 | 28.8 |
| speculative_schmear | beater_behind | recorded | 15,625 | 46.3 | 60.6 | 69.6 |
| speculative_schmear | no_beater_behind | recorded | 12,283 | 37.6 | 54.9 | 58.4 |
| over_take | early_safe_queen | wrong | 595 | 29.8 | 33.1 | 26.8 |
| over_take | late_safe | control | 267 | 92.3 | 95.1 | 91.8 |
| over_take | late_safe_queen | recorded | 195 | 79.2 | 86.3 | 75.2 |
| over_take | early_safe_low | recorded | 56 | 97.7 | 96.2 | 96.0 |
| over_take | unsafe | recorded | 3,478 | 56.7 | 49.0 | 66.7 |
| over_take | partner_revealed | recorded | 3,292 | 71.2 | 47.1 | 55.2 |
| trump_lead | defender_first_lead | wrong | 23,971 | 0.5 | 0.2 | 1.0 |
| trump_lead | partner_early_lead | control | 23,173 | 92.0 | 93.7 | 87.3 |
| called_suit_lead | defender_first_lead | recorded | 7,020 | 74.5 | 80.9 | 88.3 |
| called_trick_fail | last_defender | wrong | 15,623 | 1.2 | 2.1 | 0.8 |
| called_trick_fail | defender_behind | wrong | 22,493 | 6.4 | 4.4 | 2.6 |
| called_trick_point_fail | last_defender | wrong | 9,948 | 0.2 | 1.7 | 0.8 |
| called_trick_point_fail | defender_behind | wrong | 14,268 | 1.7 | 2.5 | 1.3 |

- **The call is settled** at 99.9%.
- **The total fell from 8.01 to 7.50,** mostly speculative_schmear and over_trump, and failing the called
  trick fell by about half. 2.0 is at 7.79.
- **trump_lead rose again: 0.30, 0.76, 1.66** over the bootstrap and two generations. Partners lead trump
  early 87.3% of the time, from 99.9% and 93.7%, and defenders' first trump leads are back to 1.0%. It is now
  3.0's second largest family and worse than 2.0's 1.02. called_suit_lead recovered to 0.36.
- 2.0 remains better on schmear and over_take.

### 16.6 Memory and auxiliary heads, generation 2

Means of the last five health reads of the generation.

| | 2.0 gen 2 | 3.0 gen 2 | Bar |
|---|---|---|---|
| Seen-trump accuracy, % | 98.23 | 99.79 | 99.5 |
| Trump from earlier tricks recalled, trick 1 / 2 / 3, % | 95.6 / 96.6 / 98.0 | 99.7 / 99.8 / 99.8 | 99 |
| Unseen trump taken for seen, % | 2.68 | 0.27 | 0.5 |
| Known points, mean error | 0.88 | 0.77 | 1.0 |
| Secret partner, % | 99.98 | 99.98 | 99.5 |
| Higher trump unseen, % | 99.93 | 99.95 | 99 |

At the boundary's own larger read one bar is missed, unseen trump taken for seen at trick 5 (0.55 against
0.5). 2.0 first met them all at generation 5.

Linear probe of memory as in §16.3, on 900 games from the same deals, played by these three networks. Accuracy, %, by trick:

| Memory | All | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 2.0 gen 2, fail | 74.1 | 83.7 | 74.5 | 65.7 | 66.3 |
| 3.0 gen 1, fail | 83.3 | 92.3 | 86.7 | 80.4 | 76.6 |
| 3.0 gen 2, fail | 83.3 | 92.3 | 86.6 | 80.4 | 76.5 |
| 2.0 gen 2, trump | 92.1 | 92.8 | 88.4 | 89.7 | 91.9 |
| 3.0 gen 1, trump | 94.5 | 95.6 | 92.3 | 92.8 | 93.8 |
| 3.0 gen 2, trump | 96.0 | 96.8 | 93.9 | 95.0 | 95.7 |

**Fail memory did not improve in generation 2,** while trump did. The checkpoints do differ: on the same
40 games their suit memories correlate at 0.99 and moved by 14%. If this stays flat, the likely reason is
that trump has a loss on its memory and fail cards have none. Not tested.

### 16.7 Generation 3 (2026-12-30)

**3.0's best so far, and clearly ahead of 2.0 at the same point.** Trained in 16.1 hours; generation 4
started at 19:52. Checkpoints at 2.9M, 2.95M and 3M, 95% intervals, same deals.

| | 2.0 gen 3 | 3.0 gen 3 | 3.0 − 2.0 | 3.0 gen 3 − gen 2 | 3.0 gen 3 − 2.0 gen 8 |
|---|---|---|---|---|---|
| Panel A | +0.222 | +0.262 | +0.040 ± 0.027 | +0.030 ± 0.025 | −0.023 ± 0.028 |
| Panel A, called ace / jack of diamonds | +0.183 / +0.260 | +0.237 / +0.286 | | | |
| Panel B | −0.080 | −0.042 | +0.038 ± 0.030 | +0.024 ± 0.027 | −0.051 ± 0.031 |
| Panel B, called ace / jack of diamonds | −0.089 / −0.071 | −0.036 / −0.049 | | | |
| **Composite** | **+0.071** | **+0.110** | **+0.039 ± 0.020** | **+0.027 ± 0.018** | **−0.037 ± 0.021** |

- Head-to-head against generation 2: +0.031 ± 0.004, against a bar of +0.010.
- 2.0 was flat over this generation. The intervals cover the deals, not training luck.

| Greedy play, % | 2.0 gen 3 | 3.0 gen 2 | 3.0 gen 3 |
|---|---|---|---|
| Pick / alone / leaster | 41.7 / 12.6 / 2.3 | 43.1 / 18.3 / 1.7 | 43.4 / 16.4 / 1.4 |
| Called-suit lead by defenders | 68.0 | 97.1 | 98.9 |
| Trump lead by the partner | 97.3 | 88.7 | 96.2 |
| First trump lead by defenders | 4.5 | 0.7 | 0.2 |

### 16.8 Blunder battery, generation 3

As in §16.2, at 3M games. Score missed per 100 deals († per 100 called-ace deals, not in the total).

| Family | 2.0 gen 3 | 3.0 gen 1 | 3.0 gen 2 | 3.0 gen 3 |
| --- | --- | --- | --- | --- |
| over_trump | 2.19 | 2.41 | 1.96 | 1.28 |
| schmear | 0.90 | 1.25 | 1.26 | 0.61 |
| speculative_schmear | 1.48 | 1.53 | 0.96 | 1.48 |
| over_take | 1.33 | 1.47 | 1.30 | 1.17 |
| trump_lead | 1.34 | 0.76 | 1.66 | 1.35 |
| called_suit_lead | 1.37 | 0.59 | 0.36 | 0.39 |
| **total** | **8.61** | **8.01** | **7.50** | **6.29** |
| called_trick_fail † | 1.10 | 1.49 | 0.79 | 1.02 |
| called_trick_point_fail † | 0.43 | 0.66 | 0.33 | 0.62 |
| wrong_suit_call † | 2.29 | 0.04 | 0.01 | 0.00 |

Which suit is called, %:

| Call | 2.0 gen 3 | 3.0 gen 1 | 3.0 gen 2 | 3.0 gen 3 |
| --- | --- | --- | --- | --- |
| low card's suit over the 10 or King's (want 100) | 50.0 ± 0.1 | 99.2 ± 0.3 | 99.9 ± 0.1 | 100.0 ± 0.0 |
| H over C (want 50) | 41 | 50 | 50 | 50 |
| H over S (want 50) | 66 | 50 | 50 | 50 |
| S over C (want 50) | 36 | 50 | 50 | 50 |

Probability of the named play, %:

| Family | Cell | Kind | Decisions | 2.0 gen 3 | 3.0 gen 1 | 3.0 gen 2 | 3.0 gen 3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| over_trump | defender_winning | wrong | 1,634 | 63.2 | 58.8 | 61.0 | 38.4 |
| over_trump | picker_winning_rich | control | 2,428 | 93.7 | 90.3 | 95.0 | 97.1 |
| over_trump | picker_winning_cheap | recorded | 1,813 | 75.2 | 70.5 | 80.4 | 84.8 |
| over_trump | defender_winning_point_trump | recorded | 39 | 89.7 | 95.4 | 100.0 | 88.5 |
| over_trump | defender_winning_trump_only | recorded | 142 | 67.4 | 59.0 | 59.6 | 51.5 |
| schmear | partner_wins | wrong | 151 | 37.3 | 45.9 | 61.7 | 24.4 |
| schmear | defenders_winning | control | 63 | 65.5 | 66.5 | 80.0 | 75.1 |
| schmear | defender_to_act | recorded | 754 | 65.4 | 48.2 | 70.3 | 53.4 |
| schmear | visible_loss | recorded | 10,936 | 20.2 | 29.0 | 28.8 | 13.7 |
| speculative_schmear | beater_behind | recorded | 15,625 | 58.7 | 60.6 | 69.6 | 57.2 |
| speculative_schmear | no_beater_behind | recorded | 12,283 | 48.8 | 54.9 | 58.4 | 45.4 |
| over_take | early_safe_queen | wrong | 595 | 38.0 | 33.1 | 26.8 | 26.6 |
| over_take | late_safe | control | 267 | 94.9 | 95.1 | 91.8 | 96.5 |
| over_take | late_safe_queen | recorded | 195 | 86.1 | 86.3 | 75.2 | 83.2 |
| over_take | early_safe_low | recorded | 56 | 99.7 | 96.2 | 96.0 | 99.7 |
| over_take | unsafe | recorded | 3,478 | 49.6 | 49.0 | 66.7 | 55.2 |
| over_take | partner_revealed | recorded | 3,292 | 61.0 | 47.1 | 55.2 | 61.0 |
| trump_lead | defender_first_lead | wrong | 23,971 | 2.9 | 0.2 | 1.0 | 0.2 |
| trump_lead | partner_early_lead | control | 23,173 | 93.1 | 93.7 | 87.3 | 88.5 |
| called_suit_lead | defender_first_lead | recorded | 7,020 | 55.5 | 80.9 | 88.3 | 87.4 |
| called_trick_fail | last_defender | wrong | 15,623 | 1.6 | 2.1 | 0.8 | 1.6 |
| called_trick_fail | defender_behind | wrong | 22,493 | 3.2 | 4.4 | 2.6 | 2.9 |
| called_trick_point_fail | last_defender | wrong | 9,948 | 1.0 | 1.7 | 0.8 | 1.6 |
| called_trick_point_fail | defender_behind | wrong | 14,268 | 1.7 | 2.5 | 1.3 | 2.3 |

- **The total fell from 7.50 to 6.29,** against 2.0's 8.61. Most of it is over_trump and schmear: trumping
  over a winning defender fell from 61.0% to 38.4%.
- **trump_lead stopped rising,** 1.66 to 1.35, level with 2.0's 1.34. Defenders' first trump leads are
  back to 0.2%. Partners' early trump lead is 88.5%, hardly recovered from 87.3%, though the trainer's
  greedy games show 96.2%.
- **Worse than generation 2:** speculative_schmear, 0.96 to 1.48, and failing the called trick, 0.79 to
  1.02.

### 16.9 Memory and auxiliary heads, generation 3

**Every readiness bar passes for the first time;** 2.0's first pass was at generation 5. Means of the last
five health reads.

| | 2.0 gen 3 | 3.0 gen 3 | Bar |
|---|---|---|---|
| Seen-trump accuracy, % | 99.16 | 99.88 | 99.5 |
| Trump from earlier tricks recalled, trick 1 / 2 / 3, % | 98.2 / 98.4 / 99.0 | 99.9 / 99.9 / 99.9 | 99 |
| Unseen trump taken for seen, % | 1.21 | 0.16 | 0.5 |
| Known points, mean error | 0.81 | 0.72 | 1.0 |
| Secret partner, % | 99.99 | 100.00 | 99.5 |
| Higher trump unseen, % | 99.94 | 99.94 | 99 |

Linear probe of memory as in §16.3, 900 games played by these two networks. Accuracy, %, by trick:

| Memory | All | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 3.0 gen 1, fail | 82.9 | 92.0 | 85.3 | 79.4 | 76.9 |
| 3.0 gen 3, fail | 82.7 | 92.0 | 85.5 | 79.0 | 76.7 |
| 3.0 gen 1, trump | 94.4 | 96.1 | 91.9 | 92.1 | 94.0 |
| 3.0 gen 3, trump | 96.1 | 97.0 | 94.5 | 94.6 | 96.0 |

Fail memory is still flat. The probe cannot tell a limit of its own linear readout from a limit of
the memory, and play is improving without it.

### 16.10 Generation 4 (2026-12-31)

**The gain over generation 3 missed the bar, which took the entropy step. The panels held; the battery fell
back sharply.** Trained in 16.2 hours; generation 5 started at 14:39. Checkpoints at 3.9M, 3.95M and 4M, 95%
intervals, same deals.

| | 2.0 gen 4 | 3.0 gen 4 | 3.0 − 2.0 | 3.0 gen 4 − gen 3 | 3.0 gen 4 − 2.0 gen 8 |
|---|---|---|---|---|---|
| Panel A | +0.217 | +0.258 | +0.041 ± 0.030 | −0.004 ± 0.025 | −0.026 ± 0.027 |
| Panel A, called ace / jack of diamonds | +0.187 / +0.246 | +0.238 / +0.278 | | | |
| Panel B | −0.075 | −0.018 | +0.058 ± 0.030 | +0.025 ± 0.026 | −0.027 ± 0.030 |
| Panel B, called ace / jack of diamonds | −0.060 / −0.091 | −0.030 / −0.006 | | | |
| **Composite** | **+0.071** | **+0.120** | **+0.049 ± 0.021** | **+0.011 ± 0.018** | **−0.026 ± 0.020** |

- **Head-to-head against generation 3:** −0.002 ± 0.004, then +0.007 ± 0.004 on fresh deals, against a bar of
  +0.010. This is the first miss, so the play head's target for normalized entropy went from 0.668 to
  0.571. Another miss hands off to policy iteration if the memory bars pass.
- **2.0 took the same step after generation 5,** then gained 0.031, 0.016 and 0.032 over its last three.

| Greedy play | 2.0 gen 4 | 3.0 gen 3 | 3.0 gen 4 |
|---|---|---|---|
| Pick / alone / leaster, % | 42.4 / 19.3 / 1.8 | 43.4 / 16.4 / 1.4 | 43.4 / 12.8 / 1.9 |
| Called-suit lead by defenders, % | 83.4 | 98.9 | 73.3 |
| Trump lead by the partner, % | 87.1 | 96.2 | 88.5 |
| Median play logit spread | 1.9 | 2.1 | 1.6 |

### 16.11 Blunder battery, generation 4

As in §16.2, at 4M games. Score missed per 100 deals († per 100 called-ace deals, not in the total).

| Family | 2.0 gen 4 | 3.0 gen 2 | 3.0 gen 3 | 3.0 gen 4 |
| --- | --- | --- | --- | --- |
| over_trump | 2.08 | 1.96 | 1.28 | 1.32 |
| schmear | 0.85 | 1.26 | 0.61 | 0.62 |
| speculative_schmear | 1.64 | 0.96 | 1.48 | 1.72 |
| over_take | 1.20 | 1.30 | 1.17 | 1.56 |
| trump_lead | 2.32 | 1.66 | 1.35 | 3.13 |
| called_suit_lead | 1.26 | 0.36 | 0.39 | 1.41 |
| **total** | **9.35** | **7.50** | **6.29** | **9.75** |
| called_trick_fail † | 1.97 | 0.79 | 1.02 | 3.31 |
| called_trick_point_fail † | 0.54 | 0.33 | 0.62 | 1.91 |
| wrong_suit_call † | 2.29 | 0.01 | 0.00 | 0.00 |

Which suit is called, %:

| Call | 2.0 gen 4 | 3.0 gen 2 | 3.0 gen 3 | 3.0 gen 4 |
| --- | --- | --- | --- | --- |
| low card's suit over the 10 or King's (want 100) | 49.9 ± 0.0 | 99.9 ± 0.1 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| H over C (want 50) | 82 | 50 | 50 | 50 |
| H over S (want 50) | 100 | 50 | 50 | 50 |
| S over C (want 50) | 3 | 50 | 50 | 50 |

Probability of the named play, %:

| Family | Cell | Kind | Decisions | 2.0 gen 4 | 3.0 gen 2 | 3.0 gen 3 | 3.0 gen 4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| over_trump | defender_winning | wrong | 1,634 | 62.0 | 61.0 | 38.4 | 37.4 |
| over_trump | picker_winning_rich | control | 2,428 | 94.9 | 95.0 | 97.1 | 97.2 |
| over_trump | picker_winning_cheap | recorded | 1,813 | 76.3 | 80.4 | 84.8 | 82.1 |
| over_trump | defender_winning_point_trump | recorded | 39 | 90.6 | 100.0 | 88.5 | 82.9 |
| over_trump | defender_winning_trump_only | recorded | 142 | 73.3 | 59.6 | 51.5 | 60.9 |
| schmear | partner_wins | wrong | 151 | 38.3 | 61.7 | 24.4 | 44.5 |
| schmear | defenders_winning | control | 63 | 70.4 | 80.0 | 75.1 | 76.0 |
| schmear | defender_to_act | recorded | 754 | 53.9 | 70.3 | 53.4 | 59.5 |
| schmear | visible_loss | recorded | 10,936 | 19.1 | 28.8 | 13.7 | 13.5 |
| speculative_schmear | beater_behind | recorded | 15,625 | 54.4 | 69.6 | 57.2 | 52.3 |
| speculative_schmear | no_beater_behind | recorded | 12,283 | 43.7 | 58.4 | 45.4 | 41.3 |
| over_take | early_safe_queen | wrong | 595 | 36.5 | 26.8 | 26.6 | 36.2 |
| over_take | late_safe | control | 267 | 95.0 | 91.8 | 96.5 | 93.1 |
| over_take | late_safe_queen | recorded | 195 | 77.2 | 75.2 | 83.2 | 76.7 |
| over_take | early_safe_low | recorded | 56 | 99.3 | 96.0 | 99.7 | 97.3 |
| over_take | unsafe | recorded | 3,478 | 61.9 | 66.7 | 55.2 | 56.4 |
| over_take | partner_revealed | recorded | 3,292 | 69.5 | 55.2 | 61.0 | 45.8 |
| trump_lead | defender_first_lead | wrong | 23,971 | 0.5 | 1.0 | 0.2 | 1.0 |
| trump_lead | partner_early_lead | control | 23,173 | 80.5 | 87.3 | 88.5 | 74.4 |
| called_suit_lead | defender_first_lead | recorded | 7,020 | 59.1 | 88.3 | 87.4 | 54.5 |
| called_trick_fail | last_defender | wrong | 15,623 | 3.7 | 0.8 | 1.6 | 5.7 |
| called_trick_fail | defender_behind | wrong | 22,493 | 4.9 | 2.6 | 2.9 | 8.8 |
| called_trick_point_fail | last_defender | wrong | 9,948 | 1.7 | 0.8 | 1.6 | 5.5 |
| called_trick_point_fail | defender_behind | wrong | 14,268 | 1.7 | 1.3 | 2.3 | 6.7 |

- **The total rose from 6.29 to 9.75,** the worst of 3.0's reads and just above 2.0's 9.35.
- **Leads are most of it.** trump_lead went from 1.35 to 3.13 and called_suit_lead from 0.39 to 1.41.
  Partners lead trump early 74.4% of the time (88.5% before), defenders the called suit 54.5% (87.4%).
- **Failing the called trick cost three times as much,** 1.02 to 3.31, and with point fail 0.62 to 1.91.
- **Entropy did not rise.** Normalized play entropy held at 0.67 to 0.68 all generation. In the
  trainer's greedy probes, called-suit leads were mostly above 90% until about 3.5M games and mostly 78 to
  86% from 3.75M.
- **2.0 dipped at the same stage:** 7.79, 8.61 and 9.35 over generations 2 to 4, then 5.89 at generation 8,
  after its own entropy step.
- The battery reads one checkpoint and the panels average three.

**It built up over the generation; it is not one bad checkpoint.** The battery on two checkpoints within it:

| | 3.0M | 3.5M | 3.9M | 4.0M |
|---|---|---|---|---|
| **Total** | **6.29** | **7.65** | **8.48** | **9.75** |
| trump_lead | 1.35 | 1.40 | 2.45 | 3.13 |
| called_suit_lead | 0.39 | 0.79 | 1.08 | 1.41 |
| called_trick_fail † | 1.02 | 2.56 | 2.41 | 3.31 |
| called_trick_point_fail † | 0.62 | 1.40 | 0.96 | 1.91 |
| Defenders lead the called suit, % | 87.4 | 74.3 | 65.1 | 54.5 |
| Partners lead trump early, % | 88.5 | 94.4 | 87.1 | 74.4 |
| Defenders lead trump first, % | 0.2 | 4.0 | 5.1 | 1.0 |

Called-suit leads fell at every read, before the entropy step. Partners' trump leads fell only in the last
part of the generation. The other four families together rose less, 4.55 to 5.22.

### 16.12 Memory and auxiliary heads, generation 4

The boundary's read missed two bars, unseen trump taken for seen at tricks 4 (0.52) and 5 (1.04), against
0.5. Means of the last five health reads are still improving:

| | 2.0 gen 4 | 3.0 gen 3 | 3.0 gen 4 | Bar |
|---|---|---|---|---|
| Seen-trump accuracy, % | 99.69 | 99.88 | 99.91 | 99.5 |
| Trump from earlier tricks recalled, trick 1 / 2 / 3, % | 99.6 / 99.4 / 99.6 | 99.9 / 99.9 / 99.9 | 100.0 / 99.9 / 100.0 | 99 |
| Unseen trump taken for seen, % | 0.42 | 0.16 | 0.11 | 0.5 |
| Known points, mean error | 0.74 | 0.72 | 0.68 | 1.0 |
| Secret partner, % | 100.00 | 100.00 | 100.00 | 99.5 |
| Higher trump unseen, % | 99.96 | 99.94 | 99.96 | 99 |

Linear probe of memory as in §16.3, 600 games played by these two networks. Accuracy, %, by trick:

| Memory | All | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 3.0 gen 1, fail | 81.7 | 92.1 | 83.8 | 78.0 | 74.9 |
| 3.0 gen 4, fail | 81.4 | 92.0 | 83.7 | 77.7 | 74.4 |
| 3.0 gen 1, trump | 93.7 | 95.3 | 91.9 | 90.5 | 93.1 |
| 3.0 gen 4, trump | 95.8 | 96.9 | 94.7 | 93.7 | 95.6 |

Fail memory is still flat.

### 16.13 Generation 5 (2027-01-01)

**The first generation after the entropy step beat generation 4 head-to-head and recovered most of the lost
leads. The panels did not move.** Trained in 15.5 hours; generation 6 started at 08:03. Checkpoints at 4.9M,
4.95M and 5M, 95% intervals, same deals.

| | 2.0 gen 5 | 3.0 gen 5 | 3.0 − 2.0 | 3.0 gen 5 − gen 4 | 3.0 gen 5 − 2.0 gen 8 |
|---|---|---|---|---|---|
| Panel A | +0.227 | +0.261 | +0.035 ± 0.028 | +0.003 ± 0.025 | −0.023 ± 0.028 |
| Panel A, called ace / jack of diamonds | +0.212 / +0.241 | +0.227 / +0.295 | | | |
| Panel B | −0.060 | −0.022 | +0.038 ± 0.031 | −0.004 ± 0.027 | −0.030 ± 0.031 |
| Panel B, called ace / jack of diamonds | −0.044 / −0.075 | −0.015 / −0.029 | | | |
| **Composite** | **+0.083** | **+0.120** | **+0.036 ± 0.021** | **−0.000 ± 0.018** | **−0.027 ± 0.021** |

- **Head-to-head against generation 4:** +0.021 ± 0.004, over the bar of +0.010, so the league continues.
- **The composite is +0.010 ± 0.019 over generation 3,** so the panels have been about flat for two
  generations.
- **Entropy followed its new target.** Normalized play entropy ran at about 0.54 to 0.61, from 0.67 to 0.68.
- **If generation 6 misses the bar** and passes the memory bars, its checkpoint goes to policy iteration.

| Greedy play | 2.0 gen 5 | 3.0 gen 4 | 3.0 gen 5 |
|---|---|---|---|
| Pick / alone / leaster, % | 41.3 / 15.7 / 4.6 | 43.4 / 12.8 / 1.9 | 43.8 / 16.1 / 1.5 |
| Called-suit lead by defenders, % | 59.9 | 73.3 | 91.7 |
| Trump lead by the partner, % | 96.4 | 88.5 | 95.2 |
| Trump lead by defenders on trick 0, % | 6.9 | 0.1 | 0.4 |
| Median play logit spread | 1.7 | 1.6 | 2.6 |

### 16.14 Blunder battery, generation 5

As in §16.2, at 5M games. Score missed per 100 deals († per 100 called-ace deals, not in the total).

| Family | 2.0 gen 5 | 3.0 gen 3 | 3.0 gen 4 | 3.0 gen 5 |
| --- | --- | --- | --- | --- |
| over_trump | 1.86 | 1.28 | 1.32 | 1.84 |
| schmear | 1.02 | 0.61 | 0.62 | 0.57 |
| speculative_schmear | 1.12 | 1.48 | 1.72 | 1.67 |
| over_take | 1.24 | 1.17 | 1.56 | 1.26 |
| trump_lead | 2.97 | 1.35 | 3.13 | 1.23 |
| called_suit_lead | 1.18 | 0.39 | 1.41 | 0.62 |
| **total** | **9.39** | **6.29** | **9.75** | **7.21** |
| called_trick_fail † | 1.38 | 1.02 | 3.31 | 2.27 |
| called_trick_point_fail † | 0.68 | 0.62 | 1.91 | 0.63 |
| wrong_suit_call † | 2.29 | 0.00 | 0.00 | 0.43 |

Which suit is called, %:

| Call | 2.0 gen 5 | 3.0 gen 3 | 3.0 gen 4 | 3.0 gen 5 |
| --- | --- | --- | --- | --- |
| low card's suit over the 10 or King's (want 100) | 50.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 90.6 ± 1.2 |
| H over C (want 50) | 0 | 50 | 50 | 50 |
| H over S (want 50) | 1 | 50 | 50 | 50 |
| S over C (want 50) | 3 | 50 | 50 | 50 |

Probability of the named play, %:

| Family | Cell | Kind | Decisions | 2.0 gen 5 | 3.0 gen 3 | 3.0 gen 4 | 3.0 gen 5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| over_trump | defender_winning | wrong | 1,634 | 48.5 | 38.4 | 37.4 | 42.0 |
| over_trump | picker_winning_rich | control | 2,428 | 93.8 | 97.1 | 97.2 | 92.9 |
| over_trump | picker_winning_cheap | recorded | 1,813 | 76.5 | 84.8 | 82.1 | 73.6 |
| over_trump | defender_winning_point_trump | recorded | 39 | 94.9 | 88.5 | 82.9 | 96.4 |
| over_trump | defender_winning_trump_only | recorded | 142 | 60.0 | 51.5 | 60.9 | 56.9 |
| schmear | partner_wins | wrong | 151 | 48.6 | 24.4 | 44.5 | 17.5 |
| schmear | defenders_winning | control | 63 | 77.6 | 75.1 | 76.0 | 71.0 |
| schmear | defender_to_act | recorded | 754 | 70.3 | 53.4 | 59.5 | 30.1 |
| schmear | visible_loss | recorded | 10,936 | 23.1 | 13.7 | 13.5 | 13.1 |
| speculative_schmear | beater_behind | recorded | 15,625 | 65.2 | 57.2 | 52.3 | 49.0 |
| speculative_schmear | no_beater_behind | recorded | 12,283 | 52.9 | 45.4 | 41.3 | 32.0 |
| over_take | early_safe_queen | wrong | 595 | 45.8 | 26.6 | 36.2 | 30.6 |
| over_take | late_safe | control | 267 | 98.4 | 96.5 | 93.1 | 96.8 |
| over_take | late_safe_queen | recorded | 195 | 95.9 | 83.2 | 76.7 | 78.3 |
| over_take | early_safe_low | recorded | 56 | 100.0 | 99.7 | 97.3 | 98.2 |
| over_take | unsafe | recorded | 3,478 | 62.5 | 55.2 | 56.4 | 74.2 |
| over_take | partner_revealed | recorded | 3,292 | 75.1 | 61.0 | 45.8 | 61.4 |
| trump_lead | defender_first_lead | wrong | 23,971 | 7.0 | 0.2 | 1.0 | 2.6 |
| trump_lead | partner_early_lead | control | 23,173 | 85.8 | 88.5 | 74.4 | 93.6 |
| called_suit_lead | defender_first_lead | recorded | 7,020 | 61.8 | 87.4 | 54.5 | 79.8 |
| called_trick_fail | last_defender | wrong | 15,623 | 3.1 | 1.6 | 5.7 | 3.1 |
| called_trick_fail | defender_behind | wrong | 22,493 | 3.0 | 2.9 | 8.8 | 6.8 |
| called_trick_point_fail | last_defender | wrong | 9,948 | 2.3 | 1.6 | 5.5 | 1.8 |
| called_trick_point_fail | defender_behind | wrong | 14,268 | 2.1 | 2.3 | 6.7 | 2.2 |

- **The total fell from 9.75 to 7.21,** below 2.0's 9.39 but still above generation 3's 6.29.
- **Leads account for all of the fall.** trump_lead went from 3.13 to 1.23, its lowest since generation 1, and
  called_suit_lead from 1.41 to 0.62. The other four families together went from 5.22 to 5.34.
- **over_trump rose from 1.32 to 1.84.** Overtrumping a winning defender went from 37.4% to 42.0%.
- **Point fail on the called trick is back to 0.63,** but all fail there still costs 2.27 against
  generation 3's 1.02. Most of it is with a defender still to play: 6.8% against 2.9%.
- **The right-suit call slipped for the first time in the league,** 100.0% to 90.6%, a cost of 0.43
  per 100 called-ace deals (2.0: 50.0% and 2.29). One checkpoint; watch it at generation 6.
- The battery reads one checkpoint and the panels average three.

### 16.15 Memory and auxiliary heads, generation 5

Every bar passed at the boundary, including the two missed at generation 4 (unseen trump taken for seen:
trick 4 0.52 to 0.19, trick 5 1.04 to 0.20). Means of the last five health reads:

| | 2.0 gen 5 | 3.0 gen 4 | 3.0 gen 5 | Bar |
|---|---|---|---|---|
| Seen-trump accuracy, % | 99.86 | 99.91 | 99.92 | 99.5 |
| Trump from earlier tricks recalled, trick 1 / 2 / 3, % | 99.8 / 99.8 / 99.8 | 100.0 / 99.9 / 100.0 | 100.0 / 100.0 / 100.0 | 99 |
| Unseen trump taken for seen, % | 0.19 | 0.11 | 0.09 | 0.5 |
| Known points, mean error | 0.78 | 0.68 | 0.63 | 1.0 |
| Secret partner, % | 99.99 | 100.00 | 99.97 | 99.5 |
| Higher trump unseen, % | 99.96 | 99.96 | 99.96 | 99 |

Linear probe of memory as in §16.3, 600 games played by these two networks. Accuracy, %, by trick:

| Memory | All | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 3.0 gen 1, fail | 81.3 | 91.7 | 83.5 | 77.0 | 74.5 |
| 3.0 gen 5, fail | 81.0 | 91.7 | 83.5 | 76.8 | 74.0 |
| 3.0 gen 1, trump | 93.7 | 94.7 | 90.9 | 91.5 | 93.9 |
| 3.0 gen 5, trump | 95.9 | 96.3 | 94.3 | 94.4 | 95.9 |

Fail memory is still flat, and trump memory is level with generation 4's.

## Log

- **2027-01-01:** League generation 5 done: head-to-head +0.021 after the entropy step, composite level at
  +0.120 against 2.0's +0.083. Battery total 9.75 to 7.21 as leads recovered (§16.13 to §16.15).
- **2026-12-31:** League generation 4 done: composite +0.120 against 2.0's +0.071, but head-to-head
  missed the bar, so the entropy step fired. Battery total 6.29 to 9.75, mostly leads (§16.10 to
  §16.12).
- **2026-12-30, evening:** League generation 3 done: composite +0.110 against 2.0's +0.071, battery
  total 6.29 against 8.61, every memory bar passed (§16.7 to §16.9).
- **2026-12-30:** League generation 2 done: composite +0.083 against 2.0's +0.071. trump_lead is
  rising in the battery, fail memory flat (§16.4 to §16.6).
- **2026-12-29:** League generation 1 done: composite +0.047 against 2.0's +0.023, right-suit calls
  99.2% (§16).
- **2026-12-28:** Bootstrap finished at 10:38 and paused after its panels at 11:58. Both bars cleared.
  The operator approved merging a faster suit bias and going on to the league (§15).
- **2026-12-27, night:** Built, reviewed, merged to `main`. The operator accepted the slowdown and
  approved the bootstrap, launched at 22:54 (§14).
- **2026-12-27:** 2.2's pre-launch test missed. The operator chose the symmetric network's scratch
  test over a heavier call weight, which could cost other lessons. It passed (§12).
- **2026-12-27:** The operator has another session build the network and this plan's author review it.
  §13 written as the specification.
- **2026-12-26, late:** The operator set the restart aside for 2.2 and asked for §11.
- **2026-12-26, night:** The operator approved the test in §10. Search labels taught 2.1 θ₁ the
  call: +5.8 to +7.8 score per 100 called-ace hands picked, in play-outs.
- **2026-12-26, evening:** Network built (`1390b5c5`). The scratch tests moved the diagnosis
  from the design to the training signal, and search was found to prefer the right call.
  §10 proposes acting there before any restart.
- **2026-12-26:** The operator approved building the network (§3) and the scratch test (§6)
  on a branch, once the entropy question was settled. It was: no change (§4).
- **2026-12-26:** Draft written. 2.1 paused at 14:08 for the call tests. The operator leans
  toward a full restart named 3.0 once the architecture is settled, and prefers a simple,
  general design to add-ons and game-specific rules.
