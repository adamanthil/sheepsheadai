# Sheepshead AI 3.0 Plan (December 2026)

**Status (2026-12-26): the network and the scratch test are approved and being built. The
training run is not approved yet.** 2.1 is paused in iteration 2 and restarts only if the call fix is postponed. The two
experiments in §2 are running and can still change this plan.

**3.0 is a full training run from scratch with one change to the network: the cards a
picker can call become tokens in the main attention layers, and calls are scored the way
buries and plays are.** The rules, the training phases and 2.1's policy iteration recipe
carry over.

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
| F | Fixed by suit, old suit preference removed | 50,000 | Running |
| G | Attention, old suit preference removed | 200,000 | Runs only if F reaches 53% |

- **F and G work:** build 3.0.
- **F works and G doesn't:** the signal is there but learned attention is slow on it. 3.0
  has far more training than G, so this doesn't rule it out. The scratch test in §6 decides.
- **F fails:** the design alone won't fix calls. 3.0 would also need a stronger teacher,
  such as playing out each legal call on the same deal and training on the comparison. 2.1's
  search labels plays only.

## 3. The network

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

| Step | Time | Go on if |
|---|---|---|
| 1. Finish tests F and G | Tonight | §2 |
| 2. Prototype and scratch test (§6) | The training runs take minutes | 3.0 learns the call clearly faster than 2.0's network |
| 3. Build, review, small end-to-end run | – | All tests pass; search slowdown accepted |
| 4. Bootstrap, then stop | About 9 h | §7 |
| 5. Oracle and league | About 6 days | 2.0's gates, plus the call reads each generation |
| 6. Policy iteration, 2.1's recipe | 1 day, then 3.5–4 days per iteration | 2.1 §4 |

## 6. Testing before a bootstrap

**The scratch test: two untrained networks, 2.0's and 3.0's, given the same call hands with
the right answers.** Train each whole network on hands with a lone low card and a lone 10 or
King, and read new hands every few steps.

- **It answers:** can the design represent the call, and how much faster does it learn it?
- **It doesn't answer:** whether game results teach it. F and G cover that.
- **It needs only the network code**, so a design that fails costs an afternoon.
- **It can't judge §3.2**, because keeping the called card only matters after the call.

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

The table for every model so far goes here when its first full run finishes.

## 9. Decisions

Settled by the operator on 2026-12-26:

1. **The called card stays a token after the call, and its embedding leaves the context
   token's input** (§3.2).
2. **Entropy averaging is not changed.** The operator asked for the history to be checked
   first and for a change only if there was no good reason behind it. There was (§4).
3. **The bootstrap bar is 55%** (§7).

Open:

4. **Whether to go ahead**, after tests F and G and the scratch test.
5. **What happens to 2.1.** It stays paused with 2,000 of its 7,000 games saved. If 3.0 goes
   ahead, 2.1 θ₁ is its last network and a reference for 3.0.

## Log

- **2026-12-26:** The operator approved building the network (§3) and the scratch test (§6)
  on a branch, once the entropy question was settled. It was: no change (§4).
- **2026-12-26:** Draft written. 2.1 paused at 14:08 for the call tests. The operator leans
  toward a full restart named 3.0 once the architecture is settled, and prefers a simple,
  general design to add-ons and game-specific rules.
