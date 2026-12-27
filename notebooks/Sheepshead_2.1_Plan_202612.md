# Sheepshead AI 2.1: Policy Iteration Restarted (December 2026)

**Status (2026-12-27): paused on 2026-12-26 with iteration 1 finished** and 2,000 of
7,000 games saved for iteration 2's first update. The proposed way on is
[2.2](Sheepshead_2.2_Plan_202612.md). The run launched on 2026-12-25 at 08:06 (§8.1). Blunder reads for every iteration are in
§10.1.

**2.1 is 2.0 up to the league handoff, with a new policy iteration (ExIt) phase
from there.** Bootstrap, oracle pretraining, the league, the architecture and θ₀
are 2.0's. Policy iteration starts again from 2.0's θ₀, with a different training
recipe, a different rhythm and one rule fix. The operator named it 2.1 on
2026-12-24 because so much of that phase changed.

This notebook records what changed, why, what was tried and rejected, and how to
compare the two. Two others hold the detail:

- [`Sheepshead_2.0_Plan_202611.md`](Sheepshead_2.0_Plan_202611.md) ("2.0 §n"):
  everything up to the handoff, and the log of 2.0's four iterations.
- [`Blunder_Battery_202612.md`](Blunder_Battery_202612.md) ("BB §n"): the evidence.
  BB §12 is the investigation that led here.

**Units.** "Score per 100 deals" is game score, never card points. Head-to-head
results are ± one standard error. Lower is better for "score missed".

## 1. What is shared and what is new

| Stage | 2.0 | 2.1 |
|---|---|---|
| Architecture `perceiver-recall-v2` | Built for 2.0 (2.0 §1–§3) | Same; three King-call outputs added (§5) |
| Bootstrap, oracle, league | `202611_recall_v2`, generations 1–8 | Same run, not repeated |
| **θ₀** | `league/checkpoints/checkpoint_8000000.pt`, sha `6896031db3a80e89` | **The same file** |
| Search's hidden worlds | Weighted by bids and plays; the policy picks the bury (2.0 §5, BB §8–§9) | Same weighting; **hands dealt evenly** (§7.1) |
| Policy iteration | Four iterations finished, fifth paused | **New, from θ₀** |

The search's more realistic worlds arrived on 2026-12-04, before 2.0's first
iteration, so they are part of both and explain no difference between them. The even
dealing in §7.1 is new in 2.1. A world
is weighted by the full probability of each bid and call and by each play's
probability to the power 0.25, and the bury and under card are drawn from the
policy. In 1.0, bids and calls had full weight, plays only had to be legal, and the
bury was random.

**Names.** θ₀ belongs to both. After it, always write the version: "2.0 θ₃",
"2.1 θ₃". Within a 2.1 iteration, the policy after update *j* is "2.1 iteration
*k*, update *j*"; θₖ is what leaves the iteration, after its bidding phase.

## 2. Why 2.0's policy iteration was stopped

**2.0's iterations worked, with shrinking gains.** All reads are in 2.0's log.

| | θ₀ | θ₁ | θ₂ | θ₃ | θ₄ |
|---|---|---|---|---|---|
| Play-only gain, per 100 deals | – | +2.7 ± 0.3 | +1.6 ± 0.3 | +1.25 ± 0.27 | +0.27 ± 0.26 |
| PANEL-A | +0.284 | +0.318 | +0.325 | +0.346 | +0.353 |
| PANEL-B | +0.009 | +0.055 | +0.056 | +0.065 | +0.064 |
| Blunder battery, score missed per 100 deals | 5.91 | 5.17 | 4.55 | 4.03 | 3.81 |
| Called trick, score missed per 100 called-ace deals | **0.96** | 1.58 | 1.51 | 1.58 | 1.65 |

**The last row is why it stopped.** The operator saw 1.1 defenders throw a fail card
on the called suit's first trick instead of trumping it. On that trick only a
defender can trump, so throwing off hands the picker's side a 10 or 11 point card.
2.0's league checkpoint was already good at this. Iteration 1 made it worse, and
iterations 2–4 never repaired it. The operator would not release 2.0 with that
regression, and paused the run on 2026-12-19 in iteration 5's corpus.

**What the investigation found** (BB §12):

1. **The labels are right.** Search prefers trumping in these positions, and
   playing the hands out agrees (§12.12).
2. **The student generalizes the wrong thing.** In neighboring positions, where the
   defender is also void but a teammate is winning, throwing off is often right.
   There are many more of those rows. Cross-entropy spread their lesson onto the
   called trick, moving it away from its own targets (§12.12, §12.15).
3. **The called trick is a symptom.** The student recovers only a small share of
   the improvement its targets offer on new deals. Most of the shortfall is in which
   trump to play, not in throwing off (§12.20.5).
4. **Part of what looked like a result was noise.** 2.0's last training phase ran at
   a constant learning rate, so its reads swung from epoch to epoch and the final
   checkpoint was a draw from that swing (§12.19.7).

That makes it a training problem, not a labeling or network problem. The fixes that
worked are general: a loss that counts score, more varied examples and a learning
rate that settles.

## 3. The new recipe

| | 2.0 | 2.1 | Evidence |
|---|---|---|---|
| Loss on play | Cross-entropy to the search target | Cross-entropy **plus the expected-Q term** at weight 1 | BB §12.20.6–12 |
| Search per decision | 3 replicates | **1 replicate**, on more games | BB §12.20.14 |
| Data per training | The iteration's own corpus | **Rolling window**, up to 84,000 games | BB §12.20.3, §12.20.12 |
| What trains | Whole network for 6 epochs, then the pointer's bilinear term for 4 | **Whole network throughout** | BB §12.20.12–13 |
| Learning rate | 3e-5, then 1e-3, both constant | **1e-4 falling to zero** on one cosine per update | BB §12.20.12–13 |
| Rhythm | 8,000 games, then train | **Updates of 7,000 games**: one in iteration 1, four in each later one | §4 |
| Bidding retention | Weight 10, on the current corpus | Weight 10, on the **whole window with refreshed targets** | §4 |
| Unchanged | | Targets from search labels alone, η 0.014, 256 search iterations with 1024/512 on trick-0/1 leads, leasters searched, bidding phase, certification, stop rule | |

**Expected-Q term.** For each searched decision the loss adds
Σₐ π(a)·(Q_max − Q(a)) / η, the score the policy expects to give up against search's
best play. Cross-entropy treats a probability error the same whether the card costs
nothing or a whole point. This term puts whatever error is left where it costs least.
It isn't just a sharper target: training toward sharper targets without it made the
called trick worse (§12.20.7). Its gains hold up when the hands are played out
(§12.20.9). In the full training runs its clearest effects are on individual
mistakes; it added little head to head beyond replay (§12.20.11–12).

**One replicate.** At equal search cost, 7,000 games searched once beat 2,600 games
searched three times by **1.26 ± 0.22** per 100 deals (arms C1 and C3). The called
trick was better too: 1.36 against 1.54 at the last epoch. Noisier labels cost less
than the extra variety gains. C1 also took 2.7 times the training steps, so part of
the gain may be that, and there is one seed of each.

**Replay.** Every arm trained on three iterations' corpora gained 2.9 to 4.2 per 100
deals over 2.0's own iteration 1. Some of that may come from the later corpora having
better players behind them, not from replay itself. 1.0 and 2.0 used each corpus once.

**One cosine, whole network.** The swing between epochs disappeared, and two seeds of
the same recipe (W0) agreed within 0.3 per 100 deals head to head and 0.12 on the
called trick.

**The arms that settled it.** Head to head is against 2.0's own iteration 1 network
before its bidding phase (L0e10), which is +3.1 per 100 deals over θ₀. Values are
last epoch / average of epochs 7–10.

| Arm | What it tests | Head to head | Called trick |
|---|---|---|---|
| L0e10 | 2.0's iteration 1 as it ran | 0 | 1.58 |
| Q0 | Its corpus and recipe, plus the Q term | +0.37 / +0.47 | 2.03 / 1.30 |
| W0 | Q term, replay, one cosine; 3 replicates | +3.96 / +4.14 | 1.36 / 1.48 |
| W0, second seed | | +4.24 / +4.08 | 1.44 / 1.48 |
| C3 | 2,600 games at 3 replicates, no replay | −0.14 / −0.28 | 1.54 / 1.52 |
| **C1** | **7,000 games at 1 replicate, no replay** | **+0.90 / +0.95** | **1.36 / 1.19** |

C1 is the prototype of 2.1's first update, which searches fresh games
from the same θ₀ (§8). Its gain over θ₀ is about +4.0 per 100 deals, inferred by
adding the two results, not played directly.

**The bar the operator accepted (2026-12-24):** a clear head-to-head gain over θ₀,
and a called trick no worse than W0's 1.36–1.48. **This does not fully fix the called
trick.** θ₀'s 0.96 was the original bar, and no arm's final network reached it.

## 4. How an iteration runs now

An **iteration** is still what gets certified, has a bidding phase and feeds the stop
rule. Inside it are **updates**: search 7,000 games with the current policy, then
train on the window.

- **Iteration 1 is one update** from θ₀. **Later iterations are four updates**, each
  searched by the policy the previous update produced. Search therefore follows the
  improving policy four times as often per iteration.
- **The window holds the last 84,000 games** (12 updates, about three iterations).
  Batches draw evenly from it, with no extra weight on new games.
- **Training dose.** The first update makes 10 passes over its games. Later updates
  draw 20 games from the window per new game (§6). The learning rate falls to zero over those steps, and one checkpoint is kept.
- **Every update has its own deals.** The orchestrator refuses a repeated seed.
- **Holdout.** A tenth of the first update's games never train. They are the fixed
  positions used to track sharpening. Later updates hold nothing out.

**Why not fully online training?** Small updates with a rolling window get most of
the benefit of an online replay buffer (fresh data, old examples kept) while keeping
stages that can be stopped, checked and resumed on one machine.

**Bidding retention is refreshed at every update** (operator, 2026-12-24). Search
labels plays, not bids, so a retention loss holds pick, call and bury in place while
play trains.

- **History.** 1.0 raised its weight from 1 to 10 because play training was dragging
  bidding through the shared trunk. That halved the drift without stopping it, and
  the bidding phase repairs the rest.
- **The problem replay adds.** Old games store the bidding of the policy that played
  them. Training on that would pull bidding back to where it was before the latest
  bidding phase.
- **The fix.** Before each update, the window's older games get new bidding targets
  from the network the update starts from, in memory only. All of the window's
  bidding rows can then be used. An earlier design kept only games since the last
  bidding phase, which left few rows early in each iteration.
- **Its limit.** It slows drift within an update. Small shifts can still add up, so
  each update logs how far bidding has moved. Before this change, one training moved
  bidding from θ₀ by a mean KL of 0.0002–0.0006 (C1) and 0.0004–0.0079 (L0) per head.
- **Not tested by the rehearsal**, which drops old bidding rows. Its first real test
  is iteration 2.

**New reads after each update.** They inform and gate nothing.

- **Fresh-deal check.** Before training, the current policy and the one before it are
  scored on the new games' search values, overall and for the called trick. Neither
  has trained on those deals.
- **Sharpening.** The policy's entropy, its targets' entropy, and how far it has moved
  from the previous policy and θ₀. The Q term pushes past the target and each policy
  becomes the next starting point, so sharpening could build up. If entropy keeps
  falling below the targets' without head-to-head gains, the operator can lower the Q
  weight; settings can change between updates.

## 5. The rule fix: calling a card you hold

**The bug** (BB §12.9). A picker holding all three fail aces could call a 10 already
in their own hand, making a hidden solo hand. 1.0, 1.1 and 2.0 were all trained with
it.

**The rule now.** The picker can never call a card they hold after taking the blind.
In order: an ace; an ace with an under; with all three fail aces, a 10 they don't
hold; with all three 10s as well, a fail King they don't hold. Going alone is always
allowed.

- A called King works as a called 10 did: it takes the first trick led in its suit,
  even over the ace or 10, unless trumped. After that it ranks as a normal King.
- `CALL KC`, `CALL KS` and `CALL KH` are actions 111–113. Actions 1–110 keep their
  numbers.
- θ₀ has never trained on a King call. It scores them from its card embeddings. The
  hand is too rare to justify repeating the league.

## 6. Rehearsal: does it hold up over several updates?

C1 tested one replicate without replay, and W0 tested replay at three replicates.
Nothing had tested them together or trained several updates in a row. The rehearsal
starts from C1's network and adds 7,000 of 2.0 iteration 2's games, then 7,000 of
iteration 3's, at two training doses.

**Decision rule, set beforehand:** 20 passes wins only if H3b beats H3a by more than
two standard errors (paired over the same deals against C1) and its called trick is no
worse. Otherwise 10.

| Arm | From | Passes per new game | Head to head vs C1 | Called trick |
|---|---|---|---|---|
| C1 | θ₀ | 10 | 0 | 1.36 |
| H2a | C1 | 10 | +1.29 ± 0.19 | 1.51 |
| H2b | C1 | 20 | +1.97 ± 0.20 | 1.41 |
| H3a | H2a | about 10 | +2.03 ± 0.22 | 1.54 |
| **H3b** | H2b | about 20 | **+3.12 ± 0.23** | **1.44** |
| HR | θ₀, all three at once | 10 | +2.65 ± 0.22 | 1.40 |

**Result: 20 passes.** H3b beats H3a by 1.08 ± 0.16, paired, and its called trick is
better, so the rule is met. After one update the lead was 0.68 ± 0.14. One seed each.

- **Gains keep adding up.** The second update added 1.15 ± 0.17 at 20 passes and
  0.74 ± 0.17 at 10.
- **The called trick stays inside the accepted range** at 20 passes (1.36, 1.41, 1.44)
  and leaves it at 10 (1.54). It is still worse than θ₀'s 0.96.
- **More training helped the called trick without giving back its neighbors.** On C1's
  training rows, from H3a to H3b, throwing off with a defender still to play fell from
  6.6% to 5.8%, while the teammate-winning case went from 13.9% to 14.2%.
- **Bidding held.** On the games kept out of training, its KL from θ₀ was 0.0006 for H3b
  and 0.0007 for H3a.
- **One joint fit is a strong reference.** HR trained once from θ₀ on all three sets of
  games. H3b beats it by 0.47 ± 0.16, and it beats H3a by 0.62 ± 0.16, both paired.
  Total training differs: 30,464 optimizer steps for H3a, 32,480 for HR and 50,848 for
  H3b, counting C1's. At about equal training, three steps in a row did worse than one
  joint fit, and H3b's lead over HR comes with 1.57 times the training. So the lead
  can't be credited to training in sequence. The games were fixed in advance, so this
  doesn't test the reason for rolling updates: searching with a policy that improves.

**Standard battery** (200,000 deals, score missed per 100 deals, informative only):

| Family | θ₀ | C1 | H3a | H3b | HR |
|---|---|---|---|---|---|
| over_trump | 1.94 | 1.54 | 1.35 | 1.34 | 1.34 |
| schmear | 0.40 | 0.36 | 0.29 | 0.27 | 0.28 |
| speculative_schmear | 1.22 | 0.87 | 0.74 | 0.70 | 0.71 |
| over_take | 1.15 | 1.14 | 1.14 | 1.11 | 1.12 |
| trump_lead | 0.50 | 0.19 | 0.15 | 0.15 | 0.15 |
| called_suit_lead | 0.70 | 0.42 | 0.20 | 0.16 | 0.17 |

H3a, H3b and HR are level with each other here, so the battery doesn't show where H3b's
head-to-head lead comes from. One wrong play rose from C1 to H3b: throwing an ace or ten
into a trick the hidden partner is sure to win, 32.1% to 42.9% (θ₀ 32.5%). It comes up
0.32 times per 100 deals, and the schmear family as a whole still improved.

**What it can't show.** Another policy played those games, they were searched with 3
replicates, and old bidding rows are dropped. It tests the training mechanics only.

**The called trick may rise again.** Iterations 2 and 3's targets are no worse than
C1's where the called trick matters most (throwing off 4.5% and 2.4% of the time with
a defender still to play, against 4.5%). Their targets for the neighboring case are
higher: 19.3% and 17.0% against 12.6% when a teammate is winning untrumped. The likely
cause is the interference in §2, which could appear in the real run too.

## 7. Engineering changes

Built on `pi-rolling` from `main` at `67cdb52a`, and merged into local `main` as
`efdb9a93` on 2026-12-25.

| Area | What changed | Commits |
|---|---|---|
| Rules | Card-held call fix, King calls, search dealing, web wording | `b4ab7074`–`97d7fc14` |
| Training | Q term, replay, cosine, one-replicate labels, window draws | `8c08f357`–`4b5178d8` |
| Search speed | Repeated encoder calls shared, hands in deck order, merged observations; a tool to re-search a stored corpus | `6c379fbb`–`d64de9b8` |
| Orchestrator | Updates, own deals, window, checked resume, per-update reads, status and report | `701e3264`–`5edcf4e8`, `f8e77f66` |
| Restart | Script to re-search, archive and adopt; resumable | `529aed74`, `440caee8`, `d5e504e1` |
| Search dealing | Every consistent hand counted equally (§7.1) | `8c31ac01` |
| Bidding retention | Refreshed targets, in groups of 20,000 hands | `8df2bea4`, `4c297768` |

- **Search speed.** Many imagined worlds give a seat the same hand, so the network was
  repeating identical work. Sharing it cut CPU time by 28.6% and wall time by 29.6%,
  timed on 51 of C1's games (935 searches, 8 workers, nothing else running): 4,948 to
  3,531 CPU-seconds. Rows encoded fell 38% and encoder calls 36%. Peak memory rose by
  about 0.2 GB in the largest process, to 2.1 GB. Five of the 935 decisions changed, all
  from rounding at a threshold. At this rate an update's 7,000 games take 17 to 18 hours
  to search, down from 24 to 25.
- **Resume.** Every step records the data and settings it was built from. A finished
  update keeps the settings it ran with; an unfinished one must match the config. The
  number of games per update, updates per iteration and corpus seed are fixed once the
  first update finishes.
- **A full window fits in memory.** With 84,300 games, about what the run holds from
  update 12 on, memory peaks at 26 GB of 64. Loading takes 3 to 4 minutes and refreshing the
  bidding targets 30 seconds; training at 20 passes should take about 93 minutes.
  Refreshing everything in one batch had peaked at 39 GB. Grouping it changed 15 of
  435,296 targets, none by more than 1e-6.
- **The training port is exact:** the new code reproduces C1's full training run from
  θ₀, with byte-identical checkpoints after all 10 passes.

### 7.1 Search dealt some hands too often

Found on 2026-12-24 while checking the King rule. The fix is `8c31ac01`.

**The flaw.** Search should count every hand that fits the evidence equally before
weighing it by the bids and plays. The old dealer filled seats in a fixed order from one
shuffle and gave the hidden called card to each possible holder equally often. Once a
seat had shown a void, some hands came up too often. On 20 late-hand nodes listed in
full, the furthest any card's odds of being with a given seat were off was 0.05 to 0.42
per node (median about 0.12). In one, the called card's true odds were 0.55 / 0.30 /
0.15 and the dealer gave 0.35 / 0.35 / 0.31. The searches behind 1.0, 2.0 and C1
all dealt this way.

**The fix.** Each seat draws a random set of the cards it could hold, and each world's
weight is divided by the chance of those draws. On seven kinds of node, weighted deals
now match the full list within 0.011. Search takes 2–3% longer.

**Its effect on training targets** (300 nodes with a void shown, 8 searches each way,
clustered by game; the rule was fixed beforehand):

| Read | Result | Rule |
|---|---|---|
| Share of search's gain lost by the old dealing, weighted to the corpus's mix | 3.6% ± 4.3 (95%: −5 to 12) | Upper bound under 10%: not met |
| Called-trick throw-off target | +0.16 ± 0.17 points | Met |
| Throw-off target, neighbors nobody has trumped (not in the rule) | −1.5 ± 0.8 points, from 19.9 | – |
| Best card changed, 4 searches against 4 | 24.6%, against 25.8% from noise alone | – |

The effect is too uncertain to call small, not shown to be large. The neighbors' lower
target could ease the interference in §2, but that is about two standard errors in one of
several reads. Forty nodes with no void shown gave no measurable effect.

## 8. How 2.1 starts

2.1 stays in the run directory `202611_recall_v2`, beside the league it continues.

1. **Archive 2.0's policy iteration** in that directory, with its logs, panel files,
   state and config. Links from earlier experiments are repointed. Nothing is deleted.
2. **Search iteration 1 from scratch.** The run searches its own first 7,000 games from
   θ₀, like any other update. The seed is C1's, so the deals are the same, but the plays
   differ: the three King actions shift the random draws, while θ₀'s probabilities are
   unchanged.
3. **Train from θ₀** with the finished code. No 2.0 corpus is used.

**The first plan was to adopt C1's corpus,** with the 856 games the rule fix could affect
searched again. That was done and checked: the other 6,144 games stayed identical, and
the 11 games where the picker held a callable 10 were played on fresh from the call. The
operator chose a clean search instead once the dealing flaw was found (§7.1), at a cost
of about 18 hours. The re-searched corpus stays in
`runs/label_audit_202612/onerep/corpus_2.1`, unused. C1 remains the benchmark for 2.1's
first update.

### 8.1 Launch

- **When and where.** Launched 2026-12-25 at 08:06 from the worktree
  `sheepsheadai-2.1-run`, which has its own branch and Python environment. That
  environment must not be synced while the run is live. The worktree's `runs/` is the main
  clone's.
- **How.** The orchestrator runs detached, in its own session, so no terminal or
  assistant session has to stay open. A `caffeinate` tied to it keeps the machine awake
  on mains power. After a stop, the launch command in `docs/training.md` resumes it.
- **Archive.** 2.0's policy iteration is in `pi_archive_2.0/`. All 428 files kept their
  sizes and dates, 219 links were repointed and none is broken.
- **Configuration.** The orchestrator found no config change at launch and skipped the
  finished phases. Iteration 1's search command matches 2.0's, apart from 1 replicate
  instead of 3 and 7,000 games instead of 8,000 (seed 20260903).
- **First 200 games.** 18.2 decisions searched per game, 30% resolved and 0.1% failed.
  The earlier one-replicate corpus from θ₀ had 18.3, 31% and 0.2%. Search runs at about
  400 games an hour.

## 9. Before launch and before release

**Before launch**

- [x] Training dose set: 20 passes (§6)
- [x] Rehearsal's reference arm read (HR)
- [x] Search timed on 51 games: 28.6% less CPU (§7)
- [x] C1's 10-epoch training reproduced by the new code, byte for byte (§7)
- [x] Peak memory and refresh time measured with a full window (§7)
- [x] Small end-to-end run repeated with the bidding refresh and the dealing fix
- [x] Dealing flaw fixed, timed and its effect measured (§7.1)
- [x] 2.0's θ₀ and θ₄ replayed on the strength panels with 2.1's code: differences
  accepted by the operator (§9.1)
- [x] Full test suites pass on the merged code: 836 training and search tests and 354 app
  tests, plus golden outputs, web, lint and types
- [x] Clean dry run of the archive step from the run's own worktree
- [x] Recipe name, archive name and labels changed to 2.1 (§10)
- [x] Operator approves the merge, the archive step and the launch (2026-12-25), if both
  reviewing sessions agree at each step

### 9.1 Panel check

2.0's θ₀ and θ₄ were replayed on both panels with 2.1's code, 3,996 deals each.

| Network | Panel | Deals that differ | Mean change per 100 deals |
|---|---|---|---|
| θ₀ | A | 5 | −0.06 ± 0.07 |
| θ₀ | B | 4 | +0.05 ± 0.06 |
| θ₄ | A | 5 | −0.07 ± 0.03 |
| θ₄ | B | 3 | −0.05 ± 0.03 |

Every changed deal comes from the held-card fix (`9b6f34e3`): the old rules let the
picker call a card they held.

The rule set beforehand allowed differences under two standard errors, and only from King
calls. The result missed on both counts: the cause was the other half of the rule fix,
and θ₄ on PANEL-A moved by 2.1 standard errors. The operator accepted it, because the
largest shift is far below the roughly 1 per 100 deals of uncertainty in such
comparisons. 2.0's stored panel reads are used as they are.

### 9.2 Before release

These are informative, not gates.

- **Temperatures.** Choose each head's sampling temperature on the final network. The
  current ones were tuned on 1.0.
- **Unfamiliar buries.** Search only imagines the policy's own style of bury. Check
  that 2.1's defending edge over 1.1 holds when the picker buries differently.

### 9.3 Possible extensions: is it overfitting to its own play?

Recorded 2026-12-25. Nothing here is scheduled, and the live run does not change.

**The concern.** In this phase every seat of the search games plays the current policy,
and search assumes the hidden players think like it. The league had varied opponents.

**Evidence so far**

- 1.1, trained in a similar way, has done well against people.
- 2.0's gains carried over to the fixed panels: about +6 per 100 deals from θ₀ to θ₄,
  against about +9 from adding up the head-to-heads between successive networks. The
  panels are all relatives of our own models.
- 1.1's offense does not rely on its own copies defending, within about 9 per 100 deals
  ([`Human_Pair_Defense_202611.md`](Human_Pair_Defense_202611.md) §5).
- 1.0's exploitability audit found nothing, but the same audit also missed weaknesses in
  a much weaker league checkpoint, so it says little.

**Possible validations**

1. **Every iteration:** compare the head-to-head gain with the panel gain. Head-to-head
   rising over two iterations while the panels stay flat would be the warning sign.
2. **After iteration 2:** repeat the swap test (`crossplay_offense`) on the new network,
   with 1.1 added as an outside defender. About 2 hours on one core.
3. **Before release:** train a stronger attacker against the frozen network, using search
   as in ISMCTS-BR (Timbers et al., arXiv 2004.09677). It must first find the weaknesses
   of a network known to be weak.

**Possible extension, if one of these fails.** Seat 1.0, 1.1 and league networks in some
of the search games, and let search imagine opponents like them. This needs new code and
a recipe change, so it is the operator's decision.

## 10. Comparing 2.1 with 2.0

**2.0's θ₁–θ₄ stay available as reference networks**, along with their corpora and
certifications. Each is `pi_archive_2.0/pi/iter<k>/bidding/final.pt` in the run directory.

**Compare by search spent, not iteration number.** A one-replicate game costs 0.372 of
a three-replicate game, so in units of 2.0's games:

| Search spent through | 2.0 | 2.1 |
|---|---|---|
| θ₁ | 8,000 | 2,600 |
| θ₂ | 16,000 | 13,000 |
| θ₃ | 24,000 | 23,400 |
| θ₄ | 32,000 | 33,900 |

2.1 θ₁ has about a third of 2.0 θ₁'s search behind it. The two are about level from θ₃.
This leaves out training time and the search speedup.

**Which reads can be compared**

- **Head to head** is the best test: play 2.1 θₖ against 2.0 θₖ, and against 2.0 θ₄, on
  the same deals.
- **Each version's certification gains** are against its own previous policy. They show
  whether an iteration helped, not which version is ahead.
- **Panels.** 2.0's stored panel reads predate the rule fix but can be paired deal by
  deal with 2.1's. Replaying θ₀ and θ₄ changed 3 to 5 deals in 3,996, and none of the
  mean changes exceeded 0.07 per 100 deals (§9.1).
- **Batteries.** Use the same node sets and prices for both, without the deals the rule
  fix makes illegal (§10.1).

**What a difference would mean.** The versions share θ₀ and the search's worlds, so a gap
comes from the policy iteration phase as a whole: loss, replicates, replay, schedule,
rhythm, bidding targets and the rule fix together. It can't credit any single one. The
arms in §3 are the evidence for each part.

**Labels.** The recipe name in the program config is `"2.1"`, and the archive is
named for 2.0. Reports and new rows in `panel_reference.csv` say which version they
belong to. The architecture name stays `perceiver-recall-v2`.

### 10.1 Blunder reads through policy iteration

Read after every iteration, on the network that leaves it (after its bidding phase).
2.1's columns are added as its iterations finish.

**Score missed** (lower is better), per 100 deals; the called-trick rows are per 100
called-ace deals:

| Family | θ₀ | 2.0 θ₁ | 2.0 θ₂ | 2.0 θ₃ | 2.0 θ₄ | 2.1 θ₁ |
|---|---|---|---|---|---|---|
| over_trump | 1.93 | 1.63 | 1.50 | 1.36 | 1.31 | 1.59 |
| schmear | 0.39 | 0.35 | 0.34 | 0.31 | 0.29 | 0.36 |
| speculative_schmear | 1.22 | 1.17 | 0.99 | 0.88 | 0.77 | 0.82 |
| over_take | 1.17 | 1.15 | 1.14 | 1.13 | 1.13 | 1.21 |
| trump_lead | 0.50 | 0.35 | 0.22 | 0.15 | 0.13 | 0.22 |
| called_suit_lead | 0.69 | 0.54 | 0.33 | 0.20 | 0.15 | 0.44 |
| **Standard total** | **5.89** | **5.19** | **4.53** | **4.04** | **3.79** | **4.65** |
| **called_trick_fail** | **0.96** | **1.58** | **1.51** | **1.58** | **1.65** | **1.28** |
| called_trick_point_fail | 0.22 | 0.57 | 0.67 | 0.67 | 0.61 | 0.44 |

**Deployed probability of the named play**, % (play temperature 0.5, band 1.0). It should
fall in a wrong cell and hold in a control cell. Recorded cells are not judged.

| Family | Cell | Kind | Decisions | θ₀ | 2.0 θ₁ | 2.0 θ₂ | 2.0 θ₃ | 2.0 θ₄ | 2.1 θ₁ |
|---|---|---|---|---|---|---|---|---|---|
| over_trump | defender_winning | wrong | 1,634 | 51.7 | 39.8 | 37.0 | 31.9 | 32.2 | 38.1 |
| over_trump | picker_winning_rich | control | 2,428 | 94.4 | 95.2 | 95.7 | 96.2 | 96.7 | 95.5 |
| over_trump | picker_winning_cheap | recorded | 1,813 | 74.4 | 74.6 | 76.8 | 76.9 | 78.5 | 73.9 |
| over_trump | defender_winning_point_trump | recorded | 39 | 90.8 | 86.4 | 88.9 | 87.2 | 81.0 | 88.2 |
| over_trump | defender_winning_trump_only | recorded | 142 | 64.0 | 59.4 | 58.9 | 57.9 | 57.5 | 55.0 |
| schmear | partner_wins | wrong | 151 | 32.1 | 33.3 | 38.5 | 35.5 | 35.0 | 30.4 |
| schmear | defenders_winning | control | 63 | 70.1 | 76.0 | 78.9 | 81.3 | 80.9 | 77.2 |
| schmear | defender_to_act | recorded | 754 | 40.2 | 42.6 | 47.5 | 44.6 | 43.7 | 39.8 |
| schmear | visible_loss | recorded | 10,936 | 8.2 | 7.1 | 6.9 | 6.3 | 5.8 | 7.7 |
| speculative_schmear | beater_behind | recorded | 15,625 | 55.8 | 55.8 | 59.2 | 61.1 | 62.4 | 62.3 |
| speculative_schmear | no_beater_behind | recorded | 12,283 | 33.8 | 32.6 | 34.9 | 35.7 | 35.4 | 36.9 |
| over_take | early_safe_queen | wrong | 595 | 28.2 | 27.8 | 29.6 | 28.6 | 29.5 | 33.1 |
| over_take | late_safe | control | 267 | 96.3 | 95.0 | 93.9 | 90.4 | 90.3 | 94.7 |
| over_take | late_safe_queen | recorded | 195 | 89.4 | 86.4 | 85.8 | 79.1 | 83.1 | 90.7 |
| over_take | early_safe_low | recorded | 56 | 98.0 | 96.8 | 96.0 | 94.8 | 94.7 | 98.0 |
| over_take | unsafe | recorded | 3,478 | 42.0 | 45.1 | 45.3 | 54.6 | 56.3 | 47.9 |
| over_take | partner_revealed | recorded | 3,292 | 60.3 | 62.0 | 64.6 | 66.6 | 67.5 | 63.4 |
| trump_lead | defender_first_lead | wrong | 23,971 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| trump_lead | partner_early_lead | control | 23,173 | 95.7 | 97.0 | 98.1 | 98.7 | 98.9 | 98.1 |
| called_suit_lead | defender_first_lead | recorded | 7,020 | 77.8 | 82.5 | 89.3 | 93.4 | 95.0 | 85.7 |
| called_trick_fail | last_defender | wrong | 15,623 | 1.6 | 2.9 | 2.8 | 3.0 | 3.1 | 2.3 |
| called_trick_fail | defender_behind | wrong | 22,493 | 2.6 | 4.1 | 3.8 | 4.0 | 4.2 | 3.3 |
| called_trick_point_fail | last_defender | wrong | 9,948 | 0.5 | 1.5 | 1.8 | 1.6 | 1.5 | 1.1 |
| called_trick_point_fail | defender_behind | wrong | 14,268 | 0.9 | 2.2 | 2.5 | 2.7 | 2.4 | 1.7 |

- **2.1 θ₁ on the called trick:** 0.32 ± 0.02 worse than θ₀, about half of 2.0 θ₁'s rise,
  and inside the accepted range (§3).
- **2.1 θ₁ on the standard battery:** better than θ₀ and 2.0 θ₁ in total. Its lead over
  2.0 θ₁ is mostly speculative schmears. Over-taking is the one family slightly worse
  than θ₀, with the early safe queen up from 28.2% to 33.1%.

**How it is read.** The rule fix (§5) makes 47 of the called-trick set's 37,976 deals
illegal to replay, and 53 of the standard set's 167,978: the picker called a 10♠ it held.
They are dropped for every network. The called-trick rows use all the rest (62,332
decisions). The standard rows use every fourth deal (107,915 decisions), which gives the
saved full-set totals to within 0.02. Prices come from the full sets. θ₀ replayed with
2.1's code matches its saved read exactly on 1,945 called-trick decisions.

Node sets, reads and scripts are in `runs/blunder_battery_202612/v21_pi/`. To add a
network, `read` it on both node sets there as `called_v21t<k>.json` and
`std_v21t<k>.json`, then run `table.py`.

## 11. Tried and not adopted

| Idea | Outcome | Where |
|---|---|---|
| 1.0's blended targets | No measurable effect on 2.0's corpus | BB §12.10 |
| Weighting called-trick rows ×4 | Fixed it by bending the neighbors; names one case | BB §12.13 |
| Trick-contents auxiliary head | The network learned the distinction, but play didn't improve | BB §12.16–17 |
| Weighting rows by stakes or by score missed | Missed the bar or gamed the metric | BB §12.19.1, §12.20.2 |
| Play-only branch or adapter | No change on the called trick | BB §12.19.6 |
| Interpolating toward θ₀ | Linear trade between strength and the called trick | BB §12.19.4 |
| A separate Q head for plays | No gain | BB §12.20.4 |
| Lower η (sharper targets) | Worse called trick | BB §12.20.7 |
| Reverse KL | Weaker overall than cross-entropy plus the Q term | BB §12.20.6 |
| Averaging the last epochs | Helped C1's called trick, not W0's; little effect head to head | BB §12.20.13–14 |
| Caching network calls between search batches | 1–3% faster for up to 2.9 GB per worker | – |

No fix that names a specific situation went into the recipe (operator). The called-trick
classifier in the code is used only for reporting.

## Log

- **2026-12-19.** 2.0 paused in iteration 5's corpus after the called-trick regression
  was found.
- **2026-12-22/23.** W0 and its second seed settle the loss, replay and schedule.
- **2026-12-24.** C1 beats C3, settling one replicate. The operator accepts the working
  bar, approves the rolling-window plan, the King rule and refreshed bidding targets, and
  names the restart 2.1. Orchestrator, restart script and bidding refresh built and
  reviewed. The rehearsal picks 20 passes per new game. The dealing flaw is found.
- **2026-12-25.** The dealing fix goes in. The operator chooses to search iteration 1
  from scratch and approves the merge and restart. The merged code passes every suite, and
  the operator accepts the panel check (§9.1). 2.0's policy iteration is archived and 2.1
  launches at 08:06.
- **2026-12-26.** Iteration 1 finishes at 08:47. Play-only gain +4.3 ± 0.4 per 100 deals,
  bidding phase +2.6 ± 0.5, PANEL-A +0.320, PANEL-B +0.040. The blunder batteries are read
  on θ₁, and the operator asks for them after every iteration (§10.1).
