# Sheepshead AI 2.1: Policy Iteration Restarted (December 2026)

**Status (2026-12-24): code written and reviewed on branch `pi-rolling`; not
merged, not launched.** The rehearsal picked 20 passes
per new game (§6). The pre-launch checks in §9 are still to run. The operator launches.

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
| Search's hidden worlds | Weighted by bids and plays; the policy picks the bury (2.0 §5, BB §8–§9) | Same |
| Policy iteration | Four iterations finished, fifth paused | **New, from θ₀** |

The search's more realistic worlds arrived on 2026-12-04, before 2.0's first
iteration, so they are part of both and explain no difference between them. A world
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

C1 is the prototype of 2.1's first update, which trains again on nearly the same corpus
(§8). Its gain over θ₀ is about +4.0 per 100 deals, inferred by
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

**What it can't show.** Another policy played those games, they were searched with 3
replicates, and old bidding rows are dropped. It tests the training mechanics only.

**The called trick may rise again.** Iterations 2 and 3's targets are no worse than
C1's where the called trick matters most (throwing off 4.5% and 2.4% of the time with
a defender still to play, against 4.5%). Their targets for the neighboring case are
higher: 19.3% and 17.0% against 12.6% when a teammate is winning untrumped. The likely
cause is the interference in §2, which could appear in the real run too.

## 7. Engineering changes

All on `pi-rolling`, from `main` at `67cdb52a`.

| Area | What changed | Commits |
|---|---|---|
| Rules | Card-held call fix, King calls, search dealing, web wording | `b4ab7074`–`97d7fc14` |
| Training | Q term, replay, cosine, one-replicate labels, window draws | `8c08f357`–`4b5178d8` |
| Search speed | Repeated encoder calls shared, hands in deck order, merged observations; a tool to re-search a stored corpus | `6c379fbb`–`d64de9b8` |
| Orchestrator | Updates, own deals, window, checked resume, per-update reads, status and report | `701e3264`–`5edcf4e8`, `f8e77f66` |
| Restart | Script to re-search, archive and adopt; resumable | `529aed74`, `440caee8`, `d5e504e1` |
| Bidding retention | Refreshed targets | `8df2bea4` |

- **Search speed.** Many imagined worlds give a seat the same hand, so the network was
  repeating identical work. Sharing it cut CPU time by 28% on a three-game test, to be
  timed properly before launch. Re-searching 930 stored decisions changed 5, all from
  rounding at a threshold.
- **Resume.** Every step records the data and settings it was built from. A finished
  update keeps the settings it ran with; an unfinished one must match the config. The
  number of games per update, updates per iteration and corpus seed are fixed once the
  first update finishes.
- **The training port is exact so far:** two epochs on part of C1's data give
  byte-identical checkpoints. The full 10-epoch check is in §9.

## 8. How 2.1 starts

2.1 stays in the run directory `202611_recall_v2`, beside the league it continues.

1. **Archive 2.0's policy iteration** in that directory, with its logs, panel files,
   state and config. Links from earlier experiments are repointed. Nothing is deleted.
2. **Adopt C1's corpus as update 1.** It is what this recipe would search first: the
   same θ₀, seed, deals, 7,000 games and 1 replicate. A fresh run would draw different
   plays from the same probabilities, because three more actions shift the random
   draws. The adoption record says so.
3. **Re-search the 856 games the rule fix can affect.** In 838 the picker went alone,
   where some imagined worlds hold three aces. In 22 the picker held all three (4 are
   in both groups). Their stored plays are kept, because replaying them would bias the
   sample. The exception is 11 games where the picker also held a 10: those play on
   fresh from the call.
4. **Train from θ₀ again** with the finished code. 2.0's iteration 2–5 corpora are not
   used: policies this recipe would not have produced played them.

## 9. Before launch and before release

**Before launch**

- [x] Training dose set: 20 passes (§6)
- [x] Rehearsal's reference arm read (HR)
- [ ] Search timed on at least 48 games
- [ ] C1's 10-epoch training reproduced by the new code
- [ ] Peak memory and refresh time measured with a full window
- [ ] Small end-to-end run repeated with the bidding refresh
- [ ] The 856 games re-searched, then a clean dry run of the archive step
- [x] Recipe name, archive name and labels changed to 2.1 (§10)
- [ ] Operator approves the merge, the archive step and the launch

**Before release** (informative)

- **Temperatures.** Choose each head's sampling temperature on the final network. The
  current ones were tuned on 1.0.
- **Unfamiliar buries.** Search only imagines the policy's own style of bury. Check
  that 2.1's defending edge over 1.1 holds when the picker buries differently.

## 10. Comparing 2.1 with 2.0

**2.0's θ₁–θ₄ stay available as reference networks**, along with their corpora and
certifications. Each is `pi/iter<k>/bidding/final.pt` today and moves with the archive.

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
- **Panels.** 2.0's stored panel reads predate the rule fix. Before pairing them deal by
  deal with 2.1's, re-read 2.0's θ₀ and θ₄ with 2.1's code. If they differ, re-read
  every 2.0 checkpoint used.
- **Batteries.** Use the same node sets and prices for both. The called-trick set already
  leaves out positions where the picker called a held card.

**What a difference would mean.** The versions share θ₀ and the search's worlds, so a gap
comes from the policy iteration phase as a whole: loss, replicates, replay, schedule,
rhythm, bidding targets and the rule fix together. It can't credit any single one. The
arms in §3 are the evidence for each part.

**Labels.** The recipe name in the program config becomes `"2.1"`, and the archive is
named for 2.0. Reports and new rows in `panel_reference.csv` say which version they
belong to. The architecture name stays `perceiver-recall-v2`.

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
  reviewed. The rehearsal picks 20 passes per new game.
