# Sheepshead AI 2.2: Search Teaches the Call (December 2026)

**Status (2026-12-27): built on branch `call-labels`, not merged and not launched.** 2.1 is
paused in iteration 2's first corpus. **As planned, 2.2 does not teach which suit to call:** the
test in §4.1 missed its bar (SB §7.10).

**Update (2026-12-27, night): the operator chose a run from scratch instead,** 3.0, with a network
that cannot see suit names ([3.0 plan](Sheepshead_3.0_Plan_202612.md), §14). It uses 2.2's policy
iteration without the random suit names and name-free targets (§14.2 there). `main` now runs 3.0;
2.2 as described here is on the branch `call-labels`.

**2.2 is 2.1 with changes to how policy iteration learns bidding.** Everything up to θ₀, the
network and the training of plays are 2.1's unless listed in §2. The operator named it 2.2 on
2026-12-26. 3.0 stays the name for a run from scratch.

Two notebooks hold the detail:

- [`Suit_Bias_202612.md`](Suit_Bias_202612.md) ("SB §n"): the problem and all the evidence.
- [`Sheepshead_2.1_Plan_202612.md`](Sheepshead_2.1_Plan_202612.md) ("2.1 §n"): the recipe 2.2
  starts from, and the blunder table through policy iteration (2.1 §10.1).

"Score" is game score, never card points. ± is one standard error.

## 1. Why

**Every model picks the suit to call by its name, not by what the picker holds.** With a lone 7, 8
or 9 in one suit and a lone 10 or King in another, calling the low card's suit is better. Every
model does it about half the time (SB §1–§3). PPO's signal is too noisy to teach it. Search prefers
the low suit on these hands, and in 2.1 nothing it learns there reaches the network, because 2.1
searches only plays.

## 2. What changes

| | 2.1 | 2.2 | Why |
|---|---|---|---|
| Partner choice: called suit, jack of diamonds, or alone | PPO | **Search, on every one with a choice** | SB §7.1–§7.4; §3 below for the jack of diamonds |
| Bidding phase trains | Pick, partner choice, bury | **Pick and bury only** | §3 |
| Search targets measured from | The policy's average option | **The best option**, difference capped at 16 | With the old rule the two best calls both hit the cap in 40% of these hands and tied |
| Starting point of a call's target | – | **The player's policy averaged over the six suit names** | §3.1 |
| Fail suits of a saved game | As dealt | **Renamed at random every time it is drawn** | SB §7.6–§7.9 |

**Kept simple, by decision (operator, 2026-12-26 unless noted):**

- The network is unchanged, and there is no auxiliary head.
- **Searched calls are averaged in with plays in the loss** (2026-12-27). Their own average would have
  each call pull on the shared network 20 to 40 times as hard as a play.
- There is no separate phase for calls. Two or three iterations to catch up is acceptable.
- One random naming per draw, not all six. All six would add about 7 hours to an update, and a game
  drawn about 20 times sees 5.8 of them anyway.

## 3. One teacher for each decision (operator, 2026-12-27)

| Decision | Teacher |
|---|---|
| Plays | Search |
| Partner choice, both kinds of game | Search |
| Pick, bury | PPO, in the bidding phase |

- **The bidding phase would have worked against the search.** It exists to improve what search does
  not teach, and freezes the rest so the two never train the same weights. As first built, 2.2 still
  trained the partner choice there. In 2.1 the main called-suit weights moved by 56% in that phase,
  and hearts over clubs went from 0% to 97%.
- **The jack-of-diamonds choice goes to search because it shares weights.** The same output scores
  going alone in both kinds of game, so PPO cannot train one and leave the other. Search's choice
  there was worth +0.035 ± 0.016 a decision on θ₀ and +0.009 ± 0.012 on 2.1 θ₁, so it should do no
  harm.
- **Pick and bury stay with PPO.** Search adds nothing on picks and chooses worse buries
  (−0.2 to −0.4 a decision, SB §7.5).
- **What it gives up.** 2.1's bidding phase gained +2.6 ± 0.5 per 100 deals, nearly all in
  called-ace games, while going alone fell from about 19% to 10%. Search now has to teach that.

### 3.1 Changes from the review (2026-12-27)

A second session reviewed the plan and the branch.

- **Call targets kept the player's favorite suit.** A target starts from the player's policy and is
  tilted by search. θ₀ puts a median 99.6% of each pair of calls on its favorite, enough to outweigh
  small differences in search's scores. Starting from the policy averaged over the six suit names
  fixes this for searched calls. Plays lean on names far less and keep the act-time policy. On
  iteration 1's games, θ₀'s calls:

  | | As dealt | Averaged over names |
  |---|---|---|
  | Pairs of calls where the target disagrees with search | 29.6% | **1.5%** |
  | Lone low card against a lone 10 or King (521 hands): share the target gives the low suit | 59.0 ± 1.9% | **66.6 ± 1.6%** |
  | Low suit on top in the target (search's scores: 69%) | 59% | **69%** |

- **The stop rule did not see calls.** It reads the head-to-head that takes only plays from the
  candidate. It now takes plays and the partner choice, and the drift guard watches pick and bury
  alone (`searched_only` and `pick_bury_only` in the certification file).
- **The suit is read after every update.** The check reports the score missed in choosing the suit,
  given that a call is made, which going alone less cannot improve.

## 4. What is shown and what is not

One update in the real trainer from θ₀, against 2.1's own first update (SB §7.9). It ran before §3's
changes.

| Question | Answer so far |
|---|---|
| Does relabeling hurt plays? | No measurable cost: −0.2 ± 0.3 per 100 deals, battery total 4.54 against 4.65 |
| Do searched calls hurt plays? | With their own average, −0.6 ± 0.3; averaged in with plays, −0.0 ± 0.3. One run each |
| Does it remove the suit favorites? | Mostly. Names move 1.6% of a call's probability, down from 23% |
| Do searched calls gain score? | **+1.9 ± 0.4 per 100 deals** averaged in with plays, all from going alone less |
| Is that gain new? | **Unclear.** 2.1's bidding phase taught much the same thing |
| Does the network learn which suit to call? | **Not shown.** Still 50% after one update |
| Can calls learn the suit without their own average? | **Open.** The simulation said no, but its steps were unlike the trainer's. The test below settles it |
| Does the call survive the bidding phase? | By construction: its weights and everything feeding them are frozen there |

**The evidence that the suit choice will be learned is indirect.** The same network learned it from
search's labels in separate training (SB §7.3), and in a simulation it began to move at the third
to fifth update (SB §7.8), with calls averaged on their own. That simulation took far fewer and
larger steps than a real update.

### 4.1 The test before a launch (2026-12-27: missed)

**Result: 48.7 ± 0.3% after the fourth later update, against a bar of 58%.** Full read in SB §7.10.

First 2.2's own iteration 1 training from θ₀ (§5), about an hour. Then four updates of real length, each
on 7,000 new games where **only the partner choices are searched**. Play lessons come from iteration 1's
saved games. About 8 hours, nearly all of it training.

- **Calls keep the share of the loss they would really have.** With no new searched plays, calls would
  grow from about 5% of the searched decisions to several times that, which would flatter the test.
  Their weight is cut to match.
- **What it cannot show:** the effect of fresh play lessons, and how plays fare in a real iteration.
- **The rule, set beforehand:** on held-out hands with a lone low card and a lone 10 or King, the low
  suit is the top choice in at least 58% after the fourth update, and rising.
- **The hands:** 1,902 of them, from deals this test never trains on, each read under all six suit
  names. The standard error is under half a point. θ₀ starts at 47.5%, and the search itself prefers
  the low suit in 68.5%.
- **If it misses:** give calls more weight, but far less than their own average did, and test again.

## 5. Starting it

- **From θ₀, as 2.1 did,** for a clean comparison (operator, 2026-12-27).
- **Iteration 1 is trained again, not searched again.** It uses 2.1's own 7,000 games, whose 6,312
  partner choices were searched afterwards with θ₀. Training, certification, the bidding phase and the
  panels took about 7 hours in 2.1.
- **The comparison is like for like:** the same games, the same training seed and the same 700 games
  held out.
- **What it gives up:** 2.1's bidding phase and its +2.6 per 100 deals. Search has to teach that now.
- **2.1's policy iteration is archived whole** in `pi_archive_2.1/`, its 2,000 games of iteration 2
  included, as 2.0's was. Adapted from 2.1's restart script (last in the repo at `1f0221c1`), kept as
  scratch in the `call-labels` worktree beside the searched games: `runs/call_labels/`
  `restart_policy_iteration_2_2.py` and `iter1_partner/`.
- **Rehearsed on a clone of the run (2026-12-27),** with every stage's launch blocked. The archive holds
  every file, and a relaunch by run name goes straight to building iteration 1's targets.
- **2.2 runs from a worktree of its own** at the merged commit, as 2.1 did.

**Before launch, each needing the operator's word:** the merge into main, the tag `pipeline-2.1` at
2.1's code (`efdb9a93`), and the launch.

**To read as it runs:**

- **2.2 θ₁ against 2.1 θ₁, head to head:** the first comparison of the two recipes.
- The blunder battery on every θₖ, added to 2.1 §10.1.
- The first iteration's battery and head-to-head both before and after the bidding phase. The call
  should not change.
- The called-suit read after every update (§3.1).
- How often it goes alone: PPO no longer corrects it. 2.1 θ₁ is at about 10%.
- How much buries depend on suit names after each bidding phase, which still trains them.
- **If the low card's suit is still called about half the time after iteration 3, stop and rethink**
  (proposed).

## Log

- **2026-12-26.** 2.1 paused. The operator names 2.2 and settles §2's decisions.
- **2026-12-27.** The four changes built and tested for one update (SB §7.9). The operator approves
  §3; the partner choice leaves the bidding phase.
- **2026-12-27.** Reviewed by a second session (§3.1). The operator decides that calls are averaged in
  with plays, and that 2.2 starts from θ₀.
- **2026-12-27.** The operator confirms the start from θ₀ and has §4.1's test run before any launch.
- **2026-12-27.** §4.1's test missed its bar.
