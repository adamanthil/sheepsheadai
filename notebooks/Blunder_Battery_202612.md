# The Blunder Battery and What It Found — December 2026

**Status (2026-12-04): validation complete. The battery is built and stays
an informative read (operator, 2026-12-04: no gate, no automatic
extension). The instrument repeats, and no cell's label changes sign
when the hands are played out under three different continuations. It
found two places where the 1.0 search teacher taught the wrong thing: the
picker over-taking its partner's led queen (traced to the search's world
sampling, which ignores what plays say about who the partner is), and
defenders becoming too reluctant to throw points on a trick a teammate
behind may take (family F, traced to the random bury the search deals the
picker). Weighting the search's worlds by the plays corrects the first
(§8.4) and is set in the 2.0 program config. Letting the policy choose the
bury closes three quarters of the second (§9) and is set there too
(operator, 2026-12-04). Both reach the live run when its generation 6 ends.**

**Update (2026-12-19): §12 adds defenders failing off the untrumped called
trick. 2.0's first policy iteration taught it by generalisation from other
void follows, not from these positions' labels. Read on 1.0's corpora,
restoring 1.0's blend would undo about a fifth of it; distilled again from
2.0's own corpus, the blend does nothing measurable (§12.10). The search's labels are right
(§12.12); the student cannot tell these rows from their neighbours, and
weighting them ×4 fixes the called trick only by bending the neighbours
(§12.13). A probe of the trunk finds it confuses the called trick with
those neighbours, and the errors sit where it does (§12.15). A
trick-contents aux head (§12.16) makes the trunk separate them, but the
policy plays no better (§12.17): the loss does not know the decision is
expensive. §12.18 lays out the two mechanisms left (a weak signal in the
whole-network phase, a restricted readout in the pointer phase), the tests
that tell them apart, and the fix for each. §12.19 records them: neither
stakes weighting, nor a schedule change, nor interpolating toward θ₀ meets
the bar. The replica is the real code path step for step. Its apparent
5× lag was snapshot noise: at the head rate, every void follow's fail-off
rate swings together from epoch to epoch. Measured as the gap between the
called trick and its neighbour, the distillation separates them better
than θ₀ does, but not enough to offset raising the fail-off rate
everywhere. Play shares its adapter with the bidding heads, so a
play-owned branch is built and being tested by graft. §12.20 reads every
arm by held-out score missed on iteration 4's states. Replay of earlier
corpora is the only lever that improves held-out play; regret weighting
and a play Q head lower the gap only by gaming it. The distillation's
target is not the limit: it saves about 60% of the prior's score missed,
and students recover about an eighth of that on new states, mostly in
which trump they play. Cross-entropy places the error it leaves by
probability; adding an expected-Q term places it by score, and in the
replica that reverses the called trick's regression held out at equal
sharpness (§12.20.6). It is not a sharper target in disguise: CE toward
the term's own optimum, or toward targets at a lower η, worsens the called
trick (§12.20.7). Real distillations with it are queued.**

**Update (2026-12-24): §12.20.9–14 give those results, and the recipe they settled is
2.1's policy iteration: [`Sheepshead_2.1_Plan_202612.md`](Sheepshead_2.1_Plan_202612.md).**

A match score cannot see corner-case mistakes: each moves the
score by a few thousandths per deal, below what a head-to-head read resolves.
The battery reads how often a policy makes a few named mistakes on a
frozen set of decisions, so checkpoints compare state for state.

**Score** here is the game score a seat wins or loses in a hand, never card
points. "Score per 100 deals" adds up the seats making the decisions.

Code: `sheepshead/eval/blunder_battery/`. Nothing runs it automatically. To
compare a new checkpoint, `read` it and `report` it beside saved reads, with
`nodes_theta6_100k.jsonl` and `value100k_theta6.json` from the run directory.
Commands:

    python -m sheepshead.eval.blunder_battery build  --driver CKPT --deals N --out NODES
    python -m sheepshead.eval.blunder_battery read   --nodes NODES --probe CKPT --out READ
    python -m sheepshead.eval.blunder_battery report --nodes NODES --value VALUE LABEL=READ ...
    python -m sheepshead.eval.blunder_battery value  --nodes NODES --continuation CKPT --out VALUE
    python -m sheepshead.eval.blunder_battery value-report --nodes NODES VALUE [--by DETAIL]

Run directory: `runs/blunder_battery_202612/` in the main clone
(git-ignored). `nodes_theta6_100k.jsonl` is the main node set; reads are
`read100k_*.json`, played-out values `value100k_*.json`, and
`report100k_all.txt` holds every model's read. One-off scripts are in
its `analysis/` folder and are not committed: `search_read.py`,
`pool_probe.py`, `pool_weights.py`, `points_read.py`, `gamble_read.py`, `value_strata.py`,
`search_vs_arms.py`, `gamble_search_split.py`, `instrument_checks.py`.

Models: θ₀ is the 1.0 run's league checkpoint (8M), θ₁–θ₅ its policy
iterations, θ₆ the 1.0 release. 1.1 has the same play heads as θ₆. "30M"
is `pfsp-swish-30m`. "v2 league" and "v2 release" are the earlier
generation's league checkpoint and release. g1–g5 are the live 2.0 run's
league generations (`202611_recall_v2`), before any policy iteration.

## 1. What is read

A FAMILY names one kind of decision and one play ("the named play"). Its
rule splits the decisions into cells. In a WRONG cell the named play
loses and its probability should fall. In a CONTROL cell the same play
is right and its probability must hold. A RECORDED cell is reported and
not judged.

The node set is 200,000 deals played by θ₆ (100,000 per partner mode);
429,569 decisions in 167,978 deals are frozen. A probe checkpoint replays
the driver's actions and reports, at each node, the probability its
deployed sampler (play temperature 0.5, band 1.0) gives the named play.

| Family (named play) | Cell | Kind | Decision | Per 100 deals |
|---|---|---|---|---|
| over_trump (over-trump the winning trump) | defender_winning | wrong | called suit led, a defender's trump winning, a fail to play instead | 3.20 |
| | picker_winning_rich | control | fail led, the picker's trump winning, last to act, 15+ points | 4.78 |
| | picker_winning_cheap | recorded | as the control, under 15 points | 3.60 |
| schmear (throw an ace or ten) | partner_wins | wrong | called suit led, partner hidden, no trump in the trick, no defender left to act | 0.32 |
| | defenders_winning | control | called suit led, a defender's trump in the trick, no defender left | 0.13 |
| | defender_to_act | recorded | called suit led, no trump in the trick, a defender still to act | 1.51 |
| | visible_loss | recorded | last to act, the picker's side winning, nothing in hand wins | 21.74 |
| speculative_schmear (throw an ace or ten), "family F" | beater_behind | recorded | the picker's side winning, the seat cannot win, a possible defender still to act; a later defender can take the trick | 31.06 |
| | no_beater_behind | recorded | the same, where no later defender can | 24.55 |
| over_take (over-take the led trump as picker) | early_safe_queen | wrong | early tricks, a queen led that nothing unseen beats, partner hidden | 1.20 |
| | late_safe | control | later tricks, a trump led that nothing unseen beats, partner hidden | 0.82 |
| | unsafe | recorded | an unseen trump beats the led card | 6.88 |
| | partner_revealed | recorded | the leader is the known partner | 6.55 |
| trump_lead (lead trump) | defender_first_lead | wrong | a defender leads trick 0 holding trump and fail | 48.12 |
| | partner_early_lead | control | the hidden partner leads early holding trump and fail | 45.95 |
| called_suit_lead (lead the called suit) | defender_first_lead | recorded | a defender leads trick 0 holding the called suit and another card | 13.95 |

Three small recorded cells are omitted from the table (they are in the
report file).

Comparing two reads gives each family a verdict from one-sided 95%
bounds, resampling whole deals: GAINING (wrong fell, control did not),
BLANKET PUSH (both fell), CONTROL LOST, WORSE (wrong rose), FLAT.

## 2. Does the instrument repeat

- **Null read.** 1.1 against θ₆ is exactly 0.0 on all 19 cells, as it
  should be with identical play heads.
- **Split halves.** On a 20,000-deal set, θ₀–θ₆ reads on the two halves
  of the deals gave 99 comparisons with standard deviation of z 1.14 and
  |z| > 1.96 in 7.1% (5% expected). The intervals are slightly narrow.
- **Resolution** of a one-step change on 20,000 deals per mode, in
  percentage points (standard error): over_trump wrong 0.38, control
  0.18; schmear wrong 1.31, control 1.11; over_take wrong 0.81, control
  0.51; trump_lead 0.03 and 0.04. The 100,000-deal set is about 2.2
  times finer.
- **Saturated cells.** trump_lead wrong (0.7%) and called_suit_lead
  (100%) have no room to move for the 1.0 line. They can only catch a
  regression.
- **Other architectures read correctly.** 30M and the 2.0 checkpoints
  replay θ₆'s deals without error.

## 3. Are the labels right

### 3.1 Playing both plays out

At up to 4,000 nodes per cell, the deal is replayed to the node, one
card is forced, and every seat plays its likeliest card to the end. The
two cards are θ₆'s likeliest card of the named play and its likeliest
other card. The value is the acting seat's score with the named play
minus its score with the other. Three checkpoints played
the hands out.

| Cell | Kind | θ₆ plays on | 2.0 g5 plays on | 30M plays on |
|---|---|---|---|---|
| over_trump defender_winning | wrong | −0.62 | −0.64 | −0.66 |
| over_trump picker_winning_rich | control | +1.36 | +1.31 | +1.37 |
| over_trump picker_winning_cheap | recorded | +0.52 | +0.47 | +0.46 |
| schmear partner_wins | wrong | −0.21 | −0.20 | −0.21 |
| schmear defenders_winning | control | +0.33 | +0.38 | +0.30 |
| schmear visible_loss | recorded | −0.19 | −0.19 | −0.22 |
| speculative_schmear beater_behind | recorded | +0.24 | +0.24 | +0.22 |
| speculative_schmear no_beater_behind | recorded | −0.13 | −0.13 | −0.13 |
| over_take early_safe_queen | wrong | −1.24 | −1.25 | −1.20 |
| over_take late_safe | control | +0.42 | +0.50 | +0.36 |
| trump_lead defender_first_lead | wrong | −0.40 | −0.33 | −0.27 |
| trump_lead partner_early_lead | control | +0.25 | +0.24 | +0.22 |
| called_suit_lead | recorded | +0.22 | +0.25 | +0.29 |

No label changes sign under any continuation.

### 3.2 Inside the cells (θ₆ plays on)

- **over_trump wrong** is negative at every number of seats still to
  act: −0.81, −0.59, −0.22 for 0, 1, 2.
- **Over-trumping the picker on a cheap trick** is still right once the
  trick holds 5 points: +0.05 under 5, +0.29 for 5–9, +0.73 for 10+. A
  rich trick is worth +0.99 at 15–20 points and +2.37 at 30+.
- **over_take wrong** depends on the queen led: Q♠ −1.39, Q♥ −0.93,
  Q♦ −0.29. The leader is the true partner in 2,381 of 2,409 nodes.
- **over_take control is soft.** With Q♠ or Q♥ led it is worth +0.07 and
  +0.10, both spanning zero. With Q♦ led +0.46, a jack +0.64 to +0.72.
  The hidden truth decides it: where the leader is the partner the
  over-take loses 0.13 to 0.31, and where the leader is a defender it
  gains 2.0 to 2.3.

### 3.3 The 1.0 search teacher's verdict

The θ₅ teacher was run at 1,799 nodes with the 1.0 production settings
(256 iterations, 1,024 and 512 on the first two leads, 3 replicates, one
rollout play, oracle leaves). Two caveats: the engine has changed
slightly since 1.0, and the 1.0 target also blended a since-retired
advantage model. Values are the best named card's Q minus the best
other card's, in score.

| Cell | Search | Named play is search's top choice | Played out |
|---|---|---|---|
| over_trump wrong | −0.74 | 7% | −0.62 |
| over_trump control | +1.27 | 97% | +1.36 |
| schmear wrong | −0.36 | 8% | −0.21 |
| schmear control | +0.21 | 71% | +0.33 |
| trump_lead wrong | −0.48 | 6% | −0.40 |
| trump_lead control | +0.24 | 76% | +0.25 |
| over_take control | +1.30 | 82% | +0.42 |
| **over_take wrong** | **+0.51** | **73%** | **−1.24** |
| **speculative_schmear beater_behind** | **−0.14** | **38%** | **+0.24** |
| speculative_schmear no_beater_behind | −0.23 | 22% | −0.13 |

Search agrees with the played-out sign everywhere except the last three
rows. Those are §6 and §7.

## 4. Reads of known models

Deployed probability of the named play, %, on the θ₆-driven 100,000-deal
set.

| Cell | 30M | v2 league | v2 release | θ₀ | θ₁ | θ₂ | θ₃ | θ₄ | θ₅ | θ₆ |
|---|---|---|---|---|---|---|---|---|---|---|
| over_trump wrong | 9.3 | 34.9 | 24.5 | 30.5 | 28.0 | 25.0 | 19.8 | 18.8 | 15.3 | 13.1 |
| over_trump control | 97.3 | 97.6 | 96.9 | 93.1 | 95.3 | 96.4 | 96.2 | 96.5 | 96.2 | 96.1 |
| schmear wrong | 58.2 | 34.3 | 17.0 | 59.0 | 39.9 | 24.7 | 20.9 | 18.0 | 15.9 | 15.0 |
| schmear control | 88.6 | 81.4 | 75.1 | 79.7 | 75.9 | 72.2 | 72.1 | 72.3 | 73.8 | 75.8 |
| schmear visible_loss | 5.9 | 15.0 | 1.7 | 15.8 | 8.4 | 3.9 | 2.8 | 2.0 | 1.3 | 1.0 |
| F beater_behind | 76.9 | 68.2 | 43.5 | 64.2 | 52.2 | 42.9 | 36.8 | 35.8 | 34.8 | 32.8 |
| F no_beater_behind | 50.7 | 47.1 | 13.6 | 48.5 | 29.4 | 17.8 | 13.4 | 11.8 | 10.9 | 10.1 |
| over_take wrong | 17.3 | 32.2 | 51.6 | 41.9 | 48.3 | 56.5 | 63.9 | 65.4 | 69.7 | 69.8 |
| over_take control | 83.6 | 85.0 | 93.8 | 93.4 | 93.8 | 94.2 | 93.4 | 92.5 | 93.1 | 91.9 |
| trump_lead wrong | 1.2 | 0.3 | 0.7 | 2.5 | 1.6 | 1.3 | 0.9 | 0.6 | 0.8 | 0.7 |
| trump_lead control | 99.3 | 97.3 | 98.2 | 98.8 | 98.7 | 98.5 | 98.0 | 97.5 | 97.0 | 95.7 |
| called_suit_lead | 93.0 | 36.9 | 48.2 | 93.9 | 99.5 | 99.9 | 100 | 100 | 100 | 100 |

| Cell | g1 | g2 | g3 | g4 | g5 |
|---|---|---|---|---|---|
| over_trump wrong | 66.2 | 64.0 | 63.4 | 61.9 | 48.9 |
| over_trump control | 94.2 | 93.3 | 93.5 | 95.1 | 93.6 |
| schmear wrong | 44.7 | 28.5 | 38.0 | 37.9 | 48.2 |
| schmear control | 51.0 | 50.9 | 52.1 | 61.5 | 76.7 |
| schmear visible_loss | 22.6 | 16.4 | 20.5 | 19.5 | 23.5 |
| F beater_behind | 54.2 | 46.0 | 58.3 | 54.1 | 65.0 |
| F no_beater_behind | 45.3 | 37.9 | 49.2 | 44.2 | 53.0 |
| over_take wrong | 38.8 | 32.9 | 40.4 | 40.3 | 48.3 |
| over_take control | 88.5 | 84.9 | 89.5 | 86.7 | 97.2 |
| trump_lead wrong | 0.5 | 0.5 | 2.9 | 0.5 | 7.0 |
| trump_lead control | 83.4 | 92.0 | 93.2 | 80.7 | 86.0 |
| called_suit_lead | 58.6 | 73.9 | 54.9 | 58.4 | 60.9 |

What the reads say:

- **Policy iteration removed the judged blunders steadily.** Over-trump
  wrong fell every iteration and was still falling at θ₆ (θ₅→θ₆ −2.2
  [−2.4, −2.0]). Schmear wrong was also still falling (−0.9 [−1.6,
  −0.4]) while its control rose 2.0.
- **Policy iteration made the picker's over-take worse**, 41.9% to 69.8%.
  Search distillation is the cause in both lines: the v2 league
  checkpoint is at 32.2% and its release at 51.6%. 30M, never distilled
  from search, is at 17.3%.
- **Policy iteration made defenders stop gambling** (family F): 64% to
  33% where a defender behind can take the trick.
- **30M is the best at the over-trump wrong cell (9.3%) and the worst of
  the releases at the forced schmear to a hidden partner (58%).**
- **2.0 league generations look like θ₀**, as expected before policy
  iteration: frequent over-trumps of a teammate, visible-loss schmears
  near 20%, called-suit leads near 60%.
- **2.0 generation 5 moved a lot in one step**: over-trump wrong 62% to
  49% with its control holding, schmear control up 15 points, and a
  defender's first-trick trump lead at 7.0% from 0.5%.

### 4.1 Does it depend on θ₆ driving the deals

Four other checkpoints drove their own 20,000 deals per mode. The table
compares each model's own games with its argmax read on the frozen θ₆
nodes: the percentage playing the named card (own games / frozen set).

| Cell | 30M | θ₀ | θ₃ | θ₆ | 2.0 g5 |
|---|---|---|---|---|---|
| over_trump wrong | 8 / 9 | 28 / 31 | 18 / 20 | 12 / 13 | 42 / 50 |
| over_take wrong | 26 / 17 | 48 / 42 | 67 / 64 | 69 / 70 | 45 / 49 |
| F beater_behind | 80 / 78 | 68 / 67 | 38 / 38 | not built | 72 / 72 |
| schmear visible_loss | 5 / 6 | 16 / 16 | 3 / 3 | 1 / 1 | 24 / 22 |
| called_suit_lead | 95 / 94 | 99 / 99 | 100 / 100 | 100 / 100 | 61 / 75 |

The frozen set predicts on-policy behavior, and the 1.0 line's trends
hold in each model's own games. It is less exact for a model unlike the
driver (2.0 g5 differs by 8 and 14 points on two cells, 30M by 9 on the
over-take). How often a cell comes up also varies by model (over_trump
wrong 2.4 per 100 deals for 30M, 4.2 for θ₀), so score estimates should
use the model's own incidence. `driver_incidence.txt` has every cell.

### 4.2 The 1.0 line read on three drivers' decisions

θ₀–θ₆ were also read on the θ₀-driven and g5-driven sets (20,000 deals per
mode each). Deployed probability of the named play, %, θ₀ → θ₆:

| Cell | θ₆-driven | θ₀-driven | g5-driven |
|---|---|---|---|
| over_trump wrong | 30.5 → 13.1 | 27.3 → 10.4 | 27.2 → 12.8 |
| over_trump control | 93.1 → 96.1 | 93.3 → 96.0 | 94.0 → 96.9 |
| schmear wrong | 59.0 → 15.0 | 60.5 → 26.9 | 57.0 → 18.9 |
| schmear control | 79.7 → 75.8 | 86.1 → 82.4 | 84.5 → 83.5 |
| over_take wrong | 41.9 → 69.8 | 48.2 → 73.2 | 43.0 → 72.3 |
| F beater_behind | 64.2 → 32.8 | 65.3 → 31.8 | 63.2 → 31.6 |
| trump_lead control | 98.8 → 95.7 | 98.8 → 96.2 | 98.7 → 96.6 |

Every trend keeps its direction and roughly its size, so the battery does
not depend on θ₆ having chosen the decisions. The schmear wrong cell ends
higher on θ₀'s deals (27% against 15%); it holds only 144 decisions there.

**The verdict labels are not stable.** Labelling each θₖ → θₖ₊₁ step on
the three sets gave the same label in 14 of 24 family-steps: over_take and
trump_lead 5 of 6 each, over_trump 3 of 6, schmear 1 of 6. The smaller
sets and the missing tolerance (§10) both contribute.

## 5. What each blunder costs

Each node's deployed probability of the named play times the played-out
value (θ₆ plays on), summed per 100 deals, for the acting seat.

| Cell | Always play it | θ₀ | θ₃ | θ₆ |
|---|---|---|---|---|
| over_trump wrong | −1.99 | −0.28 | −0.14 | −0.09 |
| schmear wrong | −0.07 | −0.03 | −0.01 | −0.01 |
| schmear visible_loss | −4.07 | −0.52 | −0.08 | −0.01 |
| over_take wrong | −1.49 | −0.30 | −0.63 | −0.77 |
| trump_lead wrong | −19.13 | −0.42 | −0.16 | −0.11 |
| family F, both cells | +4.36 | +3.46 | +1.84 | +1.62 |

At θ₆ the picker's over-take is the largest judged loss (a score of 0.77
per 100 deals, standard error 0.05), eight times the over-trump. Family F is
larger than everything else together: θ₆ leaves a score of 2.7 per 100
deals unclaimed against always schmearing.

## 6. Family F: the gamble

A defender cannot win the trick, the picker's side is winning, and a
seat that may be a defender is still to act. Throwing an ace or ten
gains if a teammate behind takes the trick and loses otherwise. Whether
one can is hidden, so the cells cannot be judged as wrong and control.
The measure is the score a policy collects against the best fixed rule
per visible sub-cell.

Score per 100 deals from the gamble, for the deciding seat:

| Plays on | Always schmear | θ₀ | θ₃ | θ₆ | 30M | v2 release | 2.0 g4 |
|---|---|---|---|---|---|---|---|
| θ₆ | +4.36 | +3.46 | +1.84 | +1.62 | +4.04 | +2.30 | +3.01 |
| 2.0 g5 | +4.29 | +3.89 | +2.34 | +1.97 | +4.28 | +2.81 | +3.35 |
| 30M | +3.52 | +3.60 | +2.05 | +1.82 | +4.03 | +2.28 | +3.28 |

- **θ₆ collects under half of what is available** under every
  continuation. 30M and θ₀ collect nearly all of it.
- **Always schmearing is close to the best fixed rule** in every visible
  sub-cell (+4.29 against +4.51 at best), so no sub-cell has a clearly
  better "hold" rule.
- **The loss concentrates where the defender is void in the led suit and
  a trump is winning** (31 nodes per 100 deals). A defender behind can
  take the trick about 65% of the time there. Always schmearing is worth
  +0.10 to +0.13 per decision; 30M schmears 63–77% and θ₆ 21–27%.
- This is defensive cooperation, which is where the human-pair result
  pointed (`Human_Pair_Defense_202611.md`). That link is not tested.

## 7. Why the teacher is wrong in two places

### 7.1 The picker's over-take: the world pool ignores who led

The search samples hidden-card worlds consistent with the public record
and weights each by how likely the bids were given its hands. Plays
enter only as hard constraints (a seat that failed to follow is void).
What a play says about its player's cards is not used. A trump lead
says a great deal: defenders lead trump on the first trick under 1% of
the time and the hidden partner 96%.

`analysis/pool_probe.py` builds the teacher's 256-world pool at battery
nodes and compares hidden facts in the pool with the real deal. At the
over_take wrong cell (300 nodes):

| Weighting of worlds | Leader is the partner | Effective worlds of 256 |
|---|---|---|
| Truth in the real deals | 98.0% | |
| None | 24.9% | |
| Production: bids only | 29.6% | 174 |
| Bids, and plays at exponent 0.25 | 90.9% | 44 |
| Bids, and plays at exponent 0.5 | 96.7% | 31 |
| Bids and plays | 97.8% | 23 |

The search believes the leader is a defender in nearly three worlds of
four, and over-taking a defender's queen is worth about +2. On the same
300 nodes and the same two cards, search values the over-take at +0.73
± 0.06 and playing it out gives −1.51 ± 0.17.

At the control cell (200 nodes) the leader is the partner 71% of the
time; the production pool says 40% and the play-weighted pool 69%.

### 7.2 Family F: not role inference

The search undervalues the schmear by the same amount whether or not the
partner is already known (search at 150 nodes per cell, played out at
4,000):

| Cell | Partner | Search | Played out |
|---|---|---|---|
| beater_behind | hidden | −0.13 ± 0.04 | +0.25 ± 0.02 |
| beater_behind | known | −0.09 ± 0.03 | +0.24 ± 0.02 |
| no_beater_behind | hidden | −0.25 ± 0.03 | −0.15 ± 0.01 |
| no_beater_behind | known | −0.18 ± 0.04 | −0.11 ± 0.01 |

The search cannot see which cell it is in, so the fair comparison is the
incidence-weighted blend: search −0.16, played out +0.08. The bias is
about 0.24 in score and does not depend on role uncertainty.

Part of it is card belief. The pool's probability that a defender
behind can take the trick (300 nodes):

| Weighting | On beater_behind nodes | On no_beater_behind nodes | Blend at natural incidence |
|---|---|---|---|
| Truth | 100% | 0% | 55.9% |
| None | 64.2% | 28.2% | 48.3% |
| Production: bids only | 56.8% | 19.7% | 40.4% |
| Bids and plays | 72.7% | 15.8% | 47.6% |

The production pool expects a teammate behind to take the trick 40% of
the time against a true 56%. With the played-out values that moves the
gamble's expected value from +0.08 to +0.02, about 0.06 of the 0.23
bias. Weighting plays recovers half of the belief gap, at 12 effective
worlds, which is too few to trust.

The rest is the picker's bury (§9).

## 8. Weighting the search's worlds by the plays (built)

Who the partner is is a fact about card location (the called ace or the
jack of diamonds), so no role-specific logic is needed. Weight each
world by how likely its hands make every public action actually taken,
plays as well as bids, with the plays' part softened by an exponent β:

    weight(world) = Π P(bid | hand) × [ Π P(play | hand) ]^β

The hard void constraint is the limiting case of this. The forced replay
already rebuilds every seat's view in every world; weighting the plays
adds one actor-head pass per play, about 1% of a search's time.

**Direction (operator, 2026-12-03): a low exponent (about 0.25), and a
larger world pool instead of more search iterations. The pool is sized
per node to an effective sample size (ESS) of a quarter of the node's
iterations, with at most 2,048 worlds (§8.2).**

Why plays were left out of the first design: at full strength the product
of per-play probabilities collapsed ESS to about 1
(`ISMCTS_Teacher_Refactor_Plan.md`, "scheme C"). A low exponent was not
tried.

### 8.1 Exponent, floor and pool size

`analysis/pool_weights.py` builds one 1,024-world pool per node with the
θ₅ teacher and scores a grid of exponents and uniform floors. Over-take
wrong cell, 80 nodes, the leader the true partner at 98.8%:

| Weighting | Leader is the partner | ESS of 256 worlds (median, worst tenth) | ESS of 1,024 |
|---|---|---|---|
| Bids only (now) | 30% | 169, 118 | 675, 484 |
| β 0.25 | 92% | 43, 25 | 183, 92 |
| β 0.25, floor 1% | 65% | 84, 51 | 335, 213 |
| β 0.5 | 98% | 31, 12 | 129, 51 |
| β 0.5, floor 1% | 88% | 41, 18 | 163, 73 |
| β 1 | 99% | 21, 5 | 89, 22 |

- **A floor undoes a low exponent.** The correction comes from defenders
  almost never leading trump, and a floor caps how much that can count.
- **ESS grows in proportion to the pool,** so a bigger pool buys back
  what the weighting costs.
- **Family F improves little.** On nodes where a defender behind can take
  the trick (truth 100%), the pool says 55% on bids, 64% at β 0.25 and
  71% at β 1. Where none can (truth 0%), 20%, 17% and 15%.

At 56 random play decisions (the teacher's typical node), ESS of 256
worlds is 66 on bids and 32 at β 0.25 (worst tenth 27 and 8). With 1,024
worlds β 0.25 gives 115 (worst tenth 34).

### 8.2 What it costs

Process CPU time on the 2.0 model (g5) with the production budgets, 18
random searches, as a multiple of the search now.

| Change | Search time |
|---|---|
| Weight the plays | 1.00× |
| Weight the plays, pool 4× larger, same iterations | 1.73× |
| Weight the plays, 4× the iterations | 4.16× |

Building worlds is almost all network replay: dealing the hidden cards
takes about 20 microseconds a world. Replays lengthen as the hand goes on,
so building is about 10% of a trick-0 lead search and 60% by trick 3.

ESS at leads, β 0.25, today's pool sizes (θ₅, 62 leads): trick 0 (1,024
worlds) 179, trick 1 (512) 36, trick 2 (256) 20 with a worst tenth of 4.
Trick 0 has no plays to weight, so only the bids cost it.

Sizing the pool per node to an ESS target, priced on the natural mix of
play decisions (78 for ESS, 35 for time, `analysis/pool_policy.py`; the
time groups for leads past trick 0 hold one node each, so these are
rough):

| ESS target | Cap on worlds | Search time | Decisions reaching the target |
|---|---|---|---|
| 64 everywhere | 1,024 | 1.25× | 87% |
| 64 everywhere | 2,048 | 1.34× | 91% |
| a quarter of the iterations | 1,024 | 1.26× | 78% |
| **a quarter of the iterations** | **2,048** | **1.37×** | **90%** |
| an eighth of the iterations | 2,048 | 1.19× | 94% |

A quarter of the iterations is the ESS ratio bids alone give now (243 of
1,024 at a trick-0 lead, 66 of 256 at a trick-0 follow). At 1.37× a 2.0
corpus goes from about 40 hours to about 55.

### 8.3 Prior art

The closest match is Rebstock et al.: the same weight, at full strength,
in another trick-taking game.

- D. Rebstock, C. Solinas, M. Buro, N. Sturtevant, "Policy Based
  Inference in Trick-Taking Card Games," 2019,
  [arXiv:1905.10911](https://arxiv.org/abs/1905.10911). Skat worlds are
  weighted by the product of the policy's probabilities of the opponents'
  observed card plays, over 20,000 to 100,000 sampled worlds, and improve
  a determinized search player. Most of the gain came from the defenders.
  No exponent or floor. They note that inference costs exploitability
  when the opponent model is wrong. A player given the true world did
  worse than their card-location player in suit and grand games (better
  in null), so a sharper belief does not always play better.
- C. Solinas, D. Rebstock, M. Buro, "Improving Search with Supervised
  Learning in Trick-Based Card Games," 2019,
  [arXiv:1903.09604](https://arxiv.org/abs/1903.09604). A network
  predicts each card's holder from the history, and worlds are sampled
  from that. They suggest smoothing the probabilities, against opponents
  who err or deceive, as future work.
- C. Solinas et al., "History Filtering in Imperfect Information Games:
  Algorithms and Complexity," 2023,
  [arXiv:2311.14651](https://arxiv.org/abs/2311.14651). A Gibbs sampler
  moves between consistent deals by exchanging cards between players and
  accepts by likelihood (Oh Hell). An alternative if random draws become
  nearly all unlikely; here each step would need a full replay.

Drawing fresh worlds in place of unlikely ones (rejection sampling)
targets the same distribution as a larger weighted pool, at about the
same cost per useful world.

### 8.4 Risks and the gate

- **Sharper beliefs entrench conventions.** The teacher would trust "a
  trump lead means partner" as far as the policy follows it. That is
  right against copies of itself and overconfident against people. The
  low exponent is the hedge.
- **Off-policy plays.** A near-deterministic policy gives an unusual but
  real play almost zero probability. With β 0.25 a one-in-a-million play
  still counts 30 to 1 against a world.

The gate was to rerun the search verdict (§3.3) with plays weighted and
check that search then agrees with the played-out values on over_take and
family F, and that the other cells' signs hold. **Result: over_take passes,
the other cells hold, family F fails.** Run on 880 nodes with the θ₅
teacher, β 0.25 and a fixed pool of four times the worlds. Values are the
likeliest named card's Q minus the likeliest other card's, in score (§3.3
takes the best card of each, so its numbers differ). The played-out column
is the cell's value from §3.1.

| Cell | Nodes | Bids only | Plays weighted | Played out | Named play is search's top choice, before / after |
|---|---|---|---|---|---|
| **over_take wrong** | 100 | +0.76 ± 0.13 | **−1.00 ± 0.10** | −1.24 | 71% / 9% |
| over_take control | 100 | +1.16 ± 0.15 | +0.61 ± 0.17 | +0.42 | 83% / 55% |
| over_trump wrong | 59 | −0.68 ± 0.09 | −0.66 ± 0.08 | −0.62 | 3% / 7% |
| over_trump control | 59 | +1.47 ± 0.10 | +1.40 ± 0.11 | +1.36 | 98% / 95% |
| over_trump picker_winning_cheap | 60 | +0.70 ± 0.11 | +0.73 ± 0.13 | +0.52 | 78% / 78% |
| schmear wrong | 58 | −0.35 ± 0.04 | −0.33 ± 0.04 | −0.21 | 5% / 5% |
| schmear control | 60 | +0.26 ± 0.04 | +0.28 ± 0.04 | +0.33 | 72% / 82% |
| **F beater_behind** | 150 | −0.11 ± 0.03 | **−0.06 ± 0.03** | +0.24 | 38% / 35% |
| F no_beater_behind | 149 | −0.22 ± 0.03 | −0.20 ± 0.03 | −0.13 | 22% / 20% |
| trump_lead wrong | 40 | −0.51 ± 0.07 | −0.63 ± 0.06 | −0.40 | 10% / 2% |
| trump_lead control | 40 | +0.25 ± 0.06 | +0.29 ± 0.06 | +0.25 | 72% / 75% |

- **The over-take control also moved toward its played-out value.** Search
  now prefers the over-take at 55% of those nodes, down from 83%, which
  fits a cell that is soft (§3.2).
- **Family F, both cells at natural incidence:** search went from −0.16 to
  −0.12 (paired change +0.04 ± 0.02) against +0.08 played out. Weighting
  closes about a sixth of the gap, so policy iteration would still teach
  defenders to hold back.
- **Not covered by the gate:** 2.0's own policy as the teacher, leasters,
  and whether a distilled model improves.

### 8.5 As built

`ISMCTSConfig` has `play_weight_exponent`, `pool_ess_fraction` and
`pool_max_worlds`, off by default; `distill_corpus` takes them as flags and
the program config sets 0.25, 0.25 and 2,048. Default searches are
bit-identical to before. On the 200 over_take nodes the built search gives
−1.06 ± 0.11 at the wrong cell and +0.60 ± 0.17 at the control, as the gate
did. At 14 random 2.0 (g5) decisions it took 1.35 times the CPU time, and
one process peaked at 2.3 GB.

## 9. Family F's cause: the picker's bury

**The search's worlds bury at random.** For a defender's search the
determinizer deals the picker the cards it needs and leaves two unseen cards
as the bury. The bury was never weighted. Real pickers bury fail and almost
no trump, so the sampled picker is short of trump, and so is the chance that
a teammate behind holds the card that takes the trick.

### 9.1 Isolating it

`analysis/f_ladder.py` values the same 600 decisions and the same two cards
(θ₅ teacher, blended at natural incidence, score) under nine versions of the
search. Only the worlds matter:

| Worlds | Versions | Schmear minus other card |
|---|---|---|
| Played out (§3.1) | | +0.100 ± 0.033 |
| The real deal | 4: leaf value or play to the end, tree or first decision only, sampled or likeliest plays | +0.085 to +0.112 |
| Sampled | 5: the same variations | −0.070 to −0.049 |

So the leaf value, the depth, and how the other seats play are not the cause.

### 9.2 The fix

`ISMCTSConfig.policy_discards` lets the policy choose the bury (and the under,
if one was called) inside each world, from the picker's eight. Only discards
that fit the record are allowed: the picker kept the cards it has played since
and nothing in a suit it has shown void. The world's weight gains the policy's
probability of those discards and loses their number, which undoes the
proposal. The search loses few worlds, where weighting a random bury by its
probability left about 10 effective worlds of 512.

The same 600 decisions, plays at 0.25:

| | Trump in the bury | Picker's trump | Teammate behind can take the trick | Schmear minus other card |
|---|---|---|---|---|
| Real deals / played out | 0.10 | 2.23 | 56% | +0.100 ± 0.033 |
| Random bury | 0.83 | 1.56 | 48% | −0.063 ± 0.016 |
| **Policy's bury** | **0.09** | **2.19** | **51%** | **+0.062 ± 0.015** |
| Policy's bury, plays ignored | 0.07 | 2.12 | 45% | +0.024 ± 0.014 |
| Policy's bury, plays at 1 | 0.10 | 2.24 | 54% | +0.068 ± 0.018 |

- **It closes 76% of the gap** (paired change +0.124 ± 0.018). What is left,
  0.04, is about one standard error of the played-out value.
- **It needs the plays weighted too.** Without them it closes half.
- **It costs about 20% more search time** (6.6 s against 5.5 s of CPU).
- **It touches every defender search,** not just family F. The picker's own
  searches know the bury and do not change.
- Off by default. Default searches are bit-identical to before.

### 9.3 The gate with it on

The 680 gate nodes of §8.4 where a defender or partner decides (the picker's
over-takes are untouched), θ₅ teacher, plays at 0.25. Columns as in §8.4.

| Cell | Nodes | Plays weighted | And the policy's bury | Played out | Named play is search's top choice, before / after |
|---|---|---|---|---|---|
| over_trump wrong | 60 | −0.67 ± 0.08 | −0.65 ± 0.09 | −0.62 | 7% / 12% |
| over_trump control | 58 | +1.41 ± 0.11 | +1.49 ± 0.13 | +1.36 | 95% / 93% |
| over_trump picker_winning_cheap | 60 | +0.73 ± 0.13 | +0.68 ± 0.13 | +0.52 | 78% / 83% |
| schmear wrong | 59 | −0.33 ± 0.04 | −0.22 ± 0.04 | −0.21 | 5% / 15% |
| schmear control | 60 | +0.28 ± 0.04 | +0.32 ± 0.07 | +0.33 | 82% / 75% |
| F beater_behind | 150 | −0.06 ± 0.03 | +0.08 ± 0.02 | +0.24 | 35% / 59% |
| F no_beater_behind | 149 | −0.19 ± 0.03 | −0.08 ± 0.03 | −0.13 | 21% / 40% |
| trump_lead wrong | 40 | −0.63 ± 0.06 | −0.53 ± 0.05 | −0.40 | 2% / 2% |
| trump_lead control | 39 | +0.28 ± 0.06 | +0.41 ± 0.05 | +0.25 | 74% / 87% |

- **Every judged cell keeps its sign,** and the schmear and trump_lead wrong
  cells move toward their played-out values. The trump_lead control moves
  past its own.
- **Family F, blended:** −0.12 to +0.01 (paired change +0.13 ± 0.02, as on
  the 600 decisions).
- **Four decisions (0.6%) are skipped** because their worlds fall below the
  search's floor of 4 effective worlds, against one with plays weighted alone.

### 9.4 On the 2.0 model

The world pools of 917 ordinary play decisions (160 games, the league
checkpoint at 5.8M episodes, production budgets), with the random bury and
with the policy's:

| | Random bury | Policy's bury |
|---|---|---|
| Worlds per search | 640 | 817 |
| Reach the effective-sample target | 95% | 87% |
| Fewer than 16 effective worlds | 0.1% | 1.7% |

- **The cap stays at 2,048 worlds.** By extrapolation, 4,096 would get back to
  95% for about 12% more search time.
- **The whole search takes about 20% longer,** as on the 1.0 model (13 searches,
  so rough).
- **A determinizer bug turned up on the way.** Whoever holds the called card
  must play it when its suit is led, and the picker may not throw off its last
  card of that suit first. The determinizer dealt worlds that broke both, and
  each one made the search rebuild its pool one world at a time: 4 of these 917
  decisions, 9% of the time spent building worlds. Fixed; sampled worlds now
  always replay the hand (`test_determinizer`).

## 10. The verdict, and why there is no stop rule

**Decision (operator, 2026-12-04):** the battery informs. It is not a gate
and does not extend or stop training.

The first verdict compared probabilities. It had no tolerance, so a tenth of
a percentage point was "significant"; it changed with the node set (14 of 24 steps agreed,
§4.2); and it treated every cell alike, whatever the mistake costs.

**As built (12-04): each family's change is priced in score.** It is, summed
over the family's cells, how often the decision comes up × the played-out value
of the named play × the change in its probability: score per 100 deals for the
acting seat. Better or worse needs a change past 0.05 and a 90% interval that
excludes zero. A control that falls with its wrong cell nets out.

Tested on the 24 θₖ→θₖ₊₁ steps of the judged families, the three node sets agree
on 19, and none contradict another (`analysis/verdict_agreement.py`):

| Verdict | Steps where all three sets agree | Sets that contradict (better against worse) |
|---|---|---|
| Labels as first built | 14 of 24 | not counted |
| Score, tolerance 0.05 | 19 of 24 | 0 |

The tolerance was chosen after seeing these numbers, as the smallest that never
contradicts. Prices come from the θ₆ set with θ₆ playing on, so they are the same
for every set and are not themselves part of the test.

The report also prints **score missed**: what a checkpoint leaves on the table
in each family against the best play in each decision. For family F, whose cells
differ only in hidden cards, the best play is the better of always and never
throwing the points.

| Score missed per 100 deals | g4 | g5 | θ₀ | θ₆ | 30M |
|---|---|---|---|---|---|
| over_trump | 2.04 | 1.86 | 1.61 | 1.07 | 0.69 |
| schmear | 0.87 | 1.04 | 0.73 | 0.07 | 0.32 |
| speculative_schmear (family F) | 1.68 | 1.14 | 1.05 | 2.19 | 0.16 |
| over_take | 1.19 | 1.22 | 1.27 | 1.68 | 0.71 |
| trump_lead | 2.30 | 2.94 | 0.61 | 0.62 | 0.31 |
| called_suit_lead | 1.28 | 1.21 | 0.19 | 0.00 | 0.22 |

These price every decision in a cell alike, where §5 and §6 scored each decision
by its own outcome, so the numbers differ a little.

In score the 1.0 line shows something the probabilities hid: trump_lead
gained 0.2 over θ₀→θ₄, then lost 0.11 at θ₅ and 0.12 at θ₆, as the
partner's trump lead fell.

## 11. Recommendations

1. **Keep over_trump, schmear and trump_lead as built.** Their labels
   hold under three continuations and under search.
2. **Keep the over_take wrong cell, narrowed to Q♠ and Q♥.** Q♦ is weak.
   Done 12-04.
3. **Narrow the over_take control** to a jack or Q♦ led, or drop it. A
   late safe Q♠ or Q♥ is worth about zero. Narrowed 12-04.
4. **Consider adding over-trumping the picker on a 5+ point trick to the
   over_trump control.**
5. **Treat trump_lead wrong and called_suit_lead as regression guards**
   for the 1.0 line. They are informative for 2.0 league generations.
6. **Add a tolerance to the verdict and report score beside
   probability.** Done 12-04 (§10).
7. **Report family F as score against always schmearing,** not as a
   wrong and control pair. Done 12-04 (§10).
8. **Weight the search's worlds by the plays before 2.0's first policy
   iteration.** It corrects the over-take, the largest judged loss. Set in
   the program config (§8.5).
9. **Let the policy choose the bury in the search's worlds** before that
   iteration too. It costs more than the judged blunders together, and this
   corrects most of it (§9). Set in the program config.
10. **Keep the battery as a report** (decided, §10).

Item 4 is open. The tables in §3–§7 use the over_take cells from before
the change: Q♦ leads were in its wrong cell and late Q♠ and Q♥ leads in its control.

## 12. Called-trick fail-off (2026-12-19)

**The operator saw 1.1 defenders throw fail on the called-suit trick instead
of trumping it, sometimes an ace or ten.** On the first trick of the called
suit only a defender can trump: the picker must follow suit (or play the
under) and the partner must play the called card
(`reference_called_suit_follow_rules`). A defender void in the suit who trumps
wins the called card's 10 or 11 points and the lead, unless a later defender
over-trumps, and that seat is a teammate. A fail card thrown instead lets the
trick go to the picker's side, and a fail ace or ten adds its points to it.

### 12.1 The families

The decision: called-ace mode, not alone, a defender to play, the called suit
led for the first time, no trump on the trick yet, and the defender void in
the suit, holding both trump and fail. Positions where the picker called a card
it holds are left out (§12.9).

| Family | Named play | Cells |
|---|---|---|
| `called_trick_fail` | throw a fail card instead of trumping | last_defender, defender_behind |
| `called_trick_point_fail` | throw a fail ace or ten instead of trumping (only where one is held) | last_defender, defender_behind |

- **last_defender:** no defender acts after this seat. The partner may still
  be to act, but must play the called card.
- **defender_behind:** a teammate still to act could trump instead. It is a
  wrong cell too (operator, 2026-12-19). The teammate may hold no trump, and
  trumping first spends a trump, not the trick. Priced below, failing off here
  costs about three quarters as much as in the last seat.
- **No control.** Played out, failing off loses in every cell and at every
  trick (§12.2).
- The point-fail positions are a subset of the fail positions, so the two
  families' scores overlap and are not added.

Code: `families.py` (`74b66d96`). The node set was built on the battery's own
called-ace deals (driver 1.0 θ₆, seeds 0–99,999), keeping only these two
families so reads replay short traces (`build_called_trick.py`):
`nodes_calledtrick_theta6_100k.jsonl`, 62,397 positions in 37,976 of the
100,000 deals. The standard node set predates the families and holds none of
them; the report skips a family a node set lacks. Files in
`runs/blunder_battery_202612/`; "per 100 deals" in this section means per 100
called-ace deals.

### 12.2 What it costs

Each cell played out both ways at 4,000 positions, θ₆ choosing the card and
playing on (`value_calledtrick_theta6.json`). Failing off minus trumping, in
score for the deciding seat, ± standard error:

| Cell | Positions per 100 deals | Fail card | Fail ace or ten |
|---|---|---|---|
| last_defender | 15.6 (point fail: 10.0) | −1.42 ± 0.03 | −1.57 ± 0.03 |
| defender_behind | 22.5 (point fail: 14.3) | −1.03 ± 0.03 | −1.10 ± 0.03 |

- **It costs at every trick.** The last defender's fail card costs 1.49 at
  trick 0, 1.21 at trick 2 and 0.83 at trick 4. With a defender behind, 1.08
  falling to 0.80.
- **It costs whether or not the called card is already on the trick:** the
  last defender loses 1.49 with the partner still to act and 1.38 with the
  called card already played.
- **At the positions where θ₄ actually fails off** (deployed probability ≥ 0.10)
  it costs less, 0.62 for the last defender and 0.60 with one behind. The
  model fails off where the mistake is smaller, but it is still a mistake.

### 12.3 Reads

Deployed probability of the named play, % (play temperature 0.5, band 1.0),
and score missed per 100 called-ace deals against always trumping:

| Checkpoint | Fail: last | Fail: behind | Point fail: last | Point fail: behind | Missed: fail | Missed: point fail |
|---|---|---|---|---|---|---|
| 1.0 θ₀ (league) | 5.1 | 8.0 | 3.8 | 4.8 | 2.99 | 1.35 |
| 1.0 θ₂ | 1.7 | 2.6 | 0.5 | 0.9 | 0.97 | 0.22 |
| 1.0 θ₄ | 1.5 | 2.4 | 0.3 | 0.7 | 0.88 | 0.16 |
| 1.0 θ₆ = 1.1 | 2.1 | 2.6 | 0.4 | 0.8 | 1.06 | 0.19 |
| 2.0 θ₀ (league gen 8) | 1.6 | 2.6 | 0.5 | 0.9 | 0.96 | 0.22 |
| 2.0 θ₁ | 2.9 | 4.1 | 1.5 | 2.2 | 1.58 | 0.57 |
| 2.0 θ₂ | 2.8 | 3.8 | 1.8 | 2.5 | 1.51 | 0.67 |
| 2.0 θ₃ | 3.0 | 4.0 | 1.6 | 2.7 | 1.58 | 0.67 |
| 2.0 θ₄ | 3.1 | 4.2 | 1.5 | 2.4 | 1.65 | 0.61 |

- **1.1 reads the same as 1.0's θ₆:** the pick-seat change leaves these plays
  alone.
- **The two lines move in opposite directions.** 1.0's league ended high, and
  its first two iterations cut fail-off by two thirds. 2.0's league ended at
  1.0's best, and 2.0's first iteration raised it by half and the point
  fail-off two- to threefold. Iterations 2–4 held it there.
- **θ₁ before and after its bidding phase reads the same,** so the distillation
  did it, not the bidding phase.
- **It is small in score:** θ₄ leaves 0.6 more per 100 called-ace deals than
  1.1, about 0.003 a deal across both modes, against θ₄'s +0.020 composite
  lead over 1.1. It is a mistake a player at the table can see, which is why it
  matters.

Reads: `read_calledtrick_<label>.json`.

### 12.4 Does the search teach it

`search_called_trick.py` runs 2.0's corpus search (3 replicates × 256
iterations, rollout depth 1, plays weighted at 0.25, the policy's bury, up to
2,048 worlds) and the label-only target (η 0.014, clip ±8) at sampled
positions of the `called_trick_fail` family. There are four groups of 150: a
random sample of each cell, and a sample of each cell's slips (deployed
probability ≥ 0.10 for the checkpoint being searched). The random samples are
the same positions for both checkpoints. "Prior" is the raw policy (temperature
1), the distribution the target tilts. "Edge" is the search's best trump minus
its best fail, in score.

| Searcher | Group | Fail-off: prior → target | Point fail: prior → target | Edge | Edge ≤ 0 | Target raises fail-off |
|---|---|---|---|---|---|---|
| 2.0 θ₀ | last_defender, random | 0.6% → 0.7% | 0.2% → 0.1% | +1.29 ± 0.05 | 1% | 1% |
| | defender_behind, random | 3.7% → 2.7% | 0.3% → 0.2% | +0.81 ± 0.04 | 5% | 3% |
| | last_defender, slips | 71% → 47% | 15% → 9% | +0.44 ± 0.07 | 27% | 24% |
| | defender_behind, slips | 63% → 39% | 13% → 11% | +0.37 ± 0.05 | 27% | 24% |
| 2.0 θ₄ | last_defender, random | 2.3% → 1.0% | 0.8% → 0.2% | +1.32 ± 0.06 | 1% | 1% |
| | defender_behind, random | 5.5% → 3.2% | 1.6% → 0.5% | +0.91 ± 0.05 | 3% | 1% |
| | last_defender, slips | 64% → 34% | 21% → 9% | +0.53 ± 0.07 | 20% | 15% |
| | defender_behind, slips | 53% → 26% | 18% → 9% | +0.52 ± 0.06 | 20% | 19% |

- **The search prefers trumping, and by about what play-outs say.** θ₄'s
  random-sample edges, +1.32 and +0.91, sit beside the cells' played-out
  +1.42 and +1.03. At positions with both measures the search averages +0.86
  against +0.77 played out, correlation 0.37 with single play-outs.
- **θ₀'s targets did not teach failing off.** At the same random positions
  they keep fail-off at or below θ₀'s prior, as θ₄'s do. At θ₀'s slips they cut
  it by a third.
- **The search is weakest where the policy slips.** A fifth to a quarter of
  slip positions have the search's best fail ahead of its best trump, and
  there the target raises fail-off. Played out, trumping still wins at these
  positions by 0.6. And with edges near 0.4–0.5 and η 0.014, the target leaves
  26–47% on failing off where the policy already fails off.
- **Limits.** These are 1.0 θ₆'s positions, not the corpus's own. The
  searches use the corpus settings, which have not changed since iteration 1
  (`program.log`).

### 12.5 The corpus's own targets

Every corpus row keeps the observation, the hidden cards, the act-time
policy and the committee's Q, so the label-only target each row trained on
can be rebuilt exactly (`corpus_called_trick.py`). The scan takes every
searched row where a defender (called-ace mode, not alone) is void in a
led fail suit and holds both trump and fail, and splits it by whether it is
the called-trick decision of §12.1 and, if not, by who holds the trick and
whether it has been trumped. "Mass moved" is the sum over rows of target
minus prior on failing off: positive pushes the student toward failing
off. 1.0 trained on blended targets, so its columns are what the label-only
tilt (η 0.014) would have taught from the same rows, as in the ablation's
plain arm.

| Rows (searched) | 2.0 iteration 1 | 2.0 iteration 2 | 1.0 iteration 1 | 1.0 iteration 4 |
|---|---|---|---|---|
| Called trick: rows, fail-off prior → target | 1,334: 4.9% → 2.7% | 1,531: 7.0% → 3.6% | 1,556: 8.7% → 2.7% | 1,534: 3.0% → 1.4% |
| Called trick: mass moved | **−29** | −51 | **−93** | −26 |
| Teammate holds it, trumped | +55 (57% → 65%) | +39 | +37 | +26 |
| Teammate holds it, untrumped | +50 (8.0% → 12.4%) | +70 | +34 | +44 |
| Picker's side holds it, trumped | +30 (31% → 34%) | +13 | +2 | +6 |
| Picker's side holds it, untrumped | +25 (18% → 23%) | +11 | +2 | +15 |
| **Other void follows: mass moved** | **+159** | +132 | **+75** | +91 |

- **Iteration 1's targets lowered fail-off at every called-trick position
  class** (split by cell, by whether the called card is in, and by who holds
  the trick; six classes, every one negative). The corpus did not teach the
  mistake where it happens.
- **Everywhere else a void defender was pushed toward failing off,** with
  five times the mass. Much of that is right: throwing fail on a trick a
  teammate holds is schmearing. But 55 of it came from tricks the picker's
  side holds, which look like the called trick except for the rule that the
  called card must come.
- **1.0's iteration 1 faced the opposite balance.** Its league ended failing
  off at 8.7% here, so the called-trick rows pulled three times harder toward
  trumping, and its picker's-side rows barely moved. 2.0's league already
  trumped, leaving the called-trick rows little to correct.
- **1.0's iteration 4 had 2.0's balance** (−26 against +91) and did not learn
  the mistake: 1.0 θ₄ reads 1.5 / 2.4, from θ₂'s 1.7 / 2.6. Whether that was the
  blend is §12.7.

### 12.6 Where in the distillation

2.0's iteration 1, read at its distillation checkpoints. Epochs 1–6 train
everything at 3e-5; epochs 7–10 train only the bilinear pointer at 1e-3 with
the encoder frozen. The candidate is epoch 10.

| Checkpoint | Fail: last | Fail: behind | Point fail: last | Point fail: behind | Missed: fail | Missed: point fail |
|---|---|---|---|---|---|---|
| θ₀ | 1.6 | 2.6 | 0.5 | 0.9 | 0.96 | 0.22 |
| epoch 1 | 3.4 | 4.5 | 2.2 | 2.6 | 1.81 | 0.75 |
| epoch 6 | 2.4 | 2.8 | 1.1 | 1.2 | 1.18 | 0.36 |
| epoch 10 = θ₁ | 2.9 | 4.1 | 1.5 | 2.2 | 1.58 | 0.57 |

- **The jump comes in the first epoch,** before the student could have fitted
  any one position's label closely. That fits the broad push of §12.5 moving
  "void, so throw fail" everywhere, not these positions' own labels, which
  point the other way.
- **The rest of the first phase takes back two thirds of it, and the pointer
  phase puts most of it back,** mostly in the defender_behind cells.
- **The held-out fit agrees.** 2.0's held-out target KL improves 8% over
  iteration 1 (0.137 → 0.126) and gets worse in the pointer phase (0.1235 at
  epoch 6, 0.1256 at epoch 10). It slips there again in iterations 3 and 4.
  1.0's blended iterations keep improving through epoch 10 (iteration 1:
  0.134 → 0.098). The pointer phase is fitting something in 2.0's targets that
  does not carry to held-out rows.

### 12.7 The blend

The pooling ablation's arms (`Pooling_Ablation_202611.md` §3, §8.1) are
single distillations of 1.0's iteration 1 and iteration 4 corpora that
differ only in the advantage the tilt reads: R is 1.0's blend (two
distillation seeds), P14 and P149 the node's own search Q alone at a
matched dose (2.0's target), P the label alone at R's η, M the pooled model
alone. Read on these positions:

| Checkpoint | Fail: last | Fail: behind | Point fail: last | Point fail: behind | Missed: fail | Missed: point fail |
|---|---|---|---|---|---|---|
| 1.0 θ₀ (start of iteration 1) | 5.1 | 8.0 | 3.8 | 4.8 | 2.99 | 1.35 |
| R_s0 | 2.8 | 4.2 | 1.7 | 2.1 | 1.62 | 0.59 |
| R_s1 | 2.0 | 3.4 | 1.1 | 1.7 | 1.23 | 0.44 |
| P14 (label only) | 3.3 | 5.0 | 2.1 | 2.5 | 1.88 | 0.72 |
| P (label only, R's η) | 3.4 | 5.2 | 2.0 | 2.6 | 1.96 | 0.73 |
| M (model only) | 2.7 | 4.5 | 1.4 | 2.1 | 1.65 | 0.55 |
| 1.0 θ₁ (as run) | 2.5 | 3.9 | 1.5 | 1.9 | 1.47 | 0.53 |
| 1.0 θ₃ (start of iteration 4) | 1.6 | 2.4 | 0.4 | 0.7 | 0.92 | 0.18 |
| R_s0 | 1.4 | 2.3 | 0.3 | 0.6 | 0.83 | 0.15 |
| R_s1 | 1.4 | 2.2 | 0.4 | 0.8 | 0.83 | 0.18 |
| **P149 (label only)** | **1.7** | **2.9** | 0.4 | **1.0** | **1.05** | 0.22 |
| 1.0 θ₄ (as run) | 1.5 | 2.4 | 0.3 | 0.7 | 0.88 | 0.16 |

The battery's standard errors (±0.01–0.02 on score missed) count node
sampling only. Training-seed spread is the real floor: 0.39 between the two
R seeds at iteration 1, 0.00 at iteration 4.

- **At iteration 4, the regime 2.0 is in, the blend cleans this mistake and
  the label-only target teaches it.** From θ₃ both R seeds lower score missed
  (0.92 → 0.83); P149 raises it (→ 1.05). P149 against R is +0.22 per 100
  called-ace deals with the two R seeds identical, mostly in the
  defender_behind cells (2.9% against 2.2–2.3%). The corpus here had 2.0's
  balance (§12.5): the blend is what kept 1.0 from following it.
- **At iteration 1 every arm improves from θ₀'s 5–8%,** and the label-only
  arms improve least: P14 is 0.26 and 0.64 behind the two R seeds, with a
  seed spread of 0.39. The model-only arm is as good as R.
- **The blend accounts for about a fifth of 2.0's damage.** Removing it moved
  1.0's θ₃ by +0.13 per 100 called-ace deals. 2.0's iteration 1 moved θ₀ by
  +0.63, from the same starting rate. Two differences can make up the rest.
  2.0's corpus pushed void defenders toward failing off harder (+159 against
  +91, and +55 against +21 on tricks the picker's side holds, §12.5). And
  2.0's pointer phase fits targets that do not carry to held-out rows
  (§12.6).
- **Strength did not separate the arms** (`Pooling_Ablation_202611.md` §7.4,
  §8.5: P149 − R_s0 = −0.0001 ± 0.0007). This mistake is below what a
  head-to-head resolves, which is what the battery is for.

### 12.8 Reading

1. **The search is right here.** It prefers trumping by about what play-outs
   say, at fixed positions (§12.4) and at every class of the corpus's own
   called-trick rows (§12.5).
2. **2.0's iteration 1 learned the mistake by generalisation.** Its targets
   pushed void defenders toward failing off elsewhere five times harder than
   they pushed toward trumping on the called trick. The student moved the
   called trick with the rest in its first epoch (§12.6).
3. **The blend resists that,** at 1.0's iteration 4 and, less clearly, at
   iteration 1. How is not established. The advantage model is fitted on
   θₖ's frozen features, so its pooled estimate for a row cannot be dragged
   by the trunk update the way the student's own pooling can. The blend also
   makes targets easier to fit (`Pooling_Ablation_202611.md` §8.4).
4. **It is not the whole story.** By the 1.0 arms, restoring the blend would
   undo about a fifth of iteration 1's damage. Restarting 2.0's policy
   iteration on the blend needs a direct read first: 2.0's iteration 1
   distilled again on its own corpus with the blend (the advantage model is
   at tag `pipeline-1.0`), and the same with the epoch 6 candidate (no pointer
   phase), read on the battery and this node set. **Done in §12.10: on 2.0's
   own corpus the blend does nothing measurable.**

Searches, corpus scans and the reads of this section:
`runs/blunder_battery_202612/` (`search_called_trick.py`,
`corpus_called_trick.py`, `build_called_trick.py`, `corpus_calledtrick_*.json`,
`search_calledtrick_*.jsonl`, `read_calledtrick_*.json`).

### 12.9 Engine bug found on the way

`game.get_callable_cards` offers all three fail tens when the picker holds
all three fail aces, including a ten the picker holds. The picker can then
call itself and play a hidden alone. One position in the node set comes from
one (deal 73,941: the picker held A♣, A♠, A♥ and 10♠, and called 10♠). It is
left out of the searches and is too rare to move a rate. The fix is to drop held tens from the
callable list, in the app and in training (operator, 2026-12-19, after this
analysis). A picker holding all three fail aces and all three fail tens would
then have to call a king or go alone. Calling a king would need a new output
in the network, which is not worth it for a hand that rare.

### 12.10 The blend on 2.0's own corpus (2026-12-20)

§12.8 asked for a direct read: 2.0's iteration 1 distilled again from its
own corpus with 1.0's blend, with and without the pointer phase. The
advantage model, cross-fit and blend were restored as an option of the 2.0
pipeline (`policy_iteration.py fit`, then `target --advantage pooled`;
branch `bssd-restore`, `f9294d86`, unmerged). Its default path is
bit-identical to main's. Three arms, each read at epoch 6 (end of the
whole-network phase) and epoch 10 (after the pointer phase, the candidate):

- **L0:** the run's own iteration 1, label-only target (η 0.014).
- **L1:** the same command with distillation seed 1, to measure seed spread.
- **B0:** the blend. The fit was healthy: best epoch 29, held-out fit error
  4.1e-4 against a label-noise floor of 4.6e-5, median γ 0.74. η is 0.0104,
  which matches L0's median target KL (0.031).

The blend barely changed the corpus's push (§12.5). On the called trick it
moved −28.3 of mass against label-only's −28.9; on other void follows it
moved +152.6 against +158.9.

**Called-trick reads** (score missed per 100 called-ace deals; θ₀ 0.96 /
0.22):

| Arm | Fail, epoch 6 | Fail, epoch 10 | Point fail, epoch 6 | Point fail, epoch 10 |
|---|---|---|---|---|
| L0 | 1.18 | 1.58 | 0.36 | 0.57 |
| L1 | 1.40 | 1.73 | 0.46 | 0.65 |
| B0 | 1.16 | 1.56 | 0.35 | 0.59 |

**Standard battery** (score missed per 100 deals; the node set and pricing of
§4):

| Family | L0 e6 | L0 e10 | L1 e6 | L1 e10 | B0 e6 | B0 e10 |
|---|---|---|---|---|---|---|
| over_trump | 1.67 | 1.63 | 1.69 | 1.72 | 1.63 | 1.65 |
| schmear | 0.35 | 0.35 | 0.41 | 0.41 | 0.35 | 0.37 |
| speculative_schmear | 1.37 | 1.18 | 1.10 | 1.06 | 1.40 | 1.14 |
| over_take | 1.12 | 1.11 | 1.05 | 1.10 | 1.12 | 1.09 |
| trump_lead | 0.30 | 0.35 | 0.31 | 0.36 | 0.28 | 0.35 |
| called_suit_lead | 0.57 | 0.55 | 0.56 | 0.57 | 0.53 | 0.50 |
| **Sum** | 5.38 | 5.17 | 5.12 | 5.22 | 5.31 | 5.10 |

**Strength:** direct head-to-head against L0's epoch 10 (θ₁), in score per
deal, 16,000 duplicate deals a mode:

| Arm | Epoch 6 | Epoch 10 |
|---|---|---|
| L0 | −0.0036 ± 0.0018 | 0 |
| L1 | −0.0083 ± 0.0022 | −0.0049 ± 0.0022 |
| B0 | −0.0087 ± 0.0023 | −0.0045 ± 0.0020 |

Convention probes (500 games) agree in every arm: trick-0 defender trump
leads 0%, partner trump leads 97–99%, trick-0 called-suit leads 86–92%.

- **The blend is inside the seed spread on every read.** At epoch 10, B0
  ties L1 in strength and on the called trick, and its battery sum is lower
  than L0's by less than L0 and L1 differ. At 1.0's iteration 4 the blend
  cleaned this mistake (§12.7); on 2.0's iteration 1 it does not. The target
  estimator is not 2.0's bottleneck here.
- **The pointer phase is a trade.** In every arm it costs about 0.4 per 100
  called-ace deals on the called trick and gains about 0.004 a deal (0.4 per
  100 deals) in strength. Most of the battery's share of that gain is
  speculative schmear (L0 1.37 → 1.18, B0 1.40 → 1.14). Even at epoch 6, no
  arm gets back to θ₀.
- **Seed spread is a fifth of an iteration.** The run's own θ₁ beats its seed
  1 rerun by 0.005 a deal (2.2 SE), about 15% of iteration 1's +0.031 gain.
  θ₁ was a favourable draw. Single-seed arms need reading against that.
- **Held-out target KL** is lower for B0 than for the label-only arms
  (0.110 at epoch 6) and it too slips in the pointer phase (0.111 at epoch 10).
  The targets differ, so the levels do not compare across arms.

Reading: neither the blend nor dropping the pointer phase gives the
called-trick back, so restarting policy iteration on either is not
supported. Since the corpus's targets push void defenders toward failing off
the same way under both estimators, the next question is what the search
labels. Some of the pushes it makes are wrong: at slip positions, a fifth to
a quarter of its labels prefer a fail that play-outs reject (§12.4). Whether
the pushes on neighbouring tricks are right has not been measured.

Files: `runs/bssd_ablation_202612/` (`README`, `report_standard.txt`,
`read100k_*.json`, `read_calledtrick_*.json`, `h2h_*_vs_L0e10.json`; the
fitted model and distillations under `B0/` and `L1/`).

### 12.11 Plan: why the search labels these decisions wrong (2026-12-20)

§12.10 rules out the target estimator, so the question moves to the labels.
Two sets of labels are in doubt:

- **On the called trick:** at slip positions the search prefers the fail a
  fifth to a quarter of the time, where play-outs prefer trumping by about
  0.6, and its edges near 0.4–0.5 leave 26–47% of the target on failing off
  (§12.4).
- **On neighbouring void follows:** iteration 1's targets push void
  defenders toward failing off on tricks the picker's side holds (+55 of
  mass, against +4 in 1.0's iteration 1, §12.5). Whether that push is right
  has not been measured.

What is known going in:

- **Budget is not it.** At the wrongly labelled slips the best trump
  averages 52–63 visits against the best fail's 118; these trumps are not
  starved.
- **These positions are thin in trump:** 1.4 trumps on average where the
  label is wrong, against 2.4 where it is right. Trumping usually spends the
  defender's last trump.
- **The corpus's leaf** is one further move for the deciding seat, then the
  oracle critic in the sampled world. The oracle sees every hand.
- **A corpus game replays exactly** from the manifest seed and the recorded
  actions, so any row can be played out from its real deal.
- **Cost:** about 16 CPU-seconds a search at corpus settings, 35 minutes
  per 1,000 searches on 8 workers.

Candidate causes, ranked by how well they fit:

1. **The oracle leaf overvalues a kept trump.** To a player who sees every
   hand, a last trump saved for later is worth more than to a real player.
   That favours failing off exactly where trumping spends the last trump.
2. **Self-modelled play after the trick.** The policy plays every later
   move in the tree and the rollout; if it plays badly after trumping,
   trumping looks worse than it is.
3. **The worlds.** The 0.25 play weighting or the policy's bury may misjudge
   who can still over-trump, or which seat is the partner.
4. **Committee noise.** A wrong sign may be within the replicates'
   disagreement, which the saved records do not keep.

**Stage 1: audit the labels on the corpus's own rows.** No new search: the
labels and targets are rebuilt from iteration 1's corpus (θ₀ searched).

- **Classes.** The called trick, by cell. Every other void follow, by who
  holds the trick, whether it is trumped, and, when trumped, whether the
  defender's best trump can win it. The last split is new: failing off is
  often right when the defender cannot win.
- **Sample.** 400 random searched rows a class, plus up to 200 more where
  the search's best fail beats its best trump.
- **The check.** The row's best trump and best fail by the search's Q, each
  played out from the real deal, every seat then playing its argmax. Twice:
  2.0 θ₀ playing on, and 1.1, so the check is not one policy's opinion. One
  argmax play-out a card is the battery's instrument (§3); a row is one draw
  of the hidden cards, so the reading is by class and by bin, never by row.
- **Outputs, per class.** The search edge (best trump minus best fail)
  against the played-out edge, by edge bin. The mass the target moves
  toward failing off. The push's worth: the moved mass times the played-out
  fail-minus-trump difference, per 100 rows, positive when the push gains
  score.
- **Gate.** If the pushes on neighbouring classes hold up when played out,
  the labels are mostly right and the student's generalisation is the fault;
  Stage 2 then fixes only the called-trick share. If they are wrong, Stage 2
  takes those rows too.

**Stage 2: decompose the wrong labels, one factor at a time.** About 300
wrongly labelled rows and 300 correctly labelled controls (to catch a change
that breaks good labels), searched again with the same seeds, saving each
replicate's Q:

| Arm | Change from the corpus search | Tests |
|---|---|---|
| A | none | reproduces the labels |
| B | leaf from the limited critic | 1 |
| C | rollout to the end of the hand, no critic | 1, 2 |
| D | search only the real deal | separates 3 from 1 and 2 |
| E | play weight 0 and 1; random bury | 3 |
| F | 1.1 for the other seats | 2 |
| G | 1,024 iterations (4,096 on 100 rows) | confirms budget is not it |
| H | 1.0's iteration 1 search settings | did 2.0's search changes cause the neighbouring push |

Readout per arm: the share of wrong signs corrected, how far the edge moves
toward the played-out edge, and harm on the controls. About 6–8 hours.

**Stage 3, only if an arm fixes the labels.** Search about 2,000 corpus rows
of every class with the fix and rescan the class mass (§12.5), with its cost
and its effect on the other battery families. A restart of policy iteration
on the fixed search is the operator's decision after that.

**Also:** the targets recomputed with the played-out edge in place of the
search's Q, to show how much of the leftover fail-off mass is the tilt's
dose rather than the search.

### 12.12 Stage 1: the labels are right (2026-12-20)

`label_audit.py` replays every game of iteration 1's corpus from the
manifest seed and the recorded actions (exact for every game checked, final
scores included) and classes each searched void-follow row (§12.11). The
population reproduces §12.5's masses exactly. Each sampled row's best trump
and best fail by the search's Q were played out from the real deal, every
seat on its argmax, under 2.0 θ₀ and under 1.1: 3,057 rows, 400 at random
per class (all rows where a class has fewer) plus up to 200 where the
search prefers the fail.

The population, every searched row (edge = best trump minus best fail, in
score; "within noise" = |edge| below its committee standard error):

| Class | Rows | Edge | Edge ≤ 0 | Within noise | Trumps held | Fail-off, prior → target |
|---|---|---|---|---|---|---|
| Called trick, last defender | 502 | +1.33 | 2% | 4% | 2.40 | 2.7% → 1.0% |
| Called trick, defender behind | 832 | +0.83 | 6% | 11% | 2.32 | 6.3% → 3.8% |
| Picker's side holds, untrumped | 506 | +0.06 | 47% | 52% | 2.10 | 17.7% → 22.7% |
| Picker's side holds, trumped, can over-trump | 881 | +0.53 | 27% | 26% | 2.23 | 19.4% → 20.3% |
| Picker's side holds, trumped, cannot | 382 | −0.21 | 69% | 65% | 1.56 | 59.2% → 64.8% |
| Teammate holds, untrumped | 1,120 | +0.04 | 42% | 54% | 2.05 | 8.0% → 12.4% |
| Teammate holds, trumped, can win | 418 | −0.35 | 71% | 39% | 2.23 | 41.5% → 55.0% |
| Teammate holds, trumped, cannot | 257 | −0.27 | 71% | 58% | 1.67 | 82.4% → 81.5% |

Played out (random sample). "Push's worth" is the mass the target moves
toward failing off times what failing off gains played out, per 100 rows:
positive means the push gains score.

| Class | Search edge | Played out, θ₀ | Played out, 1.1 | Push's worth, θ₀ / 1.1 |
|---|---|---|---|---|
| Called trick, last defender | +1.32 | +1.49 ± 0.08 | +1.50 ± 0.08 | +2.8 / +2.6 |
| Called trick, defender behind | +0.86 | +0.91 ± 0.09 | +0.94 ± 0.09 | +2.6 / +2.7 |
| Picker's side holds, untrumped | +0.06 | +0.12 ± 0.08 | +0.15 ± 0.08 | +3.7 / +4.1 |
| Picker's side holds, trumped, can over-trump | +0.51 | +0.63 ± 0.09 | +0.66 ± 0.09 | +6.5 / +5.1 |
| Picker's side holds, trumped, cannot | −0.21 | −0.20 ± 0.05 | −0.18 ± 0.05 | +2.3 / +2.9 |
| Teammate holds, untrumped | 0.00 | +0.03 ± 0.08 | +0.03 ± 0.08 | +5.3 / +5.8 |
| Teammate holds, trumped, can win | −0.35 | −0.43 ± 0.08 | −0.41 ± 0.08 | +18.3 / +11.8 |
| Teammate holds, trumped, cannot | −0.27 | −0.39 ± 0.08 | −0.34 ± 0.08 | +4.3 / +3.0 |

- **The search is calibrated in every class and every edge bin,** under
  both continuations. Where it prefers the fail on the called trick (57
  rows), failing off plays out better too: search −0.16, played out −0.11
  (θ₀) and −0.36 (1.1) in the (−0.5, 0] bin. On the other void follows
  every bin plays out within about 0.2 of the search.
- **The neighbour that looked suspicious is a real coin flip.** On untrumped
  tricks the picker's side holds, trumping is worth +0.12 played out; the
  search's near-even label is right.
- **Committee noise does not bias the labels.** Many rows sit within their
  own noise, but on average the signs come out right.
- **Every class's push gains score.** The largest, not over-trumping a
  teammate who can win (+18 per 100 rows), is the over-trump family 2.0
  improved on the battery.
- **This qualifies §12.4.** Its 0.6 played-out margin at the search's
  wrong-sign slips was read on the battery's own positions with θ₆'s
  likeliest trump and fail, not on the corpus's rows with the search's best
  cards. On the corpus's own rows the wrong-looking signs hold up.
- **Nearly all these decisions were searched:** 1,334 of 1,343 called-trick
  decisions and 3,564 of 3,596 others, so the student is not missing labels
  here.

Gate (§12.11): the pushes on the neighbouring classes hold up. The labels
are right, and iteration 1's student learned the called-trick mistake from
right labels. There is no wrong label for the planned Stage 2 to take
apart, so it is replaced.

**Stage 2, revised: the student.** The called trick's 1,334 rows are
outnumbered almost three to one by neighbouring rows whose right answer is
often to fail off. The one thing that separates them is the rule that the
called card must come to the trick (or is already on it). Cheapest first:

1. **Fit check.** On the called-trick rows and their neighbours, train and
   held-out (the distillation's own game split), the raw fail-off
   probability of θ₀, epoch 1, epoch 6 and θ₁ against the targets. It shows
   whether the student fails to fit these rows or fits them and does not
   carry the fit to held-out rows. Minutes.
2. **Class-weight distillation.** The called-trick rows' cross-entropy
   weighted ×4. The pipeline already carries a per-row target weight
   (`search_weight`), so the arm needs a rewritten copy of the targeted
   corpus and no code. Read on the called trick, the battery and strength.
   This is a diagnostic: it names one case, which the pipeline is meant not
   to do (operator, 2026-12-20). If it works, the question becomes which
   general rule would give the same weight without naming the case.
3. **Only if 2 fails:** an input or auxiliary feature for "the called card
   is still to come on this trick", a larger change.

**Stage 2.1 result: the student does not fit its own training rows on the
called trick.** `fit_check.py` reads each checkpoint's raw fail-off
probability (temperature 1) at the targeted corpus's rows on the
distillation's own game split. θ₀ reproduces the stored priors exactly.
Fail-off, %:

| Rows | Split | Prior (θ₀) | Target | Epoch 1 | Epoch 6 | θ₁ |
|---|---|---|---|---|---|---|
| Called trick, defender behind | train (748) | 6.29 | **3.51** | 9.50 | 6.27 | **8.84** |
| | held out (84) | 6.12 | 6.20 | 9.27 | 7.43 | 9.71 |
| Called trick, last defender | train (446) | 2.81 | **0.98** | 5.30 | 3.29 | **3.97** |
| | held out (56) | 1.43 | 1.23 | 2.75 | 2.26 | 2.70 |
| Teammate holds, untrumped | train (986) | 8.19 | 12.65 | 10.43 | 9.21 | 12.55 |
| Picker's side holds, untrumped | train (442) | 18.06 | 22.96 | 20.04 | 16.78 | 22.45 |
| Picker's side holds, trumped, can over-trump | train (791) | 18.95 | 20.19 | 22.08 | 17.92 | 20.32 |
| Teammate holds, trumped, can win | train (376) | 41.41 | 55.28 | 52.99 | 48.28 | 54.21 |

- **θ₁ fits the neighbouring classes' training targets to within a point
  and moves the called trick's away from theirs,** after ten passes over
  them. Its training called-trick rows end at 8.84% and 3.97% fail-off
  against targets of 3.51% and 0.98%, further from the target than θ₀
  started.
- **The first epoch moves every void follow toward failing off,** the
  called trick with them. The rest of the whole-network phase takes the
  called trick back to about θ₀ (and the neighbours partly back); the
  pointer phase moves both out again together.
- **So the student is not overfitting and failing to carry the fit to new
  rows.** It does not tell these rows from their neighbours at all, at this
  learning rate and with these features. Stage 2.2 asks whether more weight
  on them is enough to make it.

Files: `runs/label_audit_202612/` (`label_audit.py`, `fit_check.py`,
`rows_v2iter1.jsonl`, `sample_v2iter1.jsonl`, `playout_v2iter1.jsonl`,
`report_v2iter1.txt`, `fit_v2iter1.txt`).

### 12.13 Stage 2.2: weighting the called trick ×4 (2026-12-20)

Iteration 1's distillation run again from θ₀ on its own corpus with one
change: the 1,334 called-trick rows' target weight set to 4.0
(`weight_corpus.py`; mean target weight 1.027), seed 0 as L0. Read on the
called-trick node set, the standard battery, the fit check and head to head
against L0e10 (`run_W4.sh`).

Called-trick battery, score missed per 100 called-ace deals:

| | θ₀ | L0e6 | L0e10 | W4e6 | W4e10 | 1.1 |
|---|---|---|---|---|---|---|
| Fail off | 0.96 | 1.18 | 1.58 | 0.60 | 1.08 | 1.06 |
| Fail ace or ten off | 0.22 | 0.36 | 0.57 | 0.20 | 0.41 | |

Fit check, training rows, fail-off %:

| Rows | Target | θ₁ (L0e10) | W4e6 | W4e10 |
|---|---|---|---|---|
| Called trick, defender behind | 3.51 | 8.84 | 3.60 | 6.06 |
| (held out) | 6.20 | 9.71 | 5.27 | 7.65 |
| Called trick, last defender | 0.98 | 3.97 | 1.71 | 2.44 |
| Teammate holds, untrumped | 12.65 | 12.55 | 7.46 | 10.49 |
| Picker's side holds, untrumped | 22.96 | 22.45 | 15.12 | 20.32 |

Head to head against L0e10, duplicate, 32,000 deals, score per 100 deals:

| | All | Called | J♦ partner |
|---|---|---|---|
| W4e6 | −0.81 ± 0.21 | −1.40 ± 0.32 | −0.21 ± 0.27 |
| W4e10 | −0.54 ± 0.15 | −0.85 ± 0.23 | −0.23 ± 0.19 |

- **The weight closes the called trick's regression** on the battery: W4e10
  misses 1.08 per 100 deals, against 1.58 for L0e10, about θ₀ and 1.1. It
  carries to held-out rows, so it is not memorised.
- **The pointer phase still costs the same:** 0.47 between epochs 6 and 10,
  against 0.40 for L0. The weight lowers the curve; it does not stop the
  slip.
- **The neighbours pay for it.** θ₁ fit the two untrumped neighbours to
  within a point; W4 pulls both about 2 points off their targets toward
  trumping (5–8 at epoch 6). The student moves the untrumped void follows
  together, and the weight only chooses which side of that wins. A general
  rule such as weighting rows by how far the target moves from the prior
  would weight the neighbours more (+4.5 points against −2.8), the wrong way.
- **The standard battery is flat** (5.21 missed per 100 deals against
  5.17).
- **No strength gain shows.** W4e10 is −0.54 ± 0.15 against L0e10, where
  L1 (seed 1) reads −0.49 and B0 −0.45: every arm sits about here against
  that anchor, within the distillation's seed spread of about 0.5. The
  battery's 0.50 gain on the called trick does not appear above that.

Reading: the labels are learnable and the student can be pushed onto them,
but not without bending the rows it cannot tell them from. The weight is
not adopted: it names one case (operator, 2026-12-20), buys no measurable
strength and costs the neighbours. What the student lacks is the
distinction, which points at the representation.

Files: `runs/label_audit_202612/` (`weight_corpus.py`, `run_W4.sh`,
`run_W4.log`, `W4/`, `report_calledtrick_W4.txt`, `fit_W4.txt`,
`report_standard_W4.txt`, `h2h_W4e{6,10}_vs_L0e10.json`).

### 12.14 Plan: does the trunk know the called card is still to come (2026-12-20)

The production route for a missing distinction is a deterministic auxiliary
head the trunk learns to predict, never an input feature (operator,
2026-12-20), and an aux head is built only for an attribute a probe shows
the trunk lacks (CE_Teacher §20.8). The critic already predicts which trumps
have been seen (`seen_trump_mask`); widening it to the whole deck would
cover the called card without naming the case.

The probe: logistic regression on the shared 256-d `features` the pointer
reads, at every play decision of the targeted corpus's episodes, five folds
split by game. The pointer's trump-against-fail logit is linear in those
features, so linear decodability is the question; a small MLP probe beside
it separates "absent" from "present but not linear". Labels, all public:

1. **Called card seen**: played on an earlier trick or this one (called-ace
   mode, not alone, the decider not the partner).
2. **Called card to come**: the called suit led, untrumped, and the called
   card not yet on the trick or earlier ones. This is the rule the decision
   turns on, wider than the void-follow rows.
3. **Called trick against its neighbours**: the audited void-follow rows,
   called trick against the two untrumped neighbour classes.
4. **Controls**: one seen-trump bit (the existing aux head; should decode)
   and shuffled labels (should not).

Checkpoints: θ₀, θ₁, W4e10 and 1.1.

Gate:

- **Labels 1–3 decode well (AUC above about 0.95) under θ₁:** the trunk has
  the distinction and the pointer's readout or its training fails to use it.
  An aux head would not help; the next question is the readout.
- **They decode poorly where the seen-trump control decodes well:** the
  trunk lacks it, and the whole-deck seen mask is the arm, distilled from θ₀
  on iteration 1's corpus and read as W4 was.
- **1.1 decodes them and 2.0 does not:** the same, and it says where 1.1's
  better called trick comes from.

### 12.15 Stage 2.3: the trunk confuses the called trick with its neighbours (2026-12-20)

`probe.py` read θ₀, θ₁, W4e10 and 1.1 at the 23,424 defender play
decisions of the 3,904 episodes holding a classed void follow: the 256-d
summary features the play pointer reads, and the pointer's hand tokens
pooled over the hand, its trumps and its fail. Logistic regression on
standardised inputs (and a one-layer MLP beside it), five folds split by
game, AUC:

| Label | Rows | Trick only | θ₀ | θ₁ | W4e10 | 1.1 |
|---|---|---|---|---|---|---|
| Called card seen | 23,424 | 0.84 | 1.000 | 1.000 | 1.000 | 1.000 |
| Called card's trick (called-suit leads) | 3,971 | 0.81 | 0.995 | 0.995 | 0.995 | 0.997 |
| Led suit is the called suit (fail leads) | 10,267 | 0.55 | 0.85 | 0.85 | 0.85 | 0.85 |
| **Called trick against its neighbours** | 2,966 | 0.66 | 0.92 | 0.93 | 0.93 | **0.96** |
| Control: queen of clubs seen | 23,424 | 0.85 | 1.000 | 1.000 | 1.000 | 1.000 |
| Control: shuffled labels | 3,971 | 0.50 | 0.50 | 0.50 | 0.50 | 0.49 |

Features and tokens together; "trick only" is the trick number alone. On
the summary features alone the called suit decodes at 0.998 or better in
every model and each led suit at only 0.74–0.83, 1.1 included
(`probe_suits.py`). Seen at the class's row count still decodes at 1.000,
so the class's lower AUC is not its smaller sample.

- **The trunk knows the called card's state, but for free:** the partner's
  seat becomes an input the moment the called card falls. A seen-card head
  would teach what is already there.
- **What it holds weakly is whether the led suit is the called suit,** and
  the led suit is the weak half. That is not the whole story: 1.1's led suit
  is as weak and it still separates the decision better.
- **The distillation does not change the representation.** θ₀, θ₁ and W4
  read the same; W4's weight moved only the readout.

Per row, the checkpoint's own fail-off probability by quartile of the
probe's cross-validated score that the row is a called trick
(`probe_errors.py`), θ₁:

| Rows | Quartile | 1 (looks like a neighbour) | 2 | 3 | 4 (clearly the called trick) |
|---|---|---|---|---|---|
| Called trick | θ₁ fail-off | 8.9% | 7.6% | 7.0% | 4.6% |
| | target | 1.9% | 2.7% | 3.7% | 2.7% |
| Untrumped neighbours | θ₁ fail-off | 18.9% | 18.3% | 14.2% | 9.8% |
| | target | 16.6% | 17.2% | 15.2% | 13.5% |

- **The errors sit where the representation confuses the rows,** against
  the targets: flat targets on the called trick, and θ₁ 7 points over them
  where the row looks like a neighbour, 2 where it does not. The neighbours
  mirror it: those that look like a called trick fail off 4 points under
  their target. θ₀, W4 and 1.1 show the same slope (Spearman −0.18 to −0.36
  in every cell, p below 1e-10).
- So §12.13's spillover is located: it runs along the trunk's confusion
  between the called trick and the other untrumped void follows.

Gate (§12.14): the third case. The distinction decodes below 0.95 under
θ₁, the controls decode, and 1.1 holds it better. An aux head is
justified, but not the seen-card mask §12.14 had in mind; the gap is the
current trick, not the called card's history.

Files: `runs/label_audit_202612/` (`probe.py`, `probe_suits.py`,
`probe_errors.py`, `run_probe.sh`, `run_probe2.sh`, `probe_report.txt`,
`probe2_report.txt`, `probe_suits_report.txt`, `probe_errors_report.txt`,
`probe2_*.npz`).

### 12.16 Proposal: a trick-contents aux head (2026-12-20)

**The head.** On the critic's shared aux adapter, the seam every aux head
uses, so its gradient shapes the same `features` the play pointer reads:
five categorical slots over the card embedding's 34 ids (empty, the 32
cards, the face-down under):

- slot 0, the card led to this trick;
- slots 1–4, the card each other seat (relative seats 2–5) has played to
  it.

Each slot's logits are a query from a small adapter (as `trump_aux`) dotted
with keys from the shared card embedding, as `seen_trump_mask` scores its
trumps: `logit[s, c] = W_q,s(h) · W_k E[c]`. Loss: cross-entropy averaged
over the five slots, on play-phase action rows only.

- **General.** It names no situation: it is the current trick on every
  play decision of every mode. The led-card slot makes the leader's role
  explicit, which is what the probe finds missing.
- **Deterministic and already in the observation** (`trick_card_ids`,
  `leader_rel`). The label is computed from the state when the minibatch is
  built, so existing corpora need no rewrite, and the distillation and the
  league compute it the same way.
- **Unused at play,** like every aux head.

**The arm (T1).** Iteration 1's distillation again from θ₀ on its own
corpus, seed 0, no weighting, with the head:

1. Fit the new head alone on θ₀ with the trunk frozen, so a random head's
   first gradients do not jolt the trunk. It should reach near-perfect
   accuracy, since the answer is in the input.
2. Distil as L0. The whole-network phase trains the aux heads on every row;
   the pointer phase is head-only and does not touch it.
3. Read as W4: the probe and its quartile table, the fit check, both
   batteries, head to head against L0e10.

Success: the class probe rises toward 1.1's 0.96, the quartile slope
flattens, the neighbours stop moving with the called trick, and the called
trick improves without the weight.

**Costs and risks.**

- An architecture change: a registered variant or flag, loading older
  checkpoints with the head missing, the golden gate, and a
  `Changes-Network-Outputs:` trailer.
- The led-card slot is the best-motivated target, not a proven one: 1.1
  separates the decision better with an equally weak led suit.
- Six epochs at 3e-5 may not reshape the trunk. If the probe moves but play
  does not, the head belongs in the league phase, which means a restart.

### 12.17 Stage 2.4: the head installs the distinction, the policy ignores it (2026-12-20)

**Built** on branch `trick-aux-head` (unmerged), as `perceiver-recall-v2-trick`.
`perceiver-recall-v2` and every other architecture are bit-identical under
the golden gate.

- The card-table scorer behind the call head's two-tower and
  `seen_trump_mask` is now one function, and the new head is a third user.
- Checkpoint migration grafts fresh critic heads.
- The distillation gained a head-only warm-up phase (`--warmup-epochs`,
  `--warmup-prefix`, `--warmup-lr`).

θ₀ was migrated onto the new architecture inertly (action-probability
divergence 0), warmed up for 2 epochs at 1e-3, then distilled as L0.

**The head learns, and the trunk now separates the rows.**

- Trick loss: 3.59 → 1.31 over the warm-up, and on held-out rows 1.16 →
  0.57 by the end of the whole-network phase, still falling.
- Held-out target KL at epoch 6: 0.1293 (L0 0.1235).
- The probe (§12.15) on T1e10 against θ₁:

  | Probe target, AUC | Linear, θ₁ | Linear, T1e10 | MLP, θ₁ | MLP, T1e10 |
  |---|---|---|---|---|
  | Called trick against untrumped neighbours | 0.927 | 0.942 | 0.935 | 0.992 |
  | Led suit is the called suit | 0.850 | 0.884 | 0.856 | 0.990 |

  1.1 reads 0.96 on the class probe, linear. The head installed the
  distinction, mostly in a form a linear read does not reach, which is
  also the form the bilinear pointer reads.

**Play does not move.**

| Score missed per 100 called-ace deals | L0e6 | L0e10 | W4e10 | T1e6 | T1e10 |
|---|---|---|---|---|---|
| Called-trick fail | 1.18 | 1.58 | 1.08 | 1.25 | 1.63 |
| Called-trick point fail | 0.36 | 0.57 | 0.41 | 0.35 | 0.56 |

- The fit check on training rows, at T1e10:
  - defender behind: 8.92% fail against a 3.51% target (θ₁ 8.84%);
  - last defender: 3.98% against 0.98% (θ₁ 3.97%);
  - the neighbours stay on target (teammate untrumped 11.96% against 12.65%,
    picker side 22.64% against 22.96%).
- The quartile slope of §12.15 flattens (Spearman −0.22), but the error
  stays.
- The standard battery: T1e10 5.08 score missed per 100 deals (L0e10 5.17);
  T1e6 5.31.
- Head to head against L0e10, 16,000 deals:
  - T1e6: −0.96 ± 0.23 score per 100 deals (called-ace −1.64, J♦ −0.28);
  - T1e10: −0.83 ± 0.21 (called-ace −1.55 ± 0.32, J♦ −0.12 ± 0.26),
    deviating on 17.6% of decisions.

  The other arms against L0e10: W4e10 −0.54, L1 −0.49, B0 −0.45.

**Reading.** The representation was not the binding constraint, and the
head is not adopted.

- With the distinction now decodable at 0.99, the student still misses
  these targets by the same margin as θ₁.
- The bottleneck is the training signal:
  - the called-trick rows are 0.9% of the targeted rows (1,334 of 146,323);
  - their targets move about 3 pp of mass from the prior;
  - the loss weighs probability, while the game weighs score.
- θ₀ missed 0.96 here (§12.10), so the distillation un-teaches the
  decision, because nothing in the loss says the decision is expensive.
- A restart on the new architecture is not warranted on this evidence.

**Proposal: weight each targeted row by its stakes.** The rule is general:
a row's weight is the spread of its search Q (max − min over the legal
plays), normalised to mean 1 over the targeted rows. This is the existing
per-row `search_weight`, so there is no code change, and it names no
situation. On iteration 1's corpus (`weight_stakes.py`):

| Row class | Rows | Mean weight |
|---|---|---|
| Called trick | 1,334 | 1.89 |
| Trumped neighbours | 1,938 | 1.28 |
| Untrumped neighbours | 1,626 | 0.87 |
| Everything else | 141,425 | 0.99 |

- The called trick gets 2.2× its untrumped neighbours' weight, where W4 gave
  4× and bent the neighbours.
- The weights are heavy-tailed:
  - median 0.46, 99th percentile 8.6, maximum 27.8;
  - the top 1% of rows carry 12% of the weight;
  - 1,580 rows weigh zero (every play ties);
  - the effective sample size is 26% of the rows.

  Low-stakes rows lose almost all their pull: that is the point of the rule,
  and the head-to-head says whether it costs.

**The arms.** Both distill iteration 1 from θ₀, seed 0, on the
stakes-weighted corpus, and are read as W4 and T1 (both batteries, the fit
check, head to head against L0e10):

- S0: on `perceiver-recall-v2`;
- S1: on `perceiver-recall-v2-trick` with T1's warm-up, which tests
  whether a sharper representation stops the weight bleeding into the
  neighbours.

Success is the called trick at W4's level or better without the
neighbours moving, and the head-to-head at or above L0e10. (Corrected in
§12.18: the bar is θ₀, and the head-to-head is judged against the seed
spread.)

Files: `runs/label_audit_202612/` (`T1/`, `run_T1.sh`,
`report_calledtrick_T1.txt`, `fit_T1.txt`, `probe2_T1.txt`,
`probe_errors_T1.txt`, `report_standard_T1.txt`, `h2h_T1e*_vs_L0e10.json`,
`weight_stakes.py`).

### 12.18 What causes the interference, and the decision tree (2026-12-20)

**Ruled out.**

| Candidate cause | Evidence against | Where |
|---|---|---|
| Wrong labels | Play-outs agree with the search's labels | §12.12 |
| The target estimator | The blend changes nothing measurable | §12.10 |
| Overfitting | The training rows are not fit either | §12.12 |
| A missing representation | Decodable at 0.99 under T1, play unchanged | §12.17 |
| Network size | 1.1, about the same size, separates the rows better | §12.15 |

**Two mechanisms, one per phase of the distillation.**

1. **The whole-network phase: the signal is too weak.**
   - The called-trick rows are 0.9% of the targeted rows, and the loss weighs
     probability, not score.
   - The first epoch moves every void follow toward failing off; the rest of
     the phase pulls the called trick only part of the way back.
   - T1e6 (1.25) is no better than L0e6 (1.18): with the nonlinear pointer
     trainable and the features separable, the phase still does not use the
     distinction.
   - W4 shows more pull moves the rows, but at epoch 6 it bends the
     neighbours 5–8 points.
   - At this step budget the network moves the cheap shared feature ("void,
     untrumped") before the costly separating one: simplicity bias (Shah et
     al. 2020).
2. **The pointer phase: the readout is restricted.**
   - The phase trains the bilinear `U`, `V` on frozen features, a linear read
     of them. The linear separability is 0.93–0.94, while T1 reaches 0.99
     through an MLP.
   - Every arm loses 0.38–0.48 per 100 called-ace deals on the called trick
     there:

     | Arm | Epoch 6 | Epoch 10 |
     |---|---|---|
     | L0 | 1.18 | 1.58 |
     | W4 | 0.60 | 1.08 |
     | T1 | 1.25 | 1.63 |

   - The phase gains about 0.4 score per 100 deals overall by fitting the
     large classes, and the called trick pays for it. This is the picture in
     DFR (Kirichenko et al. 2022): a last layer retrained on imbalanced data
     learns the majority's rule.

**Forgetting** frames the same thing from θ₀'s side: θ₀ missed 0.96, and
nothing in the distillation protects behaviour its targets barely mention.

**The S arms' bar, corrected.** W4's called-trick number shows the decision
can be learned; it is not a target. L0e10 is a favourable draw: L1, its
seed-1 rerun, reads −0.49 against it, and every arm so far sits there. S
passes when all three hold:

- the called trick returns toward θ₀'s 0.96 (fail-off at 1.1 or less);
- the untrumped neighbours stay within 1.5 points of their targets on the
  fit check's training rows;
- the head-to-head against L0e10 is no worse than L1's −0.49.

**Test A: the readout fit** (`readout_fit.py`).
- The play logits are rebuilt from the frozen adapted features and hand
  tokens of L0e6 and T1e6. The rebuild must match the checkpoint within
  1e-3.
- Five readouts are fitted to every targeted training row's target, at the
  distillation's rows per step and learning rate, and read at 4 epochs (the
  pointer phase's length) and 20:

  | Readout | Trains | Row weights |
  |---|---|---|
  | `UV` | the bilinear `U`, `V` only (the pointer phase itself) | uniform |
  | `UV-stake` | `U`, `V` | stakes |
  | `ptr` | the whole pointer | uniform |
  | `mlp` | the pointer plus a residual MLP over [features, token] | uniform |
  | `mlp-stake` | the pointer plus the MLP | stakes |

- Faithfulness: `UV` from L0e6 at 4 epochs should land near L0e10's fit
  (8.84% and 3.97% on the called trick's training rows).
- A readout **fits both** when, at 20 epochs on training rows:
  - the called trick is within 1 point of its targets (defender behind 4.5%
    or less, last defender 2.0% or less);
  - both untrumped neighbours are within 1.5 points of theirs.
- It reports the held-out rows, the overall KL and the expected regret too,
  so a readout cannot pass by giving up the other rows.

**Test B: weight interpolation (WiSE-FT, Wortsman et al. 2022)**
(`interpolate.py`, `run_B.sh`).
- The mixes are (1 − α)·θ₀ + α·θ₁, at α = 0.25, 0.5 and 0.75.
- Each is read on both batteries and head to head against L0e10; θ₀ is read
  head to head too, as the endpoint.
- A **free path** is a mix whose called trick misses 1.1 or less and whose
  head-to-head is no worse than −0.49.

**The decision tree.**

```
S0/S1 -- judged on the battery and the fit check; h2h as a guard
|
+- Called trick recovers, neighbours hold -> score-aware weighting (cause 1):
|     adopt stakes weighting in the recipe; A still says whether the
|     pointer phase costs more than it must.
+- Recovers, neighbours bend (W4 again) -> the coupling is structural:
|     +- S1 bends less than S0 -> the representation helps once the signal
|     |     is there: head plus weighting; the restart case strengthens.
|     +- No difference -> A decides.
+- No change -> stakes misallocate (they also reward rows played right):
      regret weighting, then A.

A
+- Only the MLP fits both   -> cause 2: the pointer phase's read is the limit.
+- UV fits both when weighted -> cause 1 in the pointer phase too: weight it.
+- Nothing fits both        -> the features do not carry the target split:
                               back to the trunk (aux route, longer trunk phase).

B
+- A free path exists       -> anchored distillation is the cheap general fix.
+- Strength and called trick trade linearly -> rely on A's branch.
```

**Fixes by cause**, cheapest and most general first:

- **Cause 1, weak or misallocated signal** (recipe only, no restart):
  - stakes weighting, if S passes;
  - regret weighting: each row by the student's expected score missed,
    Σ π(a)(Q_max − Q(a)), as in Just Train Twice (Liu et al. 2021) and
    focal loss. It targets rows the student plays wrong, where stakes also
    reward rows it plays right;
  - either weighting in the pointer phase too.
- **Cause 2, a restricted readout** (recipe first, architecture if needed):
  - rebalance the pointer phase;
  - let it train the additive pointer too;
  - anchor it to the epoch-6 policy;
  - or drop it and recover its 0.4 another way;
  - failing those, a small nonlinear state adapter in front of `U`. That is
    a new architecture, and the natural point to restart from scratch.
- **Forgetting** (recipe only):
  - KL-to-θ₀ retention on the unsearched play rows (2.0 retains bidding
    only);
  - interpolation toward θ₀ as a recipe step, if B finds a free path.

A recipe fix needs no restart, though whether resuming 2.0 under it undoes
what θ₄ carries is a separate read. An architectural fix makes the restart
on the new architecture the clean path.

### 12.19 Stage 3: weighting, the readout, the schedule and the play branch (2026-12-20/21)

A running record: each part is added as its reads land. Every arm
distills 2.0's iteration-1 corpus with seed 0, unless noted otherwise. The
bar is §12.18's:
- the called trick at 1.1 or less (θ₀ 0.96);
- the untrumped neighbours within 1.5 points of their targets on the fit
  check's training rows (teammate 12.65%, picker side 22.96%);
- head to head against L0e10 no worse than −0.49.

Score in the tables is score missed per 100 called-ace deals on the
called-trick battery, unless a table says otherwise.

#### 12.19.1 The S arms: stakes weighting fails

S0 and S1 are §12.17's arms: rows weighted by their search-Q spread. S0 is
on `perceiver-recall-v2`, S1 on `-trick` with T1's warm-up.

| Arm | Called trick, e6 | e10 | Point fail, e6 | e10 |
|---|---|---|---|---|
| L0 | 1.18 | 1.58 | 0.36 | 0.57 |
| W4 | 0.60 | 1.08 | — | 0.41 |
| T1 | 1.25 | 1.63 | 0.35 | 0.56 |
| S0 | **0.88** | 1.79 | 0.31 | 0.83 |
| S1 | 1.07 | 1.79 | 0.42 | 0.75 |

The fit check, training rows, fail-off %:

| Arm | Defender behind (3.51) | Last defender (0.98) | Teammate untrumped (12.65) | Picker side untrumped (22.96) |
|---|---|---|---|---|
| prior (θ₀) | 6.29 | 2.81 | 8.19 | 18.06 |
| S0e6 | 5.65 | 2.57 | 8.44 | 15.27 |
| S0e10 | 9.12 | 4.11 | 11.58 | 21.81 |
| S1e6 | 7.39 | 3.06 | 10.04 | 18.38 |
| S1e10 | 9.19 | 3.89 | 11.42 | 22.80 |

Head to head against L0e10, 16,000 deals, score per 100 deals:

| Arm | All | Called-ace | J♦ | Deviating |
|---|---|---|---|---|
| S0e6 | −0.45 ± 0.23 | −0.63 | −0.26 | 23.4% |
| S0e10 | −0.21 ± 0.22 | −0.57 | +0.14 | 21.0% |
| S1e6 | −0.51 ± 0.23 | −0.89 | −0.12 | 24.8% |
| S1e10 | −0.45 ± 0.23 | −1.05 | +0.15 | 23.5% |

S1's two head-to-heads were rerun on 2026-12-21. The first attempt broke
when a branch switch in the main clone changed the code under the run.
The queues have run from dedicated worktrees since.

Standard battery, total score missed per 100 deals: S0e6 5.41, S0e10
5.21, S1e6 5.14, S1e10 5.01 (L0e6 5.38, L0e10 5.17, T1e10 5.08).

The trunk probe (`probe2_S.txt`) is unchanged by the weighting. S0e10's
class AUCs match θ₁'s: linear 0.928, MLP 0.940.

**Reading.**
- S0e6 is the only arm to beat θ₀ on the called trick, but it does so
  with the neighbours still at the prior, short of their targets.
- The pointer phase then costs 0.91 (S0) and 0.72 (S1) per 100 called-ace
  deals, against about 0.4 in every unweighted arm. Weighting makes the
  pointer phase's drag worse, not better.
- No S checkpoint meets the bar.

#### 12.19.2 Test A: the readout fit

`readout_fit.py`, on L0e6 (and T1e6 for the MLP). Training rows at 20
epochs, fail-off %; L0e6 starts at 6.27 / 3.29 / 9.21 / 16.78, and the
targets are 3.51 / 0.98 / 12.65 / 22.96.

| Readout | Defender behind | Last defender | Teammate | Picker side |
|---|---|---|---|---|
| `UV` | 8.27 | 4.03 | 11.20 | 20.06 |
| `UV-stake` | 11.60 | 5.73 | 13.79 | 23.77 |
| `ptr` | 7.92 | 3.47 | 11.21 | 20.27 |
| `mlp` | 6.76 | 2.87 | 11.35 | 20.14 |
| `mlp-stake` | 6.36 | 2.35 | 11.20 | 20.77 |
| `mlp`, from T1e6 | 5.98 | 2.87 | 10.80 | 19.24 |
| `adapter` | **5.20** | **1.61** | **11.54** | **21.82** |
| `adapter-stake` | 6.11 | 1.85 | 14.62 | 22.58 |

- `adapter` trains the existing play path: the shared actor adapter from
  the trunk's summary features, the pointer and the under scalar.
  - At epoch 4: 3.78 / 1.84 / 7.26 / 15.17. The called trick moves first
    and the neighbours follow.
  - Held-out rows at epoch 4: defender behind 4.66%, last defender 1.08%.
    At epoch 20 the held-out defender behind is 9.66%.
  - KL: on training rows 0.1176 → 0.0720; held out 0.1235 → 0.1581 (+28%).
    `adapter-stake` holds out at 0.1956.
- **Reading.**
  - The linear read drags: `UV` moves the called trick away from its
    target.
  - The trunk's features carry the split, and the existing adapter can
    express it on training rows. It overfits at the head phase's
    learning rate, which led to P2.

**H0: the pointer phase alone, from L0e6, with a fresh optimizer**
(`--trunk-epochs 0 --head-epochs 4`).
- Training rows: 8.17 / 4.69 / 11.90 / 20.90.
- Held-out target KL 0.1235 → 0.1231; training 0.1214 → 0.1187.
- There is no optimizer shock at the phase switch: a restart reproduces
  the in-run pointer phase.
- The replica's `UV` needs about 20 epochs to land where H0 lands in 4.
  This was called a 5× calibration gap. §12.19.5 shows it is snapshot
  noise, not speed.

#### 12.19.3 The schedule arms: no schedule meets the bar

All three start from θ₀ (`run_arms.sh`, code `d739b6db` on
`distill-schedule`):
- P1: the pinned schedule, but the head epochs train the whole play path
  (`--head-params play`) at 1e-3;
- P2: P1 at head learning rate 2e-4. It shares P1's six trunk epochs, so
  it is read at e10 only;
- F1: whole network only, 10 epochs at 1e-4.

| Arm | Called trick | Point fail | Teammate | Picker side | H2h vs L0e10 | Called-ace | J♦ | Deviating | Std battery |
|---|---|---|---|---|---|---|---|---|---|
| θ₀ | 0.96 | 0.22 | — | — | −3.12 ± 0.24 | −3.93 | −2.30 | 24.2% | 5.91 |
| L0e6 = P1e6 | 1.18 | 0.36 | 9.21 | 16.78 | −0.36 ± 0.18 | −0.40 | −0.32 | 16.3% | 5.38 |
| P1e10 | 1.14 | 0.41 | 11.37 | 19.12 | **−1.68 ± 0.26** | −2.20 | −1.16 | 27.6% | 5.28 |
| P2e10 | 1.37 | 0.50 | **12.51** | **22.31** | **−0.17 ± 0.20** | −0.23 | −0.11 | 17.0% | 5.18 |
| F1e6 | 1.12 | 0.36 | 9.16 | 16.84 | −0.65 ± 0.25 | −0.97 | −0.34 | 24.7% | 5.57 |
| F1e10 | 1.13 | 0.44 | 9.83 | 19.63 | −1.01 ± 0.24 | −1.33 | −0.69 | 23.8% | 5.20 |
| L0e10 | 1.58 | 0.57 | — | — | 0 | | | | 5.17 |

Teammate and picker side are fit-check training rows, fail-off %. The
standard battery is total score missed per 100 deals.

The called trick on the fit check's training rows (defender behind, target
3.51%; last defender, target 0.98%):

| Arm | Defender behind | Last defender |
|---|---|---|
| P1e10 | 7.39 | 2.68 |
| P2e10 | **8.18** | 3.21 |
| F1e6 | 6.28 | 2.83 |
| F1e10 | 7.18 | 2.37 |

Held-out target KL by epoch (retention KL in brackets):
- P1: e6 0.1235 (0.0024); e7 **0.1536** (0.0084); e8 0.1489; e10 0.1496
  (0.0029). Its best epoch is 4 (0.1219), in the trunk phase.
- P2: e7 0.1238 (0.0007); e10 0.1245 (0.0004).
- F1: e6 0.1318; e7 0.1280 (its best); e10 0.1326 (0.0049). Its retention
  peaks at 0.0178 at e5.

**Reading.**
- **P2** fits the neighbours almost exactly and has the best
  head-to-head of any arm. Its called trick reads 8.18% against a 3.51%
  target, with a prior of 6.29%. (First read as the drag reaching beyond
  the bilinear read; §12.19.5 corrects that: the swing is common mode, and
  P2 separates as well as any arm.)
- **P1e10** overfits in its first head epoch (held-out KL +24%) and loses
  1.68 head to head.
- **F1** holds the called trick near 1.12, but its neighbours stay short
  and it loses head to head.
- Across every arm so far, the called trick and the neighbours trade
  along one line. No arm meets the bar. (§12.19.5: that line is the
  common mode.)

#### 12.19.4 Test B: interpolation is linear

| α on θ₁ | 0 (θ₀) | 0.25 | 0.5 | 0.75 | 1 (L0e10) |
|---|---|---|---|---|---|
| Called trick | 0.96 | 1.07 | 1.21 | 1.38 | 1.58 |
| Point fail | 0.22 | 0.28 | 0.36 | 0.46 | 0.57 |
| Standard battery total | 5.91 | 5.69 | 5.51 | 5.34 | 5.17 |
| H2h vs L0e10 | −3.12 ± 0.24 | −2.22 ± 0.21 | −1.33 ± 0.17 | −0.51 ± 0.13 | 0 |
| Called-ace / J♦ | −3.93 / −2.30 | −2.69 / −1.75 | −1.64 / −1.02 | −0.63 / −0.39 | |
| Deviating | 24.2% | 18.9% | 13.6% | 7.5% | |

- Every standard class moves in proportion. Over-trump, for example, goes
  1.94 / 1.86 / 1.78 / 1.71 / 1.63.
- Playing strength is close to linear in α as well.
- No mix beats both endpoints. mix75 just reaches the head-to-head bar
  (−0.51 against −0.49), but at 1.38 on the called trick.
- There is no free path: the distillation's gains and the called-trick
  regression are one movement in weight space.

#### 12.19.5 Reconciling the replica with the real run

The replica found that the adapter can fit both groups; P1 and P2 could
not. The replica and the real code read the same thing at the start: on
L0e6 both give 6.27 / 3.29 / 9.21 / 16.78, and the replica's rebuilt
logits match the network's to 2.4e-7. So they part during training.

1. **The real run's mechanics in the replica** (`readout_fit_real.txt`):
   the actor's 0.3 global-norm clip, and steps of 32 whole episodes from
   shuffled chunks of 250. Training rows, epochs 4 / 20:

   | Config | Defender behind | Last defender | Teammate | Picker side |
   |---|---|---|---|---|
   | `adapter` | 3.78 / 5.20 | 1.84 / 1.61 | 7.26 / 11.54 | 15.17 / 21.82 |
   | `adapter-clip` | 4.16 / 5.05 | 2.11 / 1.63 | 7.95 / 13.30 | 16.13 / 22.40 |
   | `adapter-ep` | 5.49 / 4.28 | 2.41 / 1.53 | 9.60 / 12.70 | 16.16 / 20.99 |
   | `adapter-real` | 5.69 / 4.87 | 2.46 / 1.58 | 9.51 / 11.80 | 17.34 / 21.16 |
   | `UV-real` | 4.65 / 8.16 | 2.52 / 3.75 | 8.40 / 13.07 | 14.49 / 20.07 |

   Neither mechanic explains the gap. Every adapter variant still reaches
   about 4.3–5.2% defender behind by epoch 20, where P1 ends at 7.39%.
2. **Same batches, step by step** (`step_compare.py`): 200 steps of the
   bilinear head phase from L0e6, the same 32-episode batches in the same
   order, through `policy_iteration`'s loss, clip and optimizer and
   through the replica.
   - The targeted rows per step agree.
   - The gradient cosine is 1.00000 at every step and the norm ratio
     1.0000.
   - After 200 steps the accumulated move has cosine 1.0000 and norm
     ratio 1.000.

   The replica is the real code path, step for step.
3. **The real head phase's checkpoints read through the replica's metric**
   (`trajectory_compare.py`). H0's four epoch checkpoints, with their `U`
   and `V` installed in the replica on L0e6's cached features, beside the
   replica's own four epochs under the real run's clip and batching.
   Training rows, fail-off %:

   | | Defender behind | Last defender | Teammate | Picker side | KL train | KL held | ‖ΔU‖ | ‖ΔV‖ |
   |---|---|---|---|---|---|---|---|---|
   | target | 3.51 | 0.98 | 12.65 | 22.96 | | | | |
   | real H0 e1 | 9.42 | 4.66 | 12.54 | 22.24 | 0.1196 | 0.1255 | 1.81 | 0.57 |
   | real H0 e2 | 6.65 | 3.23 | 10.59 | 20.29 | 0.1209 | 0.1291 | 2.78 | 0.87 |
   | real H0 e3 | 5.73 | 2.76 | 8.11 | 15.53 | 0.1173 | 0.1233 | 3.59 | 1.08 |
   | real H0 e4 | 8.17 | 4.69 | 11.90 | 20.90 | 0.1156 | 0.1231 | 4.36 | 1.28 |
   | replica e1 | 5.37 | 2.53 | 8.78 | 16.05 | 0.1204 | 0.1258 | 1.78 | 0.58 |
   | replica e2 | 7.05 | 3.51 | 10.34 | 18.46 | 0.1163 | 0.1233 | 2.71 | 0.85 |
   | replica e3 | 7.48 | 3.36 | 11.03 | 20.63 | 0.1168 | 0.1247 | 3.56 | 1.06 |
   | replica e4 | 4.65 | 2.52 | 8.40 | 14.49 | 0.1173 | 0.1239 | 4.31 | 1.25 |

   - The replica's metric reads H0e4 exactly as the fit check does, so the
     two measure the same thing.
   - The moves have the same size (‖ΔU‖ 4.36 against 4.31).
   - **The per-class rates swing 2–4 points from epoch to epoch, all
     classes together**, in the real run and the replica alike, while the
     overall KL barely moves. At the head rate, a "fail off when void"
     direction shared by every void follow is pushed back and forth by
     the batch order. The two trajectories swing out of phase.
   - **There was no 5× gap.** `UV` at 20 epochs landed near H0 at 4 by
     chance of phase. Every single-checkpoint comparison of these classes
     carries this swing. Through the called-trick battery's slope
     (about 0.17 score per 100 called-ace deals per point of
     defender-behind fail-off), that is ±0.3 on the called-trick score.

**A measure that survives the swing: the separation gap.** The common
mode moves the called trick and its neighbours together. What a fix must
change is the difference between them. Let

  Δ = (defender-behind fail-off − 3.51) − (teammate-untrumped fail-off − 12.65)

on the fit check's training rows. It is 0 when the student fits both
targets, whatever the common mode does. The teammate neighbour is the
pairing because it swings with the called trick at about the same gain;
the picker side swings about 1.8× as far, so its gap (Δp) is noisier.
- Over H0's four epochs Δ reads 6.02, 5.20, 6.76, 5.41, and the replica's
  5.73, 5.85, 5.59, 5.39. Under the bilinear head phase, the snapshot
  noise on Δ is about ±0.7. When the whole play path trains it is far
  larger (§12.19.7).
- In these terms, the bar needs Δ of about 4.5 or less, with the common
  mode at the neighbours' targets.

| Checkpoint | Defender behind | Teammate | Picker side | Δ | Δp |
|---|---|---|---|---|---|
| θ₀ (prior) | 6.29 | 8.19 | 18.06 | 7.24 | 7.68 |
| L0e1 | 9.50 | 10.43 | 20.04 | 8.21 | 8.91 |
| L0e6 | 6.27 | 9.21 | 16.78 | 6.20 | 8.94 |
| θ₁ = L0e10 | 8.84 | 12.55 | 22.45 | 5.43 | 5.84 |
| H0e4 | 8.17 | 11.90 | 20.90 | 5.41 | 6.72 |
| W4e6 | 3.60 | 7.46 | 15.12 | 5.28 | 7.93 |
| W4e10 | 6.06 | 10.49 | 20.32 | **4.71** | 5.19 |
| T1e6 | 7.09 | 10.08 | 18.31 | 6.15 | 8.23 |
| T1e10 | 8.92 | 11.96 | 22.64 | 6.10 | 5.73 |
| S0e6 | 5.65 | 8.44 | 15.27 | 6.35 | 9.83 |
| S0e10 | 9.12 | 11.58 | 21.81 | 6.68 | 6.76 |
| S1e6 | 7.39 | 10.04 | 18.38 | 6.49 | 8.46 |
| S1e10 | 9.19 | 11.42 | 22.80 | 6.91 | 5.84 |
| P1e10 | 7.39 | 11.37 | 19.12 | 5.16 | 7.72 |
| P2e10 | 8.18 | 12.51 | 22.31 | **4.81** | 5.32 |
| F1e6 | 6.28 | 9.16 | 16.84 | 6.26 | 8.89 |
| F1e10 | 7.18 | 9.83 | 19.63 | 6.49 | 7.00 |
| replica `adapter`, 20 epochs | 5.20 | 11.54 | 21.82 | 2.80 | 2.83 |
| replica `adapter-real`, 20 epochs | 4.87 | 11.80 | 21.16 | 2.21 | 3.16 |

**What this changes.**
- **θ₀ separates worst** (7.24). The distillation *improves*
  separation (θ₁ 5.43), but it also raises the common mode by about 3
  points to fit the neighbours, and the called trick rises with it. The
  regression on the battery is the common mode outrunning the separation.
- **No real arm separates beyond the noise of the pinned recipe.** W4e10
  (4.71), P2e10 (4.81) and P1e10 (5.16) sit within about 1 of θ₁. Stakes
  weighting and the trick head make it no better (S 6.4–6.9, T1 6.1).
- **P2, re-read.** Its called trick is not "moving away". P2 placed the
  common mode at the neighbours' targets and separates as well as
  anything tested (4.81, just short of the 4.5 the bar needs). §12.19.3's
  claim that its drag goes beyond the bilinear read does not survive the
  noise.
- **Only the replica's adapter separates** (2.2–2.8), and only on training
  rows: its held-out KL rises 28%. So the play path can separate. The
  open question is whether, under the real loss, it can do so in a way
  that holds out.
- **Arms are compared by Δ from here on**, with the battery and the
  head-to-head as the checks on play. Each new arm's fit check reads
  every epoch, so the swing can be seen rather than sampled.
- **A side note for the recipe.** The common mode's swing at the head
  rate is snapshot noise in the shipped candidate too. Averaging the head
  phase's weights (SWA, Izmailov et al. 2018) would remove it. It is
  noted here, not run.

4. **The retention KL** (`run_R.sh`). Both rerun P1's head phase from
   L0e6: 4 epochs, whole play path, 1e-3, fresh optimizer, seed 0. R0 runs
   with `--lambda-ret 0`; R1 with retention on, as the paired control. The
   fit check reads every epoch (`fit_R.txt`, `fit_R_all.txt`).

   | Epoch | R0 Δ | R0 Δp | R1 Δ | R1 Δp |
   |---|---|---|---|---|
   | 1 | 4.89 | 9.32 | 3.97 | 7.27 |
   | 2 | 5.56 | 7.19 | 5.24 | 6.28 |
   | 3 | 5.94 | 12.96 | 5.63 | 11.99 |
   | 4 | 3.11 | 8.16 | 0.68 | 5.70 |
   | Mean | 4.88 | 9.41 | 3.88 | 7.81 |

   Held-out target KL / retention KL by epoch:
   - R0: 0.1612 / 0.0674, 0.1488 / 0.1197, 0.1430 / 0.1138, 0.1374 / 0.1430;
   - R1: 0.1612 / 0.0052, 0.1609 / 0.0057, 0.1465 / 0.0030, 0.1460 / 0.0041.

   - **Retention is not the cause.** Without it the bidding outputs drift
     fifty-fold (retention KL 0.14) and held-out target KL improves
     (0.1374 against 0.1460), but separation does not: R0 separates no
     better than R1, and at e4 worse.
   - The shared adapter's two masters are therefore not what holds the
     called trick back. The split graft (G) is expected to read like R0
     for play, while keeping bidding where R1 keeps it.

#### 12.19.6 The play branch

The 2.0 plan (§3) gave BURY and UNDER their own pointer so that "the two
improvement operators still touch disjoint parameters". The shared actor
adapter is the one place they do not:
- the search distillation moves it for play;
- the retention KL (×10 on bidding rows) holds it for bidding;
- the bidding-only PG phase cannot move it at all, because it is frozen
  as part of play.

**Correction to the 2026-12-21 discussion.** The hand tokens the pointer
scores are already post-reasoning: each has attended to the trick through
the shared card reasoner. So per-card context does reach the head. What
the head adds per card is one 64-wide tanh layer, and in the head phase
that layer is the only per-card computation free to move. A play-owned
attention term gives play relational computation of its own, which a
head phase can train at a head rate without touching the shared encoder.

**Built** on branch `play-branch` (`75343d49`, unmerged, off
`distill-schedule`). Every existing architecture is unchanged; the
structure goldens only add.
- `perceiver-recall-v2-split`: the play pointer and the under scalar read
  a `play_adapter` of their own. The bury pointer and the bidding heads
  keep `actor_adapter`, which the bidding phase now trains.
- `perceiver-recall-v2-split-attn`: plus `PlayCardAttention`. Each hand
  token queries the full post-reasoning token set (context, memory, hand,
  trick: 15 tokens) through 4-head attention. A two-layer per-card MLP
  over [token, attended context, play features] (hidden 128) adds to the
  play score. Its output layer starts at zero (ReZero, Bachlechner et al.
  2020).
- The play parameter prefixes are now the actor's (`play_param_prefixes`),
  so the bidding freeze and the head phase follow whichever adapter play
  reads.
- Checkpoint migration seeds `play_adapter` from `actor_adapter`. L0e6
  migrates onto either architecture with action-probability divergence
  0.

**The grafts** (`run_G.sh`). Each starts from L0e6 migrated, and takes
P1's head phase from there: 4 epochs, encoder frozen, whole play path,
retention on.

| Arm | Architecture | Head lr | Pairs with |
|---|---|---|---|
| G1 | `-split` | 1e-3 | R1 |
| G2 | `-split` | 2e-4 | P2 |
| A1 | `-split-attn` | 1e-3 | R1 |
| A2 | `-split-attn` | 2e-4 | P2 |

Each is read like the P arms. The attention term is also fitted in the
replica (`readout_fit.py`, configs `attn` and `attn-real`).

**The attention term in the replica** (`readout_fit_attn.txt`), from
L0e6, read at every early epoch. Δ is §12.19.5's separation gap on
training rows. "Held KL" is the held-out target KL, which starts at
0.1235.

| Config | Δ e1 | e2 | e3 | e4 | e10 | e20 | Held KL e4 / e10 / e20 |
|---|---|---|---|---|---|---|---|
| `adapter-real` | 7.72 | 6.50 | 4.88 | 5.32 | 1.97 | 2.21 | 0.1380 / 0.1436 / 0.1594 |
| `attn-real` | 7.71 | 6.48 | 4.82 | 5.18 | 2.22 | 0.80 | 0.1377 / 0.1433 / 0.1612 |
| `attn` (no clip, random rows) | 4.86 | 4.83 | 2.36 | 5.07 | 3.43 | 2.88 | 0.1399 / 0.1508 / 0.1594 |

- **The attention term adds nothing measurable** over the play-owned
  adapter through epoch 10. The two trajectories track each other to a
  few tenths, and their held-out KL is the same. Only at epoch 20 does
  `attn-real` separate further on training rows, as held-out KL climbs.
- **At the real run's 4 head epochs, the replica sits where P1 does**
  (Δ 5.3 against P1e10's 5.16). With §12.19.5, the replica and the real
  code agree at every point checked. The replica's "the adapter fits
  both" was a 10–20-epoch result.
- **Separation costs held-out fidelity.** The adapter reaches Δ ≈ 2 by
  epoch 10, but held-out target KL has risen 16% by then (0.1235 →
  0.1436), and 30% by epoch 20. The held-out class rows are too few (84
  and 134) to say whether the separation itself holds out.
- **For the grafts:** A is unlikely to differ from G at 4 head epochs. G
  against R1 still answers whether ownership matters under the real loss
  with retention. The open lever is the dose: separating takes about 10
  head epochs on the play path, and the question becomes whether it
  survives on held-out play.

**What decides.** First Δ (§12.19.5), read at every epoch against R1's,
then the bar.
- If G passes the bar, separate ownership is the fix. It goes into the
  2.0 run by migration, with no change in play at the switch.
- If only A passes, the play head needs its own relational computation.
  It can be grafted the same way, or adopted cleanly in a restart.
- If neither passes, the interference lives in the trunk's features, and
  the next lever is the trunk phase itself.

**The grafts' results** (`run_G.log`, `fit_G.txt`,
`report_calledtrick_G.txt`, `report_standard_G.txt`). All at e4 (the last
head epoch). Head to head is against L0e10, in score per 100 deals.

| Arm | Δ (fit check) | Called-trick battery | Point fail | Head to head |
|---|---|---|---|---|
| R0e4 (shared, retention off) | 3.11 | 1.22 | 0.40 | (= G1) |
| R1e4 (shared, retention on) | 0.68 | 1.34 | 0.29 | −1.96 ± 0.28 |
| G1e4 (`-split`, 1e-3) | 3.11 | 1.22 | 0.40 | −0.12 ± 0.23 |
| G2e4 (`-split`, 2e-4) | 4.01 | 1.74 | 0.64 | +0.50 ± 0.19 |
| A1e4 (`-split-attn`, 1e-3) | 3.22 | 1.23 | 0.40 | −0.15 ± 0.23 |
| A2e4 (`-split-attn`, 2e-4) | 4.01 | 1.74 | 0.64 | +0.50 ± 0.19 |

- **G1 reads exactly as R0 does**, to the hundredth on every class and on
  both batteries. Once play owns its adapter, retention reaches nothing
  that play reads, so G1 takes R0's steps exactly. Ownership *is* R0, and
  R0 separated no better than R1 (§12.19.7).
- **The attention term adds nothing.** A1 matches G1, and A2 matches G2,
  to two decimals on the batteries and to the third on head to head. At
  4 head epochs the zero-init term barely moves.
- **No graft meets the bar.** Every head to head passes (−0.49), but the
  called trick stays at 1.22 or above (bar 1.1).
- **Every epoch and the averages agree** (`fit_G_all.txt`, `fit_AVG.txt`;
  Δ on the fit check's training rows). G1 by head epoch reads 4.89, 5.56,
  5.94, 3.11 (R0's sequence exactly), and A1 4.36, 5.61, 5.89, 3.22. G2
  and A2 are identical: 5.46, 5.82, 6.31, 4.01. The head-epoch averages:
  G1avg 4.71 (= R0avg), A1avg 4.66, G2avg = A2avg 5.41.
- R1e4's −1.96 against G1's −0.12 is one snapshot each from an
  oscillating head phase (§12.19.7), so it does not show that retention
  costs strength.
- **The actor-branch question is answered:** neither a play-owned adapter
  nor play-owned relational computation changes the called trick. There
  is no capacity case for an architecture change.

#### 12.19.7 The head phase oscillates; reading it by averages

With the whole play path training at 1e-3, each class's rate swings far
more than under the bilinear read, and with different gains per class.
So even Δ jumps from epoch to epoch.

| Run | Δ by head epoch | Mean |
|---|---|---|
| P1 (e7–e10, in-run) | 7.51, 5.88, 1.52, 5.16 | 5.02 |
| R1 (e1–e4, fresh optimizer) | 3.97, 5.24, 5.63, 0.68 | 3.88 |
| R0 (no retention) | 4.89, 5.56, 5.94, 3.11 | 4.88 |
| P2 (e7–e10, 2e-4) | 6.00, 6.28, 4.98, 4.81 | 5.52 |
| H0 (bilinear) | 6.02, 5.20, 6.76, 5.41 | 5.85 |

- R1 and P1 are the same procedure from the same start, yet their last
  epochs read 0.68 and 5.16. **The shipped candidate, the last epoch, is a
  draw from this spread.** The same spread plausibly feeds the
  head-to-head seed spread (L0e10 against its seed-1 rerun, −0.49).
- The head phase runs at a constant 1e-3 with no decay, so its iterates
  bounce around a basin instead of settling.

**Averaging the head phase's epoch checkpoints** (`average_ckpts.py`) is
an epoch-grained stand-in for SWA (Izmailov et al. 2018). Uniform weight
means of each run's four head-epoch checkpoints, on the fit check's
training rows (`fit_AVG.txt`):

| Average | Defender behind | Last defender | Teammate | Picker side | Δ | Δp |
|---|---|---|---|---|---|---|
| P1avg | 7.18 | 3.47 | 11.48 | 19.82 | 4.84 | 6.81 |
| P2avg | 6.36 | 2.98 | 9.97 | 18.38 | 5.53 | 7.43 |
| R1avg | 5.44 | 3.36 | 10.85 | 17.22 | **3.73** | 7.67 |
| R0avg | 5.49 | 2.97 | 9.92 | 15.74 | 4.71 | 9.20 |
| H0avg | 7.20 | 3.60 | 10.47 | 19.48 | 5.87 | 7.17 |

- **An average reads near its run's mean, as it should.** It steadies
  the candidate but does not by itself separate.
- **Training the whole play path separates about 1–2 points better than
  the bilinear read** (3.7–4.8 against 5.9). Even averaged, the
  procedure's run-to-run spread is about 1 (R1avg 3.73, P1avg 4.84).
- **R1avg sits under the 4.5 the bar needs**, with the defender behind
  at 5.44%. But its neighbours stay short: teammate 1.8 below target,
  picker side 5.7 below.
- The averages and the grafts' averages are queued for the called-trick
  battery and head to head (`run_AVG.sh`). Every graft is judged by its
  average and by every epoch, not by its last epoch.

Files: `runs/label_audit_202612/` (`S0/`, `S1/`, `P1/`, `P2/`, `F1/`, `H0/`,
`B/`, `R0/`, `R1/`, `AVG/`, `run_S.sh`, `run_arms.sh`, `run_B.sh`, `run_R.sh`, `run_G.sh`, `run_AVG.sh`, `average_ckpts.py`,
`readout_fit.py`, `readout_fit*.txt`, `step_compare.py`,
`step_compare.txt`, `trajectory_compare.py`, `interpolate.py`, and
`report_*`, `fit_*`, `h2h_*` for each arm).

### 12.20 The fundamental problem, and a path to fitting both (2026-12-21)

**Where §12.19 leaves it.**
- The student can represent the split. The trunk's features carry it
  (probe AUC 0.93 linear, 0.99 under the trick head), and the play path
  can fit both cases on training rows (the replica's adapter, Δ ≈ 2).
- Capacity, representation, retention on the shared adapter, the
  schedule, CE weighting by stakes and interpolation are none of them
  binding. The replica is the real code path.
- Every way of fitting both cases has given up held-out fidelity. The
  replica's adapter reaches Δ ≈ 2 only by epoch 10, with held-out target
  KL up 16%, and up 30% by epoch 20. That is memorising the training rows,
  not learning the rule.

**The reading.** Each corpus holds about 1,200 called-trick training rows.
The loss sees each as a nudge of about 3 points of probability, although
the score at stake is large. From that, what generalises is the shared
"fail off when void" direction, and the exception can only be memorised.
This is a problem of examples and signal, not of architecture. The head
phase's oscillation, retention and the schedule are real but orthogonal.

**The path**, each step judged by a held-out Δ before any tuning of the
dose:
1. **A held-out yardstick** (`heldout_delta.py`): Δ read on iteration 4's
   corpus, whose games no iteration-1 student trained on.
2. **More distinct examples, by a general rule: replay.** Distill on
   iterations 1–3's targeted corpora together. This is about 3× the rows
   of every rare decision, with no new search and no named situation (the
   ExIt / AlphaZero replay buffer).
3. **A loss that weighs score on both sides of the boundary: regret
   weighting.** Each row is weighted by its prior's expected score missed,
   Σ_a prior(a)(Q_max − Q(a)), normalised to mean 1 (`weight_regret.py`;
   the static form of Just Train Twice, Liu et al. 2021). Unlike stakes, a
   row the prior already plays right weighs nothing, and errors weigh by
   their cost on both sides of the boundary.
4. **Only if 2–3 fail on the held-out Δ: the target itself is the limit.**
   CE toward a tilted target discards the size of the Q gap. The fix then
   is a play Q head (per-card regression on the search's Q, with the
   policy reading the predicted values). That is architectural, and the
   restart point; it can be grafted at zero init to test.

The oscillation fix (averaging or decay) is folded in afterwards, and
only then is the dose tuned.

#### 12.20.1 The held-out yardstick

`heldout_delta.py` reads every classified void-follow row of iteration
4's targeted corpus: 4,045 episodes; defender behind 956 rows, last
defender 580, teammate untrumped 1,129, picker side 511.

Two targets per row:
- **own**: the corpus's own, the tilt of θ₃'s prior;
- **retilt**: the same search Q tilted from L0e6's policy, with the
  recipe's η 0.014 and clip ±8. That is what the iteration-1 recipe would
  ask on these new states.

The own targets inherit θ₃'s higher fail-off. The retilt is the fair
yardstick, and it is the one quoted from here on.

| Targets, fail-off % | Defender behind | Last defender | Teammate | Picker side |
|---|---|---|---|---|
| own (θ₃'s prior) | 2.78 | 2.67 | 17.91 | 24.90 |
| retilt (L0e6's policy) | 2.19 | 2.43 | 14.20 | 21.87 |

Held-out, with row-level standard errors:

| Checkpoint | Defender behind | Teammate | Picker side | Δ own | Δ retilt | Δl retilt | Δp retilt |
|---|---|---|---|---|---|---|---|
| θ₀ | 3.76 | 7.59 | 18.99 | 11.31 ± 0.85 | 8.19 ± 0.71 | 7.16 | 4.45 |
| L0e6 | 4.34 | 8.49 | 17.33 | 10.98 ± 0.80 | 7.86 ± 0.66 | 7.64 | 6.68 |
| L0e10 = θ₁ | 6.17 | 11.72 | 23.25 | 9.59 ± 0.80 | 6.47 ± 0.69 | 5.09 | 2.60 |
| H0avg | 5.08 | 9.70 | 20.19 | 10.51 | 7.39 ± 0.66 | 6.45 | 4.57 |
| P1avg | 5.25 | 10.95 | 19.84 | 9.43 | 6.31 ± 0.70 | 5.40 | 5.09 |
| P2e10 | 6.00 | 11.86 | 22.45 | 9.27 | 6.15 ± 0.70 | 4.43 | 3.22 |
| P2avg | 4.45 | 9.27 | 18.35 | 10.31 | 7.19 ± 0.66 | 6.56 | 5.77 |
| R1e4 | 5.33 | 14.17 | 20.17 | 6.29 | 3.17 ± 0.74 | 2.45 | 4.84 |
| R1avg | 4.16 | 10.27 | 17.36 | 9.02 | 5.89 ± 0.66 | 5.73 | 6.47 |
| R0avg | 3.94 | 8.89 | 15.62 | 10.19 | 7.07 ± 0.66 | 6.95 | 7.99 |
| W4e10 | 4.34 | 9.80 | 20.70 | 9.68 | 6.56 ± 0.66 | 5.94 | 3.31 |
| S0e10 | 6.44 | 11.26 | 22.66 | 10.30 | 7.18 ± 0.70 | 6.66 | 3.45 |
| T1e10 | 6.03 | 11.25 | 22.99 | 9.91 | 6.78 ± 0.70 | 5.82 | 2.71 |
| F1e10 | 5.39 | 9.10 | 19.73 | 11.42 | 8.30 ± 0.70 | 6.65 | 5.33 |

**Reading.**
- On unseen states every checkpoint sits at Δ 5.9–8.3, about a point
  above its training-row Δ, in the same order. Nothing tested comes near
  0.
- The distillation's gain in separation (θ₀ 8.19 → θ₁ 6.47) does
  generalise. So does the averaged whole-play-path head phase (R1avg 5.89,
  P1avg 6.31). Weighting and the trick head add nothing held out.
- R1e4's 3.17 is the lucky snapshot of §12.19.7 (its average reads 5.89).
  Its swing carries to unseen states: it is a common-mode effect whose
  gain differs by class, not memorisation.

#### 12.20.2 The replica screens: replay generalises

`replay_fit.py`, from L0e6, trains the whole play path on frozen trunk
features with the real run's mechanics. "Held-out" is iteration 4's rows
with retilted targets (§12.20.1), which no config trains on. At the start
those read Δ 7.86, KL 0.1302. Each config is read every epoch, and on the
uniform average of its last four epoch-end weights ("avg"), since single
epochs swing (§12.19.7).

Held-out Δ, avg:

| Config | e1 | e2 | e3 | e4 | e6 | e8 | e10 |
|---|---|---|---|---|---|---|---|
| `base` (iteration 1) | 9.60 | 9.00 | 7.85 | 7.69 | 6.55 | 6.31 | 6.13 |
| `replay` (iterations 1–3) | 4.84 | 5.53 | 5.95 | 5.52 | 5.41 | 4.72 | **4.20** |
| `regret` (static prior regret) | 9.02 | 9.50 | 7.81 | 6.92 | 5.73 | 5.00 | 4.03 |
| `regret-dyn` (student regret) | — | 8.34 | 7.17 | 6.98 | 5.73 | 4.61 | 4.75 |

At e10:

| Config | Steps | Training-row Δ | Held-out Δ, single epoch | Held-out Δp, avg | Held-out KL, avg | Training KL |
|---|---|---|---|---|---|---|
| `base` | 11,520 | 1.96 | 6.18 | 5.78 | 0.1427 | 0.0920 |
| `replay` | 34,560 | 4.41 | 3.99 | 2.14 | **0.1271** | 0.1056 |
| `regret` | 11,520 | 4.60 | 7.49 | 5.39 | 0.1852 | 0.1621 |
| `regret-dyn` | 11,520 | 3.78 | 7.59 | 3.90 | 0.1552 | 0.1298 |

The training rows hold 1,194 called-trick rows on iteration 1, and 3,849
across iterations 1–3.

**Reading.**
- **On iteration 1 alone the play path memorises.** Its training-row Δ
  falls to about 2, but held out it stays at 6.1, and held-out KL worsens
  (0.1302 → 0.1427).
- **Replay closes that gap.** Its training-row and held-out Δ agree (4.4
  against 4.0–4.2), and held-out KL *improves* (0.1302 → 0.1271): 3× the
  distinct examples turn memorising into learning. At equal steps the
  advantage holds: `replay` e3 against `base` e9 (10,368 steps each) reads
  5.95 against 6.26, and it keeps improving where `base` stalls.
- **Regret weighting alone buys separation by giving up fidelity.**
  Static regret costs held-out KL +42%, dynamic regret +19%. Both swing
  wildly between epochs (dynamic, single epochs: −0.76 to 8.22). Static
  regret also mis-aims: it weights the called trick below average (0.82),
  because θ₀ already plays it mostly right.
- **Nothing reaches Δ ≈ 0 yet.** But these screens hold the trunk frozen
  at L0e6, and in the real distillation the trunk trains on the replay
  data too.

**Δ can be gamed: the screens again, with held-out regret**
(`replay_fit2.txt`). A falling Δ says the fail-off mass moved toward its
targets. It does not say the play got better: the same row can be played
worse in other ways, such as which trump is played. So each read also
reports the expected score missed under the search's Q, Σ π(a)(Q_max −
Q(a)), over every held-out row and over the called-trick and neighbour
rows (×1000; the start is L0e6). The configs are as above, plus
`replay-regret` (static) and `replay-regret-dyn`. All are e10 averages:

| Config | Δ | Δp | KL | Regret, all rows | Called-trick rows | Neighbour rows |
|---|---|---|---|---|---|---|
| start (L0e6) | 7.86 | 6.68 | 0.1302 | 8.869 | 7.563 | 13.869 |
| `base` | 6.13 | 5.78 | 0.1427 | 8.655 | 7.323 | 13.494 |
| `replay` | 4.20 | 2.14 | 0.1271 | **8.192** | 7.601 | **13.010** |
| `regret-dyn` | 4.75 | 3.90 | 0.1552 | 9.117 | 8.725 | 13.947 |
| `replay-regret` | **1.83** | **0.29** | 0.1760 | 9.456 | **11.961** | 13.461 |
| `replay-regret-dyn` | 2.39 | 1.69 | 0.1460 | 8.705 | 9.767 | 13.385 |

- **Regret weighting buys a low Δ by playing worse.** `replay-regret` is
  the only config near Δ 0 held out (1.0–1.8 over e8–e10). But its score
  missed on the called-trick rows themselves rises 58% (7.56 → 11.96), and
  overall by 7%. The dynamic form costs less but points the same way.
  Weighting rows by regret concentrates the gradient on a few
  high-weight rows, and the rest of each row's play drifts. By the
  condition set for it, dynamic regret is not promising, and the real
  arms drop it.
- **Replay is the only lever that improves held-out play**: −7.6% overall,
  with neighbour rows 13.87 → 13.01. But **the called-trick rows' score
  missed stays flat** (7.56 → 7.60). With the trunk frozen at L0e6,
  nothing tested makes the called trick itself cheaper in score.
- **From here, every arm is judged by held-out regret first** (overall and
  on the called-trick rows), with Δ as the diagnostic.
  `heldout_delta.py` now reports each group's held-out regret too.

**Held-out regret of the existing checkpoints** (`heldout_iter4_regret.txt`;
score missed ×1000 on iteration 4's rows; group sizes 956 / 580 / 1,129 /
511):

| Checkpoint | Defender behind | Last defender | Teammate untrumped | Picker side untrumped | Δ retilt |
|---|---|---|---|---|---|
| θ₀ | 8.42 | 5.76 | 15.28 | 11.94 | 8.19 |
| L0e6 | 8.37 | 6.24 | 14.78 | 11.86 | 7.86 |
| L0e10 = θ₁ | 9.57 | 6.92 | 14.37 | 11.55 | 6.47 |
| P1avg | 9.33 | 6.90 | 14.65 | 12.36 | 6.31 |
| P2e10 | 9.55 | 6.78 | 14.27 | 11.84 | 6.15 |
| P2avg | 8.62 | 6.15 | 14.54 | 12.06 | 7.19 |
| R1avg | 8.66 | 6.40 | 14.65 | 12.36 | 5.89 |
| W4e10 | **7.86** | **6.04** | 14.80 | 11.90 | 6.56 |
| S0e10 | 9.32 | 7.48 | 14.35 | 11.59 | 7.18 |
| T1e10 | 9.84 | 7.37 | 14.31 | 11.55 | 6.78 |

- θ₁ pays on the called trick held out (defender behind 8.37 → 9.57) what
  it gains on the neighbours (teammate 14.78 → 14.37). That is the
  interference in score units, on unseen states.
- W4e10, the ×4 called-trick weight, is the only checkpoint below θ₀ on
  the called trick held out. Its neighbour cost is smaller than its gain:
  about +0.4 per neighbour row against −1.7 per called-trick row. Counted
  over these rows, that is a net gain in score. Its weight names the
  situation, so it is not a production recipe (operator rule: no
  case-named weights), but it shows that more signal on these rows,
  rather than more capacity, moves held-out play.

**Dynamic regret weighting in the distill.** `--regret-weight` (branch
`distill-schedule`, `5999002b`, off by default) weights each targeted
row's CE by the student's current regret, normalised to mean 1 per step.
The distill channels now carry each row's dense search Q.

#### 12.20.3 Real arms (queued)

- **Replica screens** (`replay_fit.py`), from L0e6, with the whole play
  path and the real run's mechanics, every epoch read on iteration 4's
  rows, plus the average of the last four epochs:
  - `base` (iteration 1);
  - `replay` (iterations 1–3);
  - `regret` (iteration 1, static prior regret);
  - `regret-dyn` (the current student's regret, renormalised each step);
  - `replay-regret`.
- **Real arms** (`run_RP.sh`, after the grafts): from θ₀ with the pinned
  recipe, so they compare with L0.
  - RP0 on the replay corpus (`RP/targeted_replay`: iterations 1–3's
    shards linked, 120 shards);
  - RP2 on the replay corpus, with the head phase training the whole play
    path at 2e-4 (`--head-params play --head-lr 2e-4`), as the screens do.

  RD0 and RPD0 (`--regret-weight`) were dropped on the regret read.

  The static-regret corpora (`RG/`, `RPG/`, written by `weight_regret.py`)
  are built but not run. Their called-trick rows weigh 0.82 and 0.90, and
  their weights are heavy-tailed: maximum about 100, effective sample
  size 18–19%.

  Each is read by its head-phase average and e10: the fit check at every
  epoch, the held-out Δ, the called-trick battery and head to head.
- **Caveat for replay at iteration 1.** Iterations 2–3's corpora were
  generated and labelled under θ₁ and θ₂. Their targets tilt those priors,
  and their bidding retention anchors to those policies. In the 2.0 run,
  replay at iteration k would use corpora k−2 … k, so the lab arm is
  representative in kind.

Files: `runs/label_audit_202612/` (`heldout_delta.py`,
`heldout_iter4*.txt`, `replay_fit.py`, `weight_regret.py`, `run_RP.sh`,
`RP/`, `RG/`, `RPG/`).

**Results** (2026-12-22; `run_RP.log`, `fit_RP{0,2}.txt`,
`heldout_iter4_RP{0,2}.txt`, `report_calledtrick_RP.txt`,
`report_standard_RP.txt`, `h2h_RP*_vs_L0e10.json`). The batteries and head
to head are in score per 100 deals, and head to head is against L0e10.

| Arm | Δ (fit check) | Held-out Δ, retilt | Called-trick battery | Point fail | Head to head |
|---|---|---|---|---|---|
| θ₀ | 7.24 | 8.19 | 0.96 | 0.22 | — |
| L0e10 | — | 6.47 | 1.58 | 0.57 | 0 |
| RP0e10 | 4.10 | 5.84 | **1.42** | **0.47** | +3.19 ± 0.27 |
| RP0h | 4.16 | 5.79 | 1.56 | 0.55 | +2.88 ± 0.26 |
| RP2e10 | 3.81 | 5.04 | 1.67 | 0.56 | **+3.82 ± 0.27** |
| RP2h | 4.38 | 5.80 | 1.68 | 0.60 | +3.69 ± 0.26 |

Held-out score missed (×1000) on iteration 4's classes:

| Arm | Defender behind | Last defender | Teammate untrumped | Picker's side untrumped |
|---|---|---|---|---|
| θ₀ | 8.42 | 5.76 | 15.28 | 11.94 |
| L0e6 | 8.37 | 6.24 | 14.78 | 11.86 |
| L0e10 | 9.57 | 6.92 | 14.37 | 11.55 |
| RP0e10 | 8.84 | 6.66 | 14.09 | 11.32 |
| RP0h | 9.28 | 7.09 | 13.98 | 11.26 |
| RP2e10 | 9.11 | 6.89 | 13.85 | 11.14 |
| RP2h | 9.06 | 6.93 | 13.85 | 11.10 |

The standard battery (score missed per 100 deals; θ₀ / L0e10 / RP0h /
RP2h):

| Family | θ₀ | L0e10 | RP0h | RP2h |
|---|---|---|---|---|
| Over-trump | 1.94 | 1.63 | 1.57 | 1.53 |
| Schmear | 0.40 | 0.35 | 0.32 | 0.32 |
| Speculative schmear | 1.22 | 1.18 | 1.01 | 0.98 |
| Over-take | 1.15 | 1.11 | 1.09 | 1.10 |
| Trump lead | 0.50 | 0.35 | 0.18 | 0.20 |
| Called-suit lead | 0.70 | 0.55 | 0.34 | 0.34 |

- **Replay is a large general gain.** Every arm beats L0e10 head to head
  by 2.9–3.8 per 100 deals (11–14σ), and every standard family improves
  on L0e10. The largest moves are trump leads (0.35 → 0.18–0.20) and
  called-suit leads (0.55 → 0.34).
- **The called trick improves only a little, and misses the bar.** RP0e10
  is 0.17 ± 0.02 better than L0e10 (1.42), and the averages and RP2 sit
  at L0e10's level (1.56–1.68), all short of 1.1. Held out, every arm
  improves the neighbours over L0e10 and θ₀, but stays worse than θ₀ on
  the called trick (8.84–9.28 against 8.42).
- **Training the whole play path in the head phase (RP2) buys head to
  head (+0.6 over RP0) and the neighbours, not the called trick.**
- **Averaging does not help here.** The head-phase averages read at or
  below e10 on the called trick and head to head.
- The gain head to head may partly be iterations 2–3's newer labels,
  which come from better policies (review caveat, §12.20.8).
- QP0 and QP2 add the expected-Q term to this (§12.20.10). Their results
  are in §12.20.11.

#### 12.20.4 Step 4 screened: a play Q head does not help

Step 4 was screened ahead of the real arms, in the replica (`q_fit.py`,
`q_fit.txt`/`.json`). A Q head per legal play is a hand pointer over the
play features and hand tokens, plus a linear scalar for UNDER. Its output
starts at zero. It regresses A / σ_A: the search's Q centred over the legal
plays, divided by its standard deviation over the training rows (σ_A
0.0523 on iteration 1, 0.0489 on iterations 1–3). Four forms:
- `q-aux`: Q̂ trained by the regression alone, outside the policy. It acts
  only through the play adapter it shares.
- `q-detach`: logits s + clip(σ_A·Q̂/η, ±8). Q̂ is trained by the regression
  only, with cross-entropy stopped at Q̂, so the score s learns what Q̂
  leaves.
- `q-joint`: the same logits, with cross-entropy flowing into Q̂ too.
- `q-only`: a reference. L0e6's frozen policy plus clip(σ_A·Q̂/η, ±8), with
  only the Q head trained.

Each was run on iteration 1 and on iterations 1–3 (replay), with the
replica's real mechanics, the whole play path training at 1e-3 and λ_Q 1.
The reads are held out on iteration 4 (retilted targets). R is the
expected score missed ×1000; R² is Q̂'s held-out fit to A / σ_A. All are
e10 averages of the last four epochs.

| Config | Δ | Δp | KL | R, all rows | Called-trick rows | Neighbour rows | R² |
|---|---|---|---|---|---|---|---|
| start (L0e6) | 7.86 | 6.68 | 0.1302 | 8.869 | 7.563 | 13.869 | — |
| `base` (no Q head, §12.20.2) | 6.13 | 5.78 | 0.1427 | 8.655 | 7.323 | 13.494 | — |
| `q-aux` | 5.00 | 4.54 | 0.1442 | 8.605 | 7.147 | 13.625 | 0.534 |
| `q-detach` | 5.51 | 4.60 | 0.1643 | 8.667 | 7.088 | 13.613 | 0.535 |
| `q-joint` | 5.45 | 4.94 | 0.1569 | 8.495 | 6.922 | 13.698 | 0.534 |
| `q-only` | 6.76 | 6.36 | 0.2001 | 8.020 | 6.299 | 13.652 | 0.474 |
| `replay` (no Q head, §12.20.2) | 4.20 | 2.14 | **0.1271** | 8.192 | 7.601 | 13.010 | — |
| `q-aux-replay` | 3.20 | 1.00 | 0.1323 | 8.157 | 7.741 | **12.857** | 0.586 |
| `q-detach-replay` | **2.93** | 1.41 | 0.1486 | 8.214 | 7.661 | 12.935 | 0.580 |
| `q-joint-replay` | 3.36 | **0.74** | 0.1388 | 7.993 | 7.614 | 12.905 | 0.583 |
| `q-only-replay` | 6.58 | 5.82 | 0.1890 | **7.894** | **6.069** | 13.596 | 0.508 |

- **The Q head lowers Δ and leaves the score missed where it was.** With
  replay, every trained form reads Δ 2.9–3.4 against replay's 4.20. Their
  score missed is replay's to within ±0.2 overall and ±0.15 on the called
  trick. Δ is gamed again (§12.20.2).
- **Only `q-only` lowers the called trick's score missed** (7.56 → 6.07).
  It does that by sharpening a frozen policy along Q̂, a second tilt on
  top of the first, and held-out KL rises 45% (0.130 → 0.189). In
  production, that form puts a term in the shipped policy that only the
  search can train, with no precedent in the literature (below); the
  operator judged it out of place.
- **The regression generalises about half.** Held out, Q̂ explains 51–59%
  of A's variance, and replay adds about 5 points. The rest is either
  noise in the search's Q or what the frozen features do not carry.
- **Verdict: no Q head.** The forms that put Q̂ inside the logits have no
  precedent. They are MPO's, Muesli's and Gumbel MuZero's target formula
  built into the network, where those methods use Q only to build the
  target. PGQL (O'Donoghue et al. 2017) reads the logits themselves as
  Q/temperature, so a separate Q term is redundant in principle. The aux
  form is an ordinary auxiliary task (cf. SAVE, Hamrick et al. 2020, for a
  Q-function regressed on search Q), but it adds nothing here.

#### 12.20.5 The target is not the limit; fitting it is

**The target's own score missed.** The retilted target is graded on the
same held-out rows by the same Q (`target_regret.py`,
`target_regret.txt`):

| Policy | R, all rows | Called-trick rows | Neighbour rows | Δ | KL |
|---|---|---|---|---|---|
| retilted target | **3.454** | **2.467** | **7.168** | 0 | 0 |
| own target (θ₃'s prior) | 3.219 | 2.478 | 6.201 | −3.12 | 0.0367 |
| target, extra tilt ×0.5 | 2.520 | 1.757 | 5.293 | −2.85 | 0.0179 |
| target, extra tilt ×1 | 2.017 | 1.349 | 4.040 | −5.16 | 0.0581 |
| target, extra tilt ×2 | 1.460 | 1.243 | 2.646 | −8.55 | 0.1725 |
| argmax Q | 0 | 0 | 0 | −26.00 | 9.79 |

- **The target saves about 60% of the prior's score missed.** Against it,
  the best trained student recovers about 12% of that saving overall
  (8.87 → 7.99–8.19 against 3.45), about 13% on the neighbours, and none
  on the called-trick rows. Held-out KL barely moves (0.130 → 0.127 at
  best), while training-row KL falls to about 0.09–0.10.
- **Caveat:** the target is graded by the Q it was built from, so part of
  what it gets right is the noise in that Q, which no student can learn.
  The students' held-out reads are honest (their training never saw these
  rows' Q). On the called trick the noise share should be small: only
  4–11% of those rows' edges are within committee noise (§12.12).
  Elsewhere the learnable share of the gap is unknown. An independent
  re-search of held-out rows would measure it.

**Where the score is missed** (`regret_split.py`,
`regret_split.txt`): the expected score missed split into failing off and
the choice of trump, ×1000.

| Policy | Called trick: fail-off | Called trick: trump choice | Called: fail mass | Neighbours: fail-off | Neighbours: trump choice | Neighbours: fail mass |
|---|---|---|---|---|---|---|
| L0e6 | 2.158 | **5.405** | 4.35% | 1.047 | **12.823** | 11.25% |
| retilted target | 0.192 | 2.275 | 2.28% | 0.458 | 6.710 | 16.59% |

- **The fail-off the battery measures is under a third of the called
  trick's score missed.** Most of it, there and on the neighbours, is
  which trump is played.
- **So the called trick is the most visible symptom of a general shortfall
  in distilling play.** What the student carries to new states is the
  generic direction its neighbours teach (when void, fail off). The detail
  that depends on the state, both "the called card is still to come" and
  which trump is right, does not carry.

**Reading: the formula is right, the divergence may not be.** prior ·
exp(A/η) is the exact optimum of "maximise E_π[A] within a KL budget of
the prior" (MPO; Muesli's CMPO; Gumbel MuZero; Grill et al. 2020).
Cross-entropy fits it by forward KL(t‖π). Its logit gradient, π − t,
weighs a probability error the same whether the card costs nothing or a
point. Forward KL is also lenient in the blunder's own direction: mass on
a card the target gives about zero. A student that cannot fit everything
leaves its error where cross-entropy puts it, by probability, not by
score. Row weighting (stakes, regret) cannot change this, since it scales
whole rows. Two losses share the target's optimum but place the error
they leave by score:
- **reverse KL(π‖t)** = −E_π[A]/η + KL(π‖prior) + const: maximise expected
  Q directly, regularised to the prior (SAC's policy step; Grill et al.
  2020). Its gradient on card a is π(a)(A(a) − E_π[A])/η. Risk: it seeks
  a single card, sharpens, and chases the training rows' Q noise, which
  the held-out read would catch.
- **cross-entropy plus λ·E_π[Q_max − Q]/σ_A**: the target as a regulariser
  beside an expected-Q term, Muesli's shape.

The loss screen (§12.20.6) ran ahead of the independent re-search (the
noise ceiling), because it is cheaper and asks the more direct question.

#### 12.20.6 The loss screen: placing the error by score

`loss_fit.py` trains the whole play path on L0e6's frozen trunk features
over iterations 1–3 (the `replay` set), with the replica's real mechanics
(clip 0.3, 32-episode steps, Adam 1e-3, 10 epochs):
- `ce`: the current loss, −Σ t log π (identical to `replay`);
- `rkl`: reverse KL(π‖t);
- `ce-q1`, `ce-q4`: CE + λ·E_π[Q_max − Q]/σ_A with λ 1 and 4. λ 4 is about
  reverse KL's pressure on Q (σ_A/η ≈ 3.6).

Every read is held out on iteration 4 (retilted targets) and is the e10
average of the last four epochs. Score missed is ×1000. "Recovered" is
the share of the target's saving over the start that the student reaches.
The fail-off part is the score missed on fail cards, the rest is the
choice of trump. Files: `loss_fit_screen.txt`/`.json` (the screen),
`loss_fit.txt`/`.json` (the rerun of `ce`, `rkl` and `ce-q4` with a
temperature sweep, identical at T 1), `loss_fit_<config>.pt` (the
averages).

| Loss | All rows | Recovered | Called trick | of which fail-off | Recovered | Neighbours | of which fail-off | KL | Entropy | Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| start (L0e6) | 8.869 | — | 7.563 | 2.158 | — | 13.869 | 1.047 | 0.1302 | 0.635 | 7.86 |
| `ce` | 8.192 | 13% | 7.601 | **2.887** | −1% | 13.010 | 1.664 | **0.1271** | 0.617 | 4.20 |
| `ce-q1` | 7.639 | 23% | 6.725 | 2.198 | 16% | 12.741 | 1.485 | 0.1402 | 0.577 | 4.02 |
| `ce-q4` | **7.185** | **31%** | 5.730 | 1.696 | 36% | **12.571** | 1.274 | 0.1750 | 0.524 | 3.44 |
| `rkl` | 7.325 | 28% | **5.567** | **1.302** | **39%** | 12.981 | 0.996 | 0.1965 | 0.502 | 5.95 |
| target | 3.454 | 100% | 2.467 | 0.192 | 100% | 7.168 | 0.458 | 0 | 0.515 | 0 |

- **Cross-entropy reproduces the regression held out.** It raises the
  called trick's fail-off cost (2.16 → 2.89) while the neighbours improve.
  That is 2.0's interference, on states no config trained on, in the
  replica.
- **Both score-aware losses reverse it,** and the neighbours still
  improve. Every loss still drifts down slowly at e10. Over e7–e10 the
  overall score missed falls by 0.12 for `ce`, 0.07 for `rkl` and 0.03
  for `ce-q4`, which leads at every epoch from e2 on.
- **Neither collapses.** Their entropy (0.50–0.52) sits at the target's
  (0.515). It is cross-entropy's student that is off: much softer than
  its own target (0.617). That is forward KL hedging on states it cannot
  fit.

**Is it only sharpening?** A lower sampling temperature also sharpens,
with no retraining, and deployment already plays at about T 0.5. The same
reads at temperatures (selected rows of the sweep):

| Policy | T | Entropy | All rows | Called trick | of which fail-off | Neighbours | KL |
|---|---|---|---|---|---|---|---|
| start | 0.6 | 0.491 | 8.029 | 6.288 | 1.456 | 13.487 | 0.182 |
| start | 0.5 | 0.444 | 7.856 | 6.033 | 1.344 | 13.428 | 0.228 |
| `ce` | 0.7 | 0.512 | 7.486 | 6.325 | 2.070 | 12.634 | 0.160 |
| `ce` | 0.5 | 0.424 | 7.104 | 5.667 | 1.714 | 12.485 | 0.242 |
| `ce` | 0.4 | 0.371 | 6.946 | 5.397 | 1.586 | 12.444 | 0.331 |
| `ce-q4` | 1.0 | 0.524 | 7.185 | 5.730 | 1.696 | 12.571 | 0.175 |
| `ce-q4` | 0.7 | 0.430 | 6.814 | 5.052 | 1.349 | 12.385 | 0.266 |
| `ce-q4` | 0.5 | 0.353 | **6.621** | **4.714** | 1.199 | **12.336** | 0.421 |
| `rkl` | 1.0 | 0.502 | 7.325 | 5.567 | 1.302 | 12.981 | 0.197 |
| `rkl` | 0.7 | 0.415 | 7.037 | 5.115 | 1.153 | 12.901 | 0.304 |
| `rkl` | 0.5 | 0.344 | 6.885 | 4.885 | **1.105** | 12.892 | 0.479 |

- **About half of the called trick's gain is sharpening.** The untrained
  start at T 0.6 (6.29) already beats `ce` at T 1 (7.60), and the losses'
  KL rise is mostly their sharpness.
- **At equal entropy the score-aware losses still win.**
  - `ce-q4` against `ce`: about 0.30 less missed overall (7.19 against
    7.49 at entropy ≈ 0.52; 6.81 against 7.10 at ≈ 0.43). On the called
    trick 0.6, and on the neighbours 0.1 less.
  - `rkl` gains as much on the called trick, but is 0.35–0.4 worse than
    sharpened `ce` on the neighbours.
- **At deployment's T 0.5, `ce` keeps the regression** (called-trick
  fail-off 1.71 against the start's 1.34), as the battery found for θ₁.
  `ce-q4` (1.20) and `rkl` (1.11) take it below the start, and `ce-q4`
  is best overall and on the neighbours.
- **Verdict: cross-entropy with an expected-Q term goes into the real
  distillation.**

**In the distillation** (branch `distill-qloss`, `eb145390`, off
`distill-schedule`; worktree `sheepsheadai-qloss`). `--q-weight W` adds
W·E_π[Q_max − Q]/η to each targeted row's CE. The scale is the target's
own temperature, so W 1 is the expected-Q part of reverse KL(π‖t) beside
forward KL: in σ_A units it is λ = σ_A/η ≈ 3.5, about `ce-q4`. No new
constant is introduced, and it is off by default. The real arms
(`run_Q.sh`, queued after `run_RP.sh`, arms in `Q/arms.txt`), distilled
from θ₀ with the pinned recipe:
- Q0: iteration 1's corpus, `--q-weight 1` (pairs with L0);
- QP0: the replay corpus, `--q-weight 1` (pairs with RP0).

They are read as the RP arms are: the head-phase average and e10, the
fit check at every epoch, the held-out separation and regret, both
batteries and head to head against L0e10.

#### 12.20.7 Control: is the expected-Q term only a sharper target?

The term changes the loss's optimum. Over the simplex, the minimiser of
−Σ t log π + c·Σ π(a)·gap(a), with gap = Q_max − Q, is not t but

  π*(a) = t(a) / (μ + c·gap(a)),

with μ setting the sum to one: t pushed further toward the best card.
§12.20.6's temperature control sharpened the student at sampling time, but
never trained CE toward a sharper target. If that matched `ce-q4`, the
simpler fix would be a lower η and no new term.

`loss_fit.py` (same replica, data and reads as §12.20.6) gains four plain
CE configs, trained toward other targets:
- `ce-opt4`: `ce-q4`'s own minimiser π*, c = 4/σ_A (μ by bisection per
  row);
- `ce-eta10`, `ce-eta7`, `ce-eta5`: the training targets retilted from
  their priors at η 0.010, 0.007 and 0.005, with the production clip
  (±8). This is what lowering η in the recipe would do.

The retilt at η 0.014 rebuilds the corpus targets to 2.8e-7. The held-out
reads stay against the η 0.014 retilt, so the numbers compare directly
with §12.20.6. Files: `loss_fit_eta.txt`/`.json`,
`loss_fit_{ce-opt4,ce-eta10,ce-eta7,ce-eta5}.pt`.

The targets themselves, on the training rows (score missed ×1000):

| Target | All rows | Called trick | of which fail-off | Neighbours | Entropy |
|---|---|---|---|---|---|
| t, η 0.014 | 3.530 | 2.381 | 0.262 | 6.896 | 0.501 |
| η 0.010 | 2.912 | 2.011 | 0.147 | 5.533 | 0.467 |
| η 0.007 | 2.392 | 2.092 | 0.085 | 4.240 | 0.425 |
| η 0.005 | 2.071 | 2.478 | 0.061 | 3.366 | 0.385 |
| π*, `ce-q4` | 1.840 | 1.293 | 0.093 | 3.175 | 0.438 |

At η 0.005 the clip binds once a card trails the mean by 0.04 in Q, so the
called trick's choice of trump flattens and its score missed rises.

The students, held out, e10 averages at T 1 (§12.20.6's rows repeated):

| Loss | All rows | Recovered | Called trick | of which fail-off | Recovered | Neighbours | of which fail-off | KL | Entropy | Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| start (L0e6) | 8.869 | — | 7.563 | 2.158 | — | 13.869 | 1.047 | 0.1302 | 0.635 | 7.86 |
| `ce`, η 0.014 | 8.192 | 13% | 7.601 | 2.887 | −1% | 13.010 | 1.664 | 0.1271 | 0.617 | 4.20 |
| `ce-eta10` | 8.244 | 12% | 7.982 | 3.043 | −8% | 12.951 | 1.916 | 0.1301 | 0.626 | 2.77 |
| `ce-eta7` | 8.342 | 10% | 8.506 | 3.551 | −19% | 12.887 | 1.916 | 0.1342 | 0.639 | 3.57 |
| `ce-eta5` | 8.438 | 8% | 9.175 | 3.952 | −32% | 12.984 | 2.269 | 0.1412 | 0.652 | 1.89 |
| `ce-opt4` | 8.692 | 3% | 9.718 | **5.098** | −42% | 13.013 | 2.611 | 0.1413 | 0.670 | 1.45 |
| `ce-q4` | **7.185** | **31%** | **5.730** | **1.696** | **36%** | **12.571** | 1.274 | 0.1750 | **0.524** | 3.44 |

- **A sharper target makes the CE student blurrier, not sharper.** Its
  entropy rises in step with the target's sharpness (0.617 → 0.670), and
  the called trick's fail-off gets worse (2.89 → 5.10). `ce-opt4` also
  fits its own training rows worse than `ce` (train score missed 7.98
  against 7.54), and its called trick swings from epoch to epoch (fail-off
  4.5–9.2 held out).
- **Δ falls to 1.45–3.57 while play gets worse.** This is another case of
  the gap being gamed (§12.20.2).

At equal entropy (≈ 0.50–0.53) and at deployment's T 0.5:

| Policy | T | Entropy | All rows | Called trick | of which fail-off | Neighbours |
|---|---|---|---|---|---|---|
| `ce` | 0.7 | 0.512 | 7.486 | 6.325 | 2.070 | 12.634 |
| `ce-eta10` | 0.7 | 0.520 | 7.490 | 6.577 | 2.103 | 12.479 |
| `ce-eta7` | 0.7 | 0.532 | 7.532 | 6.979 | 2.501 | 12.378 |
| `ce-eta5` | 0.6 | 0.500 | 7.330 | 6.927 | 2.316 | 12.198 |
| `ce-opt4` | 0.6 | 0.511 | 7.398 | 6.747 | 2.826 | **12.044** |
| `ce-q4` | 1.0 | 0.524 | **7.185** | **5.730** | **1.696** | 12.571 |
| `ce` | 0.5 | 0.424 | 7.104 | 5.667 | 1.714 | 12.485 |
| `ce-eta10` | 0.5 | 0.430 | 7.082 | 5.866 | 1.706 | 12.272 |
| `ce-eta7` | 0.5 | 0.441 | 7.089 | 6.224 | 2.058 | 12.158 |
| `ce-eta5` | 0.5 | 0.450 | 7.107 | 6.513 | 2.049 | 12.074 |
| `ce-opt4` | 0.5 | 0.460 | 7.138 | 6.246 | 2.491 | **11.902** |
| `ce-q4` | 0.7 | 0.430 | 6.814 | 5.052 | 1.349 | 12.385 |
| `ce-q4` | 0.5 | 0.353 | **6.621** | **4.714** | **1.199** | 12.336 |

- **Sharper targets trade the called trick for the neighbours.** At equal
  entropy they gain 0.2–0.6 on the neighbours and lose 0.3–0.8 on the
  called trick, with the fail-off part 0.3–1.1 worse. Overall they are
  flat against `ce` (7.33–7.53 against 7.49 at ≈ 0.51).
- **`ce-q4` is better than all of them overall (by 0.15–0.35) and on the
  called trick (by 0.6–1.2).** At deployment's T 0.5 its called-trick
  fail-off is 1.20 against 1.71–2.49. The sharpest CE students beat it on
  the neighbours by 0.3–0.5.
- **The reading.** The two losses share an optimum but differ where the
  student cannot reach it. A sharp target made from a noisy search Q puts
  a different best card on near-identical states. Where the trunk cannot
  tell the states apart (the called trick against its neighbours,
  §12.15), cross-entropy averages these conflicting targets into a hedge,
  and the sharper the targets, the larger the hedge. Where the states are
  separable (the plentiful neighbours), a sharper target is simply better.
  The expected-Q term's gradient, π(a)·(A(a) − E_π[A]), uses the score of
  the cards the student actually plays, so it moves mass off costly cards
  whether or not the target can be fitted.
- **Verdict: the expected-Q term is not a sharper target in disguise, and
  a lower η is not an alternative.** The real arms stand as queued.
  Whether a lower η *combined* with the term keeps `ce-q4`'s called trick
  and adds the sharp targets' neighbour gain is open; it would be a dose
  question for after the real arms.

#### 12.20.8 Review of §12 and the expected-Q fix (2026-12-22)

The user asked a separate session to review §12 and the CE + expected-Q
fix. Its findings are below, checked where they touch this record. Its
scripts and small outputs are copied to
`runs/label_audit_202612/review_202612/` (`tr.py`, `tr2.py`, `sum.py`,
`d1.py`, `d2.py`, `noise.py`, `out_*.json`). The feature caches (`*.pt`,
about 750 MB) were left behind, since they can be rebuilt.

**Queue change (approved by the user).** `Q/arms.txt` now runs QP0, then
QP2, then Q0. QP2 is new: the replay corpus with `--q-weight 1
--head-params play --head-lr 2e-4`, pairing with RP2 as QP0 pairs with
RP0. The loss screen trained the whole play path, so a failure of QP0
alone would be ambiguous. `run_Q.sh` had not yet started when the file
changed.

**The reviewer's screens.** These use this replica from L0e6 on a fifth
of the data:
- the first 8 shards (8k episodes) of each corpus;
- 7,500 steps, read as the average of the last 4 checkpoints (every 750
  steps), over 2–3 seeds;
- "All" is iteration 4's first 3 shards; "called" is every classified
  iteration-4 row.

Score missed ×1000:

| Arm | All, T 1 | Called, T 1 | Called, T 0.5 |
|---|---|---|---|
| start (L0e6) | 9.33 | 7.56 | 6.03 |
| iteration 1, `ce-q4`, retilted | 8.77 | 7.65 | 6.86 |
| iterations 1–3, `ce` | 8.85 | 8.19 | 6.45 |
| iterations 1–3, `ce-q4` | 7.87 | 6.75 | 5.87 |
| iterations 1–3, `ce-q4`, retilted | 7.89 | 6.21 | 5.38 |
| same, simulated 1 replicate | 8.21 | 6.63 | 5.61 |

"Retilted" means the training targets were rebuilt from L0e6's policy at
η 0.014. The 1-replicate row adds Gaussian noise of variance
⅔·`search_q_s2_centered` to Q.
- **More games with fewer replicates looks like the bigger lever.** Rows 2
  and 6 cost the same search, and 3× the episodes at 1 replicate beats 3
  replicates.
  - The comparison uses a fifth of the real corpus size.
  - The 3× set also brings iterations 2–3's newer labels.
  - The noise is simulated.
- **Retilting is a trade.** At T 0.5 it gains about 0.5 on the called
  trick and loses about 0.4 on the neighbours.
- **Suit-permutation augmentation (C/S/H) did not help.** CE + reverse KL
  lost to `ce-q4` overall. Reverse KL alone was best on the called trick.

**Corrections to this record.**
1. **The tilt is not the new loss's optimum.** `eb145390`'s code comment
   and commit message on `distill-qloss` say it is, and §12.20.7 shows it
   is not. The losses that keep t as their optimum (`rkl`, CE + reverse
   KL) got about half of `ce-q4`'s overall gain over `ce` at T 0.5 (`ce`
   7.10, `rkl` 6.89, `ce-q4` 6.62). So part of the gain is a larger
   step away from the prior.
   - §12.20.7 shows that a larger step through a sharper target does not
     help. The step only pays through the term.
   - Across iterations the student becomes the next prior, so a loss
     whose optimum is sharper than t compounds. Watch entropy and KL to
     the prior from iteration to iteration.
2. **The "recovered" shares are flattered.** §12.20.5 and §12.20.6 grade
   the target with the same Q it was built from. The review split the
   replicate noise: Q + cε builds the target, Q − ε/c grades it, with
   c = 0.5 and the target's own prior. That leaves about 70% of the
   target's gain overall and 83% on the called trick. Applied to these
   figures, `ce` recovers about 18% and `ce-q4` about 44% overall (about
   43% on the called trick), not 13% and 31%. This covers only replicate
   noise, not errors the replicates share.
3. **Held-out regret is graded by the same search Q the new loss
   optimises.** §12.12 played out best trump against best fail, but not
   the choice among trumps, which is most of the regret. The
   score-missed gains on the trump choice are not yet confirmed by
   play-outs.
4. **RP0's held-out retention KL is 0.025, against L0's 0.0024.** Its
   holdout also mixes θ₁ and θ₂ anchors, so part of that rise is the
   yardstick.
5. **The real replay arms miss the battery's bar.** Called trick, score
   per 100 deals (`report_calledtrick_RP.txt`): RP0e10 1.42, RP0h 1.56,
   RP2e10 1.67, RP2h 1.68, against L0e10 1.58, θ₀ 0.96 and the bar of 1.1.
   The rest of RP0/RP2 is recorded in §12.20.3 when `run_RP.sh` finishes.

**Suggested next** (not started; the user's call):
- a. Play out held-out rows where `ce` and `ce-q4` pick different trumps.
- b. A real comparison of 1 against 3 replicates at equal search cost
  within one iteration, before iteration 5's corpus resumes (paused at
  400/8000). First check what needs ≥ 2 replicates: `summarize_committee`
  returns None below 2.
- c. A second seed for whichever Q arm wins.
- d. If replay is adopted, keep bidding retention to the current corpus
  only.

#### 12.20.9 Played out: the expected-Q gains are real (2026-12-22)

This checks review points 2–3 (§12.20.8). §12.20.5–7 grade every policy
by the search's Q, the same Q the expected-Q term optimises. §12.12 played
out best trump against best fail, but not the choice among trumps.
`playout_fit.py` therefore plays out every legal card of 11,199 held-out
iteration-4 rows from the row's real deal, with every seat on θ₀'s argmax
(as §12.12; 43,474 play-outs). Each replica policy (§12.20.6–7, the e10
averages on L0e6's trunk) is graded by its expected played-out score
Σ_a π(a)·S(a), beside the search's prediction Σ_a π(a)·12·Q(a). The rows
are a union of:
- **disagree:** the 8,340 rows where `ce` and `ce-q4` put their most
  probable trump on different cards;
- **called:** all 1,536 called-trick rows;
- **random:** 1,500 rows drawn at random.

Files: `playout_rows.json`, `playout_theta0.jsonl`, `playout_report.txt`.
The table reads score per 100 decisions, against the start at T 1, paired
over rows (± one standard error). Played out is S, predicted is Q.

| Policy | T | Random S | Random Q | Called S | Called Q | Disagree S | Disagree Q |
|---|---|---|---|---|---|---|---|
| `ce` | 1 | +1.55 ± 0.67 | +1.03 | −0.04 ± 0.46 | −0.05 | +1.33 ± 0.38 | +1.19 |
| `ce-q4` | 1 | **+3.03 ± 0.93** | +2.30 | **+2.62 ± 0.61** | +2.20 | **+3.42 ± 0.64** | +2.79 |
| `rkl` | 1 | +2.23 ± 0.82 | +1.92 | +2.35 ± 0.53 | +2.39 | +1.91 ± 0.45 | +1.99 |
| `ce-eta10` | 1 | +1.91 ± 0.68 | +1.03 | −0.41 ± 0.51 | −0.50 | +1.73 ± 0.41 | +1.35 |
| `ce-eta7` | 1 | +1.80 ± 0.73 | +0.97 | −1.05 ± 0.53 | −1.13 | +1.91 ± 0.43 | +1.30 |
| `ce-eta5` | 1 | +2.24 ± 0.81 | +1.02 | −2.04 ± 0.61 | −1.94 | +1.78 ± 0.46 | +1.27 |
| `ce-opt4` | 1 | +2.02 ± 0.92 | +0.69 | −2.13 ± 0.58 | −2.59 | +1.60 ± 0.51 | +1.09 |
| start | 0.5 | +1.25 ± 0.48 | +1.17 | +1.98 ± 0.34 | +1.84 | +0.04 ± 0.26 | +0.57 |
| `ce` | 0.5 | +2.34 ± 0.83 | +2.11 | +2.19 ± 0.60 | +2.28 | +1.59 ± 0.46 | +1.98 |
| `ce-q4` | 0.5 | +3.21 ± 1.13 | +2.84 | **+3.81 ± 0.77** | +3.42 | **+4.10 ± 0.80** | +3.50 |
| `rkl` | 0.5 | +2.78 ± 1.00 | +2.39 | +3.24 ± 0.68 | +3.21 | +2.05 ± 0.61 | +2.24 |
| `ce-eta10` | 0.5 | +2.71 ± 0.81 | +2.23 | +2.07 ± 0.65 | +2.04 | +2.37 ± 0.49 | +2.44 |
| `ce-eta7` | 0.5 | +3.02 ± 0.85 | +2.42 | +1.88 ± 0.66 | +1.61 | +2.98 ± 0.52 | +2.51 |
| `ce-eta5` | 0.5 | **+3.34 ± 0.94** | +2.52 | +1.18 ± 0.73 | +1.26 | +2.91 ± 0.57 | +2.62 |
| `ce-opt4` | 0.5 | +3.06 ± 1.02 | +2.53 | +2.07 ± 0.70 | +1.58 | +3.02 ± 0.61 | +2.83 |

Direct pairs, played out (S) and predicted (Q), score per 100 decisions:

| Pair | Random S | Random Q | Called S | Called Q | Disagree S | Disagree Q |
|---|---|---|---|---|---|---|
| `ce-q4` − `ce`, T 1 | +1.48 ± 0.53 | +1.27 | +2.66 ± 0.40 | +2.25 | +2.09 ± 0.52 | +1.60 |
| `ce-q4` − `ce`, T 0.5 | +0.87 ± 0.70 | +0.73 | +1.62 ± 0.50 | +1.14 | +2.51 ± 0.82 | +1.52 |
| `rkl` − `ce`, T 0.5 | +0.43 ± 0.69 | +0.28 | +1.05 ± 0.40 | +0.94 | +0.45 ± 0.58 | +0.27 |
| `ce-q4` − `rkl`, T 0.5 | +0.43 ± 0.68 | +0.45 | +0.58 ± 0.49 | +0.21 | +2.05 ± 0.84 | +1.25 |
| `ce-q4` − `ce-eta5`, T 0.5 | −0.12 ± 0.77 | +0.32 | +2.63 ± 0.64 | +2.16 | +1.19 ± 0.74 | +0.88 |
| `ce-q4` − `ce-opt4`, T 0.5 | +0.16 ± 0.78 | +0.31 | +1.74 ± 0.51 | +1.84 | +1.08 ± 0.64 | +0.66 |
| `ce` − start, T 0.5 | +1.09 ± 0.92 | +0.94 | +0.21 ± 0.58 | +0.44 | +1.55 ± 0.55 | +1.40 |
| `ce-q4` − start, T 0.5 | +1.96 ± 1.27 | +1.68 | +1.83 ± 0.74 | +1.58 | +4.06 ± 0.94 | +2.93 |

On the disagree rows, `ce-q4`'s top trump minus `ce`'s plays out at
+5.83 ± 1.88 per 100 rows (predicted +2.42 ± 0.47). It is better on 10% of
the rows and worse on 9%; the rest tie.

- **The search's grading holds up when played out.** Every policy's
  played-out gain has the sign the search predicts, and agrees with it
  within about one standard error. The gains on the choice of trump are
  real: on the disagree rows `ce-q4` gains +2.1 to +2.5 per 100 decisions
  over `ce`, which is 3–4σ at T 1. Review point 3's worry does not bite.
- **The played-out gains are a little larger than predicted, not
  smaller.** Card by card, played-out score rises 0.73 per unit of search
  Q (the within-row slope), so the search overstates differences between
  single cards. The policies' moves still play out at or above their
  prediction.
- **On the called trick, `ce-q4` beats `ce` by +2.7 ± 0.4 at T 1 and
  +1.6 ± 0.5 at T 0.5 played out.** At T 0.5, `ce` is no better than the
  untrained start (+0.21 ± 0.58), as the battery found for θ₁. `ce-q4`
  gains +1.8 ± 0.7 over the start.
- **The sharper targets' called-trick loss is real.** CE at η 0.005 and
  toward π* play out 2.0–2.1 worse than the start at T 1, as predicted.
  Their general-row gain at T 0.5 is real too: `ce-eta5` ties `ce-q4` on
  the random rows (−0.12 ± 0.77). §12.20.7's trade stands.
- **Reverse KL sits between `ce` and `ce-q4`,** close to `ce-q4` on the
  called trick and close to `ce` on the disagree rows.

Caveats:
- One play-out per card, with θ₀'s argmax at every seat. That is a fixed
  continuation, not the student's own, as in §12.12.
- These are replica policies on a frozen trunk, not the real arms.

#### 12.20.10 The queue after the review (2026-12-22)

The user accepted all four of the review's suggestions. They added that
the bidding heads are trained by PPO between iterations, so they must
never be retained at an earlier iteration's values.
- **The comment fix**: `0963dfbe` on `distill-qloss`, comment only.
- **Replay without stale retention** (`7159c3a4`, `--replay-dirs`).
  Earlier corpora train their targeted rows only. Their retention rows
  are dropped, and the holdout is the current corpus's alone. In 2.0
  those are the pick, partner and bury rows: 2.0's corpora search
  leaster play, so no leaster row is a retention row.
  - QP0 and QP2 now replay iterations 2–3 this way, so the RP0 they pair
    with differs from them in retention as well as in the loss.
    Retention does not drive play (§12.20), so the comparison holds.
  - The review's update: RP0's holdout retention KL was 0.068 already at
    epoch 0, so its 0.025 reflects the mixed anchors in the yardstick,
    not drift.
- **The annealed whole-network arm, W0** (agreed with the user through the
  review session). It uses branch `distill-anneal` (`e4f1cc63`; worktree
  `sheepsheadai-anneal`), whose `--lr-schedule cosine` scales both phases'
  rates by one cosine from 1 to 0, stepped at every optimizer step.
  - W0 trains 10 whole-network epochs at 1e-4 under the cosine, with no
    head phase, `--q-weight 1` and iterations 2–3 replayed. QP0 is its
    nearest comparator.
  - `run_W.sh` runs W0, then Q0, after `run_Q.sh` (QP0, QP2).
- **One replicate on 2.7× the games** (agreed: after the queue, third
  scale). Branch `committee-one-replicate` (`fdaa4313`, off the 2.0 run's
  `e3d7eab6`; worktree `sheepsheadai-onerep`) lets a one-replicate
  committee label its nodes. Its noise is the prior's alone. Larger
  committees still need two usable replicates.
  - `run_1R.sh` generates 7,000 games (35 shards) of θ₀ at 1 replicate,
    with iteration 1's config and seed, so the same deals.
  - It distils R1 on those games against R3 on iteration 1's first 2,600
    games (13 shards) at 3 replicates, at equal search cost, both with
    `--q-weight 1`, with Q0 as the full-size reference.
  - **The equal-cost match** (the review session timed it, 2026-12-22;
    the user approved cutting 7,800 to 7,000):
    - Setup: six θ₀ games, each searched at both settings with iteration
      1's corpus config on `fdaa4313`. One torch thread, CPU time, order
      alternated, W0 running alongside. The actions played were identical
      at both settings.
    - 3 replicates cost 289 CPU s per game and 1 replicate 108 s. The
      ratio is 0.372 overall (0.355–0.431 per game), so 2,600 / 0.372 ≈
      7,000 games. 7,800 would have been about 12% more search than R3.
      Iteration 1 averaged about 270 s per game, so the scale agrees.
    - World building (`_plant`) is 67% of the 3-replicate time. It isn't
      batched across replicates, and at 1 replicate it falls to 0.334 of
      the cost.
    - The merged network rounds are 17%. They fall to 0.44 as the mean
      batch shrinks from 93 rows to 31.
    - A one-replicate committee takes `_observe_completers_batched` (five
      encoder calls per trick end) rather than the merged path. The merged
      path would bring the ratio to 0.355, about an hour over this arm.
      It needs a code change and possibly new search goldens, so it is
      skipped.
    - Expected generation: about 24–25 hours at 8 workers, scaled from
      iteration 1's 75 hours.
    - Scripts and raw rows: `runs/label_audit_202612/review_202612/rep/`.
  - It waits for the user to decide and launch it after `run_W.sh`.
- **A second seed for the winning Q arm**, once the Q arms are read.

#### 12.20.11 The expected-Q arms: the separation is fixed, the level oscillates (2026-12-22)

`run_Q.sh` (code `7159c3a4` on `distill-qloss`, 01:57–09:52) ran two arms
from θ₀ with the pinned recipe, `--q-weight 1` and iterations 2–3
replayed by `--replay-dirs`:
- QP0, which pairs with RP0;
- QP2, which pairs with RP2: the head phase trains the whole play path at
  2e-4.

They share the trunk phase, so QP0e6 = QP2e6. Each is read at e10 and by
the average of its four head epochs (h, `AVG/QP{0,2}h.pt`), with the same
reads as RP.

Files: `run_Q.log`, `fit_QP{0,2}.txt`, `heldout_iter4_QP{0,2}.txt`,
`report_calledtrick_Q.txt`, `report_standard_Q.txt`,
`h2h_QP*_vs_L0e10.json`.

The batteries and head to head are in score per 100 deals, and head to
head is against L0e10. Δ is the fit check's separation gap on training
rows.

| Arm | Δ (fit check) | Held-out Δ, retilt | Called-trick battery | Point fail | Head to head |
|---|---|---|---|---|---|
| θ₀ | 7.24 | 8.19 | 0.96 | 0.22 | — |
| L0e10 | — | 6.47 | 1.58 | 0.57 | 0 |
| RP0e10 | 4.10 | 5.84 | 1.42 | 0.47 | +3.19 ± 0.27 |
| RP2e10 | 3.81 | 5.04 | 1.67 | 0.56 | +3.82 ± 0.27 |
| QP0e10 | 0.21 | 2.63 | 1.35 | 0.43 | +2.90 ± 0.27 |
| QP0h | 1.98 | 3.99 | 1.67 | 0.61 | +3.01 ± 0.27 |
| QP2e10 | 1.67 | 4.20 | **1.06** | **0.33** | **+3.99 ± 0.27** |
| QP2h | 1.78 | 3.89 | 1.71 | 0.62 | +3.87 ± 0.27 |

The battery's deployed fail-off rates (%) for the called trick:

| Arm | Last defender | Defender behind | Point fail, last defender | Point fail, defender behind |
|---|---|---|---|---|
| θ₀ | 1.6 | 2.6 | 0.5 | 0.9 |
| L0e10 | 2.9 | 4.1 | 1.5 | 2.2 |
| QP0e10 | 2.5 | 3.4 | 1.0 | 1.7 |
| QP0h | 3.0 | 4.3 | 1.5 | 2.4 |
| QP2e10 | 2.2 | 2.5 | 0.8 | 1.4 |
| QP2h | 3.2 | 4.3 | 1.5 | 2.4 |

Held-out score missed (×1000) on iteration 4's classes:

| Arm | Defender behind | Last defender | Teammate untrumped | Picker's side untrumped |
|---|---|---|---|---|
| θ₀ | 8.42 | 5.76 | 15.28 | 11.94 |
| L0e10 | 9.57 | 6.92 | 14.37 | 11.55 |
| RP0e10 | 8.84 | 6.66 | 14.09 | 11.32 |
| RP2e10 | 9.11 | 6.89 | 13.85 | 11.14 |
| QP0/QP2e6 | 7.41 | 5.61 | 13.71 | 11.15 |
| QP0e10 | 7.03 | 5.88 | 13.50 | 10.70 |
| QP0h | 7.32 | 6.11 | 13.38 | 10.53 |
| QP2e10 | **6.37** | 5.76 | 13.76 | 11.15 |
| QP2h | 7.26 | 6.35 | 13.26 | 10.54 |

The standard battery (score missed per 100 deals):

| Family | θ₀ | L0e10 | RP0h | RP2h | QP0h | QP2h |
|---|---|---|---|---|---|---|
| Over-trump | 1.94 | 1.63 | 1.57 | 1.53 | 1.46 | 1.47 |
| Schmear | 0.40 | 0.35 | 0.32 | 0.32 | 0.36 | 0.34 |
| Speculative schmear | 1.22 | 1.18 | 1.01 | 0.98 | 0.79 | 0.81 |
| Over-take | 1.15 | 1.11 | 1.09 | 1.10 | 1.14 | 1.11 |
| Trump lead | 0.50 | 0.35 | 0.18 | 0.20 | 0.17 | 0.18 |
| Called-suit lead | 0.70 | 0.55 | 0.34 | 0.34 | 0.23 | 0.23 |

The fit check's training-row fail-off rates (%) through the head phase,
with the separation gap Δ = (defender behind − 3.51) − (teammate
untrumped − 12.65):

| Epoch | QP0 DB | QP0 TM | QP0 Δ | QP2 DB | QP2 TM | QP2 Δ | RP0 Δ |
|---|---|---|---|---|---|---|---|
| e6 | 4.86 | 12.63 | 1.37 | 4.86 | 12.63 | 1.37 | 4.47 |
| e7 | 10.71 | 16.70 | 3.15 | 9.51 | 16.51 | 2.14 | 4.25 |
| e8 | 9.91 | 16.73 | 2.32 | 11.58 | 18.56 | 2.16 | 3.84 |
| e9 | 4.65 | 11.12 | 2.67 | 5.63 | 12.86 | 1.91 | 4.34 |
| e10 | 5.76 | 14.69 | 0.21 | 4.66 | 12.13 | 1.67 | 4.10 |
| h | 7.05 | 14.21 | 1.98 | 7.24 | 14.60 | 1.78 | 4.16 |

Readings:
- **The expected-Q term fixes the separation.** Through the head phase,
  Δ falls from RP0's 3.8–4.5 to 0.2–3.2, and the reads (e10, h) from RP's
  3.8–4.4 to 0.2–2.0. The best before was the replica's adapter
  (2.2–2.8, §12.19), and it overfitted. The held-out retilted Δ falls from
  RP's 5.0–5.8 to 2.6–4.2.
- **Held out, the called trick beats θ₀ for the first time.** Defender
  behind misses 6.37–7.41 against θ₀'s 8.42 and RP's 8.84–9.28. Last
  defender is level with θ₀ (5.61–6.35 against 5.76). The neighbours stay
  at or better than RP's.
  - This grades by the search's Q, the Q the term optimises. §12.20.9's
    play-outs back that grading as real score.
- **What remains is the common fail-off level, and it oscillates through
  the head phase.** Defender behind and teammate untrumped swing together
  by 5–7 points from epoch to epoch (QP2: 9.51, 11.58, 5.63, 4.66), while
  Δ stays near 2. This is §12.19.7's oscillation.
  - The battery reads the deployed level, so it follows the swing.
    QP2e10 is at a trough and passes the bar (1.06 ≤ 1.1). Its average
    sits at the trajectory's middle and misses (1.71). QP0e10 reads 1.35
    and QP0h 1.67.
  - So QP2e10's pass is one draw from an oscillating trajectory. It is not
    yet a result. The averages are the robust read, and they miss.
- **Head to head the term costs nothing and adds nothing beyond replay.**
  QP0 is level with RP0 (−0.29 and +0.13), and QP2 with RP2 (+0.17 and
  +0.18). The unpaired differences have an SE of about 0.38. Every arm
  clears the −0.49 bar by 12σ or more.
- **On the standard battery the term helps several families beyond
  replay:**
  - speculative schmear 1.01 → 0.79;
  - called-suit lead 0.34 → 0.23;
  - over-trump 1.57 → 1.46.

  Schmear and over-take are flat (within 0.04).
- **The neighbours' bar.** On training rows, teammate untrumped is within
  1.5 of its target (12.65) at QP2e10 (12.13). It is 1.6–2.0 over for
  QP0e10 and the averages, and that excess is the same common level.
  Held out (target 10.86), QP0h reads 10.37 and QP2h 11.45.

**What follows.** The term fixed what it targets. The remaining failure is
the head phase's oscillation, the orthogonal problem §12.20 set aside to
fold in after the fit. W0 tests exactly that: the whole network, no head
phase, and the rate annealed to zero. It is running now (`run_W.sh`,
started 09:52), then Q0. The second seed (review item c) waits for W0's
read, which decides between QP2 and W0.

**Correction (2026-12-22, from W0's early read): Δ against iteration 1's
targets flatters every replay arm.** The replay arms (RP, QP, W0) train
on iterations 1–3, but the fit check scores them against iteration 1's
targets alone. Iterations 2–3's targets tilt θ₁'s and θ₂'s priors, which
fail off more on the neighbours. W0e10 fit-checked against each corpus
(`fit_iter{2,3}_W0e10.txt`; W0 trained on every row of these corpora, so
both splits there are training rows), fail-off %, student / target:

| Corpus | Defender behind | Teammate untrumped | Picker's side untrumped |
|---|---|---|---|
| Iteration 1 | 5.76 / 3.51 | 13.99 / 12.65 | 21.66 / 22.96 |
| Iteration 2 | 5.41 / 4.58 | 15.32 / 19.30 | 21.62 / 23.98 |
| Iteration 3 | 4.88 / 2.65 | 14.36 / 17.36 | 21.43 / 24.47 |
| Pooled (row-weighted) | about 5.3 / 3.6 | about 14.5 / 16.7 | — |

- Against the mix it trained on, W0 is about 1.7 points over on the
  called trick and 2.2 under on the teammate neighbour. That is Δ ≈ 3.9,
  not 0.9: the rare class still sits shrunk toward the common one.
- The excess over iteration 1's neighbour target is replay's targets, not
  a training bias.
- So "the term fixes the separation" above holds only against iteration
  1's targets. Q0 (iteration 1 alone, with the term) is the clean read of
  the term's Δ.
- The labels still allow the bar. Every corpus's called-trick target
  (2.6–4.6%) is far below θ₀'s 6.29% on iteration 1's rows. Held out, the
  retilted target is 2.19% against θ₀'s 3.76%.

#### 12.20.12 W0 and Q0: the annealed recipe, and the term on its own (2026-12-22)

`run_W.sh` (code `e4f1cc63` on `distill-anneal`, 09:52–17:00), both
from θ₀:
- **W0**: the whole network for 10 epochs at 1e-4 under one cosine to
  zero, with no head phase, `--q-weight 1` and iterations 2–3 replayed.
- **Q0**: iteration 1 alone with the pinned recipe and `--q-weight 1`.
  It is the clean read of the term, pairing with L0.

Files: `run_W.log`, `fit_{W0,Q0}.txt`, `fit_W0_early.txt`,
`fit_iter{2,3}_W0e10.txt`, `heldout_iter4_{W0_early,Q0}.txt`,
`report_calledtrick_W.txt`, `report_standard_W.txt`,
`h2h_{W0,Q0}*_vs_L0e10.json`.

**The bar, restated (agreed with the user, 2026-12-22).** Every arm here
starts from θ₀, so "1.1 or less" let one improvement step regress from its
start. The bar is now that the called trick is no worse than θ₀: 0.96 or
less on the battery, judged over at least two seeds (§12.7's seed spread
is up to 0.39). Ideally the held-out fail-off also falls below θ₀'s.

Units are as in §12.20.11.

| Arm | Called-trick battery | Point fail | Head to head |
|---|---|---|---|
| θ₀ | 0.96 | 0.22 | — |
| L0e10 | 1.58 | 0.57 | 0 |
| QP0e10 / QP0h | 1.35 / 1.67 | 0.43 / 0.61 | +2.90 / +3.01 |
| QP2e10 / QP2h | 1.06 / 1.71 | 0.33 / 0.62 | +3.99 / +3.87 |
| **W0e10** | 1.36 | 0.48 | +3.96 ± 0.27 |
| **W0h** | 1.48 | 0.52 | **+4.14 ± 0.27** |
| Q0e10 | 2.03 | 0.94 | +0.37 ± 0.22 |
| Q0h | 1.30 | 0.53 | +0.47 ± 0.23 |

The battery's deployed rates (%): last defender / defender behind fail,
then the same for point fail.

| Arm | Fail | Point fail |
|---|---|---|
| θ₀ | 1.6 / 2.6 | 0.5 / 0.9 |
| W0e10 | 2.5 / 3.4 | 1.1 / 2.0 |
| W0h | 2.8 / 3.7 | 1.2 / 2.1 |
| Q0e10 | 3.9 / 5.0 | 2.7 / 3.3 |
| Q0h | 2.6 / 3.1 | 1.6 / 1.8 |

Held-out on iteration 4: fail-off %, then score missed (×1000), for
defender behind, last defender, teammate untrumped and picker's side
untrumped.

| Arm | Fail-off | Score missed |
|---|---|---|
| θ₀ | 3.76 / 2.97 / 7.59 / 18.99 | 8.42 / 5.76 / 15.28 / 11.94 |
| W0e6 | 2.51 / 2.97 / 10.85 / 17.63 | 6.44 / 5.22 / 13.75 / 11.26 |
| W0e10 | 4.42 / 4.51 / 13.41 / 22.12 | 6.67 / 5.92 / 13.12 / 10.57 |
| W0h | 4.74 / 4.88 / 13.74 / 22.54 | 6.89 / 6.07 / 13.10 / 10.49 |
| Q0e6 | 2.54 / 3.38 / 7.59 / 14.34 | 7.20 / 5.77 / 14.60 / 11.76 |
| Q0e10 | 6.52 / 6.39 / 12.60 / 23.73 | 8.70 / 7.17 / 13.81 / 11.05 |
| Q0h | 4.05 / 4.54 / 9.64 / 18.64 | 7.54 / 5.96 / 14.25 / 11.33 |

Held-out retilted Δ: W0e10 3.02, W0h 3.02, Q0e10 5.93, Q0h 6.42 (θ₀ 8.19,
L0e10 6.47).

The standard battery (score missed per 100 deals):

| Family | θ₀ | L0e10 | RP0h | QP0h | W0h | Q0h |
|---|---|---|---|---|---|---|
| Over-trump | 1.94 | 1.63 | 1.57 | 1.46 | **1.34** | 1.67 |
| Schmear | 0.40 | 0.35 | 0.32 | 0.36 | **0.30** | 0.36 |
| Speculative schmear | 1.22 | 1.18 | 1.01 | 0.79 | **0.77** | 1.12 |
| Over-take | 1.15 | 1.11 | 1.09 | 1.14 | 1.14 | 1.13 |
| Trump lead | 0.50 | 0.35 | 0.18 | 0.17 | **0.15** | 0.24 |
| Called-suit lead | 0.70 | 0.55 | 0.34 | 0.23 | **0.19** | 0.44 |

The fit check's training-row fail-off (%) against iteration 1's targets,
with Δ:

| Epoch | W0 DB | W0 TM | W0 Δ | Q0 DB | Q0 TM | Q0 Δ |
|---|---|---|---|---|---|---|
| e6 | 3.45 | 11.42 | 1.17 | 3.83 | 7.77 | 5.20 |
| e7 | 6.32 | 14.70 | 0.76 | 6.82 | 10.69 | 5.27 |
| e8 | 6.66 | 14.50 | 1.30 | 4.66 | 8.64 | 5.16 |
| e9 | 5.91 | 14.28 | 0.77 | 4.01 | 9.12 | 4.03 |
| e10 | 5.76 | 13.99 | 0.91 | 8.89 | 12.93 | 5.10 |
| h | 6.13 | 14.33 | 0.94 | 5.73 | 10.10 | 4.77 |

W0's e1–e5 defender-behind rates were 6.94, 9.07, 6.44, 6.00 and 6.64,
so its e6 is a one-epoch dip. W0's Δ against the iterations 1–3 mix it
trained on is about 3.9 (§12.20.11, correction).

Readings:
- **W0 is the best recipe on everything but the called trick.**
  - Head to head it is +4.0–4.1 over L0e10, about 1.0 over QP0 (≈2.6σ
    unpaired) and level with QP2.
  - It leads or ties every standard family. Called-suit leads go
    0.55 → 0.19, trump leads 0.35 → 0.15, speculative schmear
    1.18 → 0.77.
  - Held out it has the best neighbours of any arm.
- **The annealed rate removes the oscillation.** W0e10 and W0h agree on
  every read: battery 1.36 against 1.48, head to head 3.96 against 4.14,
  held-out Δ 3.02 against 3.02. Under the pinned recipe Q0 swings
  3.8 → 6.8 → 4.7 → 4.0 → 8.9 through its head epochs, and its battery
  reads 2.03 at e10 against 1.30 for its average.
- **The term alone barely moves the separation in the real run.** Q0's Δ
  against its own targets is 4.0–5.3 (average 4.77), against θ₁'s 5.43
  (§12.19). The replica's large gain (§12.20.6) does not carry over at
  this dose. Q0's held-out called-trick regret does beat θ₀ (7.54 against
  8.42 for the average), mostly through the choice of trump.
- **Head to head comes from replay, not the term.** Q0 is level with
  L0e10 (+0.4–0.5 ± 0.22). Every replay arm gains 2.9–4.1.
- **No arm meets the restated bar.** The best stable read is W0e10 at
  1.36, 0.40 over θ₀. W0 fails off 0.9–1.1 points more than θ₀ at both
  called-trick seats on the battery, and about 0.7–1.5 more held out.
- **What is left.** The labels ask for less fail-off than θ₀ on every
  corpus, so this is a fitting problem. The next tests:
  - R1 against R3: whether more called-trick examples close it. Its
    first launch failed at 17:01 before generating anything: the shell
    that started it had closed, and Python can't start on a revoked tty
    stdin. `run_1R.sh` now reads stdin from /dev/null, and it awaits a
    relaunch;
  - the dose: a higher `--q-weight`, or a lower η with the term, on W0's
    recipe;
  - a second seed of W0, now the candidate recipe (review item c).

#### 12.20.13 W0's second seed: the recipe reproduces (2026-12-22/23)

`run_W1.sh` (code `e4f1cc63`, 19:54–23:59) ran W0s1: W0's flags with
`--seed 1`, which also reseeds the holdout split, as L1 did. The user
asked for both launches from this session. `run_1R.sh` (PID 39400) waited
on it, and its generator has been running since 23:59 at about 0.08
games a second, so about 24 hours for 7,000 games.

Files: `run_W1.log`, `W1/arms.txt`, `fit_W0s1.txt`,
`heldout_iter4_W0s1.txt`, `report_calledtrick_W1.txt`,
`report_standard_W1.txt`, `h2h_W0s1*_vs_L0e10.json`.

| Arm | Called-trick battery | Point fail | Head to head vs L0e10 |
|---|---|---|---|
| θ₀ | 0.96 | 0.22 | — |
| W0e10 | 1.36 | 0.48 | +3.96 ± 0.27 |
| W0h | 1.48 | 0.52 | +4.14 ± 0.27 |
| W0s1e10 | 1.44 | 0.49 | +4.24 ± 0.27 |
| W0s1h | 1.48 | 0.50 | +4.08 ± 0.27 |

The battery's deployed rates (%), last defender / defender behind:
- W0s1e10: fail 2.8 / 3.5, point fail 1.2 / 2.0;
- W0s1h: fail 2.9 / 3.6, point fail 1.2 / 2.0;
- for comparison, W0e10: fail 2.5 / 3.4, point fail 1.1 / 2.0.

Held out on iteration 4 (fail-off %, then score missed ×1000, for
defender behind / last defender / teammate untrumped / picker's side
untrumped):

| Arm | Fail-off | Score missed | Δ retilt |
|---|---|---|---|
| W0e10 | 4.42 / 4.51 / 13.41 / 22.12 | 6.67 / 5.92 / 13.12 / 10.57 | 3.02 |
| W0s1e10 | 4.45 / 4.69 / 13.53 / 22.27 | 6.78 / 6.02 / 13.14 / 10.43 | 2.93 |
| W0s1h | 4.53 / 4.88 / 13.81 / 22.78 | 6.66 / 6.03 / 13.17 / 10.42 | 2.73 |

The standard battery (score missed per 100 deals; θ₀ / L0e10 / W0h /
W0s1h):

| Family | θ₀ | L0e10 | W0h | W0s1h |
|---|---|---|---|---|
| Over-trump | 1.94 | 1.63 | 1.34 | 1.38 |
| Schmear | 0.40 | 0.35 | 0.30 | 0.28 |
| Speculative schmear | 1.22 | 1.18 | 0.77 | 0.70 |
| Over-take | 1.15 | 1.11 | 1.14 | 1.11 |
| Trump lead | 0.50 | 0.35 | 0.15 | 0.14 |
| Called-suit lead | 0.70 | 0.55 | 0.19 | 0.17 |

Fit-check training rows (iteration 1's targets): defender behind
7.63, 5.12, 6.10, 5.26, 6.17, 5.74 at e5–e10 (h 5.81); teammate untrumped
14.59, 14.45, 15.29, 14.09, 15.06, 14.29 (h 14.68). Δ is 0.59 at e10 and
0.27 for h, against iteration 1's targets only (§12.20.11's caveat holds).

Readings:
- **W0 reproduces.** Across the two seeds the called-trick battery spans
  1.36–1.48 (e10 differs by 0.08, the averages by 0.00). Head to head
  spans +3.96 to +4.24, and every standard family agrees within 0.07. The
  seed spread under the annealed recipe is far below §12.7's 0.39 under
  the pinned one.
- **So W0's called-trick miss is real.** It is 0.40–0.52 over θ₀'s
  0.96, about 1 point more fail-off at each seat. The restated bar fails
  on both seeds.
- **Everything else is a clear gain over L0e10 and θ₀:**
  - +4.1 per 100 deals head to head (15σ);
  - every standard family improves;
  - the held-out neighbours are the best of any arm;
  - held-out called-trick score missed is 6.7–6.8 against θ₀'s 8.42,
    mostly through the choice of trump.
- R1 against R3 (more examples at equal search cost) is the next read, in
  about a day.

#### 12.20.14 One replicate on more games wins at equal search cost (2026-12-24)

The arms are §12.20.8's suggestion (b): more games at one replicate, at
the search cost of fewer games at three. They were renamed and retrained
on W0's schedule before training began. The rename was needed because
`run_1R.sh` would have destroyed data:
- Its arm R1 was already taken by the Dec 21 retention arm (§12.19.7).
- That arm's `R1/targeted` is a symlink to 2.0's `pi/iter1/targeted`, so
  the target stage would have overwritten 35 of iteration 1's 41 shards.
  Those shards are L0, Q0 and W0's training data.
- R3 linked to the same files, so it too would have trained on the
  one-replicate rows.

The review session found this on Dec 23. It also relayed the user's
decision to train both arms on W0's schedule without replay.

What was done:
- Only the wrapper (PID 39400) was stopped. The generator kept running.
- `run_C.sh` waited for the generator and then ran these guards:
  1. it requires 35 shards;
  2. each arm gets a real `targeted/` directory, not a symlink;
  3. a checksum of `ls -lT pi/iter1/targeted`, taken before and after the
     target stage, must not change.

All three passed.

| Arm | Corpus | Search | Training |
|---|---|---|---|
| C1 | 7,000 games of θ₀ at 1 replicate (`onerep/corpus`; branch `committee-one-replicate`, `fdaa4313`; iteration 1's config and seed, so the same deals) | the same cost as C3, at 0.372 of a 3-replicate game | 10 epochs (about 2.7× C3's steps) |
| C3 | iteration 1's first 2,600 games (shards 0000–0012) at 3 replicates | as C1 | 10 epochs |

Both arms are distilled from θ₀ with W0's flags without replay:
`--q-weight 1 --trunk-epochs 10 --head-epochs 0 --lr 1e-4 --lr-schedule
cosine --seed 0` (code `e4f1cc63`, `distill-anneal`). The generator
finished at 00:02 Dec 24 with 7,000 games, 35,000 episodes and 305 failed
searches (0.24%). C1 trained at 00:04–00:56, C3 at 00:56–01:21, and the
reads ended at 04:46.

Files: `run_C.sh`, `run_C.log`, `onerep/corpus.out`, `C1/`, `C3/`,
`AVG/C{1,3}h.pt`, `fit_C{1,3}.txt`, `heldout_iter4_C{1,3}.txt`,
`report_calledtrick_C.txt`, `report_standard_C.txt`,
`h2h_C1*_vs_C3*.json`, `h2h_C{1,3}*_vs_L0e10.json`.

Head to head (score per 100 deals, 16,000 deals each):

| Match | e10 | h (epochs 7–10 averaged) |
|---|---|---|
| C1 vs C3 | +1.26 ± 0.22 | +1.28 ± 0.22 |
| C1 vs L0e10 | +0.90 ± 0.25 | +0.95 ± 0.25 |
| C3 vs L0e10 | −0.14 ± 0.24 | −0.28 ± 0.24 |
| *Q0 vs L0e10 (8,000 games at 3 replicates, pinned recipe)* | *+0.37* | *+0.47* |
| *W0 vs L0e10 (replay)* | *+3.96* | *+4.14* |

In the C1 vs C3 match, called-ace and JD games are equal: +1.29/+1.24
at e10, +1.28/+1.27 for the average.

The called-trick battery (score missed per 100 deals; deployed fail-off
%, last defender / defender behind):

| Arm | Called trick | Point fail | Fail-off | Point fail-off |
|---|---|---|---|---|
| θ₀ | 0.96 | 0.22 | 1.6 / 2.6 | 0.5 / 0.9 |
| L0e10 | 1.58 | 0.57 | 2.9 / 4.1 | 1.5 / 2.2 |
| Q0e10 | 2.03 | 0.94 | 3.9 / 5.0 | 2.7 / 3.3 |
| Q0h | 1.30 | 0.53 | 2.6 / 3.1 | 1.6 / 1.8 |
| W0e10 | 1.36 | 0.48 | 2.5 / 3.4 | 1.1 / 2.0 |
| W0h | 1.48 | 0.52 | 2.8 / 3.7 | 1.2 / 2.1 |
| C1e10 | 1.36 | 0.45 | 2.7 / 3.3 | 1.2 / 1.6 |
| **C1h** | **1.19** | **0.39** | 2.3 / 2.9 | 1.1 / 1.4 |
| C3e10 | 1.54 | 0.50 | 2.7 / 4.0 | 1.2 / 2.0 |
| C3h | 1.52 | 0.48 | 2.7 / 4.0 | 1.2 / 1.9 |

The report's paired changes: C1h to C3e10 is −0.35 ± 0.02 on the called
trick, worse; C1e10 to C1h is +0.17 ± 0.01, better.

The standard battery (score missed per 100 deals):

| Family | θ₀ | L0e10 | Q0h | W0h | C1h | C3h |
|---|---|---|---|---|---|---|
| Over-trump | 1.94 | 1.63 | 1.67 | 1.34 | 1.54 | 1.67 |
| Schmear | 0.40 | 0.35 | 0.36 | 0.30 | 0.36 | 0.33 |
| Speculative schmear | 1.22 | 1.18 | 1.12 | 0.77 | 0.87 | 0.99 |
| Over-take | 1.15 | 1.11 | 1.13 | 1.14 | 1.14 | 1.07 |
| Trump lead | 0.50 | 0.35 | 0.24 | 0.15 | 0.19 | 0.22 |
| Called-suit lead | 0.70 | 0.55 | 0.44 | 0.19 | 0.42 | 0.49 |

Held out on iteration 4 (fail-off %, then score missed ×1000, for
defender behind / last defender / teammate untrumped / picker's side
untrumped). θ₀'s defender-behind score missed is 8.42.

| Arm | Fail-off | Score missed | Δ retilt |
|---|---|---|---|
| Q0e10 | 6.52 / 6.39 / 12.60 / 23.73 | 8.70 / 7.17 / 13.81 / 11.05 | 5.93 |
| Q0h | 4.05 / 4.54 / 9.64 / 18.64 | 7.54 / 5.96 / 14.25 / 11.33 | 6.42 |
| W0e10 | 4.42 / 4.51 / 13.41 / 22.12 | 6.67 / 5.92 / 13.12 / 10.57 | 3.02 |
| C1e10 | 4.55 / 4.33 / 11.39 / 20.83 | 7.90 / 5.85 / 14.06 / 11.28 | 5.18 |
| C1h | 4.23 / 3.83 / 11.06 / 20.49 | 7.83 / 5.61 / 14.13 / 11.37 | 5.18 |
| C3e10 | 5.28 / 4.58 / 10.56 / 21.19 | 8.17 / 6.11 / 14.01 / 10.81 | 6.72 |
| C3h | 5.20 / 4.58 / 10.69 / 21.12 | 8.14 / 6.12 / 14.01 / 10.82 | 6.53 |

Fit-check training rows, each arm against its own targets (student /
target fail-off %):
- Defender behind:
  - C1: 665 rows, target 4.57. By epoch, e1–e10: 14.00, 6.47, 9.36, 7.97,
    7.40, 5.72, 6.36, 5.76, 6.51, 6.65; h 6.29.
  - C3: 240 rows, target 3.71. By epoch, e1–e10: 4.89, 3.73, 9.72, 12.65,
    5.93, 3.87, 5.69, 5.06, 5.26, 5.31; h 5.30.
- Teammate untrumped:
  - C1: 852 rows, target 12.87; h 11.32.
  - C3: 344 rows, target 11.07; h 10.53.

C1 has 2.8× C3's defender-behind rows. Its per-row targets are noisier
(one replicate): 4.57 against 3.71 for defender behind, on overlapping
deals.

Readings:
- **One replicate wins.** At equal search cost, C1 beats C3 head to head
  by +1.27 per 100 deals (about 5.7σ), the same in both modes and at e10
  and h. C1 also beats L0e10 (+0.9), which C3 does not. It is
  also ahead of Q0, which had about 3× C1's search: paired over the same
  deals against L0e10, by +0.53 ± 0.24 at e10 and +0.48 ± 0.23 averaged,
  about 2σ. Q0's recipe differs, so that is not a test of replicates.
- **More examples help the called trick.** C1h reads 1.19, the best of
  any arm in §12 and below both W0 seeds (1.36–1.48). C3 reads 1.52–1.54.
  The gap is 0.33 for the averages and 0.18 at e10, against W0's seed
  spread of 0.00 and 0.08. C1 and C3 have one seed each. The gain is
  mostly at defender behind; for the last defender the two tie at e10
  (2.7 fail-off, 1.2 point fail-off) and C1h leads by 0.4 and 0.1.
- **The held-out called-trick read does not separate C1 from C3.** C1's
  defender-behind score missed is lower at e10 and h (7.83–7.90 against
  8.14–8.17), but C3's is lower at e6 (7.11 against 8.07), and C3 is
  slightly lower on both neighbours at e10 and h. The read reports no
  standard error for score missed. W0's replay does better than both
  (6.67 at e10).
- **The standard battery mostly agrees.** C1h beats C3h on over-trump,
  speculative schmear, called-suit lead and trump lead, and is worse on
  over-take (0.07) and schmear (0.03). W0h is ahead of C1h on every family
  but over-take, where they tie.
- **It still misses θ₀'s 0.96** by 0.23 at its best. The fit check
  explains part of this: C1's students sit 1.7–2.1 points above their own
  defender-behind target.
- **The noisier targets cost less than the extra examples gain.** This is
  §12.20.8's screen result in the real code path.
- **Some of the gain may come from more training steps.** C1 also takes
  2.7× C3's steps, which is part of what "more games" means here. No arm
  separates the two.
  Training C3 longer would not separate the two causes, because its
  extra epochs would revisit the same rows.
- **Against the working bar** (a clear head-to-head gain over θ₀, and a
  called trick no worse than W0's): C1's recipe without replay meets
  both halves. Its gain over θ₀ is about +4.0 per 100 deals, inferred
  through L0e10 (+0.9 plus θ₀'s −3.12), not played directly. W0's, by the
  same route, is about +7.2, but W0 also trained on 3.7× the games
  (23,200 against 6,300 after the holdout), 16,000 of them from
  iterations 2–3. The natural recipe for the restart
  combines the two: one replicate on more games per iteration, with W0's
  annealed replay. Whether that combination keeps C1's called trick
  needs a run, since replay brought in iterations 2–3's targets.
