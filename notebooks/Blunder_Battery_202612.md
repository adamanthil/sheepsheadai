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
