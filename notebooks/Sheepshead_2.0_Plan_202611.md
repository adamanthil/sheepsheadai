# Sheepshead AI 2.0 Plan (November 2026)

**Status (2026-11-27): BUILT, ready to launch.** Every change in the scope
table is built on `main` and the four pre-launch gates pass (§5). The
orchestrator's defaults are the 2.0 run; §8 is the launch runbook. The design
was settled by the operator on 11-22 (both oracle gates, the release criterion,
the tripwires, the leaster cert rule), 11-25 (the corpus samples the policy at
every node, `Acting_Mode_Twin_202611.md`) and 11-26 (label-only distillation,
the relative spread bar, the JD reveal reads). One number changed in the build
and wants the operator's eye before launch: the three panel tripwire floors
were re-read on today's panel files and moved up (§5).

**Update (2026-12-04): running as `202611_recall_v2`. The search changed before
the first policy iteration:** it now draws more realistic hidden worlds, after the
blunder battery showed the old ones taught two mistakes (§5, "The search's hidden
worlds"; evidence in [`Blunder_Battery_202612.md`](Blunder_Battery_202612.md)).

**Update (2026-12-24): 2.0's policy iteration will not resume.** It stays paused in
iteration 5's corpus. Policy iteration restarts from this run's θ₀ with a new recipe,
as **2.1**: [`Sheepshead_2.1_Plan_202612.md`](Sheepshead_2.1_Plan_202612.md). Everything
here up to the league handoff also holds for 2.1, and 2.0's θ₁–θ₄ are kept as reference
networks.

## Open before launch

Nothing is left to build. Two items are the operator's:

| # | Item | State |
|---|---|---|
| 1 | Build | Done 11-27: history oracle, bury head, leaster search with terminal rollouts, shadow critic, offline gate driver, relative spread bar, JD reveal reads, tripwires (§5 build order; commits in the log) |
| 2 | Pre-launch gates | All four pass (§5) |
| 3 | Panel references | 1.0's recorded panel reads do not pair with today's panels: the members moved to `models/` on 10-27, which changes the seat draws. 1.0's tripwire checkpoints were re-read; the floors in §5 start from the re-read levels. The operator lowered the two league floors on 11-29 (§5) |
| 4 | Spread bar | Built: the cert fails a candidate more than 0.3 below θ_k's spread on the same seeds |
| 5 | Tilt temperature (may revisit) | η is fixed at 0.014 (`PolicyIterationConfig.eta`). Auto-tuning it per iteration is not built; if nothing changes before launch, 0.014 stands |
| 6 | JD reveal probes | Built: both reads in every cert, for the candidate and θ_k. They gate nothing |

## Scope of 2.0

`sheepsheadai-2.0` is a full retrain from scratch on the architecture
`perceiver-recall-v2`, three to four weeks of wall time (§8). It combines four changes to
the model and the training recipe:

| # | Change | 1.0 today | 2.0 | Kind | Status | Detail |
|---|---|---|---|---|---|---|
| 1 | **Seat at the pick** | `leader_rel` is 0 before play, so the agent cannot see its position relative to the dealer | The seat reaches the trunk and the oracle from the deal on | Observation | Built | §1 |
| 2 | **History oracle** | Recurrent oracle that must learn to recall who played what | Feed-forward oracle with one token per card and its location, about 6× faster to fit | Architecture | Built | §2 |
| 3 | **Separate bury head** | BURY and UNDER share the play pointer, so they stop improving after the league | Their own pointer and bilinear term, trained in the bidding PPO phase | Architecture | Built | §3 |
| 4 | **Leaster search** | Leaster play is held to θ_k by retention and never improves in policy iteration | Leasters are searched, with rollouts played to the end of the hand | Training recipe | Built | §4 |

Two recipe simplifications ride along, both decided from ablations on 1.0's corpora
(§5): the corpus samples the policy at every node, and distillation targets are built
from the search labels alone. A third change was made during the run (12-04): the
search's hidden worlds (§5). Everything else about the trunk and program is unchanged: the `perceiver-recall`
encoder and play pointer, and the bootstrap → oracle → league → policy iteration
phases.

| Program phase | What changes |
|---|---|
| Bootstrap | Seat is visible from episode 1; the bury head learns on its own |
| Oracle pretraining | Fits the history oracle (and a recurrent control for the gate) |
| League | History oracle is the GAE baseline; online gate over the first 200k episodes |
| Policy iteration, corpus and distill | Leasters are searched; retention covers bidding heads only; the corpus samples the policy at every node (no committee acting); targets come from the search labels alone (no advantage model); the search's hidden worlds are weighted by the plays, and the policy chooses the picker's bury in them (12-04) |
| Policy iteration, bidding PPO | Bury trains alongside pick and partner |

Release version and architecture name are independent, as they are for 1.0, so
the architecture name carries no release number.

**Not in 2.0.**

- Blitz/crack/recrack: a separate future run
  (`Blitz_Crack_Recrack_Plan_202607.md`).
- An aux head locating the hidden partner in another seat: not indicated by the
  probe in the appendix.
- Terminal-only bootstrap, uniform-window population, searched bury nodes and
  belief-based search (search over public belief states; the 12-04 change improves
  the sampled worlds and is not this): tracked in `Training_Program_Redesign_202609.md` and
  `Arm_D_Review_202610.md`.
- Possible improvements, left out to keep the recipe simple: referee-corrected
  search labels (`Arm_D_Review_202610.md` §9.12 option 2) and weighting search
  budget toward called games (§9.20).

## Releases and sequence

| Release | Architecture | How it is produced | Purpose |
|---|---|---|---|
| `sheepsheadai-1.0-202610` (deployed) | `perceiver-recall` | `202609_recall_rc` program, θ₆ | Current model; seat-blind at PICK/PASS |
| `sheepsheadai-1.1` (candidate) | `perceiver-recall-pickseat` | Zero-init residual surgery on θ₆, then PPO (§6) | Seat-aware pick/pass analysis tool, without a retrain |
| `sheepsheadai-2.0` (planned) | `perceiver-recall-v2` | Full retrain from scratch | The four changes above |

1. Finish run 2, score the tool's seat accuracy, certify against 1.0 and run 1,
   and ship it as 1.1 unless it is clearly worse (§6).
2. Build the history oracle, bury head and leaster search, and pass the
   pre-launch gates (§5). Done 11-27.
3. Launch the `perceiver-recall-v2` retrain (§8). The offline and online oracle
   gates run inside it, after bootstrap.

## 1. Seat at the pick

### Why

The seat relative to the dealer matters in human play, and `leader_rel` was
intended to carry it. Every model since `a803e3e` (2025-10-03) has been
seat-blind at PICK/PASS: that commit dropped the player's position and
`last_passed` from the observation and introduced `leader_rel` already gated to 0
before play. `picker_position` does not fill the gap, because it is 0 until
someone picks.

Measured on the deployed model (53,739 forced PICK/PASS pairs, argmax play,
earlier seats rejection-sampled to pass), the PICK − PASS score difference for
near-threshold hands (log-odds −1..1):

| Mode | Seat 1 | Seat 2 | Seat 3 | Seat 4 | Seat 5 |
|---|---|---|---|---|---|
| Called ace | −0.71 | −0.62 | −0.30 | +0.20 | +0.84 |
| JD | −1.17 | −1.00 | −0.47 | +0.87 | +2.00 |

Seat 5 − seat 1 is +2.0 to +3.1 points in every strength band. A crude cross-fit
rule that flips decisions by mode, band and seat gained about +0.01 points per
hand. That figure has no proper error bar and is likely a lower bound, but it is
the only estimate so far of what seat is worth at the pick.

### Observation contract (built, `5ee887a`)

`get_state_dict` is the current observation and reports `leader_rel` before play.
Architectures trained on something older declare what they need changed through
`ArchitectureSpec.legacy_observation`, applied in `observation_for` and
`oracle_observation_for`. The latest agent has no adapter.

| Contract | Picker memory | Actor sees pre-play leader | Oracle sees pre-play leader |
|---|---|---|---|
| `LEGACY_PICKER_MEMORY` | yes | no | no |
| `LEGACY_SEATLESS_RECALL` (includes θ₆) | no | no | no |
| `LEGACY_PICK_SEAT_SURGERY` | no | yes | no |
| Current (`None`) | no | yes | yes |

Every golden comparison stayed bit-identical through this change. A registry test
allowlists the architectures that may read the current observation, because a
bypassed gate cannot fail loudly.

### In the 2.0 architecture

`perceiver-recall-v2` uses the plain `perceiver-recall` builders under the current
observation, with no residual and no masking. It was registered in `5ee887a` as
`perceiver-recall-seated` and renamed on 11-27 (`3c384a9`); no checkpoints
existed under the old name. Because seat is available while the pick head still has
high entropy, the entropy limit seen in the 1.1 residual (§6) should not apply.
How much a retrain gains from seat alone is unmeasured.

## 2. History oracle

The oracle's GRU exists only to recall who played what, and in which order. With
every hand and that history given explicitly, a feed-forward network can represent
U(h, s) with no recall error.

Evidence is in `Oracle_History_Probe_202610.md`: about 6× the recurrent oracle's
training throughput at 57% of its parameters, and offline at least as good as a
fresh recurrent oracle (weak O3, one recurrent seed). The gates in §5 can still
reverse this decision.

**D1. Input layout.** 33 tokens: context plus one per deck card (357k parameters
at the probe's size). Each card token is
`MLP(card, location, seat, role, trick, order, under)`, followed by the same
transformer (4 layers, 4 heads, d_token 64), readout, value trunk and heads as the
production oracle.

| Location | Seat | Trick / order |
|---|---|---|
| hand | holder | none |
| blind (stays here all game in a leaster) | none | none |
| bury | picker | none |
| held under (declared, not yet played) | picker | none |
| current trick | player | trick, position from the leader |
| played in an earlier trick | player | trick, position from the leader |

Seats are relative to the acting player. `role` carries the picker and
secret-partner bits. `under` marks the called-under card wherever it is, including
after it is played face-down.

**D2. Context token.** The production oracle's fields, unchanged: the header
scalars, `points_taken_rel`, `secret_partner_rel`, and the called and under card
embeddings. Seat arrives through `leader_rel`. The pass order needs no input of
its own, since seat implies who has already passed. A per-seat "took a trick"
input was considered for leasters and not added (§7.2): eligibility is nearly
derivable from `points_taken_rel`, and leaster search no longer reads the oracle.

**D3. Source of the table.** `Player.get_card_locations()` returns a (32, 5) uint8
table (location, seat, trick, order, under), computed at decision time from `hand`,
`game.blind`, `game.bury`, `game.under_card`, `game.history` and `game.leaders`,
with the precedence blind, bury, held under, hands, played.
`get_oracle_state_dict` adds it as `card_locations` for every caller; the recurrent
oracle ignores the key. A determinized ISMCTS world is a real `Game` replayed to
the root, and worlds whose `history` differs from the real game are dropped
(`ismcts.py:1332`), so worlds need no special handling.

**D4. Network.** `HistoryOracleEncoder` and `HistoryOracleValueNetwork` live in
`agent/oracle.py`. The encoder is built directly from the shared pieces (card
embedding with informed init, seat and role embeddings, context MLP,
`TransformerCardReasoning`), not by subclassing and deleting modules as the probe
does. The network keeps the existing interface: `forward_sequences`,
`forward_sequences_full`, `aux_losses`, `has_aux_heads`, `param_groups`. It
flattens non-empty rows, runs them feed-forward, and re-pads to (B, T). The probe
then imports the production classes.

**D5. Aux heads.** Keep both validated oracle heads (per-seat team membership and
team points with bury), at the same coefficients. `team_aux_labels` skips empty
rows. Both heads stay masked on leaster rows. A leaster aux head and upweighting
leaster rows were considered and not adopted (operator, 11-20): the oracle is
weak in leasters (§7.2), but there it only sets baseline variance for leaster
play in the league.

**D6. Selection.** `ArchitectureSpec.build_oracle`, defaulting to the recurrent
network, replaces the direct construction at `ppo.py:293` and
`pretrain_oracle.py:293`; `pretrain_oracle` gains `--arch`. The architecture name
determines the layout, with no new checkpoint field. `perceiver-recall-v2` uses
the history oracle, and `perceiver-recall-v2-gru-oracle` is registered as the
control arm for the gates.

**D7. Checkpoint safety.** The two oracle loads use `strict=False` so headed and
headless checkpoints interchange, which would also accept a mismatched layout with
random weights. One helper replaces them, tolerating missing or unexpected keys
only under the aux heads (`team_membership`, `team_points`) and raising on anything
else.

**D8. Recurrent-only plumbing.** The network declares `uses_event_frames = False`.
Collection then stores `oracle_state=None` on trick-observation events, at
`pfsp_runtime.py`, `distill_corpus.py`, `traced_game.py`, the two research-probe
sites and `_OracleCapture.record_trick`. Decision rows keep their event index, under
one rule for the placeholders:

- `store_episode_events` keeps the field whenever it was provided
  (`if "oracle_state" in ev`). Dropping a `None` would remove the key, and consumers
  would then fail or skip. Limited-mode events never carry the key, so they are
  unchanged.
- Oracle states are required only on action events, at `_fill_oracle_values`
  (`ppo.py:930`) and the distill oracle step (`policy_iteration.py:895`). The network,
  `_build_oracle_minibatch`, `_oracle_extra_epochs` and `pretrain_oracle.py:148` accept
  `None` on observation events.
- A test confirms that a distill epoch changes the history oracle's weights. The check
  at `policy_iteration.py:895` skips oracle training without an error when a state is
  missing, so nothing else would catch this.

In ISMCTS, `_OracleCapture` records nothing, so `sim.oracle_seq + [state]` is just the leaf state and the per-world
prefix stream goes away. Recurrent architectures keep this path unchanged.

**D9. Start of training.** No distillation. The probe's distillation step was to
avoid discarding a 7.7M-episode critic in a running league, and 2.0 has none to
protect. It uses the program's existing oracle pretraining, `pretrain_oracle` on
the bootstrap policy's 40,000 episodes, passed as `--oracle-init`. The run uses
the seed-42 fit from the offline gate, not the better of the two seeds.

The speedup applies to oracle fitting and not to rollouts, so the wall-clock gain
on the whole program is unmeasured.

## 3. Separate bury head

**Today.** BURY and UNDER are scored by the play pointer. The bidding PPO phase
freezes the pointer to keep it disjoint from the play operator, and the corpus does
not search bury, so bury is fixed after the league apart from retention. The stake
is unmeasured at handoff; the generation-1 bury-only split was +0.003 ± 0.007.

**Design: a second pointer and bilinear term over hand tokens, for the bury phase
only.**

- **B1. Scope.** The head scores both BURY and UNDER, the two families the bidding
  group already treats as the bury head. `PLAY UNDER` stays with play.
- **B2. Code.** Extract the pointer into a `HandPointer` module used by the new
  head, `bury_pointer`, behind an actor flag. Legacy parameter names stay as they
  are. About 41k new parameters.
- **B3. Inputs.** The same `feat` and post-reasoning hand tokens as play, so bury
  shares the trunk's representation and only the scorer is separate.
- **B4. Training.** Ordinary PG in bootstrap and league. In the bidding phase it
  trains automatically, since `bury_pointer` does not match `PLAY_HEAD_PREFIXES`,
  and `BiddingHyperparams` already sets its 0.04 entropy for this case. Bury's
  normalized entropy is about 0.19, against pick's 0.06, so PG has signal. In
  distill it behaves like pick and partner: retention KL during trunk epochs, frozen
  during head epochs (the name filter matches only `pointer_U` and `pointer_V`).
- **B5. Composability.** The two improvement operators still touch disjoint
  parameters, which is the reason the pointer is frozen today.

**Alternatives rejected.** Unfreezing the shared pointer moves play during the
bidding phase. Conditioning one pointer on the phase still shares parameters.
Scoring bury pairs jointly adds outputs for a decision the sequential pointer
already expresses. Searching bury nodes is the noisiest option, as the decision
farthest from terminal, and can be added later on this head with no architecture
change.

## 4. Leaster search

**Today.** The corpus searches play nodes only when `not game.is_leaster`
(`distill_corpus.py:391`). Leaster plays go to the retention set, so distill holds
them to θ_k and nothing rewards improvement.

**Evidence.**

- *Headroom.* The θ₆ search-ceiling run already searched leasters. It deviated from
  the policy at 47.6% of 754 leaster nodes against 31.4% elsewhere, and leaster deals
  scored +0.439 ± 0.131 for the searching hero against +0.059 ± 0.024 on the rest
  (41 and 459 deals). Leasters were 8% of deals and about 40% of θ₆'s remaining
  ceiling. The ceiling is a best response to the current agent, so this bounds the
  gain rather than predicting it, and 41 deals is few.
- *Drift.* The per-iteration leaster-hand edges against θ_k were +0.0185, −0.0126,
  +0.0151, +0.0003, −0.0219, −0.0062, summing to −0.007 ± 0.020 per leaster hand: a
  random walk, not a measured decline. The divergence is real, though. The share of
  leaster deals that changed rose from 7.3% to 10.7% between iterations 2 and 5 while
  standard play's fell (`Arm_D_Review_202610.md` §9.18).

**Goal (operator, 11-20).** Leaster play in 2.0 is at least as good as in 1.0.
Leasters are a small and noisy part of play, and tables that play doublers never
see them, so improving them further is not a goal of this run.

**Design.**

- **L1. Recipe.** Remove the leaster exclusion, and give leasters the same
  lead-feature branch as alone hands. Retention becomes bidding heads only. Every
  unforced play is searched at the recipe's p = 1.0, so no leaster row loses its
  anchor without gaining a target.
- **L2. Terminal rollouts (changed 11-20).** Leasters use the same search
  algorithm and budget (256 iterations, t0 leads 1024, t1 leads 512, 3 replicates)
  as every other node, but their rollouts play to the end of the hand instead of
  stopping at an oracle leaf. The corpus passes a terminal `d_rollout` on leaster
  nodes; any value above `ORACLE_LEAF_MAX_BOOTSTRAP_DEPTH` (12) also disarms the
  oracle capture. Reason: in leasters the oracle is no more accurate than the
  limited critic (§7.2), and terminal rollouts cost about 15% less at equal
  accuracy (§7.4). Leaster labels then do not depend on the oracle at all.
- **L3. Determinization.** Reused. `_sample_leaster_deal` handles voids and forced
  plays, and the forced replay weights each PASS, so "everyone passed" is evidence
  the world pool already uses. Leaster worlds are covered by the replay-equivalence
  tests. (The sampler's docstring says "no importance weighting"; that describes
  the sampler. The replay director weights every forced bidding action in any
  world, `is_weighted_bidding_action`. Confirmed by reading, 11-20.)
- **L4. Node classes.** `play_cell` labels about 600 leaster nodes per corpus as
  "partner". Report every leaster seat under one role, so the class-variance fit does
  not get thin spurious cells.
- **L5. Cost.** The iteration-6 corpus had 22,860 leaster nodes against 217,140 std
  and alone nodes. Assuming the same unforced share, that is about +10% searched
  nodes: about +5 hours per 46-hour corpus and about +30 hours over six iterations.
  Terminal rollouts make this an upper estimate (§7.4).

## 5. Build order and gates

**Build order.** Rename the architecture; card-location table and its tests (D3);
oracle network (D4–D5); registry and load guard (D6–D7); plumbing (D8); bury head
(§3); leaster search with terminal routing (§4); corpus acting mode and distillation target (below); gate
tooling and final references (below). Build from `main`.

**Before launch.** All four passed on 11-27.

| Gate | Test | Pass | Result |
|---|---|---|---|
| Table correctness | Full games, both modes, including called under, alone and leaster | All 32 cards located at every decision; bit-equal to the probe's `build_card_locations` replay | Pass: 800 random-play games, 27,894 decisions, 343 alone, 20 leasters, 16 under calls (`test_card_locations.py`) |
| No regression | `check_goldens` (the arch goldens exclude the oracle; the search goldens exercise the recurrent oracle through its leaves), plus θ₆'s oracle values over 400 full games | Every existing comparison bit-identical; θ₆'s oracle values differ by exactly 0 | Pass: every architecture and the search fixture bit-identical through the oracle commits (the bury-head commit changes `perceiver-recall-v2` alone, by its trailer); 14,218 oracle values of the 1.0 release identical before and after, max difference 0 |
| Distill trains the oracle | One distill epoch on the history oracle (D8) | Oracle weights change | Pass (`test_label_only_distill.py`): over half the oracle's tensors move, and the epoch logs an oracle loss |
| References present | Every path in `FinalConfig.references` at launch | All exist; a missing file is otherwise skipped with only a log line, at the end of the run | Pass, and now enforced: the orchestrator refuses to start while a reference or panel file is missing |

**Corpus acting mode: policy sampling at every node (operator, 11-25).** 1.0's corpus
played the committee's argmax at resolved searched nodes and sampled the policy elsewhere.
2.0 samples the policy at every node: `committee_act_frac` is 0.0 in the 2.0 program
config (`program_config.py`; the default is 1.0 today). Search, targets and row selection
are unchanged; only the move that continues the game differs. Once 2.0 no longer needs to
reproduce a 1.0 corpus, the committee-acting branch in `distill_corpus.py` can be removed.

Evidence (`Acting_Mode_Twin_202611.md`): a quarter-size twin at θ₀ on the same deals read
policy-sampled minus committee-acted at +0.0006 ± 0.0011 on 64,000 deals per mode, against
a seed floor of +0.0008 ± 0.0010; the trick-0 called-suit lead tied (99.80% against
99.79%). The earlier −0.0055 ± 0.0021 for sampling (`CE_Teacher_Design_202608.md` §20.13
addendum 16), on which the twin was dropped on 11-22, compared two students that both
failed to improve under the one-epoch schedule.

Not covered by the twin, and so watched in the run:

- **Compounding.** The twin is one step from θ₀. Committee acting was meant to put the
  next iteration's search on improved lines, and an effect of that kind appears only in
  later iterations. Each iteration's play-only cert is compared with 1.0's at the same
  iteration. 1.0's play-only reads from `runs/202609_recall_rc/pi/iter{k}/cert.json`:
  +0.0198, +0.0100, +0.0056, +0.0046, +0.0006, +0.0013 for iterations 1–6 (SE 0.002–0.003).
  A lineage that stops compounding where 1.0 did not is the signal. The iteration-1
  tripwire below is unchanged.
- **Trick-0 defender trump lead in JD.** It was seed-sensitive in the twin (3.3% and 6.2%
  for the two committee seeds, 7.2% policy-sampled, θ₀ 5.4%) and did not separate the
  arms. It is read at each iteration's cert along with the trick-0 called-suit lead.

**Distillation target: search labels alone (operator, 11-26).** 1.0 fitted an advantage
model on θ_k's frozen features, blended it with each node's search label (Fay–Herriot) and
tilted the policy by the blend. 2.0 tilts by the node's own centered search Q:
`policy_iteration --blend search`, the arm the pooling ablation ran
(`Pooling_Ablation_202611.md`). The rest of the recipe is as 1.0's final: tilt
t ∝ p · exp(clip(Q̃/η, ±8)), uniform CE weights, 6 trunk epochs at 3e-5 and 4 head epochs
at 1e-3, λ_ret 10, last-epoch candidate, the same cert.

- **η = 0.014**, fixed for every iteration. The blend shrinks noisy labels toward the
  model, so at 1.0's η of 0.0097 the raw labels give a 60% larger step (target KL p50
  0.071 against 0.044) and read 0.005 lower on play-only. The ablation matched the step size
  instead: 0.0140 at iteration 1 and 0.0149 at iteration 4. One value is used for both,
  as 1.0 used one; the two differ by 6%. Each iteration's target KL p50 is logged; 1.0's
  were 0.044 at iteration 1 and 0.018 at iteration 4. *May be revisited (operator,
  11-26):* auto-tuning η per iteration, for example to a target KL p50, instead of a
  fixed value. If nothing changes before launch, 0.014 stands.
- **Evidence.** Label-only minus blend, direct duplicate h2h on fresh deals: −0.0009 ±
  0.0016 at iteration 1 (16,000 deals per mode) and −0.0001 ± 0.0007 at iteration 4
  (64,000), each inside the blend's own seed spread. Trick-0 called-suit lead and
  defender trump lead tied at both. The acting-mode twin ran label-only throughout.
- **What goes away.** The advantage-model fit, its cross-fit, the class noise model and
  the model-variance setting no longer affect the target. `fit` still builds the row
  table. The code stays, since 1.0's recipe must remain reproducible; the 2.0 config
  selects `search`.
- **Build.** `blend` and `eta` are not in `PolicyIterationConfig` today
  (`run_training_program.py` passes neither). Add both, set `search` and 0.014 for 2.0,
  and let `target` skip the model when the blend is `search`.

Not covered by the ablation, and so watched in the run:

- **A chain of label-only iterations.** Both ablation steps started from a θ_k that the
  blend had produced. Compounding is read the same way as for the acting mode above.
- **Leaster nodes.** They are new in 2.0, and their labels come from terminal rollouts.
  The existing leaster-hand cert rule covers them.
- **Head sharpness.** Label-only students were slightly less sharp than blend students
  at equal step size (play-logit spread 3.28 against 3.69 at iteration 1, 4.64 against
  5.07 at iteration 4) with no difference in strength or conventions. The spread is
  logged each iteration.

**The search's hidden worlds (operator, 12-04).** Search samples deals of the cards a
player cannot see and averages over them. The
[blunder battery](Blunder_Battery_202612.md) found two ways those deals were wrong in
1.0, and that policy iteration had taught a mistake from each:

| What was wrong | What it taught | Fix |
|---|---|---|
| Deals ignored what the plays say about who holds what, so search often took a player leading trump, usually the partner, for a defender | The picker over-takes its partner's led queen: 42% at θ₀, 70% at θ₆ | Weight each deal by how likely the policy was to make the plays in it, to the power 0.25 |
| The picker was dealt a random bury, often trump, which left it about 0.7 trump short | Defenders stop throwing points on a trick a teammate may still win: 64% to 33% (30M: 77%) | The policy chooses the bury in each deal, among those the hand allows |

Weighting leaves fewer deals that count, so each search now deals more of them, until
their effective number is a quarter of its iterations (at most 2,048). Settings, in
`PolicyIterationConfig`: `play_weight_exponent` 0.25, `policy_discards` on,
`pool_ess_fraction` 0.25, `pool_max_worlds` 2,048.

- **Evidence** (1.0's θ₅ as the teacher, in game score, against playing the hands out). The
  over-take: search said +0.76, now −1.00; played out −1.24. Throwing the points:
  search said −0.06 with the plays weighted, now +0.06; played out +0.10. The other
  judged plays keep their sign.
- **Not tested:** distilling from these labels. Iteration 1's cert is the first test.
- **Cost:** searching takes about 1.6 times as long (1.35 for the weighting and larger
  pools, 1.2 for the bury), so a corpus goes from about 40 hours to about 65.
- **Also fixed:** the determinizer sometimes dealt the called ace to a player whose plays
  ruled it out, which made the search much slower at those decisions.

**Spread bar: relative to θ_k (operator, 11-26).** The cert fails a candidate whose median play-logit
spread is under 3.6. That number was the starting spread of an earlier lineage (3.56–3.60)
and guarded against the collapse seen there (3.56 → 2.12). 1.0's θ₀ itself read 3.22,
and the label-only iteration-1 students read 3.12–3.28 while gaining +0.015 to +0.022
play-only. With bars enforced, 2.0's iteration 1 would probably halt on this bar alone.
Decided: fail when the candidate's spread is more than 0.3 below θ_k's, read in the same
cert. Every label-only student so far would pass (the lowest is 0.10 under θ₀), and the
earlier collapse would still fail. The alternative, reporting the spread and gating
nothing on it, was not taken.

**JD reveal probes: informational only (operator, 11-26).** Each iteration's cert also
reports, in JD mode under greedy play, for a non-picker JD holder: (a) the distribution
and mean of the trick at which the JD is played, with the share of reveals that were
forced (the JD the only legal card), and (b) the rate of playing the JD at trick-0 nodes
where another card was legal. Neither gates anything and neither enters the release
criterion or the tripwires; they are logged to show whether a label-only, policy-sampled
lineage drifts in when it gives the partner away. Reference reads on 1.1
(`JD_Concealment_202611.md` §5, 100,000 deals): mean reveal trick 2.57, 39.8% forced,
trick-0 JD rate 16.6% (11.7% when leading). That study found every way of holding the JD
longer loses points, so a later reveal is not a target. To build: the two reads in the
cert's convention pass, from the node record of `runs/jd_concealment_202611/jd_engine.py`.

**Gate tooling (built 11-27, `training/oracle_gate.py`).**

- Pause point: `--stop-after oracle` pauses after pretraining and the offline gate
  (`bootstrap` is accepted too). A failed gate halts without it.
- Offline gate: `oracle_gate offline` makes the four fits on the run's own dataset with
  the production classes and `pretrain_oracle`'s recipe, and writes the paired ΔMSE and
  ΔEV by stratum and the verdict to `oracle/gate/gate.json`. Finished fits are reused, so
  an interrupted gate resumes. The run's `oracle_init.pt` is `candidate_s42.pt`, which is
  bit-identical to `pretrain_oracle pretrain --seed 42`. The dataset stores every
  post-trick frame, so the one dataset fits both layouts.
- Online gate: a shadow critic in the league trainer (`--shadow-arch`, `--shadow-init`,
  `--shadow-until`). The recurrent oracle starts from `control_s42.pt`, has its own
  optimizer, and trains on the same minibatches, loss and epochs as the baseline oracle,
  including the oracle-only extra epochs; its values never enter the advantages. Each
  update appends both critics' squared error against the realized return and the pick
  and play advantage sums under each baseline to `league/checkpoints/shadow_gate.csv`. At
  200k episodes the trainer pools the last 100k, writes `shadow_gate.json`, and drops the
  shadow's module and optimizer; on a fail it first saves the checkpoint with the shadow
  in it and exits 3. A run with a shadow ends bit-identical to one without, in every
  network including the history oracle (`test_oracle_gate.py`). A restart inside the
  window resumes the shadow from the checkpoint; one past 200k attaches none.
- Continuing on the recurrent oracle after a failed gate: `oracle_gate adopt-control`
  re-saves a checkpoint as `perceiver-recall-v2-gru-oracle`. The policy tensors are
  untouched, and a shadow critic and its optimizer become the oracle. §8 has the steps.

**Final comparison.** `FinalConfig.references` becomes:

| Reference | Path | Why |
|---|---|---|
| 1.1 | `models/sheepsheadai-1.1-202611.pt` | The deployed model, and the release bar |
| 1.0 | `models/sheepsheadai-1.0-202610.pt` | 1.1's parent; the reference for the leaster goal |
| v2 release | `models/v2-release.pt` | Best agent from the earlier training pipeline |
| 30M | `models/pfsp-swish-30m.pt` | Long-running anchor |

iter11 P1 is dropped.

**Release criterion (operator, 11-22).** 2.0 is an end-to-end retrain on a simpler and
faster architecture, so matching 1.1 is enough to release.

| Read | Instrument | Clean |
|---|---|---|
| Strength | Duplicate h2h against 1.1, 8,000 deals/mode as in 1.0's final (SE about 0.006) | Not statistically worse: edge above −2 SE |
| Conventions | The final convention probes: defender trump lead at trick 0, partner trump lead, called-suit lead | No regression against 1.0's final reads, 0.84% / 96.9% / 93.6%. The greedy probe carries about 1 point of noise on identical weights |
| Called-suit over-trump | Fresh-deal scan, 4,000 seeds (`Arm_D_Review_202610.md` §9.19) | Hoped no higher than θ₆'s 21.9% ± 2.3 overall, 9.5% ± 3.0 at trick 0 |

All three clean: release. Any other outcome, including a mixed one: the operator
reviews and makes the call. The final phase records the first two reads as clean or
not (strength: edge above −2 SE; conventions: within 1 point of 1.0's reads on the
wrong side) and prints the command for the third, which is a research instrument the
operator runs on `final/release.pt`. Nothing is enforced. If the strength read is within noise, the operator decides
then whether a larger read is worth its cost (32,000 deals/mode would give an SE near
0.003). 1.0's recorded reads serve as 1.1's baseline: 1.1's encoder
and all 23 of 1.0's actor tensors are bit-identical to 1.0's (checked 11-22), and the
only addition is the pick residual. Play in a given state is therefore the same; only
which hands get picked differs (3.3% of deal-seats in the cert).

**Tripwires against 1.0's trajectory (operator, 11-22).** Each trips when 2.0 is a full
stage behind 1.0's curve. A trip halts for operator review; it is not an automatic kill.
Composite is the per-deal PANEL-A ∪ PANEL-B mean.

| Point | 1.0 read, recorded | 1.0 re-read 11-27 | Trips if (set 11-22) | Trips if (as built) | Why here |
|---|---|---|---|---|---|
| Bootstrap end (400k) | Composite −0.233 | −0.230 | Below −0.31, 1.0's 300k level | Below **−0.294**, 1.0's 300k re-read | Where the separate bury head would show |
| Generation 2 boundary | Composite +0.086 (PANEL-A +0.215, PANEL-B −0.044) | +0.097 (+0.227, −0.032) | Below +0.041, 1.0's generation-1 level | Below **+0.035**, 0.021 under 1.0's generation-1 re-read (+0.056) | First read with the history oracle as baseline. Replaces the PANEL-A ≥ +0.06 bar |
| Handoff | Composite +0.116 | +0.135 | Below +0.075 | Below **+0.070**, 0.024 under the like-for-like +0.094 (see below) | Before about 19 days of policy iteration |
| Iteration 1 cert | Play-only +0.0198 ± 0.0029 | n/a | Play-only below +0.010 | Unchanged | Before iteration 2's two-day corpus |

**Re-read of 1.0's tripwire checkpoints (11-27).** The recorded reads named the panel
members by their old `runs/...` paths; the members now sit in `models/`, the field's
seat order is taken over the paths, and so the seat draws differ. Same members and
deals, not pairable per deal. Each point was re-read as the same three-checkpoint
composite on 3,996 deals (`runs/202609_recall_rc/panel_rereads_202611/`; composite SE
0.010–0.015):

| Point | PANEL-A, recorded → re-read | PANEL-B, recorded → re-read | Composite, recorded → re-read |
|---|---|---|---|
| Bootstrap 300k | −0.146 → −0.112 | −0.470 → −0.477 | −0.308 → −0.294 |
| Bootstrap 400k | −0.065 → −0.047 | −0.401 → −0.413 | −0.233 → −0.230 |
| Generation 1 | +0.178 → +0.207 | −0.096 → −0.096 | +0.041 → +0.056 |
| Generation 2 | +0.215 → +0.227 | −0.044 → −0.032 | +0.086 → +0.097 |
| Generation 3 | +0.210 → +0.245 | −0.057 → −0.049 | +0.077 → +0.098 |
| Generation 8 (handoff) | +0.238 → +0.268 | −0.006 → +0.002 | +0.116 → +0.135 |

PANEL-A reads 0.012–0.034 higher on today's seat draws at every point; PANEL-B moves
by 0.012 or less. The first two floors are defined as 1.0's level at a named point, so
they take that point's re-read. The handoff floor was a number, +0.075 against 1.0's
+0.116; it is moved by the +0.019 the re-read moved 1.0's handoff, to +0.094. 1.0's generation 3,
which the +0.075 sat just under (recorded +0.077), re-reads +0.098, so reading the
floor as "1.0's generation-3 level" would land within 0.004 of it.
That like-for-like +0.094 was the one judgment in the rebasing.

**League floors lowered (operator, 11-29).** The generation-2 floor is +0.035 and the
handoff floor +0.070, each about 0.02 under its like-for-like level. A floor one stage
behind 1.0 is a small distance on this curve: 1.0 gained 0.038 from generation 2
(+0.097) to its handoff (+0.135), so the margins were 0.041, about three SE of one
read. Read noise alone would rarely trip that, but the spread between training seeds
has never been measured (one 1.0 run), and the PANEL-A seat redraw alone moved reads
by up to 0.034. A handoff after three generations was the exposed case: 1.0's
generation 3 re-reads +0.098, 0.004 above the old floor. A trip still halts for
review. The bootstrap floor (margin 0.064) and the iteration-1 floor are unchanged.

A tripwire is read once and recorded in the program state. A trip halts with exit 2;
relaunching the same command continues past it (the 1.0 generation-2 gate could only be
passed by editing its threshold).

The existing health gates stay: bootstrap escape by 30k episodes (watched by the
operator; the orchestrator checks only the bootstrap's final greedy leaster rate), and
the convention hard bounds each generation (partner trump lead ≥ 50%, defender trump
lead at trick 0 ≤ 10%).

**Inside the run (thresholds pre-registered by the operator, 2026-11-09).**

| Gate | When | Test | Pass |
|---|---|---|---|
| Oracle, offline (about 5–6 hours) | Oracle pretraining, on 2.0's own bootstrap dataset | Fit a history and a recurrent oracle, seeds 42 and 43 (four fits), the probe's paired ΔMSE. ΔEV is ΔMSE over that stratum's own return variance | Fails only if, overall or in `pick`, `play_lead_t02_defender` or `play_t3plus`, the seed-mean deficit exceeds ΔEV 0.005 and history is worse in all four seed pairings. `leaster` is reported, not gated |
| Oracle, online | First 200k league episodes, one run with the recurrent oracle as a shadow critic, removed at 200k on a pass | Paired per-row ΔMSE and advantage σ on the same rollouts, over the last 100k | History's EV within 0.01 of the shadow's; pick and play advantage σ no more than 2% higher |

The oracle choice applies to the whole model. A fail on either gate halts for review.
The default outcome is to continue on the recurrent oracle: offline it is already fit,
and online the shadow is already trained on the run's data, so neither needs a restart.

Changes from the review (11-20) and the operator's decisions (11-22):

- *Leaster stratum dropped as a pass condition.* The October difference there (+0.002
  MSE) is within seed noise (§7.1), both layouts sit at the limited critic's level in
  leasters (§7.2), and leaster search no longer reads the oracle (L2). On a 40k-episode
  dataset the stratum's SE (about 0.0009) also exceeds the bar (about 0.0006).
- *Offline gate reads seeds, not row-sampling error.* Small strata carry seed-to-seed
  spread of the same order as the bar (§7.1), so a fail needs all four pairings to
  agree. This makes the offline gate a screen for gross failure; the online gate is the
  precise test.
- *Online gate is a shadow critic, not two arms.* Two league arms play different games,
  and the registered thresholds sat at that comparison's noise floor (§7.3). Pairing on
  identical rows cancels it, so the thresholds stay as registered. It does not test
  whether the policy learns better under one baseline; two 200k arms could not resolve
  that either. The control arm, its 200k pause point and its load path are no longer
  needed.

**Optional policy-iteration extension.** The aggregate stop rule stays as in 1.0, and
the iterate it stops on is the default release. After it fires, run up to two more
iterations as candidates. Adopt the later iterate only if called-suit over-trumping is
significantly lower and it is no more than 2 SE behind the stopped iterate on both
duplicate h2h and the PANEL-A ∪ PANEL-B composite. Use more than 1.0's 3,996 panel deals
(SE about 0.005) for this decision. Over-trumping was still falling 2–4 points per
iteration when 1.0 stopped, while the θ₃→θ₆ gain did not appear on the panels (h2h
+0.0068 ± 0.0036, composite −0.0016 ± 0.0057), so the extension must not be able to
replace the release without passing this check.

**Measured during the run, with no separate validation.**

- Leaster search: the leaster-hand cert edge after the first policy iteration, against
  the series in §4. The edge has an SE of 0.007–0.012 per iteration. If it reads more
  than 2 SE negative at any cert, the run halts for review (operator, 11-22); the goal
  is no worse than 1.0. No pre-launch leaster twin is planned. Built as a tripwire on
  each iteration's distill cert (not the bidding cert, whose leaster hands differ by
  who picked). 1.0's own series would have tripped it once: iteration 5 read −0.0219 ±
  0.0077, 2.8 SE negative, and iteration 2 read 1.9 SE negative.
- Bury head: bury entropy and the picker's bury quality through bootstrap, because the
  head no longer inherits play's early gradients. The review suggested measuring the
  stake first with a function-preserving surgery on θ₆; the operator declined (11-20)
  and the head goes into training as designed.

## 6. The 1.1 interim release: pick-seat residual

1.1 brings seat to the pick/pass analysis tool without a retrain. The tool's value
depends on reasoning about seat more than on absolute strength.

**Design.** Zero-initialized residuals fed the head's features, a seat embedding and
the partner mode (`architectures/pick_seat.py`), added to the PICK logit and the
limited critic's value, win and expected-return heads. The trunk keeps seeing
`leader_rel = 0` before play. The oracle is unchanged and seat-blind, which adds
variance to the GAE baseline at picks but no bias. Training freezes everything except
the actor's residual and the critics, so any gain is attributable to seat.

| | Run 1 (complete, fallback) | Run 2 (complete, ships as 1.1) |
|---|---|---|
| Episodes | 200,000 (about 10¼ hours) | 500,000 (about 24 hours at 5.2–5.4 eps/s) |
| Pick entropy coefficient | 0.08 fixed | 0.8 → 0.08, linear over 400k, then held for 100k (`53ad37d`) |
| Seat residuals | Pick, `V` | Pick, `V`, `Win %`, expected final return (`b9d5e4f`) |
| Start | `theta6_pickseat.pt` | `theta6_pickseat_v2.pt` |
| League copy | `league_snapshot` | `league_snapshot2` |
| Output | `runs/pick_seat_202611/run1/final.pt` | `runs/pick_seat_202611/run2/final.pt`, log `run2.log`, checkpoints every 50k |
| Certification vs 1.0 | PASS, +0.0018 ± 0.0015 | PASS, +0.0103 ± 0.0030 |

Both starting checkpoints reproduce θ₆ exactly: every shared tensor is identical,
including the oracle, with zero difference in action probabilities and values over 400
full games.

**Run 1 results.** The same 3,000 hands at each seat, earlier seats forced to pass
(their hands are not conditioned on having passed):

| | Seat 1 | Seat 2 | Seat 3 | Seat 4 | Seat 5 |
|---|---|---|---|---|---|
| θ₆ argmax PICK %, called / JD | 22.3 / 28.3 | same | same | same | same |
| Run 1 argmax PICK %, called / JD | 21.7 / 26.9 | 21.1 / 27.2 | 21.5 / 27.7 | 22.2 / 28.1 | 22.5 / 28.7 |
| Near-threshold log-odds (θ₆: −0.11) | −1.76 | −1.64 | −1.00 | −0.30 | 0.00 |
| Decisions flipped vs θ₆, called / JD (%) | 0.7 / 1.4 | 1.3 / 1.1 | 0.8 / 0.6 | 0.1 / 0.3 | 0.3 / 0.5 |

The direction matches §1, but few decisions moved. Only about 2% of hand-and-seat
combinations sit within ±1 log-odds of the threshold in θ₆. The pick head is nearly
deterministic, so PPO rarely samples the other action and gets little counterfactual
signal. That limit is what run 2's annealed entropy targets.

In the tool, on 1,500 hands: `V` varies by seat (mean +0.02, −0.18, −0.19, −0.03, +0.61
points; per-hand spread 0.87 points), and PICK probability moves more than 5 points
across seats on 7.9% of hands and more than 25 points on 2.9%. Run 1 has no seat input
to `Win %` or expected return, which run 2 adds.

Certification against 1.0 (`policy_iteration cert`, 8,000 deals/mode, routed reads
skipped because the play path is bit-identical; `runs/pick_seat_202611/cert/cert.json`):
edge **+0.0018 ± 0.0015** (called +0.0013 ± 0.0019, JD +0.0024 ± 0.0023, leaster hands
+0.0020 ± 0.0042), with 3.3% of deal-seats deviating. Non-inferior, and not
distinguishable from zero.

| Probe | Run 1 | θ₆ (same seeds) |
|---|---|---|
| PICK | 31.4% | 33.1% |
| Leaster | 10.3% | 8.4% |
| ALONE | 14.3% | 13.4% |
| Partner trump lead (bar 96.5) | 96.6% | 97.1% |
| t0 trump lead (bar 4.0) | 0.8% | 0.6% |
| Called-suit lead | 90.8% | 93.3% |

**Decision after run 2.** Early stop if pick entropy has not clearly risen by 150k
episodes. Otherwise:

1. Certify `run2/final.pt` against 1.0 with `policy_iteration cert` (8,000 deals/mode),
   and run a head-to-head against run 1's `final.pt`.
2. Score per-seat PICK log-odds and `V` against the forced PICK/PASS results of §1, with
   run 1 as the baseline, and check that `Win %` and expected return vary by seat in the
   tool.
3. Ship run 2 as 1.1 unless it is clearly worse: behind run 1 by more than 2 SE, or
   failing certification against 1.0.

**Run 2 results.** Run 2 ships as 1.1: it beats both 1.0 and run 1 by about 3.4 SE.

Training finished without incident. Greedy health over 200 games every 50k: PICK
28–36%, leaster 3.5–15.5%. The 15.5% at 150k fell back to 12.0%, then 5.0% (noise at
n = 200). The 500k check: PICK 33.6%, leaster 6.5%, t0 trump lead 0.0%, partner trump
lead 98.7%. Sampled pick rate held at 17–18% throughout.

Certification against 1.0 (`runs/pick_seat_202611/cert_run2/cert.json`, same settings
as run 1): edge **+0.0103 ± 0.0030** (called +0.0044, JD +0.0162; leaster hands
−0.0055 ± 0.0106), with 14.1% of deal-seats deviating, against 3.3% for run 1. Against
run 1 on the same instrument (`h2h_run2_vs_run1/cert.json`, bars not enforced): edge
**+0.0092 ± 0.0027** (called +0.0034, JD +0.0149).

| Probe (4 seeds) | Run 2 | Run 1 | θ₆ |
|---|---|---|---|
| PICK | 31.6% | 31.4% | 33.1% |
| Leaster | 6.6% | 10.3% | 8.4% |
| ALONE | 13.1% | 14.3% | 13.4% |
| Partner trump lead (bar 96.5) | 97.4% | 96.6% | 97.1% |
| t0 trump lead (bar 4.0) | 1.4% | 0.8% | 0.6% |
| Called-suit lead | 93.2% | 90.8% | 93.3% |

Pick decisions scored against §1's forced PICK/PASS outcomes (2,687 hands × 5 seats ×
4 reps, played out under θ₆, weighted back to natural frequency and to the chance that
earlier seats pass). Value of the pick decisions over always passing, ×1000 points per
pick decision: θ₆ +425.5, run 1 +434.5, run 2 +454.2. Run 2 − θ₆ **+28.7 ± 3.6**; run 2
− run 1 **+19.7 ± 3.5**.

| Seat | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| θ₆ PICK % (natural weights) | 27.0 | 30.5 | 36.0 | 44.5 | 61.9 |
| Run 2 PICK % | 22.1 | 25.3 | 32.7 | 54.1 | 75.6 |
| Measured PICK − PASS, θ₆ near-threshold hands (points) | −0.94 | −0.81 | −0.38 | +0.54 | +1.43 |
| Run 2 log-odds on those hands (run 1) | −3.84 (−1.64) | −3.32 (−1.55) | −1.73 (−0.92) | +2.86 (−0.22) | +5.08 (+0.08) |
| Decision value change vs θ₆ (×1000) | +39 | +29 | +7 | −12 | +108 |

The seat 5 gain comes from picking hands θ₆ passed into a leaster: from θ₆ log-odds −6
to −1, picking is worth +0.8 to +1.1 points there, and run 2 picks 98–100% of them.
Seat 4's −12 is almost all the weakest bin (−21 ± 21), so it is noise. The outcomes
were played with θ₆ in the earlier seats, which now pass more often, so this score
shows direction and calibration; the h2h is the deciding read.

In the tool (1,500 hands, earlier seats passing): `Win %` by seat 43.7, 39.3, 39.4,
41.9, 46.7 (per-hand spread 12.0 points, p90 18.1); expected return +0.04, −0.20,
−0.14, +0.03, +0.83 (spread 1.05); `V` +0.16, +0.01, −0.05, +0.10, +1.03 (spread 1.13,
run 1 0.87). PICK probability moves more than 5 points across seats on 29% of hands and
more than 25 points on 22% (run 1: 7.9% and 2.9%). In θ₆ and run 1, `Win %` and
expected return do not vary by seat.

**Release.** `runs/pick_seat_202611/run2/final.pt`, byte-identical, is
`sheepsheadai-1.1-202611.pt` (sha256 `f21ea6d9f13e`, 14,977,443 bytes, arch
`perceiver-recall-pickseat`). It is smaller than 1.0's file because the
optimizer state covers only the residual and critics. The manifest moves the
`deploy` role and 1.0's sampling (T 0.5 on pick, partner and play, bury 0, band
1.0) onto it. The temperature sweep was not rerun, because the play path is
unchanged. 1.0 stays pinned with the new `reference` role (`2c5d0d4`) for the
final comparison in §5. The app's pick analysis and game simulation run on the
file.

## 7. Review of the plan (2026-11-20)

The code references in §2–§5 were checked against the code and hold. The findings
below changed L2 and the oracle gates. Scripts and outputs are in
`runs/leaster_review_202611/`.

### 7.1 History against recurrent in leasters: within seed noise

The October probe's leaster stratum (3,492 test rows), test MSE by fit:

| Fit | Leaster MSE |
|---|---|
| Production oracle (7.7M online) | 0.0208 |
| Recurrent, seed 42 | 0.0221 |
| Stateless, seeds 42 / 43 | 0.0246 / 0.0228 |
| History, seeds 42 / 43 | 0.0241 / 0.0238 |

History − recurrent is +0.0020 (z +3.5 on row sampling), but recurrent has one seed, and
the stateless arm, which is the same network, moves 0.0018 between its two seeds. The
difference is not established.

### 7.2 The oracle is no better than the limited critic in leasters

60,000 games from `checkpoint_7700000.pt` against itself (4,572 leasters, 425,595
decision rows), each critic scored against the terminal return (`critic_by_trick.py`).
Explained variance:

| Rows | Limited | Oracle |
|---|---|---|
| Standard play, trick 0 | 0.34 | 0.62 |
| Standard play, last trick | 0.81 | 0.95 |
| Leaster play, trick 0 | 0.04 | 0.04 |
| Leaster play, trick 1 | 0.06 | 0.09 |
| Leaster play, trick 2 | 0.11 | 0.11 |
| Leaster play, trick 3 | 0.17 | 0.15 |
| Leaster play, trick 4 | 0.26 | 0.25 |
| Leaster play, last trick | 0.33 | 0.35 |
| Leaster, all rows | 0.163 | 0.166 |

- Leaster-play MSE, limited − oracle: +0.0001 ± 0.0002 (bootstrap over episodes). The
  oracle gets nothing from the hidden cards in leasters.
- At the last trick every card is forced and the oracle sees every hand, so the result
  is determined apart from ties. It explains 35%, against 95% in standard games. Its
  mean value there is +1.8 points for eventual winners and −0.5 for losers (true +4 and
  −1). Early-trick leasters may still be mostly noise; this read cannot separate noise
  from underfit before the last tricks.
- Cause not tested. Per-seat points are already an input, and eligibility (took a
  trick) is nearly derivable from them, so a missing input is unlikely. Leasters are
  about 7% of rows and both aux heads are masked there.
- Decision (operator): do nothing to the oracle for leasters. Options considered and
  not adopted: a "took a trick" input, a leaster aux head (a per-seat winner head is the
  value target on another scale), and upweighting leaster rows. A leaster-only fit would
  show whether the network can represent the target, if this is revisited.

### 7.3 Online gate thresholds against 1.0's league log

From `runs/202609_recall_rc/league/checkpoints/training_progress.csv`, first 600k
episodes:

- `ev_oracle` has a per-update SD of about 0.035, with about 67 updates per 100k
  episodes. The difference of two arms' 100k means has an SE near 0.006, so the 0.01
  bar is about 1.6 SE. Adjacent 50k means within the one run range from 0.573 to 0.606.
- Advantage σ 50k means range 0.168–0.180 for pick and 0.118–0.124 for play, about ±3%
  within one run, against a 2% bar.

### 7.4 Leaster search: terminal rollouts against oracle leaves

60 leaster play nodes from sampled 1.0 games, 12 per trick 0–4, 53 with more than one
live action; 3 replicates per config; reference 2048 iterations to terminal
(`leaster_bench.py`, 8 concurrent workers on CPU).

| Config | Seconds per committee | Per-replicate advantage SD (points) | Advantage RMSE against reference (points) |
|---|---|---|---|
| 256 iterations, oracle leaf (d_rollout 1) | 13.4 | 0.147 | 0.101 |
| 256 iterations, terminal | 11.4 | 0.160 | 0.111 |
| 512 iterations, oracle leaf | 26.1 | 0.109 | 0.104 |
| 512 iterations, terminal | 23.1 | 0.129 | 0.096 |
| 1024 iterations, oracle leaf | 50.1 | 0.098 | 0.074 |

- Terminal rollouts are about 15% cheaper: evaluating the recurrent oracle on the event
  stream costs more than playing out the hand. The history oracle would narrow this by
  an unmeasured amount.
- At equal iterations the two are indistinguishable (paired RMSE, terminal − oracle
  leaf: +0.009 ± 0.009 at 256, −0.009 ± 0.012 at 512).
- More iterations help either way (1024 − 256: −0.037 ± 0.011), at 4× the time.
- The reference's own pooled advantage has an SE near 0.05 points, which floors these
  RMSE figures. The reference shares the terminal estimand, so this shows the oracle
  leaf buys nothing in leasters, not that terminal is more accurate.

### 7.5 Smaller points

Accepted: a release criterion and trajectory tripwires (both set 11-22, §5), a fixed seed for `--oracle-init` (D9), and the L3 wording (confirmed). Declined:
the bury-head pre-measurement (§5).

## 8. Launch runbook (2026-11-27)

The orchestrator's defaults are the 2.0 run, so the launch is the program's ordinary
command. Run everything from the repository root.

### Launch

```sh
# 1. What will run: the full configuration and the generation-1 trainer command.
uv run --frozen training-program --run-name 202611_recall_v2 --dry-run

# 2. Launch. The orchestrator checks that every reference and panel file exists,
#    takes the run's lock, and works through the five phases.
mkdir -p runs/202611_recall_v2
nohup uv run --frozen training-program --run-name 202611_recall_v2 \
    >> runs/202611_recall_v2/orchestrator.log 2>&1 &
echo $! > runs/202611_recall_v2/orchestrator.pid
```

The same command resumes the run after any stop: a crash, a reboot, a pause, a halt
for review. It refuses to start while the previous orchestrator, or a stage it
launched, still holds `program/orchestrator.lock`. Do not `uv sync`, or otherwise
change the environment, while the run is live: 1.0 lost an orchestrator to a torch
upgrade under it. Keep the machine from sleeping, as for 1.0.

To pause at a boundary for a look, add `--stop-after bootstrap`, `--stop-after oracle`
(after the offline gate) or `--stop-after iter<k>.<corpus|distill|cert|bidding>`, and
relaunch without it.

### Monitor

```sh
# Where the run stands: phase, lock holder, progress and time to the next boundary,
# gates and tripwires read, latest decisions. Read-only; --watch 600 repeats.
uv run --frozen python -m sheepshead.training.program_status --run-name 202611_recall_v2

# The orchestrator's own log; decisions are the lines marked with a star.
tail -f runs/202611_recall_v2/program/program.log
grep '★' runs/202611_recall_v2/program/program.log
```

| File under `runs/202611_recall_v2/` | What it holds |
|---|---|
| `program/program.log`, `program/state.json` | Every stage command, decision, gate and tripwire |
| `program/report.md` | Tables of generations, iterations, gates, tripwires and release reads; rewritten at a pause, a halt and the end |
| `program/bootstrap.log`, `oracle.log`, `league_gen<g>.log`, `pi_iter<k>.log`, `final.log` | The stage processes' own output |
| `bootstrap/checkpoints/`, `league/checkpoints/` | `training_progress.csv` per update, `greedy_health.csv` every 50k episodes, checkpoints every 50k |
| `oracle/gate/gate.json` | The offline gate: four fits, ΔEV by stratum, verdict |
| `league/checkpoints/shadow_gate.csv`, `shadow_gate.json` | The online gate's per-update sums and its verdict at 200k |
| `pi/iter<k>/` | `corpus/manifest.json` (games done), `target_report.json` (target KL p50), `distill_log.jsonl`, `cert.json` |

### What stops the run, and the way on

The orchestrator exits 2 and writes the reason as the last banner of `program.log`
and in `report.md`. Nothing is killed or rolled back.

| Stop | When | Way on |
|---|---|---|
| Bootstrap did not escape the all-PASS attractor | Greedy leaster rate above 50% at 400k | Operator review |
| Tripwire: bootstrap end, generation 2, handoff, iteration-1 play-only | The read is below its floor (§5) | Relaunch continues past it; the trip stays on record |
| Tripwire: leaster hands | An iteration's leaster-hand edge is more than 2 SE negative | Relaunch continues |
| Offline oracle gate fails | After the four fits, about 4–6 hours into the oracle phase | The operator chooses the oracle by placing `oracle/oracle_init.pt` (below), then relaunches. A relaunch alone halts again |
| Online oracle gate fails | League episode 200k; the trainer exits 3 | Relaunch keeps the history oracle. To switch, convert the 200k checkpoint first (below) |
| Leaster rate climbing over a generation (above 30% and up ten points), convention hard bounds | A generation boundary | Halts once; the relaunch continues past it with the halt on record |
| Aux heads not ready at the generation cap | Generation 10 | Halts once; the relaunch hands off regardless |
| A failed cert, a stage that exits non-zero | As in 1.0 | Operator review, then relaunch |

Continuing on the recurrent oracle, the default outcome of a failed gate:

```sh
# After a failed OFFLINE gate (nothing has trained on an oracle yet):
uv run --frozen python -m sheepshead.training.oracle_gate adopt-control \
    --ckpt runs/202611_recall_v2/bootstrap/final.pt \
    --control-arch perceiver-recall-v2-gru-oracle
cp runs/202611_recall_v2/oracle/gate/control_s42.pt runs/202611_recall_v2/oracle/oracle_init.pt
# (To keep the history oracle instead: cp .../gate/candidate_s42.pt .../oracle_init.pt)

# After a failed ONLINE gate (the shadow in the 200k checkpoint becomes the oracle):
uv run --frozen python -m sheepshead.training.oracle_gate adopt-control \
    --ckpt runs/202611_recall_v2/league/checkpoints/checkpoint_200000.pt \
    --control-arch perceiver-recall-v2-gru-oracle
```

`adopt-control` keeps the original beside the checkpoint as `*.before-adopt-control`.
The run then continues as `perceiver-recall-v2-gru-oracle`: the same encoder, actor
and limited critic, with the recurrent oracle.

### Watched by the operator, not automated

| Read | Where | Reference |
|---|---|---|
| Bootstrap escape by 30k episodes | `program_status`, or `leaster_rate` in `bootstrap/checkpoints/training_progress.csv` | The health gate of §5 |
| Bury head through bootstrap | `ent_norm_bury` in `training_progress.csv` | Bury's normalized entropy is about 0.19 in 1.0 (§3) |
| Compounding per iteration | `program_status` (play-only per iteration) | 1.0: +0.0198, +0.0100, +0.0056, +0.0046, +0.0006, +0.0013 for iterations 1–6 (SE 0.002–0.003) |
| Target KL p50 per iteration | `kl_target_prior_p50` in `pi/iter<k>/target_report.json` | 1.0: 0.044 at iteration 1, 0.018 at iteration 4 |
| Trick-0 called-suit lead; trick-0 defender trump lead in JD | `t0_called_suit_lead_rate`, `t0_trump_lead_rate_jd` in `cert.json` (candidate and θ_k) | Twin: 99.8% called-suit at θ₀; JD trump lead 3.3–7.2% and seed-sensitive |
| Play-logit spread | `probe_means` and `theta_k_probe_means` in `cert.json` | Label-only students ran 0.4 less sharp than blend students |
| Play sharpness for a sampler | `play_top_prob_med`, `play_top2_gap_med`, `play_band_multi_rate` in `cert.json` (candidate and θ_k) | Top card's median probability, median top-two logit gap, share of multi-legal play nodes with a second card inside the 1.0-nat deploy band. 1.1: 0.876, 2.09, 33.2%. 1.0's handoff θ₀: 0.701, 1.02, 49.3% |
| Sampled strength at the end | `final sampled h2h` in `program.log`, `final/h2h_sampled_vs_v1_1.json` | 2.0 against 1.1, both under 1.1's deployed sampling: a lower bound until the sweep is rerun |
| JD reveal | `jd_reveal` in `cert.json` | 1.1: mean reveal trick 2.57, 39.8% forced, trick-0 rate 16.6% (11.7% leading) |
| Release read 3, called-suit over-trump | The command the final phase prints | θ₆: 21.9% ± 2.3 overall, 9.5% ± 3.0 at trick 0 |
| Corner-case mistakes | The [blunder battery](Blunder_Battery_202612.md), run by hand on any checkpoint (`python -m sheepshead.eval.blunder_battery read`, then `report`). Informative only: it gates and extends nothing | §4 there. The two to watch from iteration 1 are the picker's over-take of its partner's queen, which 1.0 made worse every iteration, and defenders throwing points to a teammate |
| Optional policy-iteration extension | By hand after the stop rule fires (§5) | |

### Expected timeline

Bootstrap about 8 hours, then two panel reads (1 hour); oracle dataset and the four
gate fits about 4–6 hours (1.0's stage hours on this machine). League and corpus
measured on 2.0 hybrid checkpoints on 11-29, CPU workers: each league generation
about 16 hours (generation 1 about 21, with the shadow critic to 200k), three to eight
generations (1.0 took eight; the cap was ten until 12-01); each policy iteration about 65 hours of corpus (40 before the 12-04 search change, §5;
an estimate until the first one runs), then distill, cert and the bidding phase, so
about 3 to 3.5 days (1.0 took six iterations); final about an hour and the
exploitability audit. About four to five weeks, against the six planned from 1.0's
hours.

### As built: where the code differs from the text above

- **Program defaults.** `ProgramConfig()` is the 2.0 run. 1.0's configuration is the
  `config.json` beside its state.
- **D3.** The table's codes live in `game.py` (`LOC_*`, `COL_*`); the observation key
  is `card_locations`.
- **D6.** `ArchitectureSpec.build_oracle` holds the oracle class, so
  `uses_event_frames` is read without building an oracle: league workers act in
  limited mode and still have to know whether to store frames.
- **D7.** The helper is `agent.oracle.load_oracle_state`. It checks the keys before
  copying anything.
- **D8.** One helper, `observation.last_trick_oracle_observation_for`, serves every
  collection site. The pretraining dataset and the shadow period store the frames
  regardless.
- **B2.** `HandPointer` is the bury head's module and `pointer_scores` the function it
  shares with the play pointer, whose parameter names are unchanged.
- **L1.** Leaster search is `distill_corpus --search-leasters`
  (`PolicyIterationConfig.search_leasters`, on for 2.0); off is the 1.0 recipe.
- **Search modules (12-04).** The determinizer moved from `game.py` to
  `search/determinizer.py`, and building and weighting the hidden worlds to
  `search/world_pool.py`. `_OracleCapture` is now `search/oracle_streams.py`. Line
  numbers and method names above that point into `ismcts.py` or `game.py` are older.
- **L4.** Every leaster seat's role is `solo` in the node class.
- **Label-only target.** `target` reads the corpus's searched rows and no model. On a
  row with Q the target equals the ablation's. (As built, this was `--blend search`
  with a `fit` stage that stopped early; the cleanup of the same day removed the flag,
  the stage and the advantage model. See the log.)
- **Cert.** θ_k is probed on the same seeds as the candidate, for the spread bar; the
  cert takes about 8 minutes longer.

## Appendix: partner-seat probe (why no new aux head)

`Called_Suit_Schmear_202611.md` §7.2. Linear probe for "the next seat holds the called
card" on θ₆'s encoder output: 50,000 called-ace games, 31,487 positions, held out by
game, excluding positions where the next seat is the picker (the rules answer those).
The script is in session scratch only.

| Defenders left after the actor | Held-out n | True rate | Mean P, 2D outputs | Mean P, tokens |
|---|---|---|---|---|
| 0 (forced) | 2,169 | 1.000 | 0.991 | 0.995 |
| 1 | 4,219 | 0.519 | 0.505 | 0.503 |
| 2 | 1,418 | 0.344 | 0.328 | 0.320 |

At the 108 held-out schmear spots mean P is 0.987, and 1.000 at the 17 where θ₆'s top
choice is the A/10. By that notebook's criterion the trunk has the information and the
problem is the policy head or the training labels, so an aux head is not indicated. The
forced answer can also be read from the public count of defenders left, so this rules
out a missing input more than it shows the trunk reasons about the partner. The search
read at the WRONG nodes (§7.1 there) has not been run.

## Log

- **2026-11-09.** Seat audit and history. Residual built (`0859d0d`, `7466dfc`); run 1
  complete and certified. Observation contract committed (`5ee887a`). Partner-seat probe
  read. Run 2 launched (`b9d5e4f`, `53ad37d`). History oracle, bury head and leaster
  search designed; oracle gate thresholds pre-registered; architecture name set to
  `perceiver-recall-v2`. Notebook created.
- **2026-11-10.** Run 2 complete (500k). Certified against 1.0 at +0.0103 ± 0.0030 and
  beat run 1 by +0.0092 ± 0.0027; pick decisions score +0.029 ± 0.004 points per
  decision above θ₆ on the forced PICK/PASS hands. Ships as 1.1
  (`models/sheepsheadai-1.1-202611.pt`); manifest deploy entry moved to it.
- **2026-11-20.** Plan reviewed (§7). Leaster search moves to terminal rollouts: the
  oracle matches the limited critic in leasters (last-trick EV 0.35), and terminal
  rollouts are about 15% cheaper at equal accuracy. The oracle is left as designed for
  leasters, and the leaster stratum leaves the offline gate's pass conditions. Open
  before launch: the online and offline oracle gate definitions, the acting twin, the
  release criterion, the tripwires and the leaster cert rule.
- **2026-11-22.** Operator decisions: acting-mode twin dropped; release criterion is
  "not statistically worse than 1.1" with no convention regression and, hoped, no more
  called-suit over-trumping, mixed results going to operator review; a leaster-hand
  edge more than 2 SE negative halts the run for review. Online oracle gate becomes a
  shadow-critic paired test; offline gate fails only on a seed-consistent deficit;
  tripwires set at one stage behind 1.0's curve. Release h2h at 8,000 deals/mode, with
  a larger read at the operator's option if it lands within noise. The shadow critic
  is removed at 200k. No
  operator decisions remain open.
- **2026-11-24.** Acting-mode twin reopened (`Acting_Mode_Twin_202611.md`): the 11-22
  drop rested on a comparison of two non-improving students. The pooling ablation
  (`Pooling_Ablation_202611.md`) found the Fay–Herriot blend adds nothing measurable over
  dose-matched label-only distillation at iterations 1 and 4; whether 2.0 drops the
  advantage model is an open operator decision.
- **2026-11-25.** Acting-mode twin read: no measurable one-step cost to policy sampling at
  every node (+0.0006 ± 0.0011). Dropping committee acting from 2.0 is recommended and
  awaits the operator.
- **2026-11-25.** Operator decision: 2.0's corpus samples the policy at every node
  (`committee_act_frac` 0.0). Per-iteration cert and trick-0 convention reads are the
  guard (§5).
- **2026-11-26.** Operator decision: 2.0 distills from the search labels alone
  (`--blend search`, η 0.014), per the pooling ablation; the advantage model and
  Fay–Herriot blend are not used. The play-logit-spread cert bar becomes relative: fail
  when more than 0.3 below θ_k, since label-only students would fail the fixed 3.6 at
  iteration 1 (§5). η stays fixed at 0.014 for now; the operator may revisit auto-tuning
  it before launch.
- **2026-11-26.** JD concealment study concluded (`JD_Concealment_202611.md`): the hidden
  partner is worth about 0.06 a deal, but holding the JD longer loses points in every
  arm. No change to the plan. Operator: add the reveal-trick distribution and the
  trick-0 JD rate to the per-iteration cert as informational reads, gating nothing (§5).
- **2026-11-27.** Built, on `main`. Architecture renamed `perceiver-recall-v2`
  (`3c384a9`). Card-location table (`c87701c`); history oracle, `build_oracle`, the
  `perceiver-recall-v2-gru-oracle` control, the guarded oracle load and the event-frame
  plumbing (`f1ee887`); offline gate driver, shadow critic and `adopt-control`
  (`1ad7397`); separate bury head (`90ae862`); leaster search with terminal rollouts
  (`3bbf246`); label-only targets without the advantage model (`d92b6df`); JD reveal
  reads (`65adb2e`); relative spread bar, with θ_k probed in the cert (`133da7c`); the
  program's defaults, gates, tripwires, release reads and launch preflight (`ea40e7f`);
  `program_status` (`684df94`); trick-0 convention reads (`fe8dfac`). The four
  pre-launch gates pass (§5). 1.0's tripwire checkpoints were re-read on today's panel
  files: the recorded reads do not pair, PANEL-A reads 0.012–0.034 higher, and the
  three panel floors moved to −0.294, +0.056 and +0.094 (§5; on 11-29 the operator
  lowered the two league floors to +0.035 and +0.070). A rehearsal of the whole
  program at production worker and search settings (`runs/_rehearsal_v2`: 3,000-episode
  phases, MPS workers, 256-iteration committees, routed reads, the four references)
  ran to `PROGRAM FINISHED`; both oracle gates halted it on its toy data, as they
  should with neither oracle trained, and the documented relaunches carried it on. On
  6,000 episodes of 1.0's oracle dataset the production history oracle beat a recurrent
  fit by ΔMSE −0.024 (z −3.6), in line with October. An independent review of the diff
  found a generation-1 relaunch re-applying the pretrained oracle (`8f6958c`, fixed). §8 is the launch runbook. Not built: auto-tuned η,
  an automated over-trump scan in the final phase, the optional policy-iteration
  extension.
- **2026-11-27.** Operator: label-only distillation may leave a softer play head than
  the blend, and the deployed sampling will have to account for it. Added three
  sharpness reads at multi-legal play nodes to every cert, and a final h2h against 1.1
  with both under 1.1's sampling, as a lower bound. After the run: rerun the
  temperature sweep on the release (bury included, now that it has its own head), then
  a sampled h2h at the chosen settings before the deploy role moves.
- **2026-11-27, pipeline cleanup.** Operator: delay the launch to clean the training
  pipeline, dropping 1.0 support (the tag `pipeline-1.0` keeps it). Twenty-one commits,
  about 17,700 lines removed and 5,200 added, every one bit-identical on a new
  end-to-end fingerprint (`check_goldens`, unit `program`: a seeded toy run of every
  stage) except the commit that removed committee acting, which carries the trailer.
  - *Removed:* the advantage model, the `fit` stage, `--blend`, cross-fitting, committee
    acting and 38 of 45 registered architectures with their ablation drivers. Kept:
    `full`, `perceiver-shared-v2`, `perceiver-shared-v2-bp`, `perceiver-recall`,
    `perceiver-recall-pickseat`, `perceiver-recall-v2`, `perceiver-recall-v2-gru-oracle`.
  - *Restructured:* one game driver (`game.turns`) and one set of situation predicates
    (`sheepshead/situations.py`) for library code; the greedy probe as one class per
    read; the oracle and shadow critic as one kind in the update; checkpoint I/O and
    rollout bookkeeping out of the agent class; the orchestrator split into
    `program_run`, `program_stages`, `program_reads` and `program_report`; every stage's
    arguments declared once as a dataclass that both the stage and the orchestrator
    use (`stage_args.py`), with every value spelled out in the launched command.
  - *Config:* a config names its recipe (`"recipe": "2.0"`); a file for another recipe
    or with an unknown field is refused, and a relaunch logs every field that differs
    from the run's saved config.
  - *Found on the way:* leaster search drew its trick tie-breaks from OS entropy (the
    world game was unseeded; now seeded from the deal), so a leaster corpus was not
    reproducible.
  - *Verified fresh:* full suite, both golden gates, the smoke program, and a rehearsal
    at production worker and search settings (`runs/_rehearsal_cleanup`, the earlier
    rehearsal's config) to `PROGRAM FINISHED`; both oracle gates halted it on its toy
    data and the documented relaunches carried it on, as before.
  - *Not done:* the PPO update is still methods on the agent class; deals in the
    bootstrap, the oracle dataset and the probes are still unseeded outside the
    fingerprint.
  - *Research scripts (11-28):* 37 scripts wrote the game loop by hand. 24 whose
    studies are closed were deleted (all of `research/validation`, the readout and
    auxiliary-head audits, and seven probes); the 13 kept now use `game.turns`, each
    with identical output before and after on a small run.
- **2026-11-29, pre-launch review.** Operator: lower the generation-2 and handoff
  panel floors to +0.035 and +0.070 (a reseed of 1.0 could have tripped the rebased
  ones), then review the pipeline again before launch.
  - *Fixed:* handoff at the pre-step boundary read the wrong generation's aux heads;
    the leaster-climb and convention halts repeated on every relaunch (now halt once);
    checkpoints, the oracle dataset, gate fits and copied seeds were written in place
    (now atomic); a bidding phase with no `final.pt` was carried forward silently; every
    league invocation replayed the same deals (the trainer reseeded the global
    generator the deal seeds came from); a worker killed hard hung its stage forever
    (now a timeout fails it); the health probe's deals ignored its seed; a corpus
    checkpoint without an oracle fell back to limited-critic leaves silently (now
    refused); a handoff of a theta_0 outside the cert's convention bars now warns.
  - *Search leaf encoded twice:* a simulation reaching a tree leaf encoded the state,
    committed the memory, and encoded it again for the first rollout action. Fixed
    (the leaf's probabilities choose the first rollout action). Measured old against
    new on 640 play nodes of 1.0's iteration-6 corpus (480 standard, 160 leaster; 3
    replicates at 256 and 1024 iterations): the labels move no more than a reseed
    moves them (argmax moved at 32.6% of standard nodes between old and new, 35.6%
    between two seeds of old), the mean value shift is 0.000 ± 0.001, neither is closer
    to the 1024-iteration labels, and the search is no faster. A correctness fix with
    no measurable effect on the labels.
  - *Devices:* CPU beat MPS with compilation in every regime on 2.0 checkpoints: league
    17.3 against 7.2 episodes/s, league with the shadow critic 6.7 against 4.55,
    corpus 48 games 1,113 s against 1,273 s. League workers and the corpus encoder
    now default to CPU; the timeline in §8 is from these rates.
  - *Left as is, for the operator:* the cert's convention bars are absolute and
    tighter than the league's bounds (a failed cert re-raises until `cert.json` is
    removed); bidding phases add anchors to the shared league, rejected candidates
    included; read caches are keyed by generation or iteration index only; bidding,
    distill and the exploit audit restart from zero after a crash; the bootstrap's
    dispatch window overshoots (26 transitions per game assumed, about 34.5
    measured).
  - *Verified on the final code:* both suites, lint and types, the golden check
    (only `search` and `program` differ, at the commits that say so), and two
    rehearsals to `PROGRAM FINISHED`, one keeping the candidate oracle and one
    adopting the control.
- **2026-12-01.** League handoff rule changed at the generation-3 boundary of
  `202611_recall_v2` (operator). The run to that point: bootstrap level with 1.0
  (composite −0.223 against −0.230); generation 1 at +0.023 and generation 2 at +0.071,
  each about 0.03 behind 1.0's re-read on the same deals (−0.033 ± 0.011, −0.027 ±
  0.011), the generation-2 gap all on PANEL-B; conventions and memory ahead of 1.0 at
  both boundaries. Generations take 13.5–19 hours against 1.0's 55.
  - *Head-to-head bar +0.020 → +0.010.* The bar is search's yield at equal compute,
    and +0.020 was set for a two-day generation. Over a 15-hour generation, 1.0's
    iterations put that yield between +0.002 (realised, about +0.04 over five
    iterations) and +0.007 (the design figure, +0.026 per 2.5 days); twice the design
    figure gives +0.013. 2.0 has no measurement of its own before the handoff, so
    +0.010 is a judgment inside that range, taken from the upper end so that an error
    hands off early. The same bar still triggers the entropy step.
  - *Deals 2,000 → 16,000 per mode.* At 2,000 the SE is about 0.012 and the 2-SE
    condition alone asks for +0.025; at 16,000 it is about 0.0045. The read takes about
    27 minutes instead of 3.5.
  - *Cap 10 → 8.* More generations sharpen the prior that search starts from. 1.0
    handed off after eight (median play logit spread 3.1) and iteration 1 still
    installed +0.020 play-only; nine and ten are untested. The low-mass share at
    convention nodes, the quantity §5.1 of the 1.0 design names, is not read at
    boundaries in either run.
  - *Handover.* The orchestrator that launched generation 3 was stopped during its
    training; a waiter (`runs/202611_recall_v2/resume_after_gen3.sh`) relaunches it at
    the boundary with `config_handover_gen3.json`. The three values are also the
    program's defaults from this commit, cherry-picked onto the run's branch, so a
    relaunch by run name keeps them. Generation 3's training hours are under-recorded.
- **2026-12-02.** Generation 3 of `202611_recall_v2` judged under the 12-01 rule:
  head-to-head +0.028 ± 0.004 on 16,000 deals, continue. Composite +0.071, unchanged
  from generation 2 (+0.000 ± 0.011 on the same deals) and 0.027 ± 0.011 behind 1.0's
  generation 3, which was also flat on the panels. Called-suit lead 81.4% → 68.0% and
  trick-0 defender trump lead 0.2% → 4.5%; seen-trump false-seen unchanged at 1.95%.
  - *A first failure at generation 7 hands off without the entropy step* (operator).
    With the cap at 8, a step at the generation-7 boundary would be followed by one
    generation, which the cap ends and the settled-checkpoint rule passes over: 15
    hours for a checkpoint that is not used. The aux gate still applies, so a handoff
    there with the memory heads not ready continues to generation 8 at the unstepped
    target. Deciding by a low-lead share read whether the generation after a step may
    hand off was built and dropped as more machinery than the case warrants; the
    settled-checkpoint rule is otherwise unchanged.
- **2026-12-04.** The search's hidden worlds changed before the first policy iteration
  (operator; §5, evidence in [`Blunder_Battery_202612.md`](Blunder_Battery_202612.md)).
  The run was relaunched at the generation-6 boundary on `main`'s code (`e6e52762` on the
  run's branch), so both fixes and the refactored search are in place for iteration 1. The
  merge also brought the app's rule for a tied leaster (earliest trick, not a draw), about
  1 hand in 1,000.
- **2026-12-05.** Generation 8 of `202611_recall_v2` reached the cap and stopped for
  review instead of handing off: one memory read missed its bar. It is the strongest
  checkpoint of the league, and the operator hands it off to policy iteration by
  relaunching the program.

  | | Gen 6 | Gen 7 | Gen 8 |
  |---|---|---|---|
  | Head-to-head against the previous generation (score per deal) | +0.031 ± 0.004 | +0.016 ± 0.004 | +0.032 ± 0.004 |
  | PANEL-A | +0.235 | +0.288 | +0.284 |
  | PANEL-B | −0.056 | −0.012 | +0.009 |
  | Pick rate | 41.5% | 42.0% | 31.5% |
  | Leaster rate | 2.6% | 2.1% | 9.3% |
  | Alone rate | 13.4% | 13.9% | 19.2% |
  | Trick-0 defender trump lead / called-suit lead / partner trump lead | 0.0 / 84.2 / 97.4% | 0.7 / 84.6 / 97.8% | 0.0 / 82.5 / 98.0% |

  - *The miss.* Seen-trump false-seen on trick 5 read 0.60% against the 0.5% bar
    (generations 5–7: 0.42, 0.35, 0.22%). All four probes rose together (0.37–0.79%,
    against 0.12–0.32% at generation 7), so the rise is real, and trick 4 rose too
    (0.17 → 0.39%, under the bar). Every other memory bar passes with room to spare.
    Trick 5 is the last trick, where each seat holds one card and the play is forced,
    so the miss cannot change a play. A likely cause, untested, is the shift to
    leasters: hands that play out differently give late-hand memory less practice.
    Policy iteration keeps training the memory heads; the read is worth watching at
    its first boundary.
  - *Bidding.* Generation 8 picks much less, plays more leasters and goes alone more,
    and still beats generation 7 by 0.032 a deal. A 31.5% pick rate is near the
    operator's view of about 30% as right. 1.0's generation 7 picked 36.3% with 5.4%
    leasters.
  - *Blunder battery* (1.0's node set, priced by 1.0's played-out score). Score missed
    per 100 deals against the best play at each decision:

    | Family | θ₀ (1.0) | θ₁ (1.0) | θ₂ (1.0) | θ₃ (1.0) | θ₄ (1.0) | θ₆ (1.0) | Gen 5 | Gen 7 | Gen 8 = θ₀ (2.0) | θ₁ (2.0) | θ₂ (2.0) | θ₃ (2.0) | θ₄ (2.0) |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | Over-trump | 1.61 | 1.37 | 1.20 | 1.13 | 1.09 | 1.07 | 1.86 | 1.40 | 1.94 | 1.63 | 1.52 | 1.37 | 1.32 |
    | Schmear | 0.73 | 0.40 | 0.20 | 0.15 | 0.12 | 0.07 | 1.04 | 0.57 | 0.40 | 0.35 | 0.35 | 0.32 | 0.30 |
    | Speculative schmear | 1.05 | 1.35 | 1.68 | 1.99 | 2.02 | 2.19 | 1.14 | 2.02 | 1.22 | 1.18 | 1.00 | 0.88 | 0.78 |
    | Over-take | 1.27 | 1.37 | 1.45 | 1.58 | 1.61 | 1.68 | 1.22 | 1.21 | 1.15 | 1.11 | 1.11 | 1.10 | 1.12 |
    | Trump lead | 0.61 | 0.45 | 0.43 | 0.40 | 0.40 | 0.62 | 2.94 | 0.85 | 0.50 | 0.35 | 0.23 | 0.15 | 0.13 |
    | Called-suit lead | 0.19 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 1.21 | 0.77 | 0.70 | 0.55 | 0.34 | 0.21 | 0.16 |
    | **Total** | **5.46** | **4.96** | **4.96** | **5.25** | **5.24** | **5.63** | **9.41** | **6.82** | **5.91** | **5.17** | **4.55** | **4.03** | **3.81** |

    The θ₁ columns were added on 2026-12-09, from `read100k_theta1.json` and
    `read100k_v2theta1.json`; the θ₂ and θ₃ columns on 2026-12-16, from
    `read100k_theta2.json`, `read100k_theta3.json`, `read100k_v2theta2.json` and
    `read100k_v2theta3.json`; the θ₄ columns on 2026-12-19, from
    `read100k_theta4.json` and `read100k_v2theta4.json`. Totals are the sums of the
    rows above them.

    Generation 8 misses about as much as 1.0 did, before any policy iteration.
    Over-trump is the biggest open blunder: a defender over-trumps a winning partner
    in 52% of those spots (generation 7 36%, θ₀ 31%, θ₆ 13%); in 1.0 search's teaching
    fixed it during policy iteration. The picker's over-take of an early safe queen is
    the lowest yet at 28% (θ₀ 39%); 1.0's policy iteration raised it to 68% through
    the play-weighting flaw, so this read tests the fix. Called-suit leads sit at 77%
    on these spots against 1.0's 94–100%, at 0.7 per 100 deals. Speculative schmear:
    generation 8 throws more aces and tens than θ₆ yet misses less, since throwing is
    usually right there when played out. Reads in
    `runs/blunder_battery_202612/read100k_g7.json` and `read100k_g8.json`.
- **2026-12-09.** Iteration 1 of `202611_recall_v2` adopted θ₁ (play-only gain +0.027 ±
  0.003, full head-to-head +0.031 ± 0.003, PANEL-A +0.318, PANEL-B +0.055). On the
  blunder battery θ₁ misses 5.2 per 100 deals against θ₀'s 5.9 (1.0's iteration 1: 5.5 →
  5.0). Over-trump improved most: the defender over-trumping a winning partner fell
  52.1% → 40.4%, worth +0.31 per 100 deals (1.0's iteration 1: 30.5% → 28.0%, +0.24).
  Trump lead (+0.15) and called-suit lead (+0.15, 77.2% → 82.1%) improved; schmear,
  speculative schmear and over-take were flat. The picker's over-take of an early safe
  queen stayed low, 28.1% → 26.7%, where 1.0's iteration 1 raised it 38.9% → 45.5%: the
  first sign that the play-weighted worlds no longer teach it.
- **2026-12-12.** Iteration 2 adopted θ₂ (play-only gain +0.016 ± 0.003, full
  head-to-head +0.015 ± 0.003, PANEL-A +0.325, PANEL-B +0.056; 1.0's iteration 2:
  +0.010, +0.012, +0.289, +0.050). The bidding phase added +0.002 ± 0.003 and was
  adopted. Blunder battery 5.17 → 4.55, where 1.0's iteration 2 stayed at 4.96: better
  on over-trump, speculative schmear, trump lead and called-suit lead, worse on none.
  The over-take of an early safe queen held at 28.8% (1.0's θ₂: 54.2%).
- **2026-12-16.** Iteration 3 adopted θ₃ (play-only gain +0.0125 ± 0.0027, full
  head-to-head +0.013 ± 0.003, PANEL-A +0.346, PANEL-B +0.065; 1.0's iteration 3:
  +0.006, +0.006, +0.290, +0.056). Both panel reads are above every 1.0 iteration. The
  bidding phase added +0.002 ± 0.002 and was adopted; the leaster tripwire cleared
  (+0.015 ± 0.012). Blunder battery 4.55 → 4.03, where 1.0's iteration 3 went 4.96 →
  5.25. The defender over-trumping a winning partner fell 37.9% → 32.2% (1.0's θ₃
  19.8%); called-suit leads rose to 93.2% (1.0: 100%). Speculative schmear keeps
  improving by throwing more (0.88 against 1.0's 1.99 at θ₃). The early-safe-queen
  over-take stayed at 27.8% (1.0's θ₃: 62.0%), but the over-take control fell 94.7% →
  91.7% and the over-take when an unseen trump can beat the led card rose 46.1% →
  55.2%, so the family's score is flat at 1.10. The play logit spread rose for the
  first time, 3.11 → 3.21 (1.0 rose 0.3–0.5 an iteration).
- **2026-12-19.** Iteration 4 adopted θ₄ with the first gain under the stop rule's bar:
  play-only +0.0027 ± 0.0026 (1.0 SE), full head-to-head +0.004 ± 0.003, PANEL-A
  +0.353, PANEL-B +0.064 (1.0's iteration 4: +0.0046 at 2.1 SE, +0.004, +0.301,
  +0.052). The bidding phase added −0.000 ± 0.002 and was adopted; the leaster
  tripwire cleared (+0.008 ± 0.012). Iteration 5 runs; a second short gain stops the
  program after it.

  Paired per deal against the reference releases (the reads share deals; the
  composite is the mean of PANEL-A and PANEL-B; θ₀ is generation 8's three-checkpoint
  read, the others single checkpoints):

  | 2.0 | Composite | − 1.1: PANEL-A | PANEL-B | Composite | − 1.0 (θ₆): composite |
  |---|---|---|---|---|---|
  | θ₀ | 0.146 | −0.032 ± 0.013 | −0.053 ± 0.014 | −0.042 ± 0.011 | −0.038 ± 0.010 |
  | θ₁ | 0.186 | +0.002 ± 0.012 | −0.007 ± 0.013 | −0.003 ± 0.010 | +0.002 ± 0.010 |
  | θ₂ | 0.190 | +0.009 ± 0.012 | −0.006 ± 0.013 | +0.002 ± 0.010 | +0.006 ± 0.009 |
  | θ₃ | 0.206 | +0.030 ± 0.012 | +0.004 ± 0.012 | +0.017 ± 0.009 | +0.021 ± 0.009 |
  | θ₄ | 0.208 | +0.037 ± 0.012 | +0.003 ± 0.012 | +0.020 ± 0.009 | +0.024 ± 0.009 |

  1.1 reads 0.189 and 1.0 0.185. θ₄ is the first 2.0 checkpoint 2 SE above 1.1 on
  the composite (2.1 SE), carried by PANEL-A; on PANEL-B 2.0 is level with 1.1. θ₄
  against θ₃ is +0.003 ± 0.005, as flat as the cert's gain. The iteration rows are in
  [`panel_reference.csv`](panel_reference.csv).

  Blunder battery 4.03 → 3.81, where 1.0's iteration 4 stayed at 5.24. Speculative
  schmear (+0.11) and called-suit lead (+0.05, 94.9%) improved, the rest flat. The
  defender over-trumping a winning partner held at 33.0% (1.0's θ₄ 18.8%), and the
  early-safe-queen over-take at 29.3% (1.0's θ₄ 63.5%).
- **2026-12-19, later.** The operator saw 1.1 defenders throw fail on the untrumped
  called trick instead of trumping it. The battery's new called-trick families
  (`Blunder_Battery_202612.md` §12) show 2.0 worse there than 1.1. Fail-off is
  3.1% / 4.2% at θ₄ against 2.1% / 2.6% for 1.1, last defender / defender behind, and
  point fail-off two to three times 1.1's rate. That leaves 1.65 per 100 called-ace
  deals against 1.06. 2.0's league checkpoint was at 1.1's level; iteration 1's
  distillation raised it and iterations 2–4 held it. The search and the corpus's own
  targets prefer trumping at these positions. The student learned the mistake by
  generalising from other void follows, where the targets push toward failing off
  five times harder. Read on the pooling ablation's arms, 1.0's blend resists this
  and the label-only target does not (`Pooling_Ablation_202611.md` §8.7), but the
  blend accounts for about a fifth of 2.0's change. The operator would not release
  2.0 with this regression. **The run is paused** at the iteration 5 corpus
  (400/8000 games kept, shard boundary, 21:38); a relaunch by run name resumes it.
  The operator may shelve it and restart policy iteration from iteration 1's
  distillation, depending on further reads. Engine bug found on the way:
  `get_callable_cards` lets a picker holding all three fail aces call a ten it holds
  (§12.9); fix after this analysis, in the app and in training.
- **2026-12-20.** The blend ablation on 2.0's own iteration 1 corpus
  (`Blunder_Battery_202612.md` §12.10). 1.0's advantage model and blend were restored
  as a target option of the 2.0 pipeline (branch `bssd-restore`, unmerged) and
  distilled against the run's own label-only target and a seed 1 rerun of it. The
  blend is inside the seed spread on every read. Called trick at epoch 10: 1.56 per
  100 called-ace deals against 1.58 and 1.73. Battery 5.10 against 5.17 and 5.22.
  Head-to-head against θ₁: −0.0045 ± 0.0020 a deal, the seed 1 rerun −0.0049 ±
  0.0022. Stopping before the pointer phase recovers about 0.4 per 100 called-ace
  deals but costs about 0.004 a deal in strength, and no arm gets back to θ₀'s 0.96.
  Neither change supports restarting policy iteration. The run stays paused while a
  study of the search's labels at these and neighbouring positions is designed.
