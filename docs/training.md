# Training guide

The operator's guide to the training program: what to run, what lands on
disk, and what decides each phase. The design, thresholds and reasoning live
in the notebooks listed under [Methodology](#methodology); this page does not
repeat them.

Timings are from a 10-core M1 Max with 8 game workers. Every artifact of a
run lives under `runs/<run-name>/` (gitignored).

## Setup

```bash
uv sync --extra dev                                   # torch, the package, test tools
uv run pytest sheepshead/tests -m "not slow"          # ~1 min sanity check
uv run python -m sheepshead.devtools.check_goldens    # bit-exact vs upstream
uv run python -m sheepshead.eval.fetch_models         # reference checkpoints -> models/
uv run training-program --smoke --run-name _smoke     # every phase on a toy config, ~5 min
```

The smoke run must end with `PROGRAM FINISHED`. It proves the plumbing, not
the learning.

The reference and panel checkpoints are required: the orchestrator refuses
to start while a file named in `final.references`, `league.panel` or
`league.panel_b` is missing. `fetch_models` puts them all in `models/`.

## The orchestrator

`uv run training-program` runs the whole program from one configuration tree
(`sheepshead/training/program_config.py`). The defaults are the
pre-registered run, 3.0: a run from scratch on the suit-symmetric
`perceiver-recall-v3` (Sheepshead 3.0 Plan notebook), with 2.0's bootstrap
and league, no oracle gates, and 2.1's rolling policy iteration with the
partner choice searched. The code that ran 1.0 and 2.0 is at the tags
`pipeline-1.0` and `pipeline-2.0`; 2.1 runs from its own worktree. Each
run's configuration loads in its own tree and is refused here.

```bash
uv run training-program --run-name 202612_recall_v3             # the pre-registered run
uv run training-program --config runs/x/config.json      # a modified program
uv run training-program --dry-run --run-name 202612_recall_v3   # print the config and first command
```

`--config` takes JSON shaped like `ProgramConfig`. It must name the recipe
this tree runs (`"recipe": "3.0"`); fields it leaves out keep their
defaults, and a field that does not exist is an error. `--stop-after bootstrap`, `--stop-after oracle`, `--stop-after
iter<k>.update<j>.<corpus|targets|distill>` or `--stop-after
iter<k>.<cert|bidding>` pauses at that boundary; re-run without it to
resume.

A long run is launched detached, with its output and pid beside the run:

```bash
mkdir -p runs/202612_recall_v3
nohup uv run --frozen training-program --run-name 202612_recall_v3 \
    >> runs/202612_recall_v3/orchestrator.log 2>&1 &
echo $! > runs/202612_recall_v3/orchestrator.pid
```

Do not `uv sync` while a run is live: the stages are started from the same
environment for weeks.

A long run therefore gets a worktree of its own, on a branch of the same
name, with its own `.venv` and model files; only `runs/` is shared, linked
to the main clone's so every run directory stays in one place. A worktree
that links the main clone's `.venv` is not enough: a `uv sync` in the main
clone would change the live run. For the 3.0 run, from the main clone
once the code is merged:

```bash
git worktree add -b sheepsheadai-3.0-run ../sheepsheadai-3.0-run main
cd ../sheepsheadai-3.0-run
ln -s ../sheepsheadai/runs runs
uv sync --frozen --extra dev                          # its own .venv, from uv.lock
cp ../sheepsheadai/models/*.pt models/                # or: uv run python -m sheepshead.eval.fetch_models
uv run --frozen pytest sheepshead/tests -m "not slow" # the tree it will run
```

Before launching, check from the worktree's root that its `.venv` is its
own and imports its own code, run there and from another directory (a
script run by path does not get the working directory on its path, so only
the venv's editable install decides what it imports):

```bash
W=$(pwd -P)
test -d .venv && ! test -L .venv || echo ".venv is not a directory of its own"
for d in "$W" /; do
  (cd "$d" && "$W/.venv/bin/python" -c "import os, sys, sheepshead
f = os.path.realpath(sheepshead.__file__); print(f)
sys.exit(0 if f.startswith(sys.argv[1] + os.sep) else f'imports {f}')" "$W")
done
```

Both lines must name a file under the worktree.

Then launch from that worktree as above. Paths the orchestrator records are
relative to it (`runs/...`), so they resolve the same from the main clone.

`202611_recall_v2` restarted its policy iteration under recipe 2.1; 2.0's
is in the run's `pi_archive_2.0/`. The one-off script that did it was removed
once the run had launched (last in `a77c9ebd`,
`sheepshead/devtools/restart_policy_iteration.py`).

### Watching a run

```bash
uv run --frozen python -m sheepshead.training.program_status --run-name 202612_recall_v3
uv run --frozen python -m sheepshead.training.program_status --run-name 202612_recall_v3 --watch 600
```

`program_status` reads the run directory and nothing else. It prints the
status and phase, who holds the orchestrator lock (and warns when the state
says running but nothing does), the trainer's latest progress with the time
to the next boundary, corpus and distill progress, the oracle gates and
tripwires read so far, and the latest events.

### Run record

Written under `runs/<run-name>/program/`:

| File | Contents |
|---|---|
| `config.json` | the configuration actually run |
| `state.json` | resume state: every recorded number of every phase |
| `program.log` | one timestamped line per event |
| `<stage>.log` | stdout of each stage (`bootstrap.log`, `oracle.log`, `league_gen<g>.log`, `pi_iter<k>.log`, `final.log`) |
| `generations.csv` | one row per league generation |
| `report.md` | summary tables (generations, iterations, oracle gates, tripwires, release reads), rewritten at a pause, a halt and the end |

Markers in `program.log`: `▶` stage start (command beneath), `✔` completion,
`★` decision, `↷` stage skipped on resume, `✖` needs review.

### Resuming and exit codes

- Re-run the same command to resume. A stage whose output exists is skipped.
  The bootstrap and league trainers continue from their last checkpoint and
  a corpus from its last flushed shard. An interrupted distillation, bidding
  phase (an estimated 4–5 h) or exploit audit starts that stage again. Each step
  of a policy-iteration update is checked against the inputs it recorded;
  see phase 3.
- A relaunch builds its configuration afresh, so a default edited in the
  code since the last launch changes the run. Each field that differs from
  the saved `config.json` is logged as a `★ config changed since the last
  launch` line; read them before leaving a relaunched run alone.
- Exit code 0 means `PROGRAM FINISHED`.
- Exit code 2 means a gate failed, a tripwire tripped or a stage crashed.
  `program.log` has a `NEEDS REVIEW: ...` line.
- A tripwire or gate is read once. Re-running the same command continues
  past a tripped tripwire and past a failed online oracle gate (keeping the
  run's own oracle). A failed offline oracle gate halts again until the
  operator places `oracle/oracle_init.pt`; see phase 1.
- A league review halt (the leaster rate climbing, a convention hard bound,
  aux heads not ready at the generation cap) also halts once. The relaunch
  continues past it, and at the cap it hands off regardless; the halt stays
  on record in `state.json`, `report.md` and `program_status`.
- A second orchestrator for the same run is refused while the first, or a
  stage it launched, holds `program/orchestrator.lock`.

## Phases

| Phase | What it does | Time | Output | Decided by |
|---|---|---|---|---|
| 0 Bootstrap | shaped-reward self-play, 400k episodes | ~12 h, then ~1.3 h of panel reads | `bootstrap/final.pt` | last greedy probe's leaster rate below 50% |
| 1 Oracle | fits the history oracle; with a control architecture set, both layouts at two seeds | ~30 min (2.0's gate took it to ~4–6 h) | `oracle/oracle_init.pt`, `oracle/gate/` | offline oracle gate, if on |
| 2 League | terminal-reward PPO against a snapshot population, 1M episodes per generation | ~16 h per generation, then ~2 h of reads (~2.6 h when the head-to-head is confirmed), 3–8 generations | `league/checkpoints/checkpoint_<g>000000.pt` | handoff rule, aux-head readiness, convention bounds, online oracle gate at 200k if on, tripwires |
| 3 Policy iteration | updates (search a chunk, train on the window), then certification and a bidding fine-tune per iteration | an estimated 23 h of search per update's 7,000 games at 8 workers, then its training, four updates per iteration after the first, up to 10 iterations | `pi/iter<k>/bidding/final.pt` | adoption cert per iteration, leaster-hand rule; stops when searched-only gain stalls |
| 4 Final | head-to-head reads against references, release reads, convention battery, exploitability audit | | `final/release.pt` | recorded for operator review |

Tripwires (`gates` in the config) halt for review when the run is a full
stage behind 1.0's curve: the PANEL-A and PANEL-B composite at the bootstrap
end, at generation 2 and at the handoff; the searched-only gain of iteration 1;
and any iteration whose leaster-hand edge is more than 2 SE negative.

The commands below are the ones the orchestrator issues for the 3.0 run,
`202612_recall_v3`, leaving out arguments that match the stage's own defaults.
The orchestrator builds each from the stage's own argument declaration
(`sheepshead/training/program_stages.py`) and spells out every value,
defaults included; `program.log` has the full lines.

### Phase 0: bootstrap

```bash
uv run train-ppo --phase bootstrap --arch perceiver-recall-v3 \
    --run-name 202612_recall_v3/bootstrap --until 400000 \
    --save-interval 50000 --greedy-eval-interval 50000 --greedy-eval-games 200 \
    --num-workers 8 --seed 42
```

Under `bootstrap/checkpoints/`:

- `checkpoint_<episode>.pt`
- `training_progress.csv`: one row per PPO update
- `greedy_health.csv`: one row per greedy probe

The orchestrator then reads the last three checkpoints on both panels
(`program/panel_boot400000.npz`, `panelB_boot400000.npz`) for the
bootstrap-end tripwire.

### Phase 1: oracle pretraining

```bash
uv run python -m sheepshead.training.pretrain_oracle generate \
    --ckpt runs/202612_recall_v3/bootstrap/final.pt --episodes 40000 --workers 8 \
    --gamma 1.0 --seed 42 --out runs/202612_recall_v3/oracle/dataset.pt
uv run python -m sheepshead.training.pretrain_oracle pretrain \
    --dataset runs/202612_recall_v3/oracle/dataset.pt --arch perceiver-recall-v3 \
    --max-epochs 25 --patience 3 --seed 42 \
    --out runs/202612_recall_v3/oracle/oracle_init.pt
```

`oracle.log` has the per-epoch validation MSE.

**The oracle gates** are off in 3.0 (`oracle.control_arch: null`). Naming a
control architecture there turns both on. The offline gate then replaces the
`pretrain` step:

```bash
uv run python -m sheepshead.training.oracle_gate offline \
    --dataset runs/<run>/oracle/dataset.pt --out-dir runs/<run>/oracle/gate \
    --arch <arch> --control-arch <control arch> \
    --seeds 42,43 --dev-max 0.005 --max-epochs 25 --patience 3
```

It fits the run architecture's oracle (`candidate_s<seed>.pt`) and the
control's (`control_s<seed>.pt`) at each seed and compares them row by row
on the test split; `oracle.log` has the table of ΔEV by stratum,
`oracle/gate/gate.json` the verdict. Finished fits are reused if the gate is
interrupted. On a pass `oracle_init.pt` is the seed-42 candidate. On a fail
the run halts and the operator chooses the oracle:

```bash
# continue on the control oracle
uv run python -m sheepshead.training.oracle_gate adopt-control \
    --ckpt runs/<run>/bootstrap/final.pt --control-arch <control arch>
cp runs/<run>/oracle/gate/control_s42.pt runs/<run>/oracle/oracle_init.pt
# or keep the run's own oracle
cp runs/<run>/oracle/gate/candidate_s42.pt runs/<run>/oracle/oracle_init.pt
```

### Phase 2: league

Generation `g` trains to the absolute episode `g × 1,000,000`.

```bash
# generation 1
uv run train-ppo --phase league --arch perceiver-recall-v3 \
    --resume runs/202612_recall_v3/bootstrap/final.pt \
    --run-name 202612_recall_v3/league --league-dir runs/202612_recall_v3/league/league \
    --until 1000000 --save-interval 50000 --snapshot-interval 50000 \
    --greedy-eval-interval 50000 --greedy-eval-games 200 \
    --entropy-play-floor 0.28 --num-workers 8 --seed 42 \
    --seed-checkpoints 'runs/202612_recall_v3/seeds/*.pt' \
    --oracle-init runs/202612_recall_v3/oracle/oracle_init.pt --no-entropy-controller
# generation 2; later ones move --until and --resume on by a generation
uv run train-ppo --phase league --arch perceiver-recall-v3 \
    --resume runs/202612_recall_v3/league/checkpoints/checkpoint_1000000.pt \
    --run-name 202612_recall_v3/league --league-dir runs/202612_recall_v3/league/league \
    --until 2000000 --save-interval 50000 --snapshot-interval 50000 \
    --greedy-eval-interval 50000 --greedy-eval-games 200 \
    --entropy-play-floor 0.28 --num-workers 8 --seed 42
```

- Generation 1 seeds the population with four copies of the bootstrap final
  (`seeds/`), loads the pretrained oracle and uses fixed entropy
  coefficients. From generation 2 the entropy controller takes over
  (`checkpoints/entropy_controller.json`).
- With the oracle gates on, generation 1 also trains the control oracle as a
  shadow critic (`--shadow-*`), on the same minibatches and never read by
  the policy. Each update appends to `checkpoints/shadow_gate.csv`; at
  episode 200,000 the trainer writes the online gate's verdict to
  `checkpoints/shadow_gate.json` and drops the shadow. On a fail it exits 3
  and the run halts: re-run to keep the run's own oracle, or first convert
  `checkpoint_200000.pt` with `oracle_gate adopt-control` to continue on the
  control's.
- Workers run inference on CPU in every phase. `league.worker_device` and
  `league.worker_compile` can move the league's to MPS with a compiled
  encoder; on 2.0's network that measured less than half as fast.
- Each generation ends at a boundary checkpoint, which also joins the
  population as a hall-of-fame anchor.

After each generation the orchestrator records, in `state.json` and
`generations.csv`:

- duplicate-deal head-to-head against the previous boundary;
- the PANEL-A and PANEL-B gauntlets;
- the convention battery and the aux-head reads.

It then logs an `aux readiness gen g: READY` / `NOT READY: ...` line and a
decision line:

```
gen 3: h2h +0.0312±0.0118 improving=True panel +0.0840 panel-B -0.0310 aux_ready=True -> continue (...)
tripwire generation_2: generation-2 composite +0.0974 against floor +0.0350 -> clear
```

The rules behind the decision (`stop_rules.py`) are in the Training Program
notebook, §5.

### Phase 3: policy iteration

An iteration is the unit that is certified, gets a bidding phase and feeds
the stop rule. Inside it run **updates**: search a chunk of games with the
current policy, build the chunk's targets, then train on a window of the
most recent chunks. Iteration 1 is one update from θ_0; each later
iteration is four, each searched by the policy the last one produced. The
last update's policy is the iteration's candidate.

Update `j` of iteration `k` writes everything under
`pi/iter<k>/update<j>/`. For update 2 of iteration 2 (the run's third
update):

```bash
# 1. corpus: 7,000 policy-sampled games at one replicate (seed: base + the run-wide update number)
uv run python -m sheepshead.training.distill_corpus --resume --ckpt <player> \
    --out-dir runs/202612_recall_v3/pi/iter2/update2/corpus --games 7000 --workers 8 \
    --seed 20260905 --iters 256 --iters-schedule t0-lead:1024,t1-lead:512 --replicates 1 \
    --p-base 1.0 --p-max 1.0 --boost-lead 1.0 \
    --search-leasters --search-calls --play-weight-exponent 0.25 --pool-ess-fraction 0.25 --policy-discards \
    --node-telemetry runs/202612_recall_v3/pi/iter2/update2/corpus/nodes.jsonl
# 2. targets: the player's policy tilted by each searched row's Q
uv run python -m sheepshead.training.policy_iteration target \
    --corpus-dir runs/202612_recall_v3/pi/iter2/update2/corpus --ckpt <player> \
    --out-dir runs/202612_recall_v3/pi/iter2/update2 --eta 0.014
# 3. check: the chunk read by its player and the policy before it (gates nothing)
uv run python -m sheepshead.training.update_reads check \
    --targeted runs/202612_recall_v3/pi/iter2/update2/targeted --policy <player> \
    --previous <the previous update's player> --out runs/202612_recall_v3/pi/iter2/update2/check.json
# 4. distill: the whole network on the window, one cosine from 1e-4 to zero
uv run python -m sheepshead.training.policy_iteration distill \
    --corpus-dir runs/202612_recall_v3/pi/iter2/update2/corpus --ckpt <player> \
    --out-dir runs/202612_recall_v3/pi/iter2/update2 --trunk-epochs 20 --head-epochs 0 \
    --lr 1e-4 --lr-schedule cosine --q-weight 1.0 --lambda-ret 10.0 --holdout-frac 0.0 --seed 45 \
    --replay-dirs runs/202612_recall_v3/pi/iter1/update1/targeted:runs/202612_recall_v3/pi/iter2/update1/targeted \
    --exclude-games runs/202612_recall_v3/pi/iter1/update1/holdout_games.json
# 5. sharpness: how far the update moved, and on fixed positions (gates nothing)
uv run python -m sheepshead.training.update_reads sharpness \
    --targeted runs/202612_recall_v3/pi/iter2/update2/targeted \
    --policy-in <player> --policy-out runs/202612_recall_v3/pi/iter2/update2/distill_epoch7.pt \
    --theta0 <theta_0> --fixed runs/202612_recall_v3/pi/iter1/update1/targeted \
    --fixed-games runs/202612_recall_v3/pi/iter1/update1/holdout_games.json \
    --out runs/202612_recall_v3/pi/iter2/update2/sharpness.json
```

After the iteration's last update come the cert and the bidding phase, from
the last update's policy. The bidding phase trains pick and bury only; search
teaches the plays and the partner choice:

```bash
uv run python -m sheepshead.training.policy_iteration cert --ckpt <theta_k> \
    --out-dir runs/202612_recall_v3/pi/iter2 --candidate <last update's policy> \
    --cert-games 1000 --cert-seeds 4 --h2h-deals 8000
uv run train-ppo --phase bidding --arch perceiver-recall-v3 --resume <candidate> \
    --run-name 202612_recall_v3/pi/iter2/bidding --league-dir runs/202612_recall_v3/league/league \
    --until 200000 --save-interval 200000 --snapshot-interval 0 \
    --greedy-eval-interval 50000 --greedy-eval-games 200 --num-workers 8 --seed 44
uv run python -m sheepshead.training.policy_iteration cert --ckpt <candidate> \
    --out-dir runs/202612_recall_v3/pi/iter2/bidding_cert --candidate runs/202612_recall_v3/pi/iter2/bidding/final.pt \
    --cert-games 1000 --cert-seeds 4 --h2h-deals 8000 --no-routed-reads
```

| Step | What it does | Leaves behind |
|---|---|---|
| Corpus | the player plays 7,000 games, sampling its own policy; one search scores the legal cards at every play node, leasters to the end of the hand | `corpus/corpus_<shard>.pt`, `manifest.json`, `nodes.jsonl` |
| Targets | tilts the player's policy by each node's centered search Q at temperature η | `targeted/` |
| Check | the player and the policy before it each read the chunk: score missed against the search's best play, overall and on the called trick, paired, SE clustered by game; per void-follow class (the called trick's two, and its untrumped neighbours), fail-off at temperature 1 against the target and score missed | `check.json` |
| Distill | trains on the window toward the targets, with the expected-Q term | `distill_epoch<e>.pt`, `distill_log.jsonl`, `distill_best.json`; `holdout_games.json` on the first update |
| Sharpness | entropy of the trained policy and its targets, KL to the player overall, on the called trick and on the bidding rows by head; on the fixed positions, entropy and KL to θ_0; per void-follow class, fail-off before and after, on the chunk and the fixed positions, with row counts | `sharpness.json` |
| Cert | convention probes of the candidate and of θ_k, head-to-head and head-routed reads against θ_k, JD reveal reads | `pi/iter<k>/cert.json` |
| Bidding | PPO with the play network frozen, then a cert against the candidate | `pi/iter<k>/bidding/final.pt`, `bidding_cert/cert.json` |

The recipe (`policy_iteration` in the config):

| Field | Default | Meaning |
|---|---|---|
| `update_games` | 7,000 | games searched per update |
| `first_iteration_updates` / `updates_per_iteration` | 1 / 4 | updates in iteration 1 / in each later one |
| `window_games` | 84,000 | the training window: the most recent updates' chunks, whole updates (a multiple of `update_games`) |
| `first_update_passes` | 10 | the first update's passes over its own chunk |
| `passes_per_new_game` | 20 | each later update draws this many passes' worth of its new chunk from the whole window, in full shuffles, the last cut short |
| `first_update_holdout` | 0.1 | held-out share of the first update's games, left out of every later window: the fixed positions of the sharpening read |
| `replicates` | 1 | search replicates per node |
| `lr`, `lr_schedule`, `q_weight` | 1e-4, cosine, 1.0 | the whole network, one cosine to zero per update, the expected-Q term |
| `corpus_seed_base` | 20260902 | update `u`'s corpus seed is this plus `u`, counted across the run from 1 |

- **The window.** An update trains on its chunk and the chunks of the
  updates just before it in run order, every row of them. Their retention
  rows (pick, bury) are re-anchored in memory to the network the
  update starts from, so they hold bidding where the policy is now, after
  any bidding phase, rather than where it was when the chunk was played.
  Stored files and search targets never change. The current chunk keeps its
  stored anchors, which are its player's, the update's starting network.
- **Deals.** Every update's corpus has its own seed. A seed another update
  of the run has, or a corpus on disk made with another seed, halts for
  review.
- **Resume.** Each step records what it is built from in
  `update<j>/<step>.inputs.json` before it first runs: the player's hash and
  the search settings for the corpus, the corpus for the targets, the
  targets, window and arguments for the distill. On a relaunch, recorded
  inputs that differ, or a done step with none recorded, halt for review.
  Nothing is reused or rebuilt from what it was not built from.
  - A corpus resumes from its last flushed shard.
  - A distill cut short starts the update's training again (it is
    deterministic, so only time is lost).
  - The check and the sharpness read are read-only and run again if cut
    short.
- **Pausing.** `--stop-after iter<k>.update<j>.<corpus|targets|distill>`
  pauses inside an iteration, `iter<k>.<cert|bidding>` after its cert or
  bidding phase.
- A failed cert raises `NEEDS REVIEW`; what to do next is the operator's
  call. The bars: non-inferior to θ_k at 2 SE, bidding-route drift, partner
  trump lead at least 96.5%, trick-0 defender trump lead at most 4%, and a
  median play-logit spread no more than 0.3 below θ_k's.
- After the cert the orchestrator reads two tripwires: the leaster-hand edge
  (every iteration) and the searched-only gain (iteration 1).
- θ_{k+1} is the adopted bidding-phase checkpoint. It is also scored on
  PANEL-A and PANEL-B (`program/panel_iter<k>.npz`, `panelB_iter<k>.npz`),
  for the record only.
- `program_status` shows the last updates' check and sharpness lines,
  with a line of void-follow classes under each; `report.md` has a table
  of every update's reads and one of its void follows.

The iteration summary and stop lines in `program.log`:

```
iter 1: compounding gain (searched_only) +0.0036±0.0023; full h2h +0.0029±0.0025; theta_1 = runs/.../bidding/final.pt
policy iteration STOP: <reason>
```

The recipe and its adoption bars are in the CE Teacher notebook, §21.2, as
amended by the Sheepshead 2.0 Plan notebook, §5, and the Blunder Battery
notebook, §12.20.

### Phase 4: final certification

Under `final/`:

- `release.pt`: the adopted checkpoint
- `h2h_vs_<name>.json`: one per entry of `final.references` (1.1, 1.0, the
  v2 release, 30M)
- `exploit/gate_result.json`: the exploitability audit

`report.md` and `program.log` carry the release reads: strength against
`final.release_reference` (clean when the edge is above −2 SE) and the three
convention probes against 1.0's final reads. The third read of the release
criterion, the called-suit over-trump scan, is run by hand; the final phase
prints its command. Nothing is enforced: the release is the operator's call.

`h2h_sampled_vs_<reference>.json` is the same head-to-head with both sides
under the reference's deployed sampling (`final.release_sampling`). It is a
lower bound on the deployed comparison until the sampling temperatures are
re-tuned on the release, and is informational.

Exporting the model is a manual step. To serve it, point the API's
`SHEEPSHEAD_MODEL_PATH` at `release.pt`.

## Starting from an existing checkpoint

`start_phase: "policy_iteration"` runs phases 3 and 4 from an external
checkpoint, drawing the bidding phase's opponents from an existing league
population. The pipeline was validated this way with this config:

```json
{
  "run_name": "rc_validate_v2",
  "arch": "perceiver-shared-v2",
  "start_phase": "policy_iteration",
  "policy_iteration": {
    "theta_0": "runs/policy_iteration_202609/iter29_d8k_t6/distill_epoch10.pt",
    "league_dir": "runs/league_retention_pg/league",
    "bidding_first": true,
    "max_iterations": 1,
    "corpus_seed_base": 20260913
  },
  "final": {"references": {}, "exploit_episodes": 0}
}
```

That run used the 1.0 recipe (committee acting, the advantage model and its
Fay–Herriot blend), which is no longer in the tree: this tree refuses the
config, which names no recipe and so predates 2.0. Check out the tag
`pipeline-1.0` to repeat it as it ran.

With `bidding_first`, θ₀ gets a bidding phase as iteration 0, and iteration
1's corpus comes from the adopted result. The measured results are in the CE
Teacher notebook, §21.

## Running the instruments by hand

```bash
# the adoption battery on any checkpoint pair
uv run python -m sheepshead.training.policy_iteration cert --ckpt <reference.pt> \
    --out-dir <dir> --candidate <candidate.pt> --h2h-deals 8000
# head-routed read: bidding from one checkpoint, play from another
uv run python -m sheepshead.eval.head_routed_h2h --bid-ckpt <a.pt> --play-ckpt <b.pt> --deals-per-mode 8000
# duplicate-deal head-to-head of two league boundaries
uv run python -m sheepshead.eval.league_progress_eval --h2h <gen.pt> <prev.pt>
# the anchored PANEL-A gauntlet / rigorous paired comparison
uv run python -m sheepshead.eval.rigorous_eval --help
# re-run the greedy probes on saved checkpoints
uv run python -m sheepshead.training.reprobe_checkpoints <run>/checkpoints/checkpoint_*.pt \
    --out <run>/checkpoints/greedy_health_recall.csv
```

## Reading the trainer log

Every `train-ppo` phase prints one line per PPO update:

```
Ep 41,594 | picker_avg +1.54 | pick 19% | leaster 6.9% | advσ all/pick/play 0.123/0.154/0.108 | 6.8 eps/s  ev O/L 0.67/0.54 | Hn 0.04/0.11/0.15/0.44
```

| Field | Meaning |
|---|---|
| `picker_avg` | the training agent's mean score over its last 3,000 picked hands |
| `pick`, `leaster` | rates in the training games; not comparable to the greedy probes |
| `advσ` | advantage standard deviations: all, pick, play |
| `ev O/L` | explained variance of the oracle and limited critics |
| `Hn` | normalized entropy of the pick, partner, bury and play heads |

The same numbers land in `checkpoints/training_progress.csv`, along with the
unweighted aux losses (`aux_loss_*`).

Greedy probes go to `checkpoints/greedy_health.csv`. Their aux-head fields:

| Field | Meaning |
|---|---|
| `seen-trump acc` | accuracy over all 14 trumps |
| `seen-trump recall` | accuracy on trumps the seat knows only from memory, overall and per trick `t0-5` |
| `false-seen` | rate of "seen" on trumps the seat has not seen, overall and per trick |
| `secret` | the secret-partner self label |
| `points exact` | known points per seat, exact after rounding, with the MAE |
| `unseen-higher` | accuracy of the unseen-trump-higher head |

Rising recall with flat false-seen is memory; rising false-seen is a head
that says "seen" for everything. These reads gate the league handoff and are
informational elsewhere.

## Methodology

In `notebooks/`:

- [Sheepshead_2.0_Plan_202611.md](../notebooks/Sheepshead_2.0_Plan_202611.md):
  the 2.0 run. The four changes in §1–§4, gates, tripwires and the release
  criterion in §5, the launch runbook in §8.
- [Sheepshead_2.1_Plan_202612.md](../notebooks/Sheepshead_2.1_Plan_202612.md):
  2.1, the policy iteration restarted on rolling updates.
- [Sheepshead_3.0_Plan_202612.md](../notebooks/Sheepshead_3.0_Plan_202612.md):
  the 3.0 run and its suit-symmetric network (§12, §13).
- [Training_Program_Redesign_202609.md](../notebooks/Training_Program_Redesign_202609.md):
  the program. Phases in §4, stop rules and gates in §5, decision log in §0.
- [CE_Teacher_Design_202608.md](../notebooks/CE_Teacher_Design_202608.md):
  policy iteration. Pinned recipe in §20.14, close-out and final recipe in
  §21.
- [Learning_System_Redesign_202607.md](../notebooks/Learning_System_Redesign_202607.md):
  the league trainer's terminal-reward and oracle-critic design.
- [Architecture_Ablation_202607.md](../notebooks/Architecture_Ablation_202607.md)
  and [Blind_Bury_Ablation_202608.md](../notebooks/Blind_Bury_Ablation_202608.md):
  how the architecture was chosen.
- [Evaluation_Harnesses_202607.md](../notebooks/Evaluation_Harnesses_202607.md):
  the duplicate-deal instrument, PANEL-A and the probes.
