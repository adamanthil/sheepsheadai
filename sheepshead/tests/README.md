# Training test suite

Run everything with `uv run pytest sheepshead/tests` (from the main
checkout; inside a worktree run
`PYTHONPATH=. <main>/.venv/bin/python -m pytest sheepshead/tests` so the
shared editable install is not re-pointed). The fast loop is
`-m "not slow"` (about a minute). Mark `slow` any test that takes more
than about 2 s (it plays real episodes, runs real optimizer updates or
spawns worker pools): the test itself, or its whole file when a shared
module fixture is what costs the time.

`conftest.py` marks `core_agent` every test whose file reaches only core
and agent, the layers the app may import, directly or through the
helpers below; nobody writes the marker by hand. CI's
`training-core-agent` job runs `-m core_agent` and gates the deploy; its
`training` job runs `-m "not core_agent"`, the model-building pipeline,
which does not. A test of core or agent code that imports a higher-layer
helper leaves the deploy gate, so keep the helpers such tests need free
of the higher layers.

## Two tiers

- **Portable tests** (everything in this directory) hold on every
  platform. Numerical tests either compare two in-process computations
  (equivalence suites) or assert hand-derived values with `pytest.approx`
  tolerances — never stored float hashes. The architecture goldens here
  are structural only (`fixtures/arch_structure.json`: state_dict keys,
  parameter counts, aux flags).
- **Commit-against-commit bit-exact gate**
  (`sheepshead/devtools/check_goldens.py`): weight-init, forward-output
  and ISMCTS search fingerprints, which depend on the BLAS/LAPACK torch
  links (on macOS the OS's Accelerate framework, so an OS update moves
  them). Never committed; the driver captures them at a baseline commit
  and at the working tree, on the same machine and in the same
  environment, and requires bit identity. CI's `goldens` job runs it
  against the commit before each push; locally it defaults to the
  upstream branch:

      uv run python -m sheepshead.devtools.check_goldens

  A commit that changes outputs on purpose declares it in its message's
  trailer block, naming the affected architectures (`search` for the
  ISMCTS fixture, `all` for everything); only that commit is exempted:

      Changes-Network-Outputs: perceiver-recall (re-init pointer_V)

  The probe states are observed through
  `sheepshead.agent.observation.observation_for`, so legacy architectures
  receive the picker memory exactly as when they were captured.

## Shared helpers (non-test modules)

| Module | Provides |
| --- | --- |
| `seeding.py` | `seed_all` (Python, numpy and torch at once; imports nothing from the package) |
| `ppo_test_helpers.py` | seeded self-play `play_episodes`, `prepare_minibatch_inputs` (the `update()` preprocessing mirror) |
| `model_files.py` | `model_file(key)`: a manifest checkpoint's path; skips when it is not fetched, fails in CI |
| `program_test_helpers.py` | the orchestrator's doubles: `make_program` / `make_gated_program` in a scratch directory, `FakeStages` for an update's steps, `earlier_updates`, `touch` |
| `layering.py` | the package's import layers, read from the source: shared by `test_import_layering.py` and the `core_agent` marker |
| `game_test_utils.py` | `make_game` from fixed hands, `act` / `run_script` by action name, `sole_actor`, `decision_row`, a seeded `play_random_game` |
| `scenario_deals.py` | the hand-verified scenarios' fixed deals and trick scripts, `play_trick`, `scenario_a_after_the_bury` |
| `distill_test_helpers.py` | `fresh_agent` (recall arch), `worker_state` / `generate_game` for the corpus generator, which searches with a deterministic ISMCTS stand-in |
| `ismcts_test_helpers.py` | default `fresh_agent`, oracle-critic `seeded_agent`, `small_config`, `to_first_play_node` / `drive_to_second_bury` deal drivers |
| `suit_renaming_helpers.py` | `rename_card` / `rename_action` under a renaming of the fail suits, for the suit-symmetry tests |

Test modules never import from other test modules; anything two suites
share lives here, under a public name.

## Layout

Each test file sits in the directory of the package whose code it tests,
and its docstring says what it owns:

| Directory | Tests |
| --- | --- |
| `core/` | the game engine, rewards, scripted agent, situations, views |
| `agent/` | architectures, PPO, the observation contract, the oracle critic, deploy sampling |
| `search/` | the ISMCTS teacher, determinizer, seat models, world pool |
| `rl/` | RL building blocks: committee summary, entropy controller, watchdog, telemetry |
| `eval/` | instruments: blunder battery, h2h reads, probes, model artifacts |
| `training/` | trainers, league, distillation, policy iteration, the program |
| `research/` | research tools |
| `devtools/` | developer tools, such as the bit-exact gate's planning |

`test_import_layering.py`, which checks the whole package, and the
shared helpers above stay at the top. The directory is not what marks a
test `core_agent`: a test of agent code that imports a training helper
lives in `agent/` and runs in the `training` job.

## When you change the algorithm, what do you update?

- **A loss term or GAE behavior** — re-derive the affected
  `agent/test_ppo_loss_math` cases by hand; each test pins one term and carries
  its derivation in a comment. A failing hand-derived value after an
  intentional change means the new expected value must be worked out on
  paper, not copied from the test output.
- **A minibatch tensor column / new aux head** — the fan-out is:
  `MinibatchTensors` / `ForwardOutputs` / `FlattenedActionSteps` in
  `ppo.py`, the naive builders and `FLAT_FIELD_SOURCES` in
  `agent/test_ppo_minibatch_equivalence.py`, `store_episode_events` and
  its tests in `agent/test_ppo_event_storage.py`. The naive builders are the
  written spec of the layout — keep them obvious, not clever.
- **Event record fields or label defaults** — `agent/test_ppo_event_storage.py`.
- **An architecture** — rewrite the structural fixture
  (`uv run python -m sheepshead.devtools.capture_arch_goldens --write-structure`);
  registry consistency tests parametrize automatically. If existing
  architectures' outputs change on purpose, add the
  `Changes-Network-Outputs:` trailer (above) to that commit. A new architecture must
  also declare `legacy_picker_memory` honestly: `agent/test_recall_architecture`
  pins what each kind is fed.
- **The observation dict** — `core/test_game_rules` pins the exact key set;
  anything a human at the table cannot see stays out of it (the picker
  memory and the oracle view are separate interfaces).
- **Trainer output files, checkpoint payloads, or per-phase defaults** —
  `training/test_trainer_output_contracts.py` pins the contract on purpose;
  changing it is an interface change for the orchestrator, not a nit.
- **A program decision rule** — `training/test_stop_rules.py` replays recorded
  h2h series; a rule change must be re-derived against those numbers.
- **Reward shaping** — `core/test_training_reward_math.py`.
