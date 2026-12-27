#!/usr/bin/env python3
"""The training program's configuration (Training_Program_Redesign §6;
Sheepshead_2.0_Plan_202611): one dataclass tree that is both what the
orchestrator runs and the pre-registration artifact it writes next to its
state.

Every number here is a decision recorded in the notebooks; the defaults ARE
the pre-registered run: the 2.0 retrain on ``perceiver-recall-v2``, its
policy iteration restarted in 2026-12 on rolling updates as recipe 2.1
(Sheepshead_2.1_Plan_202612; bootstrap, oracle and league are 2.0's,
shared) and continued as 2.2, which searches the called-ace call and
renames the fail suits of every game it trains on (Suit_Bias_202612
section 7). The 1.0 run's own configuration is the
``config.json`` beside its state (``runs/202609_recall_rc/program``); a
config file written before a field existed takes the field's default here,
and the recipe code 1.0 ran that 2.0 dropped (committee acting, the
advantage model and its blend) is gone from the tree: 1.0 is reproduced
from the tag ``pipeline-1.0``, and 2.0's and 2.1's policy iteration from
``pipeline-2.0`` and ``pipeline-2.1``. ``ProgramConfig.smoke_config()``
scales everything to a minutes-long end-to-end check of the same code paths.
"""

from __future__ import annotations

import json
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass

from sheepshead.eval.panels import panel_files
from sheepshead.training.stop_rules import AuxReadinessConfig

# The recipe this tree runs. A config file must name it: the fields of a
# file written for another recipe do not mean here what they meant there
# (1.0's file would otherwise be filled in with this tree's defaults), and
# the code that ran the other recipe is at its tag.
RECIPE = "2.2"
RECIPE_TAGS = {
    "1.0": "pipeline-1.0",
    "2.0": "pipeline-2.0",
    "2.1": "pipeline-2.1",
}


@dataclass
class BootstrapConfig:
    """Phase 0: shaped self-play from scratch (§4.1)."""

    episodes: int = 400_000
    update_interval: int | None = None  # None = BootstrapHyperparams
    save_interval: int = 50_000
    greedy_eval_interval: int = 50_000
    greedy_eval_games: int = 200
    # Health gate (no strength bar, §3.4): the last greedy probe must show
    # the all-PASS attractor escaped.
    max_final_leaster_rate: float = 50.0


@dataclass
class OracleConfig:
    """Phase 1: supervised oracle pretraining (§4.2), and the two gates on
    the run architecture's oracle layout against the control's
    (Sheepshead_2.0_Plan_202611 section 5; training/oracle_gate.py).

    With ``control_arch`` set, pretraining IS the offline gate: both layouts
    are fit at every ``gate_seeds`` seed on the bootstrap dataset, the run
    starts from the first seed's fit of its own layout, and the league
    trains the control's first-seed fit beside it as a shadow critic until
    ``shadow_until``, where the online gate is read. A failed gate halts
    for review. ``control_arch = None`` runs neither gate: one fit of the
    architecture's oracle, as 1.0 did.
    """

    episodes: int = 40_000
    gamma: float = 1.0
    max_epochs: int = 25
    patience: int = 3
    control_arch: str | None = "perceiver-recall-v2-gru-oracle"
    gate_seeds: list[int] = field(default_factory=lambda: [42, 43])
    # Offline: fail only if a gated stratum's seed-mean deficit exceeds this
    # dEV and the candidate is worse in all seed pairings.
    offline_dev_max: float = 0.005
    # Online: the shadow's end episode (0 = no shadow), the trailing window
    # the verdict pools, and the two margins (pre-registered 2026-11-09).
    shadow_until: int = 200_000
    shadow_window: int = 100_000
    shadow_ev_margin: float = 0.01
    shadow_sigma_margin: float = 0.02


@dataclass
class LeagueConfig:
    """Phase 2: terminal-only league PG with the marginal-value handoff
    rule (§4.3, §5.1-§5.3)."""

    generation_episodes: int = 1_000_000
    min_generations: int = 3
    # 1.0 handed off after eight; generations past that are untested as a
    # search prior.
    max_generations: int = 8
    seed_copies: int = 4  # sample_table draws without replacement
    update_interval: int | None = None  # None = LeagueHyperparams
    save_interval: int = 50_000
    snapshot_interval: int = 50_000
    greedy_eval_interval: int = 50_000
    greedy_eval_games: int = 200
    entropy_play_floor: float = 0.28
    # Worker inference device for the league generations, when it should
    # differ from the program-level setting (throughput only; bit-exact vs
    # CPU). None keeps that setting, CPU by default. MPS + torch.compile
    # was 1.36x at 8 workers when league workers searched
    # (Distributed_Inference_202608); they no longer do, each call is one
    # row, and on perceiver-recall-v2 CPU workers measured 17.3 episodes/s
    # against 7.2 (2026-11-29, M1 Max).
    worker_device: str | None = None
    worker_compile: str | None = None
    # Handoff rule: continue while the duplicate h2h gain over the previous
    # generation is >= h2h_min_gain with the CI lower bound above zero. The
    # bar is search's yield over one 15-hour generation, which 1.0's
    # iterations put between +0.002 and +0.013 (2.0 plan log, 12-01); the
    # deals give an SE near 0.0045, enough to resolve it.
    h2h_deals: int = 16_000  # per mode
    h2h_min_gain: float = 0.01
    h2h_ci_z: float = 2.0
    # Absolute yardstick (recorded; the gen-2 review gate reads it).
    panel: list[str] = field(default_factory=lambda: panel_files("PANEL-A"))
    panel_deals: int = 3996
    # PANEL-B (tentative, 09-16): the strong-skill / cross-ecology yardstick,
    # recorded per generation and at the final; no gate reads it. Empty
    # list = not run.
    panel_b: list[str] = field(default_factory=lambda: panel_files("PANEL-B"))
    # Convention battery (guards, not triggers) and the B2 hard bounds.
    convention_probe_games: int = 1000
    convention_probe_seeds: int = 4
    partner_trump_lead_min: float = 50.0
    defender_t0_trump_lead_max: float = 10.0
    # Aux-head readiness (§5.4, 09-18): the handoff's precondition, read
    # off the same battery. Bars from the v2 retention lineage's converged
    # checkpoints (7.7M) re-probed under the 09-16 probe definition.
    aux_bars: AuxReadinessConfig = field(default_factory=AuxReadinessConfig)


@dataclass
class PolicyIterationConfig:
    """Phase 3: search-Q policy iteration to convergence (§4.4; the
    compounding recipe of CE_Teacher_Design §20.14, pinned 2026-09-12, as
    amended for 2.0 in Sheepshead_2.0_Plan_202611 section 5: leasters
    searched, the policy sampled at every corpus node, targets from the
    search labels alone; and in Blunder_Battery_202612 section 12.20 and
    the restart plan of 2026-12-24: one replicate, the expected-Q term,
    and a rolling window of updates).

    An iteration is the unit that is certified, gets a bidding phase and
    feeds the stop rule. Inside it run updates: search a chunk of games
    with the current policy, then train on the window of the most recent
    chunks. Iteration 1 is one update from theta_0; each later iteration is
    ``updates_per_iteration`` updates, each searched by the policy the last
    one produced."""

    # Games searched per update. 7,000 at one replicate costs about what
    # 2,600 cost at three (Blunder_Battery_202612 section 12.20.14).
    update_games: int = 7_000
    first_iteration_updates: int = 1
    updates_per_iteration: int = 4
    # The training window: the most recent updates' chunks, whole updates
    # in run order (a multiple of update_games).
    window_games: int = 84_000
    # Training dose. The first update trains on its own chunk alone for
    # this many passes (C1's ten epochs). Each later update draws
    # passes_per_new_game x update_games episodes' worth from the whole
    # window, in full shuffles, the last cut short. 20, not 10: in the
    # rolling rehearsal (Sheepshead_2.1_Plan_202612 section 6), two
    # updates at 20 from C1 beat two at 10 by 1.08 +- 0.16 score per 100
    # deals, paired over 32,000 deals, with a better called trick (1.44
    # against 1.54 score missed per 100 deals). A full 84,000-game window
    # then draws 140,000 games' worth per update: 1.67 shuffles.
    first_update_passes: int = 10
    passes_per_new_game: int = 20
    # Held-out share of the first update's games, kept out of every later
    # update's training too: the fixed positions of the sharpening read.
    first_update_holdout: float = 0.1
    p_base: float = 1.0
    boost_lead: float = 1.0
    boost_cs: float = 1.5
    p_min: float = 0.05
    p_max: float = 1.0
    # Search leaster play with terminal rollouts (section 4); retention is
    # then the bidding heads only. False was the 1.0 recipe.
    search_leasters: bool = True
    # Search the picker's partner choice, in called-ace and jack-of-diamonds
    # games. PPO and retention left every model choosing the called suit by
    # its name; the search does not (Suit_Bias_202612 section 7). The bidding
    # phase then trains pick and bury only, where search adds nothing or does
    # worse, so no head has two teachers. Turned off, nothing improves the
    # partner choice.
    search_calls: bool = True
    # Train on each saved game under a random naming of the fail suits every
    # time it is drawn, so nothing the network learns can hang on a suit's
    # name (same section).
    rename_suits: bool = True
    iters: int = 256
    # Trick-indexed lead budget (§20.13 add. 29b): t0 leads 1024, t1 leads
    # 512, everything else at ``iters`` (~+22% search time over all-256).
    iters_schedule: str | None = "t0-lead:1024,t1-lead:512"
    # One replicate on 2.7x the games beat three at equal search cost
    # (section 12.20.14).
    replicates: int = 1
    # The search weights its worlds by the plays as well as the bids, each
    # play's probability to this power, and grows its world pool to an
    # effective sample size of this share of the iterations
    # (Blunder_Battery_202612 section 8; about +37% search time).
    play_weight_exponent: float = 0.25
    pool_ess_fraction: float = 0.25
    pool_max_worlds: int = 2048
    # Let the policy choose the picker's bury in the search's worlds instead
    # of a random one (Blunder_Battery_202612 section 9; about +20%).
    policy_discards: bool = True
    # The committee's batched encodes on another device ("mps"). None
    # keeps them on CPU, which measured 13-20% faster on perceiver-recall-v2
    # with history-oracle leaves (2026-11-29, M1 Max; identical nodes).
    routed_encoder: str | None = None
    # Update u's corpus seed is corpus_seed_base + u, u counted across the
    # run from 1 (iteration 1's update keeps 20260903).
    corpus_seed_base: int = 20260902
    # Distill: the whole network at lr, one cosine to zero per update, the
    # expected-Q term at q_weight (section 12.20.6), retention KL x10.
    lr: float = 1e-4
    lr_schedule: str = "cosine"
    q_weight: float = 1.0
    lambda_ret: float = 10.0
    max_iterations: int = 10
    stop_se_multiple: float = 2.0
    stop_flat_iterations: int = 2
    bidding_episodes: int = 200_000
    cert_games: int = 1000
    cert_seeds: int = 4
    cert_h2h_deals: int = 8000
    # Head-routed reads in the cert (§20.14 step 5): the searched-only route
    # is the compounding statistic; the pick-and-bury route is the drift
    # guard.
    routed_reads: bool = True
    # Start the phase from an external theta_0 (validation on an existing
    # lineage) instead of the run's league handoff; the bidding phase then
    # samples opponents from ``league_dir``.
    theta_0: str | None = None
    league_dir: str | None = None
    # With start_phase="policy_iteration": run the bidding phase on theta_0
    # first (it is a certified distill candidate), then iterate from the
    # adopted checkpoint.
    bidding_first: bool = True
    # Smoke-only knobs for the distill stage (None = module defaults).
    buffer_episodes: int | None = None
    batch_segments: int | None = None
    probe_games: int | None = None
    # Tilt temperature of the distillation target in advantage units
    # (policy_iteration --eta), fixed for every iteration: each searched
    # row's target is theta_k's policy tilted by the row's own
    # search Q (label-only since 2026-11-26, Pooling_Ablation_202611).
    # 0.014 matches the label-only step to the 1.0 blend's at its 0.0097.
    # The operator may replace it with an eta tuned per iteration.
    eta: float = 0.014

    # Targeted corpora that stand in for an update's own in later training
    # windows, by "iteration.update": the same games by the same player,
    # labeled again (a recipe that searches decisions the first pass did
    # not). The update's own files stay the record of what it trained on.
    window_substitutes: dict[str, str] = field(default_factory=dict)

    def updates_in(self, k: int) -> int:
        """How many updates iteration ``k`` runs."""
        return self.first_iteration_updates if k == 1 else self.updates_per_iteration

    def update_number(self, k: int, j: int) -> int:
        """Update ``j`` of iteration ``k``, counted across the run from 1."""
        return sum(self.updates_in(i) for i in range(1, k)) + j

    def validate(self) -> None:
        """Refuse settings the program cannot run with (ValueError)."""
        self.window_updates()
        if not 0.0 < self.first_update_holdout < 1.0:
            raise ValueError(
                "policy_iteration.first_update_holdout must be in (0, 1): its "
                "held-out games are the fixed positions every update's "
                "sharpness read uses"
            )

    def window_updates(self) -> int:
        """How many updates' chunks the training window holds, the current
        one included. The window counts whole updates."""
        if (
            self.window_games < self.update_games
            or self.window_games % self.update_games
        ):
            raise ValueError(
                f"policy_iteration.window_games {self.window_games} must be a "
                f"whole number of updates of {self.update_games} games"
            )
        return self.window_games // self.update_games

    def update_passes(self, u: int) -> int:
        """Run-wide update ``u``'s training dose, in passes per new game."""
        return self.first_update_passes if u == 1 else self.passes_per_new_game


@dataclass
class FinalConfig:
    """Phase 4: final certification and audit (§4.5)."""

    # The agents the release is read against on the deployment instrument:
    # 1.1 is the deployed model and the release bar, 1.0 its parent and the
    # reference for the leaster goal, the v2 release the best agent of the
    # earlier pipeline, 30M the long-running anchor. The orchestrator
    # refuses to start while one is missing (a missing file used to be
    # skipped with a log line, six weeks in).
    references: dict[str, str] = field(
        default_factory=lambda: {
            "v1_1": "models/sheepsheadai-1.1-202611.pt",
            "v1_0": "models/sheepsheadai-1.0-202610.pt",
            "v2_release": "models/v2-release.pt",
            "prod_30m": "models/pfsp-swish-30m.pt",
        }
    )
    # The release bar (operator, 2026-11-22): the reference the strength
    # read is taken against, clean when the edge is above -2 SE.
    release_reference: str = "v1_1"
    # The release reference's deployed sampling (models/manifest.json: the
    # per-head temperatures and the logit band 1.1 plays under). The final
    # phase reads the release UNDER THESE SAME SETTINGS against the
    # reference under them: what swapping the weights and changing nothing
    # else would do. The settings were tuned on 1.0's sharper play head, so
    # for a softer head this is a lower bound on the deployed comparison,
    # and its gap to the greedy read is what a temperature sweep on the
    # release has to recover. Informational; empty = not read.
    release_sampling: dict[str, float] = field(
        default_factory=lambda: {
            "pick": 0.5,
            "partner": 0.5,
            "bury": 0.0,
            "play": 0.5,
            "band": 1.0,
        }
    )
    # 1.0's final convention reads (defender trump lead at trick 0, partner
    # trump lead, called-suit lead, %), and the greedy probe's noise on
    # identical weights. A read is clean when it is no more than the
    # tolerance on the wrong side of its reference.
    convention_references: dict[str, float] = field(
        default_factory=lambda: {
            "t0_trump_lead_rate": 0.84,
            "partner_trump_lead_rate": 96.9,
            "called_suit_lead_rate": 93.6,
        }
    )
    convention_tolerance: float = 1.0
    # 8000 deals/mode (SE about 0.006 against 1.1), as in 1.0's final.
    h2h_deals: int = 8000
    exploit_episodes: int = 50_000
    exploit_gate_deals: int = 3000


@dataclass
class GateConfig:
    """Tripwires against 1.0's trajectory (operator, 2026-11-22;
    Sheepshead_2.0_Plan_202611 section 5). Each trips when the run is a
    full stage behind 1.0's curve at that point; a trip halts for operator
    review and is never an automatic kill. Relaunching resumes past a
    tripwire that has already been read.

    The two league floors sit a further 0.02 or so below that stage
    (operator, 2026-11-29): 1.0 gained only 0.038 from generation 2 to its
    handoff, the spread between training seeds is unmeasured, and a
    handoff after three generations would have met 1.0's generation-3
    level 0.004 above the floor.

    ``composite`` is the per-deal mean of the PANEL-A and PANEL-B reads of
    the same three-checkpoint composite (SE about 0.010-0.015 on 3,996
    deals). The floors are 1.0's levels RE-READ on today's panel files on
    2026-11-27 (runs/202609_recall_rc/panel_rereads_202611): the reads
    recorded during 1.0's run named other member paths, which changes the
    seat draws, and read 0.003-0.019 lower on the composite. Recorded
    values, for reference: -0.31, +0.041, +0.075.
    """

    # Bootstrap end: 1.0's 300k composite (1.0's own bootstrap end re-reads
    # -0.230). Where the separate bury head would show.
    bootstrap_composite_min: float = -0.294
    # Generation 2 boundary: 0.021 under 1.0's generation-1 composite
    # (+0.056; its generation 2 re-reads +0.097). The first read with the
    # history oracle as baseline.
    gen2_composite_min: float = 0.035
    # Handoff, before about two weeks of policy iteration: 0.024 under the
    # like-for-like level (+0.094: the operator's +0.075 against 1.0's
    # recorded +0.116, moved by the +0.019 the re-read moved 1.0's handoff,
    # to +0.135).
    handoff_composite_min: float = 0.070
    # Iteration 1 cert: the searched-only route (1.0 read +0.0198 +- 0.0029
    # on plays alone).
    iter1_searched_only_min: float = 0.010
    # Every iteration's cert: halt when the leaster-hand edge against
    # theta_k is more than this many SE negative (the goal is leaster play
    # no worse than 1.0's).
    leaster_edge_se: float = 2.0


@dataclass
class ProgramConfig:
    recipe: str = RECIPE
    run_name: str = "202611_recall_v2"
    arch: str = "perceiver-recall-v2"
    seed: int = 42
    num_workers: int = 8
    worker_device: str | None = None
    worker_compile: str | None = None
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)
    oracle: OracleConfig = field(default_factory=OracleConfig)
    league: LeagueConfig = field(default_factory=LeagueConfig)
    policy_iteration: PolicyIterationConfig = field(
        default_factory=PolicyIterationConfig
    )
    final: FinalConfig = field(default_factory=FinalConfig)
    gates: GateConfig = field(default_factory=GateConfig)
    smoke: bool = False
    # "bootstrap" runs every phase; "policy_iteration" skips to phase 3 from
    # ``policy_iteration.theta_0`` (validation of the final phases on an
    # existing lineage).
    start_phase: str = "bootstrap"
    # Pause the program after a boundary — "bootstrap", "oracle" (after
    # pretraining and the offline gate), an update's "iter<k>.update<j>.corpus",
    # ".targets" or ".distill", or "iter<k>.cert", "iter<k>.bidding" — for operator
    # work on what the run has produced (a look at the gate's fits, an
    # ablation on an iteration's corpus, a recipe change). The state is
    # saved as "paused"; relaunching without the knob resumes at the next
    # stage through the ordinary skips. Not persisted across launches:
    # build_config rebuilds the config.
    stop_after: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "ProgramConfig":
        """A config from its JSON dict. The dict must name this tree's
        recipe and may name only fields that exist; fields it leaves out
        take their defaults."""
        recipe = d.get("recipe", "1.0")
        if recipe != RECIPE:
            tag = RECIPE_TAGS.get(recipe)
            raise ValueError(
                f"this config is for recipe {recipe!r}"
                + ("" if "recipe" in d else " (it names none, so it predates 2.0)")
                + f"; this tree runs {RECIPE!r}"
                + (f". Check out the tag {tag} to run it" if tag else "")
            )
        return _from_dict(cls, d, "")

    @classmethod
    def load(cls, path: str) -> "ProgramConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def smoke_config(cls, run_name: str) -> "ProgramConfig":
        """A minutes-long end-to-end run of every phase."""
        cfg = cls(run_name=run_name, num_workers=2, smoke=True)
        # No PPO update inside the 40-episode bootstrap: a from-scratch
        # policy falls into the all-PASS attractor within a few updates and
        # then plays only leasters, which leaves the search corpus with
        # nothing to search (leaster play is a retention row). The init
        # policy still picks, so the downstream phases see standard games;
        # the update path itself is covered by test_league_smoke.
        cfg.bootstrap = BootstrapConfig(
            episodes=40,
            update_interval=1_000_000,
            save_interval=20,
            greedy_eval_interval=20,
            greedy_eval_games=4,
            max_final_leaster_rate=101.0,  # a 40-episode run never escapes
        )
        # Both gates run: the offline one on a 16-episode dataset, the
        # shadow through generation 1. No PPO update fires in the smoke's
        # league, so the online verdict has nothing to read and is recorded
        # as not evaluated; its arithmetic is covered by test_oracle_gate.
        cfg.oracle = OracleConfig(
            episodes=16, max_epochs=2, patience=1, shadow_until=10, shadow_window=10
        )
        cfg.league = LeagueConfig(
            generation_episodes=20,
            min_generations=2,
            max_generations=3,
            seed_copies=4,
            # No PPO updates in the smoke's league generations either (same
            # attractor reason as the bootstrap); the phase's update path is
            # exercised by test_league_smoke and by the bidding phase below.
            update_interval=1_000_000,
            save_interval=10,
            snapshot_interval=10,
            greedy_eval_interval=10,
            greedy_eval_games=2,
            h2h_deals=3,
            worker_device=None,
            worker_compile=None,
            panel=[],  # the run's own bootstrap seeds
            panel_b=[],
            panel_deals=6,
            convention_probe_games=3,
            convention_probe_seeds=1,
            partner_trump_lead_min=0.0,
            defender_t0_trump_lead_max=100.0,
            aux_bars=AuxReadinessConfig(
                seen_trump_acc_min=0.0,
                seen_trump_false_seen_max=100.0,
                seen_trump_recall_min=0.0,
                unseen_higher_acc_min=0.0,
                points_mae_max=1e9,
                secret_acc_min=0.0,
            ),
        )
        cfg.policy_iteration = PolicyIterationConfig(
            update_games=12,
            updates_per_iteration=2,
            window_games=24,
            first_update_passes=1,
            passes_per_new_game=1,
            first_update_holdout=0.34,
            p_base=1.0,
            boost_lead=1.0,
            p_max=1.0,
            iters=8,
            iters_schedule=None,
            replicates=1,
            routed_reads=False,
            routed_encoder=None,
            max_iterations=2,
            bidding_episodes=20,
            cert_games=3,
            cert_seeds=1,
            cert_h2h_deals=3,
            buffer_episodes=10,
            batch_segments=4,
            probe_games=0,
        )
        cfg.final = FinalConfig(
            references={},
            release_sampling={},
            h2h_deals=3,
            exploit_episodes=20,
            exploit_gate_deals=4,
        )
        cfg.gates = GateConfig(
            bootstrap_composite_min=-10.0,
            gen2_composite_min=-10.0,
            handoff_composite_min=-10.0,
            iter1_searched_only_min=-10.0,
            leaster_edge_se=1e9,
        )
        return cfg


def _from_dict(cls, d: dict, where: str):
    """Rebuild a config tree from its JSON dict (nested dataclasses are
    recognized by their default factories). A key that is no field is an
    error: it is a typo, or a knob this recipe no longer has, and either
    way the run would not be the one the file describes."""
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ValueError(
            f"unknown config field(s) {', '.join(where + k for k in unknown)}"
        )
    kwargs = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        default = f.default_factory() if f.default_factory is not MISSING else None
        if isinstance(v, dict) and default is not None and is_dataclass(default):
            kwargs[f.name] = _from_dict(type(default), v, f"{where}{f.name}.")
        else:
            kwargs[f.name] = v
    return cls(**kwargs)
