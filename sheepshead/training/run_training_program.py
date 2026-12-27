#!/usr/bin/env python3
"""The training program, end to end (Training_Program_Redesign_202609
§4-§6; Sheepshead_2.0_Plan_202611 section 5): one resumable orchestrator
over the five phases, driven by a ``ProgramConfig`` that doubles as the
pre-registration artifact.

  0  bootstrap        train_ppo --phase bootstrap (shaped self-play, 400k),
                      then the bootstrap-end panel tripwire.
  1  oracle           pretrain_oracle generate on the bootstrap, then the
                      offline oracle gate (oracle_gate offline): both
                      layouts fit at every seed; the run starts from the
                      first seed's fit of its own. Without a control
                      architecture, one pretrain_oracle fit.
  2  league           train_ppo --phase league, one generation per
                      invocation, judged by the marginal-value handoff rule
                      (stop_rules.py): duplicate h2h vs the previous
                      generation, fresh-deal confirmation on a miss, one
                      play-target entropy step, then handoff from the last
                      SETTLED boundary. Panel endpoint, convention battery,
                      B2 hard bounds and the tripwires ride along.
                      Generation 1 carries the control oracle as a shadow
                      critic to the online oracle gate.
  3  policy iteration distill_corpus -> policy_iteration all -> cert ->
                      train_ppo --phase bidding -> cert, per iteration,
                      until the certified gain is below 2 SE twice. The
                      iteration-1 tripwire and the leaster-hand rule read
                      each cert.
  4  final            duplicate h2h vs the reference agents, the release
                      reads, the one-time exploitability audit, release.pt.

A failed gate or a tripped tripwire stops the run for operator review
(exit 2). Relaunching is the override: a tripwire or gate already read is
not read again.

Everything is keyed to on-disk artifacts plus an atomic state.json under
runs/<run-name>/program/, so re-invoking with the same config converges to
where it left off. A flock on program/orchestrator.lock, inherited by each
stage subprocess, refuses a relaunch while the previous orchestrator or a
stage it launched is still running. Exit codes: 0 finished, 2 needs
operator review.

Usage:
  uv run python -m sheepshead.training.run_training_program --run-name 202611_recall_v2
  uv run python -m sheepshead.training.run_training_program --smoke --run-name _smoke
  uv run python -m sheepshead.training.run_training_program --config my.json
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import time
from pathlib import Path
from typing import Optional

from sheepshead.eval.league_progress_eval import (
    CONFIRM_SEED,
    PANEL_SEED,
    eval_endpoint,
    h2h_duplicate,
    load_endpoint,
)
from sheepshead.eval.panel_reads import write_panel_reads
from sheepshead.rl.atomic_files import write_json_atomically
from sheepshead.rl.corpus_rows import TARGETED_SUBDIR
from sheepshead.rl.entropy_controller import EntropyTargetController
from sheepshead.training import program_stages as stages
from sheepshead.training.distill_corpus import file_sha16
from sheepshead.training.policy_iteration import CERT_BARS
from sheepshead.training.program_config import ProgramConfig
from sheepshead.training.program_reads import (
    CONVENTION_KEYS,
    composite,
    convention_battery,
    leaster_climb,
    release_review,
)
from sheepshead.training.program_report import report_lines, write_generations_csv
from sheepshead.training.program_run import (
    NeedsReview,
    ProgramRun,
    StopAfter,
    copy_atomically,
    latest_checkpoint_below,
)
from sheepshead.training.program_status import recipe_line
from sheepshead.training.stop_rules import (
    HandoffRuleConfig,
    IterationRuleConfig,
    aux_readiness,
    decide_handoff,
    generation_verdict,
    iteration_stop,
    settled_generation,
)

_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


class Program(ProgramRun):
    def preflight(self) -> None:
        """Refuse to start a run that would fail, or silently skip a read,
        weeks in: every reference and panel file must exist now."""
        cfg = self.cfg
        needed = {
            **{f"reference {k}": v for k, v in cfg.final.references.items()},
            **{f"PANEL-A member {i}": v for i, v in enumerate(cfg.league.panel)},
            **{f"PANEL-B member {i}": v for i, v in enumerate(cfg.league.panel_b)},
        }
        missing = [f"{k} ({v})" for k, v in needed.items() if not os.path.exists(v)]
        if cfg.final.release_reference not in cfg.final.references and (
            cfg.final.references
        ):
            missing.append(
                f"release_reference {cfg.final.release_reference!r} is not a reference"
            )
        try:
            cfg.policy_iteration.validate()
        except ValueError as err:
            raise SystemExit(str(err)) from None
        if missing:
            raise SystemExit(
                "missing before launch: "
                + "; ".join(missing)
                + " (uv run python -m sheepshead.eval.fetch_models)"
            )

    def ensure_bootstrap(self) -> None:
        cfg = self.cfg
        if os.path.exists(self.paths.bootstrap_final):
            self.skip("bootstrap", self.paths.bootstrap_final)
            return
        resume = latest_checkpoint_below(
            self.paths.bootstrap_ckpt_dir, cfg.bootstrap.episodes
        )
        cmd = stages.bootstrap_trainer(cfg, resume)
        self._run("bootstrap", cmd, "bootstrap.log")
        if not os.path.exists(self.paths.bootstrap_final):
            raise NeedsReview("bootstrap finished without final.pt")
        # Health gate only (§3.4): the attractor must have been escaped.
        greedy = os.path.join(
            self.paths.bootstrap_dir, "checkpoints", "greedy_health.csv"
        )
        if os.path.exists(greedy):
            with open(greedy) as f:
                rows = list(csv.DictReader(f))
            if rows:
                last = float(rows[-1]["leaster_rate"])
                self.state.setdefault("bootstrap", {})["final_leaster_rate"] = last
                if last > cfg.bootstrap.max_final_leaster_rate:
                    raise NeedsReview(
                        f"bootstrap ended with greedy leaster rate {last:.1f}% "
                        "(all-PASS attractor not escaped)"
                    )
        self._save_state()

    def bootstrap_tripwire(self) -> None:
        """Panel reads of the bootstrap's last three checkpoints, the
        composite the league generations use, and the bootstrap-end
        tripwire on them (Sheepshead_2.0_Plan_202611 section 5: where the
        separate bury head would show). The files are named as
        research/bootstrap_panel_reads names them."""
        if "bootstrap_end" in self.state.get("tripwires", {}):
            self._tripwire("bootstrap_end", None, 0.0, "")
            return
        cfg = self.cfg
        rec = self.state.setdefault("bootstrap", {})
        episodes, step = cfg.bootstrap.episodes, cfg.bootstrap.save_interval
        ckpts = []
        for back in (2, 1, 0):
            path = os.path.join(
                self.paths.bootstrap_dir,
                "checkpoints",
                f"checkpoint_{episodes - back * step}.pt",
            )
            ckpts.append(path if os.path.exists(path) else self.paths.bootstrap_final)
        for key, members, label, stem in (
            ("panel", cfg.league.panel, "panel", "panel"),
            ("panel_b", cfg.league.panel_b, "panel-B", "panelB"),
        ):
            if key not in rec:
                rec[key] = self._panel_read(
                    ckpts, members, f"{label} bootstrap", f"{stem}_boot{episodes}.npz"
                )
        self._save_state()
        self._tripwire(
            "bootstrap_end",
            composite(rec),
            cfg.gates.bootstrap_composite_min,
            "bootstrap-end composite",
        )

    def ensure_seeds(self) -> str:
        """Materialize the generation-1 population seeds (copies of the
        bootstrap final); called right before generation 1 trains, never
        while merely rendering its command (--dry-run)."""
        os.makedirs(self.paths.seeds_dir, exist_ok=True)
        for i in range(self.cfg.league.seed_copies):
            dst = os.path.join(self.paths.seeds_dir, f"seed_{i}.pt")
            if not os.path.exists(dst):
                copy_atomically(self.paths.bootstrap_final, dst)
        return self.paths.seeds_glob

    # ------------------------------------------------------------------ #
    # Phase 1: oracle pretraining
    # ------------------------------------------------------------------ #
    def ensure_oracle(self) -> None:
        cfg = self.cfg
        if os.path.exists(self.paths.oracle_init):
            self.skip("oracle pretraining", self.paths.oracle_init)
            return
        dataset = self.paths.oracle_dataset
        if not os.path.exists(dataset):
            self._run(
                "oracle generate", stages.oracle_generate(cfg, self.paths), "oracle.log"
            )
        ora = cfg.oracle
        if not ora.control_arch:
            self._run(
                "oracle pretrain", stages.oracle_pretrain(cfg, self.paths), "oracle.log"
            )
            return
        # The offline oracle gate: both layouts at every seed. Its fits are
        # reused on a relaunch, so an interrupted gate resumes.
        gate_json = os.path.join(self.paths.oracle_gate_dir, "gate.json")
        if not os.path.exists(gate_json):
            self._run(
                "oracle offline gate",
                stages.oracle_offline_gate(cfg, self.paths),
                "oracle.log",
            )
        with open(gate_json) as f:
            gate = json.load(f)
        self.state.setdefault("oracle_gates", {})["offline"] = {
            "passed": gate["passed"],
            "failed_strata": gate["failed_strata"],
            "mean_dev": {s: c["mean_dev"] for s, c in gate["strata"].items()},
        }
        self._event(
            "offline oracle gate: "
            + ("PASS" if gate["passed"] else f"FAIL in {gate['failed_strata']}")
            + "; dEV "
            + "  ".join(
                f"{s} {c['mean_dev']:+.4f}"
                for s, c in gate["strata"].items()
                if c["gated"] or s == "leaster"
            ),
            decision=True,
        )
        self._save_state()
        if not gate["passed"]:
            raise NeedsReview(
                f"offline oracle gate FAILED in {gate['failed_strata']} "
                f"({gate_json}). To continue on the control oracle: `"
                + stages.adopt_control_command(
                    self.paths.bootstrap_final, ora.control_arch
                )
                + "` and "
                f"copy {self.paths.gate_fit('control')} to {self.paths.oracle_init}. To keep "
                f"the run's own oracle: copy {self.paths.gate_fit('candidate')} to "
                f"{self.paths.oracle_init}. Then relaunch"
            )
        # The first seed's fit, not the better of the seeds (plan D9).
        copy_atomically(self.paths.gate_fit("candidate"), self.paths.oracle_init)

    def _online_gate(self) -> Optional[dict]:
        path = os.path.join(self.paths.league_ckpt_dir, "shadow_gate.json")
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)

    def _record_online_gate(self) -> None:
        """Record the trainer's online oracle gate once it exists. A gate
        that could not be evaluated is a review outside the smoke run."""
        gates = self.state.setdefault("oracle_gates", {})
        gate = self._online_gate()
        if gate is None or "online" in gates:
            return
        gates["online"] = gate
        if not gate.get("evaluated", True):
            self._event(f"online oracle gate: NOT EVALUATED ({gate.get('why')})")
            self._save_state()
            if not self.cfg.smoke:
                raise NeedsReview(
                    f"online oracle gate could not be evaluated: {gate.get('why')}"
                )
            return
        self._event(
            f"online oracle gate at episode {gate['episode']:,}: "
            + ("PASS" if gate["passed"] else "FAIL")
            + f"; EV {gate['ev_oracle']:.4f} vs shadow {gate['ev_shadow']:.4f}; "
            + "  ".join(
                f"{head} adv SD ratio {cell['ratio']:.3f}"
                for head, cell in gate["heads"].items()
            ),
            decision=True,
        )
        self._save_state()
        if not gate["passed"]:
            # Raised where the fail is first recorded, whoever saw the
            # trainer exit: an orphaned trainer can fail the gate after its
            # orchestrator died, and the relaunch must still halt once.
            ckpt = os.path.join(
                self.paths.league_ckpt_dir, f"checkpoint_{gate['episode']}.pt"
            )
            raise NeedsReview(
                f"online oracle gate FAILED at episode {gate['episode']:,}: "
                + "; ".join(gate["failures"])
                + ". To continue on the control oracle: `"
                + stages.adopt_control_command(ckpt, self.cfg.oracle.control_arch)
                + "`, then relaunch. To keep the run's own oracle: relaunch"
            )

    # ------------------------------------------------------------------ #
    # Phase 2: league
    # ------------------------------------------------------------------ #
    def _gen_record(self, g: int) -> dict:
        return self.state["league"]["generations"].setdefault(str(g), {})

    def _prev_ckpt(self, g: int) -> str:
        return self.paths.bootstrap_final if g == 1 else self.paths.boundary_ckpt(g - 1)

    def ensure_generation_trained(self, g: int) -> None:
        if os.path.exists(self.paths.boundary_ckpt(g)):
            self.skip(f"league gen {g} training", self.paths.boundary_ckpt(g))
            return
        resume = latest_checkpoint_below(
            self.paths.league_ckpt_dir, self.paths.boundary(g)
        ) or self._prev_ckpt(g)
        rec = self._gen_record(g)
        if g == 1:
            self.ensure_seeds()
        # A gate verdict the trainer wrote that no orchestrator has read yet.
        self._record_online_gate()
        t0 = time.time()
        try:
            self._run(
                f"league gen {g}",
                stages.league_trainer(self.cfg, self.paths, g, resume),
                f"league_gen{g}.log",
            )
        except NeedsReview:
            # A trainer that exited on a failed online gate: halt on the
            # gate, with the way on, rather than on the exit code.
            self._record_online_gate()
            raise
        finally:
            rec["train_hours"] = (
                rec.get("train_hours", 0.0) + (time.time() - t0) / 3600.0
            )
        self._record_online_gate()
        if not os.path.exists(self.paths.boundary_ckpt(g)):
            raise NeedsReview(
                f"gen {g} trainer finished without its boundary checkpoint"
            )
        self._save_state()

    def _h2h(self, g: int, seed: int, tag: str) -> dict:
        path = os.path.join(self.program_dir, f"h2h_gen{g}{tag}.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        self.log(
            f"h2h gen {g} vs previous (duplicate, seed {seed}): "
            f"{self.cfg.league.h2h_deals} deals/mode ..."
        )
        res = h2h_duplicate(
            self.paths.boundary_ckpt(g),
            self._prev_ckpt(g),
            n_deals_per_mode=self.cfg.league.h2h_deals,
            seed=seed,
        )
        with open(path, "w") as f:
            json.dump(res, f, indent=2)
        return res

    def _composite_ckpts(self, g: int) -> list[str]:
        out = []
        for back in (2, 1, 0):
            ep = self.paths.boundary(g) - back * self.cfg.league.save_interval
            p = os.path.join(self.paths.league_ckpt_dir, f"checkpoint_{ep}.pt")
            out.append(p if os.path.exists(p) else self.paths.boundary_ckpt(g))
        return out

    def _panel_read(
        self, ckpts: list[str], members: list[str], label: str, npz_name: str
    ) -> Optional[dict]:
        """Anchored-gauntlet endpoint of ``ckpts`` (a 3-checkpoint composite)
        on the ``members`` field; cached in program/<npz_name>, and listed
        in program/panel_reads.csv with the run's other panel reads."""
        cfg = self.cfg.league
        missing = [p for p in members if not os.path.exists(p)]
        if len(members) < 4 or missing:
            self.log(f"{label} skipped: {len(members)} members, missing {missing}")
            return None
        npz = Path(self.program_dir) / npz_name
        if npz.exists():
            e = load_endpoint(npz)
        else:
            self.log(f"{label}: {cfg.panel_deals} deals ...")
            e = eval_endpoint(
                ckpts,
                n_deals=cfg.panel_deals,
                seed=PANEL_SEED,
                panel_paths=tuple(members),
                out_npz=npz,
            )
        write_panel_reads(Path(self.program_dir))
        return {
            "mean": e.score.mean,
            "lo": e.score.lo,
            "hi": e.score.hi,
            "se": e.score.se,
            "modes": e.mode_means,
            "trump_lead": e.trump_lead,
        }

    def _panel(self, g: int) -> Optional[dict]:
        """PANEL-A (the pre-registered yardstick; the gen-2 gate reads it).
        Without a configured panel the run's own bootstrap seeds serve."""
        cfg = self.cfg.league
        panel = cfg.panel or sorted(
            glob.glob(os.path.join(self.paths.seeds_dir, "*.pt"))
        )
        return self._panel_read(
            self._composite_ckpts(g), panel, f"panel gen {g}", f"panel_gen{g}.npz"
        )

    def _panel_b(self, g: int) -> Optional[dict]:
        """PANEL-B (tentative): strong-skill / cross-ecology field, recorded
        only — no gate reads it. Not run when the list is empty."""
        if not self.cfg.league.panel_b:
            return None
        return self._panel_read(
            self._composite_ckpts(g),
            self.cfg.league.panel_b,
            f"panel-B gen {g}",
            f"panelB_gen{g}.npz",
        )

    def _conventions(self, ckpt: str, label: str) -> dict:
        """The convention battery of ``ckpt``, cached in
        program/conventions_<label>.json."""
        path = os.path.join(self.program_dir, f"conventions_{label}.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        cfg = self.cfg.league
        out = convention_battery(
            ckpt, cfg.convention_probe_games, cfg.convention_probe_seeds
        )
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        self.log(
            f"conventions {label}: "
            + "  ".join(f"{k} {out[k]:.1f}" for k in CONVENTION_KEYS)
        )
        return out

    def _health(self, g: int) -> None:
        """Leaster-trend halt on the generation's progress rows (the
        PASS-collapse attractor); greedy-gate streaks are warnings."""
        progress = os.path.join(self.paths.league_ckpt_dir, "training_progress.csv")
        if not os.path.exists(progress):
            return
        climb = leaster_climb(
            progress, self.paths.boundary(g - 1), self.paths.boundary(g)
        )
        if climb:
            self._halt_once(
                f"gen{g}_leaster_climb",
                f"gen {g}: leaster rate climbing toward PASS-collapse "
                f"({climb[0]:.2f} -> {climb[1]:.2f})",
            )

    def judge_generation(self, g: int) -> str:
        """Evaluate generation g and return the handoff action."""
        cfg = self.cfg.league
        rule = HandoffRuleConfig(
            min_gain=cfg.h2h_min_gain,
            ci_z=cfg.h2h_ci_z,
            min_generations=cfg.min_generations,
            max_generations=cfg.max_generations,
        )
        rec = self._gen_record(g)
        if "decision" in rec:
            self.skip(f"gen {g} evaluation", f"decision {rec['decision']['action']}")
            return rec["decision"]["action"]
        self._health(g)
        primary = self._h2h(g, PANEL_SEED, "")
        verdict = generation_verdict(g, primary["edge"], primary["se"], rule)
        confirm = None
        if verdict.needs_confirmation:
            confirm = self._h2h(g, CONFIRM_SEED, "_confirm")
            verdict = generation_verdict(
                g,
                primary["edge"],
                primary["se"],
                rule,
                (confirm["edge"], confirm["se"]),
            )
        rec["h2h"] = primary
        rec["h2h_confirm"] = confirm
        rec["improving"] = verdict.improving
        rec["panel"] = self._panel(g)
        rec["panel_b"] = self._panel_b(g)
        rec["conventions"] = self._conventions(self.paths.boundary_ckpt(g), f"gen{g}")
        conv = rec["conventions"]
        if conv["partner_trump_lead_rate"] < cfg.partner_trump_lead_min:
            self._halt_once(
                f"gen{g}_partner_trump_lead",
                f"gen {g}: partner trump lead {conv['partner_trump_lead_rate']:.1f}% "
                f"below the B2 bound {cfg.partner_trump_lead_min}",
            )
        if conv["t0_trump_lead_rate"] > cfg.defender_t0_trump_lead_max:
            self._halt_once(
                f"gen{g}_defender_t0_trump_lead",
                f"gen {g}: defender t0 trump lead {conv['t0_trump_lead_rate']:.1f}% "
                f"above the B2 bound {cfg.defender_t0_trump_lead_max}",
            )
        if g == 2:
            self._save_state()
            self._tripwire(
                "generation_2",
                composite(rec),
                self.cfg.gates.gen2_composite_min,
                "generation-2 composite",
            )
        ready, failures = aux_readiness(conv, cfg.aux_bars)
        rec["aux_ready"] = ready
        rec["aux_failures"] = failures
        self.log(
            f"aux readiness gen {g}: "
            + ("READY" if ready else "NOT READY: " + "; ".join(failures))
        )
        history = [
            bool(self.state["league"]["generations"][str(h)]["improving"])
            for h in range(1, g + 1)
        ]
        # The handoff takes the settled generation's checkpoint, which is
        # g - 1 right after the entropy step: its aux heads are the ones
        # that must be ready, not g's.
        step = self.state["league"]["step_generation"]
        settled = settled_generation(g, step)
        if settled != g:
            settled_rec = self._gen_record(settled)
            ready = bool(settled_rec.get("aux_ready"))
            failures = [
                f"gen {settled} (the settled boundary): {f}"
                for f in settled_rec.get("aux_failures", [])
            ]
        decision = decide_handoff(history, g, step, rule, aux_ready=ready)
        rec["decision"] = {"action": decision.action, "reason": decision.reason}
        self._event(
            decision=True,
            msg=f"gen {g}: h2h {primary['edge']:+.4f}±{primary['se']:.4f}"
            + (
                f" (confirm {confirm['edge']:+.4f}±{confirm['se']:.4f})"
                if confirm
                else ""
            )
            + f" improving={verdict.improving}"
            + (f" panel {rec['panel']['mean']:+.4f}" if rec["panel"] else "")
            + (
                f" panel-B {panel_b['mean']:+.4f}"
                if (panel_b := rec.get("panel_b"))
                else ""
            )
            + f" aux_ready={ready}"
            + f" -> {decision.action} ({decision.reason})",
        )
        if decision.action == "entropy_step":
            self._entropy_step(g)
        self._write_generations_csv()
        if decision.action == "review":
            self._save_state()
            raise NeedsReview(
                f"gen {g}: {decision.reason}: {'; '.join(failures)}; relaunch "
                "to hand off regardless"
            )
        return decision.action

    def _entropy_step(self, g: int) -> None:
        path = os.path.join(self.paths.league_ckpt_dir, "entropy_controller.json")
        if not os.path.exists(path):
            raise NeedsReview(
                f"gen {g}: entropy step requested but no controller sidecar"
            )
        ctrl = EntropyTargetController.load(path)
        moved = ctrl.step_targets()
        ctrl.save(path)
        self.state["league"]["step_generation"] = g
        self._event(
            f"gen {g}: play-target step "
            + (
                ", ".join(f"{h} {o:.3f}->{n:.3f}" for h, (o, n) in moved.items())
                if moved
                else "(targets not yet initialized; nothing to step)"
            )
        )

    def _write_generations_csv(self) -> None:
        write_generations_csv(
            os.path.join(self.program_dir, "generations.csv"),
            self.state["league"]["generations"],
            self.paths.boundary,
        )

    def run_league(self) -> str:
        """Generations until handoff; returns theta_0 (the handoff checkpoint)."""
        league = self.state["league"]
        if league.get("handoff"):
            return league["handoff"]["checkpoint"]
        g = 1
        while True:
            self.section(
                f"league generation {g}: train to episode {self.paths.boundary(g):,}"
            )
            self.ensure_generation_trained(g)
            action = self.judge_generation(g)
            if action == "review":
                # Only a relaunch gets here (the review itself halts): the
                # operator has looked and hands off at the cap regardless.
                self._event(
                    f"gen {g}: handing off with the aux heads not ready, on "
                    "the operator's relaunch",
                    decision=True,
                )
                action = "handoff"
            if action == "handoff":
                settled = settled_generation(g, league["step_generation"])
                ckpt = self.paths.boundary_ckpt(settled)
                league["handoff"] = {"generation": settled, "checkpoint": ckpt}
                self._event(
                    f"HANDOFF after gen {g}: theta_0 = gen {settled} ({ckpt})",
                    decision=True,
                )
                self._warn_of_cert_bars(settled)
                self._save_state()
                self._tripwire(
                    "handoff",
                    composite(self._gen_record(settled)),
                    self.cfg.gates.handoff_composite_min,
                    f"handoff (generation {settled}) composite",
                )
                return ckpt
            g += 1

    def _warn_of_cert_bars(self, settled: int) -> None:
        """Say so now when theta_0 itself reads outside a convention bar
        every cert holds its candidate to: the first cert comes after a
        two-day corpus, and a student rarely reads better than its
        teacher's starting point by much."""
        conv = self._gen_record(settled).get("conventions") or {}
        partner = conv.get("partner_trump_lead_rate")
        t0 = conv.get("t0_trump_lead_rate")
        outside = []
        if partner is not None and partner < CERT_BARS["partner_trump_lead_min"]:
            outside.append(
                f"partner trump lead {partner:.1f}% under the cert's "
                f"{CERT_BARS['partner_trump_lead_min']}%"
            )
        if t0 is not None and t0 > CERT_BARS["t0_trump_lead_max"]:
            outside.append(
                f"trick-0 defender trump lead {t0:.1f}% over the cert's "
                f"{CERT_BARS['t0_trump_lead_max']}%"
            )
        if outside:
            self._event(
                f"WARNING: theta_0 (gen {settled}) reads outside the cert bars: "
                + "; ".join(outside)
                + ". Iteration 1's candidate must clear them",
                decision=True,
            )

    # ------------------------------------------------------------------ #
    # Phase 3: policy iteration
    # ------------------------------------------------------------------ #
    def run_update(self, k: int, j: int, policy: str, rec: dict) -> str:
        """Update ``j`` of iteration ``k`` from ``policy``: search a chunk of
        games with it, build the chunk's targets, then train. Returns the
        trained policy, the next update's player."""
        pi = self.cfg.policy_iteration
        u = pi.update_number(k, j)
        up_dir = self.paths.update_dir(k, j)
        corpus_dir = os.path.join(up_dir, "corpus")
        os.makedirs(up_dir, exist_ok=True)
        seed = pi.corpus_seed_base + u
        self._check_corpus_seed(k, j, seed, corpus_dir)
        urec = rec.setdefault("updates", {}).setdefault(str(j), {})
        urec.update(u=u, seed=seed, policy_in=policy)
        name = f"iter {k} update {j}"
        log_name = f"pi_iter{k}.log"
        policy_sha = file_sha16(policy)
        self._check_numbering()
        # An update that finished every step keeps the settings it ran with;
        # one still in progress must match the config throughout.
        finished = all(
            os.path.exists(os.path.join(up_dir, done))
            for done in (
                os.path.join("corpus", "manifest.json"),
                os.path.join(TARGETED_SUBDIR, "manifest.json"),
                "check.json",
                "distill_best.json",
                "sharpness.json",
            )
        )

        # Each step records what it is built from before it runs: the data
        # (hashes) must always match; its settings must match unless the
        # update finished, when a change is logged and the update kept.
        manifest = os.path.join(corpus_dir, "manifest.json")
        search = self._search_settings()
        done, search_ran = self._step_done(
            name,
            up_dir,
            "corpus",
            {"policy": policy_sha, "seed": seed},
            search,
            manifest,
            finished,
            partial_ok=True,
        )
        if done and self._corpus_incomplete(corpus_dir, pi.update_games):
            done = False
        if os.path.exists(manifest):
            self._check_corpus_manifest(name, manifest, policy_sha, search_ran)
        if done:
            self.skip(f"{name} corpus", manifest)
        else:
            self._run(
                f"{name} corpus",
                stages.corpus(self.cfg, u, policy, corpus_dir),
                log_name,
            )
            self._check_corpus_manifest(name, manifest, policy_sha, search)
        self._check_stop(k, f"update{j}.corpus")

        targeted = os.path.join(up_dir, TARGETED_SUBDIR, "manifest.json")
        target_data = {"policy": policy_sha, "corpus": file_sha16(manifest)}
        if self._step_done(
            name, up_dir, "targets", target_data, {"eta": pi.eta}, targeted, finished
        )[0]:
            self.skip(f"{name} targets", targeted)
        else:
            self._run(
                f"{name} targets",
                stages.targets(self.cfg, policy, corpus_dir, up_dir),
                log_name,
            )
        self._check_stop(k, f"update{j}.targets")

        check_path = os.path.join(up_dir, "check.json")
        targeted_dir = os.path.join(up_dir, TARGETED_SUBDIR)
        previous = self._previous_player(k, j)
        check_inputs = {
            "policy": policy_sha,
            "previous": file_sha16(previous) if previous else None,
            "targets": file_sha16(targeted),
        }
        if self._step_done(
            name, up_dir, "check", check_inputs, {}, check_path, finished
        )[0]:
            self.skip(f"{name} check", check_path)
        else:
            self._run(
                f"{name} check",
                stages.update_check(targeted_dir, policy, previous, check_path),
                log_name,
            )
        with open(check_path) as f:
            urec["check"] = _check_summary(json.load(f))

        best_path = os.path.join(up_dir, "distill_best.json")
        window = self._window(k, j)
        now = window.replay
        # The data hashes are of the window the distill recorded (its files
        # must not have changed); its settings hold the window too, so a
        # finished update keeps the one it trained on when window_games
        # changes, and one still in progress must have the config's.
        recorded = self._recorded_settings(up_dir, "distill")
        ran = recorded if recorded and "window" in recorded else None
        window_dirs = ran["window"] if ran else now
        exclude = ran["exclude"] if ran else window.exclude
        for d in window_dirs:
            if not os.path.exists(os.path.join(d, "manifest.json")):
                raise NeedsReview(f"{name}: its window's {d} has no targets")
        distill_cmd = stages.distill(self.cfg, u, policy, corpus_dir, up_dir, window)
        distill_data = {
            "policy": policy_sha,
            "targets": file_sha16(targeted),
            "window": [
                file_sha16(os.path.join(d, "manifest.json")) for d in window_dirs
            ],
            "exclude": [file_sha16(path) for path in exclude],
        }
        distill_settings = _flag_settings(distill_cmd[3:]) | {
            "window": now,
            "exclude": window.exclude,
        }
        if self._step_done(
            name,
            up_dir,
            "distill",
            distill_data,
            distill_settings,
            best_path,
            finished,
        )[0]:
            self.skip(f"{name} distill", best_path)
        else:
            # A training cut short restarts from the update's start; the run
            # is deterministic, so only time is lost.
            for stale in glob.glob(os.path.join(up_dir, "distill_epoch*.pt")) + [
                os.path.join(up_dir, "distill_log.jsonl"),
                os.path.join(up_dir, "holdout_games.json"),
            ]:
                if os.path.exists(stale):
                    os.remove(stale)
            self._run(f"{name} distill", distill_cmd, log_name)
        with open(best_path) as f:
            urec["policy_out"] = json.load(f)["checkpoint"]
        self._save_state()
        self._check_stop(k, f"update{j}.distill")

        sharp_path = os.path.join(up_dir, "sharpness.json")
        # theta_0 is the first update's player.
        theta0 = policy if (k, j) == (1, 1) else self._player(1, 1)
        first = self.paths.update_dir(1, 1)
        fixed = os.path.join(first, TARGETED_SUBDIR)
        fixed_games = os.path.join(first, "holdout_games.json")
        sharp_inputs = {
            "policy_in": policy_sha,
            "policy_out": file_sha16(urec["policy_out"]),
            "theta0": file_sha16(theta0),
            "targets": file_sha16(targeted),
            "fixed": file_sha16(os.path.join(fixed, "manifest.json")),
            "fixed_games": file_sha16(fixed_games),
        }
        if self._step_done(
            name, up_dir, "sharpness", sharp_inputs, {}, sharp_path, finished
        )[0]:
            self.skip(f"{name} sharpness", sharp_path)
        else:
            self._run(
                f"{name} sharpness",
                stages.update_sharpness(
                    targeted_dir,
                    policy,
                    urec["policy_out"],
                    theta0,
                    fixed,
                    fixed_games,
                    sharp_path,
                ),
                log_name,
            )
        with open(sharp_path) as f:
            urec["sharpness"] = _sharpness_summary(json.load(f))
        self.state["policy_iteration"].setdefault("numbering", self._numbering())
        self._save_state()
        return urec["policy_out"]

    def _numbering(self) -> dict:
        """The config fields that number updates and seed their corpora."""
        pi = self.cfg.policy_iteration
        return {key: getattr(pi, key) for key in NUMBERING}

    def _check_numbering(self) -> None:
        """Refuse a config that would renumber the updates already done."""
        ran = self.state["policy_iteration"].get("numbering")
        if ran is None:
            return
        now = self._numbering()
        changed = [key for key in NUMBERING if ran.get(key) != now[key]]
        if changed:
            raise NeedsReview(
                "policy_iteration "
                + ", ".join(
                    f"{key} {ran.get(key)!r} -> {now[key]!r}" for key in changed
                )
                + ": finished updates were numbered and seeded with the old "
                "value; restore it to resume this run"
            )

    def _previous_player(self, k: int, j: int) -> str | None:
        """The policy that played the chunk before update (k, j)'s, in run
        order; None for the run's first update."""
        pi = self.cfg.policy_iteration
        if (k, j) == (1, 1):
            return None
        kk, jj = (k, j - 1) if j > 1 else (k - 1, pi.updates_in(k - 1))
        return self._player(kk, jj)

    def _player(self, k: int, j: int) -> str:
        """The policy that played update (k, j)'s chunk, from the state."""
        rec = self.state["policy_iteration"]["iterations"].get(str(k), {})
        player = rec.get("updates", {}).get(str(j), {}).get("policy_in")
        if not player:
            raise NeedsReview(f"the state records no player for iter {k} update {j}")
        return player

    def _search_settings(self) -> dict:
        """The config's settings that shape a corpus's rows."""
        pi = self.cfg.policy_iteration
        return {key: getattr(pi, key) for key in SEARCH_SETTINGS}

    def _check_corpus_manifest(
        self, name: str, manifest: str, policy_sha: str, search: dict
    ) -> None:
        """A corpus on disk was searched by this update's player with
        ``search``'s settings: its manifest names the player's hash and
        them."""
        with open(manifest) as f:
            made = json.load(f)
        problems = []
        if made.get("ckpt_sha256_16") != policy_sha:
            problems.append(
                f"player {made.get('ckpt_sha256_16')} is not this update's {policy_sha}"
            )
        config = made.get("config", {})
        for key, want in search.items():
            if config.get(key) != want:
                problems.append(f"{key} {config.get(key)!r}, config {want!r}")
        if problems:
            raise NeedsReview(f"{name}: {manifest}: " + "; ".join(problems))

    def _recorded_settings(self, up_dir: str, step: str) -> dict | None:
        """The settings ``step`` of the update in ``up_dir`` recorded."""
        path = os.path.join(up_dir, f"{step}.inputs.json")
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)["settings"]

    def _step_done(
        self,
        name: str,
        up_dir: str,
        step: str,
        data: dict,
        settings: dict,
        done_path: str,
        finished: bool,
        partial_ok: bool = False,
    ) -> tuple[bool, dict]:
        """Whether an update's ``step`` is done, and the settings it was
        built with. Its inputs are recorded (atomically) before it first
        runs, as ``data`` (hashes of what it reads) and ``settings``.

        Recorded data that differs, or a done step with nothing recorded,
        halts for review: a step is never reused or rebuilt from what it
        was not built from. Recorded settings that differ halt too while
        the update is in progress; once it has finished every step it keeps
        the settings it ran with, and each difference is logged.
        ``partial_ok``: the step resumes its own partial output (the
        corpus), so an unrecorded partial output is a review too."""
        path = os.path.join(up_dir, f"{step}.inputs.json")
        recorded = None
        if os.path.exists(path):
            with open(path) as f:
                recorded = json.load(f)
        if recorded is not None:
            if recorded["data"] != data:
                changed = sorted(
                    key
                    for key in data.keys() | recorded["data"].keys()
                    if data.get(key) != recorded["data"].get(key)
                )
                raise NeedsReview(
                    f"{up_dir}: {step} was built from other inputs "
                    f"({', '.join(changed)} differ from {path})"
                )
            ran = recorded["settings"]
            changed = sorted(
                key
                for key in settings.keys() | ran.keys()
                if settings.get(key) != ran.get(key)
            )
            if changed and not finished:
                raise NeedsReview(
                    f"{up_dir}: {step} was started with other settings "
                    + "; ".join(
                        f"{key} {ran.get(key)!r}, config now {settings.get(key)!r}"
                        for key in changed
                    )
                    + " (an update keeps its settings until it finishes)"
                )
            for key in changed:
                was, now = ran.get(key), settings.get(key)
                if isinstance(was, list) and isinstance(now, list):
                    was, now = f"{len(was)} entries", f"{len(now)}"
                else:
                    was, now = repr(was), repr(now)
                self.log(f"{name} {step} ran with {key} {was}; config now {now}")
        if os.path.exists(done_path):
            if recorded is None:
                raise NeedsReview(f"{done_path} exists with no record of its inputs")
            return True, recorded["settings"]
        if recorded is None:
            parent = os.path.dirname(done_path)
            if partial_ok and os.path.isdir(parent) and os.listdir(parent):
                raise NeedsReview(
                    f"{parent} holds a partial {step} with no record of its inputs"
                )
            write_json_atomically(path, {"data": data, "settings": settings})
            return False, settings
        return False, recorded["settings"]

    def _window(self, k: int, j: int) -> stages.Window:
        """Update (k, j)'s window before its own chunk: the updates just
        before it in run order, whole updates, up to window_updates in all.
        The first update's held-out games stay out of all of them."""
        pi = self.cfg.policy_iteration
        order = [
            (kk, jj)
            for kk in range(1, k + 1)
            for jj in range(1, pi.updates_in(kk) + 1)
            if (kk, jj) < (k, j)
        ]
        earlier = order[max(0, len(order) - (pi.window_updates() - 1)) :]
        held = os.path.join(self.paths.update_dir(1, 1), "holdout_games.json")
        return stages.Window(
            replay=[self._window_chunk(kk, jj) for kk, jj in earlier],
            exclude=[held] if (1, 1) in earlier and os.path.exists(held) else [],
        )

    def _window_chunk(self, k: int, j: int) -> str:
        """The targeted corpus later windows train on for update (k, j): its
        own, or the one ``window_substitutes`` names, which must hold the
        same games by the same player."""
        own = os.path.join(self.paths.update_dir(k, j), TARGETED_SUBDIR)
        named = self.cfg.policy_iteration.window_substitutes.get(f"{k}.{j}")
        if named is None:
            return own
        made = []
        for chunk in (own, named):
            manifest = os.path.join(chunk, "manifest.json")
            if not os.path.exists(manifest):
                raise NeedsReview(f"iter {k} update {j}: {chunk} has no targets")
            with open(manifest) as f:
                m = json.load(f)
            made.append(
                {
                    "player": m.get("ckpt_sha256_16"),
                    "seed": m.get("config", {}).get("seed"),
                    "games": m.get("kept_games"),
                }
            )
        if made[0] != made[1]:
            raise NeedsReview(
                f"iter {k} update {j}: the window substitute {named} holds "
                f"{made[1]}, not the update's {made[0]}"
            )
        return named

    def _check_corpus_seed(self, k: int, j: int, seed: int, corpus_dir: str) -> None:
        """Every update deals games of its own: refuse ``seed`` when another
        update of the run has it, or when a corpus already on disk for this
        update was made with another seed."""
        for kk, irec in self.state["policy_iteration"]["iterations"].items():
            for jj, urec in irec.get("updates", {}).items():
                if urec.get("seed") == seed and (int(kk), int(jj)) != (k, j):
                    raise NeedsReview(
                        f"iter {k} update {j}: corpus seed {seed} is already "
                        f"iter {kk} update {jj}'s"
                    )
        manifest = os.path.join(corpus_dir, "manifest.json")
        if os.path.exists(manifest):
            with open(manifest) as f:
                made = json.load(f).get("config", {}).get("seed")
            if made != seed:
                raise NeedsReview(
                    f"iter {k} update {j}: {manifest} was made with seed {made}, "
                    f"not this update's {seed}"
                )

    def run_iteration(self, k: int, theta_k: str) -> tuple[str, dict]:
        """One iteration from theta_k: its updates, then the cert of the last
        update's policy against theta_k and the bidding phase; returns
        (theta_{k+1}, record)."""
        pi = self.cfg.policy_iteration
        it_dir = self.paths.iter_dir(k)
        os.makedirs(it_dir, exist_ok=True)
        rec = self.state["policy_iteration"]["iterations"].setdefault(str(k), {})
        rec["theta_k"] = theta_k
        self.section(f"policy iteration {k}: theta_{k - 1} = {theta_k}")
        policy = theta_k
        for j in range(1, pi.updates_in(k) + 1):
            policy = self.run_update(k, j, policy, rec)
        candidate = policy
        cert_path = os.path.join(it_dir, "cert.json")
        if os.path.exists(cert_path):
            self.skip(f"iter {k} cert", cert_path)
        else:
            self._run(
                f"iter {k} cert",
                stages.cert(
                    self.cfg, theta_k, it_dir, candidate=candidate, routed=True
                ),
                f"pi_iter{k}.log",
            )
        with open(cert_path) as f:
            cert = json.load(f)
        rec["cert"] = {
            k2: cert[k2]
            for k2 in (
                "candidate",
                "passed",
                "failures",
                "h2h",
                "probe_means",
                "compounding",
            )
        }
        rec["cert"]["routed"] = {
            name: {k3: v[k3] for k3 in ("edge", "se") if k3 in v}
            for name, v in cert.get("routed", {}).items()
        }
        if not cert["passed"]:
            self._save_state()
            raise NeedsReview(
                f"iteration {k} cert FAILED: {'; '.join(cert['failures'])} "
                "(WiSE-FT walk-back is an operator decision)"
            )
        self._save_state()
        # The leaster rule (operator, 2026-11-22): leaster play must not
        # fall behind theta_k; and at iteration 1, the searched-only tripwire.
        leaster = cert["h2h"].get("leaster") or {}
        if leaster.get("n") and leaster.get("se"):
            self._tripwire(
                f"iter{k}_leaster",
                leaster["edge"] / leaster["se"],
                -self.cfg.gates.leaster_edge_se,
                f"iteration-{k} leaster-hand edge {leaster['edge']:+.4f} +- "
                f"{leaster['se']:.4f}, in SE",
                why=f"more than {self.cfg.gates.leaster_edge_se:g} SE negative",
            )
        # An iteration certified under recipe 2.1 read the play-only route,
        # which was all its search taught.
        if k == 1 and "iter1_play_only" not in self.state.get("tripwires", {}):
            searched = cert.get("routed", {}).get("searched_only")
            self._tripwire(
                "iter1_searched_only",
                searched["edge"] if searched else None,
                self.cfg.gates.iter1_searched_only_min,
                "iteration-1 gain from searched decisions",
            )
        self._check_stop(k, "cert")
        theta_next = self.run_bidding_phase(k, candidate, it_dir, rec)
        self._save_state()
        self._check_stop(k, "bidding")
        rec["theta_next"] = theta_next
        self._save_state()
        return theta_next, rec

    def run_bidding_phase(self, k: int, candidate: str, it_dir: str, rec: dict) -> str:
        """Bidding-only PG phase (play heads pinned, oracle critic on) from
        ``candidate`` against the league population; adopted if not
        significantly worse than the candidate on the same battery.
        Returns the checkpoint to carry forward."""
        pi = self.cfg.policy_iteration
        bidding_dir = os.path.join(it_dir, "bidding")
        bidding_final = os.path.join(bidding_dir, "final.pt")
        if pi.bidding_episodes > 0 and os.path.exists(bidding_final):
            self.skip(f"iter {k} bidding phase", bidding_final)
        if pi.bidding_episodes > 0 and not os.path.exists(bidding_final):
            cmd = stages.bidding_trainer(self.cfg, self.paths, k, candidate)
            self._run(f"iter {k} bidding phase", cmd, f"pi_iter{k}.log")
            if not os.path.exists(bidding_final):
                raise NeedsReview(
                    f"iter {k}: the bidding phase exited cleanly without "
                    f"writing {bidding_final}"
                )
        theta_next = candidate
        if os.path.exists(bidding_final):
            bcert_dir = os.path.join(it_dir, "bidding_cert")
            os.makedirs(bcert_dir, exist_ok=True)
            bcert_path = os.path.join(bcert_dir, "cert.json")
            if os.path.exists(bcert_path):
                self.skip(f"iter {k} bidding cert", bcert_path)
            else:
                self._run(
                    f"iter {k} bidding cert",
                    stages.cert(
                        self.cfg,
                        candidate,
                        bcert_dir,
                        candidate=bidding_final,
                        routed=False,
                    ),
                    f"pi_iter{k}.log",
                )
            with open(bcert_path) as f:
                bcert = json.load(f)
            rec["bidding_cert"] = {
                "h2h": bcert["h2h"],
                "probe_means": bcert["probe_means"],
            }
            non_inferior = bcert["h2h"]["edge"] + 2.0 * bcert["h2h"]["se"] >= 0.0
            rec["bidding_adopted"] = bool(non_inferior)
            if non_inferior:
                theta_next = bidding_final
            self._event(
                f"iter {k} bidding phase: h2h vs candidate "
                f"{bcert['h2h']['edge']:+.4f}±{bcert['h2h']['se']:.4f} -> "
                f"{'ADOPTED' if non_inferior else 'not adopted'}",
                decision=True,
            )
        self._iteration_panels(k, theta_next, rec)
        rec["theta_next"] = theta_next
        self._save_state()
        return theta_next

    def _single_panels(self, ckpt: str, tag: str, label: str, rec: dict) -> None:
        """PANEL-A / PANEL-B reads of one checkpoint (the path in all three
        slots: every deal is scored once by that agent) into ``rec``, cached
        as program/panel_<tag>.npz and panelB_<tag>.npz like the generation
        reads. Without a configured PANEL-A the run's own bootstrap seeds
        serve, as for the generation reads. Informational — no rule reads
        them."""
        cfg = self.cfg.league
        panel = cfg.panel or sorted(
            glob.glob(os.path.join(self.paths.seeds_dir, "*.pt"))
        )
        for key, members, panel_label, stem in (
            ("panel", panel, f"panel {label}", f"panel_{tag}"),
            ("panel_b", cfg.panel_b, f"panel-B {label}", f"panelB_{tag}"),
        ):
            if members and key not in rec:
                rec[key] = self._panel_read(
                    [ckpt, ckpt, ckpt], members, panel_label, f"{stem}.npz"
                )
                if rec[key]:
                    self._event(
                        f"{panel_label}: {rec[key]['mean']:+.4f} "
                        f"[{rec[key]['lo']:+.4f}, {rec[key]['hi']:+.4f}]",
                        decision=True,
                    )

    def _iteration_panels(self, k: int, theta_next: str, rec: dict) -> None:
        """Panel reads of the iterate carried forward (the bidding-phase
        result when adopted, else the distill candidate), so the panel series
        continues from the league generations through phase 3. Distillation
        leaves no earlier snapshots of the iterate, so this is the
        single-checkpoint form, not the generation composite."""
        self._single_panels(theta_next, f"iter{k}", f"iter {k}", rec)

    def _check_stop(self, k: int, stage: str) -> None:
        """Raise StopAfter when ``cfg.stop_after`` names this boundary."""
        if self.cfg.stop_after and self.cfg.stop_after == f"iter{k}.{stage}":
            raise StopAfter(f"iter{k}.{stage}")

    def _check_phase_stop(self, phase: str) -> None:
        """Raise StopAfter when ``cfg.stop_after`` names this phase."""
        if self.cfg.stop_after == phase:
            raise StopAfter(phase)

    @staticmethod
    def _corpus_incomplete(corpus_dir: str, games: int) -> bool:
        with open(os.path.join(corpus_dir, "manifest.json")) as f:
            return int(json.load(f).get("kept_games", 0)) < games

    def run_policy_iteration(self, theta_0: str) -> str:
        pi = self.cfg.policy_iteration
        rule = IterationRuleConfig(
            se_multiple=pi.stop_se_multiple,
            flat_iterations=pi.stop_flat_iterations,
            max_iterations=pi.max_iterations,
        )
        state = self.state["policy_iteration"]
        if state.get("theta"):
            return state["theta"]
        theta = theta_0
        if self.cfg.start_phase == "policy_iteration" and pi.bidding_first:
            # Validation entry: the external theta_0 is a certified distill
            # candidate; run its bidding phase first (iteration 0), then the
            # next corpus comes from the adopted checkpoint.
            it0 = self.paths.iter_dir(0)
            os.makedirs(it0, exist_ok=True)
            self.section(f"policy iteration 0: bidding phase on theta_0 = {theta_0}")
            rec0 = state["iterations"].setdefault("0", {"theta_k": theta_0})
            theta = self.run_bidding_phase(0, theta_0, it0, rec0)
            self._event(
                f"iteration 0 (bidding phase on theta_0): theta = {theta}",
                decision=True,
            )
        gains: list[tuple[float, float]] = []
        k = 1
        while True:
            theta, rec = self.run_iteration(k, theta)
            comp = rec["cert"].get("compounding") or rec["cert"]["h2h"]
            gains.append((comp["edge"], comp["se"]))
            self._event(
                f"iter {k}: compounding gain ({comp.get('source', 'h2h')}) "
                f"{gains[-1][0]:+.4f}±{gains[-1][1]:.4f}; full h2h "
                f"{rec['cert']['h2h']['edge']:+.4f}±{rec['cert']['h2h']['se']:.4f}; "
                f"theta_{k} = {theta}",
                decision=True,
            )
            stop, reason = iteration_stop(gains, rule)
            if stop:
                self._event(f"policy iteration STOP: {reason}", decision=True)
                state["theta"] = theta
                self._save_state()
                return theta
            k += 1

    # ------------------------------------------------------------------ #
    # Phase 4: final certification
    # ------------------------------------------------------------------ #
    def run_final(self, theta: str) -> None:
        cfg = self.cfg
        final_dir = os.path.join(self.run_dir, "final")
        os.makedirs(final_dir, exist_ok=True)
        release = os.path.join(final_dir, "release.pt")
        if not os.path.exists(release):
            copy_atomically(theta, release)
        rec = self.state["final"]
        rec["release"] = release
        for name, ref in cfg.final.references.items():
            if not os.path.exists(ref):
                self.log(f"final h2h vs {name} skipped ({ref} missing)")
                continue
            path = os.path.join(final_dir, f"h2h_vs_{name}.json")
            if not os.path.exists(path):
                res = h2h_duplicate(release, ref, n_deals_per_mode=cfg.final.h2h_deals)
                with open(path, "w") as f:
                    json.dump(res, f, indent=2)
            with open(path) as f:
                res = json.load(f)
            rec[f"h2h_vs_{name}"] = {"edge": res["edge"], "se": res["se"]}
            self._event(
                f"final h2h vs {name}: {res['edge']:+.4f}±{res['se']:.4f}",
                decision=True,
            )
        self._sampled_release_read(rec, release, final_dir)
        rec["conventions"] = self._conventions(release, "final")
        self._single_panels(release, "final", "final", rec)
        rec["release_review"] = self._release_review(rec, release)
        gate_path = os.path.join(
            "runs", f"{cfg.run_name}/final/exploit", "gate_result.json"
        )
        if cfg.final.exploit_episodes > 0 and not os.path.exists(gate_path):
            self._run(
                "exploitability audit", stages.exploit_audit(cfg, release), "final.log"
            )
        if os.path.exists(gate_path):
            with open(gate_path) as f:
                gate = json.load(f)
            rec["exploit_audit"] = {
                "edge": gate["edge"],
                "se": gate["se"],
                "passed": gate["passed"],
            }
            self._event(
                f"exploitability audit: {gate['edge']:+.4f}±{gate['se']:.4f} "
                f"({'EXPLOITABLE' if gate['passed'] else 'gate not cleared'})",
                decision=True,
            )
        self._save_state()
        self._write_report()

    def _sampled_release_read(self, rec: dict, release: str, final_dir: str) -> None:
        """Duplicate h2h of the release against the release reference with
        BOTH under the reference's deployed sampling
        (``FinalConfig.release_sampling``): a lower bound on the deployed
        comparison until the sampling is re-tuned on the release.
        Informational; no rule reads it."""
        from sheepshead.agent.sampling import HEAD_GROUPS, DeploySampling

        final = self.cfg.final
        ref = final.references.get(final.release_reference)
        if not final.release_sampling or not ref or not os.path.exists(ref):
            return
        path = os.path.join(final_dir, f"h2h_sampled_vs_{final.release_reference}.json")
        if not os.path.exists(path):
            spec = final.release_sampling

            def sampler() -> DeploySampling:
                return DeploySampling(
                    temperature={h: float(spec.get(h, 0.0)) for h in HEAD_GROUPS},
                    band=spec.get("band"),
                )

            self.log(
                f"final sampled h2h vs {final.release_reference} "
                f"({sampler().label()} on both): {final.h2h_deals} deals/mode ..."
            )
            res = h2h_duplicate(
                release,
                ref,
                n_deals_per_mode=final.h2h_deals,
                hero_sampling=sampler(),
                field_sampling=sampler(),
            )
            res["sampling"] = spec
            with open(path, "w") as f:
                json.dump(res, f, indent=2)
        with open(path) as f:
            res = json.load(f)
        rec["h2h_sampled_vs_reference"] = {"edge": res["edge"], "se": res["se"]}
        greedy = rec.get(f"h2h_vs_{final.release_reference}")
        self._event(
            f"final sampled h2h vs {final.release_reference} (both under its "
            f"deployed sampling): {res['edge']:+.4f}±{res['se']:.4f}"
            + (
                f"; greedy read {greedy['edge']:+.4f}±{greedy['se']:.4f}"
                if greedy
                else ""
            )
            + " (lower bound until the sampling is re-tuned on the release)",
            decision=True,
        )

    def _release_review(self, rec: dict, release: str) -> dict:
        """Record the release criterion's reads (``release_review``)."""
        review, events = release_review(self.cfg.final, rec, release)
        for msg, decision in events:
            self._event(msg, decision=decision)
        return review

    def _write_report(self) -> None:
        lines = report_lines(
            self.state,
            self.cfg.run_name,
            self.phase_time_lines(),
            recipe_line(self.cfg.recipe, self.paths.run_dir),
        )
        with open(os.path.join(self.program_dir, "report.md"), "w") as f:
            f.write("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def run(self) -> int:
        self._acquire_lock()
        try:
            return self._run_program()
        finally:
            self._release_lock()

    def _run_program(self) -> int:
        cfg = self.cfg
        if self.state["status"] == "finished":
            self.log("program already finished; see program/report.md")
            return 0
        resumed = bool(self.state["events"])
        self.banner(
            f"TRAINING PROGRAM {cfg.run_name}" + (" (resumed)" if resumed else ""),
            f"config: {os.path.join(self.program_dir, 'config.json')}",
            f"state:  {self._state_path()} (status {self.state['status']}, "
            f"phase {self.state['phase']})",
            f"arch {cfg.arch}, seed {cfg.seed}, workers {cfg.num_workers}, "
            f"start_phase {cfg.start_phase}" + (", SMOKE" if cfg.smoke else ""),
        )
        for change in self._config_changes_at_launch:
            self._event(
                f"config changed since the last launch: {change}", decision=True
            )
        if self.state["status"] == "needs_review":
            self._event("resuming a needs_review run (operator override implied)")
            self.state["status"] = "running"
        if self.state["status"] == "paused":
            self._event("resuming a paused run")
            self.state["status"] = "running"
        try:
            if cfg.start_phase == "policy_iteration":
                # Validation entry (Training_Program_Redesign §7.0 / §4.4):
                # phase 3 on an external lineage from policy_iteration.theta_0.
                theta_0 = cfg.policy_iteration.theta_0
                if not theta_0 or not os.path.exists(theta_0):
                    raise NeedsReview(
                        "start_phase=policy_iteration needs policy_iteration.theta_0"
                    )
                self._event(f"starting at policy iteration from {theta_0}")
            else:
                self.begin_phase(
                    "bootstrap",
                    f"{cfg.bootstrap.episodes:,} episodes -> {self.paths.bootstrap_final}",
                )
                self.ensure_bootstrap()
                self.bootstrap_tripwire()
                self.end_phase("bootstrap")
                self._check_phase_stop("bootstrap")
                self.begin_phase(
                    "oracle",
                    f"{cfg.oracle.episodes:,} episodes -> {self.paths.oracle_init}",
                    (
                        f"offline gate against {cfg.oracle.control_arch}, seeds "
                        f"{cfg.oracle.gate_seeds}; online gate (shadow critic) at "
                        f"league episode {cfg.oracle.shadow_until:,}"
                        if cfg.oracle.control_arch
                        else "one fit, no oracle gates"
                    ),
                )
                self.ensure_oracle()
                self.end_phase("oracle")
                self._check_phase_stop("oracle")
                self.begin_phase(
                    "league",
                    f"{cfg.league.generation_episodes:,} episodes/generation, "
                    f"{cfg.league.min_generations}-{cfg.league.max_generations} generations; "
                    f"handoff when h2h gain < {cfg.league.h2h_min_gain:+.3f} "
                    f"(CI z {cfg.league.h2h_ci_z}) twice",
                )
                theta_0 = self.run_league()
                self.end_phase("league")
            pi = cfg.policy_iteration
            self.begin_phase(
                "policy_iteration",
                f"theta_0 = {theta_0}",
                f"{pi.update_games:,} policy-sampled games per update, "
                f"{pi.updates_per_iteration} updates per iteration after the first, "
                f"window {pi.window_games:,} games ("
                + (
                    "leasters searched"
                    if pi.search_leasters
                    else "leasters on retention"
                )
                + (", partner choices searched" if pi.search_calls else "")
                + f", eta {pi.eta:g}) at {pi.iters} iters"
                + (f" ({pi.iters_schedule})" if pi.iters_schedule else "")
                + f", {pi.replicates} replicate(s); {pi.passes_per_new_game} passes per "
                f"new game ({pi.first_update_passes} for the first update) @ {pi.lr:g} "
                f"{pi.lr_schedule}, q_weight {pi.q_weight:g}, lambda_ret {pi.lambda_ret:g}"
                + (", fail suits renamed at every draw" if pi.rename_suits else ""),
                f"stop: searched-only gain < {pi.stop_se_multiple:g} SE for "
                f"{pi.stop_flat_iterations} iterations, cap {pi.max_iterations}",
            )
            theta = self.run_policy_iteration(theta_0)
            self.end_phase("policy_iteration")
            self.begin_phase("final", f"release candidate = {theta}")
            self.run_final(theta)
            self.end_phase("final")
            self.state["status"] = "finished"
            self._event("PROGRAM FINISHED", decision=True)
            self._write_report()
            self.banner(
                "PROGRAM FINISHED",
                f"report: {os.path.join(self.program_dir, 'report.md')}",
                *self.phase_time_lines(),
            )
            return 0
        except StopAfter as exc:
            self.state["status"] = "paused"
            self._event(
                f"PAUSED after {exc} (stop_after): operator work; "
                "re-run the same command without --stop-after to resume",
                decision=True,
            )
            self._save_state()
            self._write_report()
            self.banner(
                f"PROGRAM PAUSED after {exc}",
                "re-run the same command (without --stop-after) to resume",
                *self.phase_time_lines(),
            )
            return 0
        except NeedsReview as exc:
            self.state["status"] = "needs_review"
            self._event(f"NEEDS REVIEW: {exc}", log_msg=f"✖ NEEDS REVIEW: {exc}")
            self._save_state()
            self._write_report()
            self.banner(
                "PROGRAM STOPPED — NEEDS REVIEW",
                str(exc),
                "fix the cause and re-run the same command to resume",
                *self.phase_time_lines(),
            )
            return 2


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-name", default=None)
    p.add_argument("--config", default=None, help="ProgramConfig JSON")
    p.add_argument("--smoke", action="store_true", help="minutes-long end-to-end check")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--stop-after",
        default=None,
        metavar="bootstrap|oracle|iter<k>.<stage>|iter<k>.update<j>.<stage>",
        help="pause after the bootstrap, after oracle pretraining and its "
        "offline gate, after an iteration's cert or bidding phase, or after "
        "an update's corpus, targets or distill, for operator work; re-run "
        "without it to resume",
    )
    return p.parse_args(argv)


def _check_summary(check: dict) -> dict:
    """What the state keeps of an update's check: each group's means, and
    each void-follow class's (a check.json from before those or the called
    suit were read has none)."""
    out = {
        group: {name: stats.get("mean") for name, stats in check[group].items()}
        | {
            "in_minus_prev_se": check[group].get("in_minus_prev", {}).get("se"),
            "rows": check[group]["in"]["rows"],
        }
        for group in ("all", "called_trick", "called_suit")
        if group in check
    }
    if "void_follows" in check:
        out["void_follows"] = {
            cls: {"rows": v["rows"], "games": v["games"]}
            | {f"fail_off_{name}": m["mean"] for name, m in v["fail_off"].items()}
            | {
                "in_minus_target": v["in_minus_target"]["mean"],
                "in_minus_target_se": v["in_minus_target"]["se"],
            }
            | {f"miss_{name}": m["mean"] for name, m in v["miss"].items()}
            for cls, v in check["void_follows"].items()
        }
    return out


def _sharpness_summary(sharp: dict) -> dict:
    """What the state keeps of an update's sharpness read."""
    return {
        "all": sharp["all"],
        "called_trick": sharp["called_trick"],
        "bidding_kl_out_in": {
            head: v["mean"] for head, v in sharp["bidding_kl_out_in"].items()
        },
        "fixed": sharp.get("fixed"),
        "void_follows": sharp.get("void_follows"),
    }


def _flag_settings(args: list[str]) -> dict:
    """A stage's flags as {flag: value}, without the ones naming paths
    (their content is in the step's data)."""
    settings: dict = {}
    i = 0
    while i < len(args):
        flag = args[i]
        if i + 1 < len(args) and not args[i + 1].startswith("--"):
            value, i = args[i + 1], i + 2
        else:
            value, i = True, i + 1
        if flag not in PATH_FLAGS:
            settings[flag] = value
    return settings


PATH_FLAGS = frozenset(
    {
        "--corpus-dir",
        "--ckpt",
        "--out-dir",
        "--replay-dirs",
        "--exclude-games",
    }
)

# The fields that number updates and seed their corpora: a finished update
# cannot be renumbered, so they are fixed once one has finished.
NUMBERING = (
    "first_iteration_updates",
    "updates_per_iteration",
    "update_games",
    "corpus_seed_base",
)

# The policy-iteration settings that shape a corpus's rows: a corpus on
# disk must have been searched with the config's.
SEARCH_SETTINGS = (
    "replicates",
    "iters",
    "iters_schedule",
    "search_leasters",
    "search_calls",
    "play_weight_exponent",
    "pool_ess_fraction",
    "pool_max_worlds",
    "policy_discards",
    "p_base",
    "boost_lead",
    "boost_cs",
    "p_min",
    "p_max",
)

STOP_STAGES = ("cert", "bidding")
UPDATE_STOP_STAGES = ("corpus", "targets", "distill")
STOP_PHASES = ("bootstrap", "oracle")


def _validate_stop_after(value: str | None) -> str | None:
    if value is None or value in STOP_PHASES:
        return value
    parts = value.split(".")
    head = parts[0]
    ok = head.startswith("iter") and head[4:].isdigit()
    if len(parts) == 2:
        ok = ok and parts[1] in STOP_STAGES
    elif len(parts) == 3:
        update = parts[1]
        ok = (
            ok
            and update.startswith("update")
            and update[6:].isdigit()
            and parts[2] in UPDATE_STOP_STAGES
        )
    else:
        ok = False
    if not ok:
        raise SystemExit(
            f"--stop-after must be {'|'.join(STOP_PHASES)}, "
            f"iter<k>.<{'|'.join(STOP_STAGES)}> or "
            f"iter<k>.update<j>.<{'|'.join(UPDATE_STOP_STAGES)}>, got {value!r}"
        )
    return value


def build_config(args) -> ProgramConfig:
    if args.config:
        try:
            cfg = ProgramConfig.load(args.config)
        except ValueError as err:
            raise SystemExit(f"{args.config}: {err}") from None
        if args.run_name:
            cfg.run_name = args.run_name
    elif args.smoke:
        cfg = ProgramConfig.smoke_config(args.run_name or "_smoke_program")
    elif not args.run_name:
        raise SystemExit("--run-name is required (or --config / --smoke)")
    else:
        cfg = ProgramConfig(run_name=args.run_name)
    stop = _validate_stop_after(getattr(args, "stop_after", None))
    if stop:
        cfg.stop_after = stop
    return cfg


def main(argv=None) -> int:
    os.chdir(_REPO_ROOT)
    args = parse_args(argv)
    cfg = build_config(args)
    program = Program(cfg)
    if args.dry_run:
        program.log("DRY RUN — configuration:")
        program.log(cfg.to_json())
        if cfg.start_phase == "bootstrap":
            program.log(
                "gen-1 league command: "
                + " ".join(
                    stages.league_trainer(cfg, program.paths, 1, "<bootstrap final>")
                )
            )
        else:
            program.log(
                f"start_phase={cfg.start_phase}: theta_0 = "
                f"{cfg.policy_iteration.theta_0}, league_dir = "
                f"{cfg.policy_iteration.league_dir}, bidding_first = "
                f"{cfg.policy_iteration.bidding_first}"
            )
        return 0
    program.preflight()
    return program.run()


if __name__ == "__main__":
    raise SystemExit(main())
