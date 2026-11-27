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
import fcntl
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

from sheepshead.eval.league_progress_eval import (
    CONFIRM_SEED,
    PANEL_SEED,
    eval_endpoint,
    h2h_duplicate,
    load_endpoint,
)
from sheepshead.rl.entropy_controller import EntropyTargetController
from sheepshead.training.program_config import ProgramConfig
from sheepshead.training.stop_rules import (
    HandoffRuleConfig,
    IterationRuleConfig,
    aux_readiness,
    decide_handoff,
    generation_verdict,
    iteration_stop,
    settled_generation,
)
from sheepshead.training.train_ppo import episode_of

# The deterministic aux heads' greedy-probe keys the boundary battery
# averages (aux_readiness reads them; §5.4).
AUX_SCALAR_KEYS = (
    "seen_trump_acc",
    "seen_trump_recall",
    "seen_trump_false_seen",
    "aux_secret_acc",
    "aux_points_exact",
    "aux_points_mae",
    "aux_unseen_higher_acc",
)
AUX_TRICK_KEYS = ("seen_trump_recall_by_trick", "seen_trump_false_seen_by_trick")

_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
CONVENTION_SEEDS = (98765, 98766, 98767, 98768)


class StopAfter(Exception):
    """The ``stop_after`` boundary was reached: pause for operator work."""


class NeedsReview(Exception):
    """The run must halt for operator judgment."""


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _hours_since(stamp: str) -> float:
    return (
        time.time() - time.mktime(time.strptime(stamp, "%Y-%m-%d %H:%M:%S"))
    ) / 3600.0


def _fmt_hours(hours: float) -> str:
    if hours < 1.0:
        return f"{hours * 60:.0f} min"
    if hours < 48.0:
        return f"{hours:.1f} h"
    return f"{hours / 24:.1f} d ({hours:.0f} h)"


class Program:
    def __init__(self, cfg: ProgramConfig):
        self.cfg = cfg
        self.run_dir = os.path.join("runs", cfg.run_name)
        self.program_dir = os.path.join(self.run_dir, "program")
        os.makedirs(self.program_dir, exist_ok=True)
        self.state = self._load_state()
        self._lock_fd: int | None = None
        # Read before anything saves the new config over the old one.
        self._config_changes_at_launch = self.config_changes()

    # ------------------------------------------------------------------ #
    # State / logging / subprocesses
    # ------------------------------------------------------------------ #
    def log(self, msg: str) -> None:
        """One timestamped line per line of ``msg`` in program.log (and on
        stdout), so a multi-line entry still greps line by line."""
        stamp = _now()
        lines = [f"[{stamp}] {part}" for part in msg.split("\n")]
        print("\n".join(lines), flush=True)
        with open(os.path.join(self.program_dir, "program.log"), "a") as f:
            f.write("\n".join(lines) + "\n")

    RULE = "=" * 72

    def banner(self, title: str, *details: str) -> None:
        """A phase boundary: a ruled header (grep for "] ==") with the facts
        the phase starts from indented beneath it."""
        self.log(self.RULE)
        self.log(title)
        for detail in details:
            self.log(f"    {detail}")
        self.log(self.RULE)

    def section(self, title: str) -> None:
        """A sub-boundary inside a phase (a generation, an iteration)."""
        self.log(f"---- {title} " + "-" * max(4, 66 - len(title)))

    def skip(self, label: str, evidence: str) -> None:
        """A stage the resume found already complete."""
        self.log(f"↷ {label}: already complete ({evidence})")

    PHASE_TITLES = {
        "bootstrap": "PHASE 0 — SHAPED SELF-PLAY BOOTSTRAP",
        "oracle": "PHASE 1 — ORACLE PRETRAINING",
        "league": "PHASE 2 — TERMINAL-ONLY LEAGUE POLICY GRADIENT",
        "policy_iteration": "PHASE 3 — SEARCH-Q POLICY ITERATION",
        "final": "PHASE 4 — FINAL CERTIFICATION",
    }

    def begin_phase(self, name: str, *details: str) -> None:
        """Enter a phase: record its first start (a resume keeps it) and
        print the phase banner."""
        self.state["phase"] = name
        times = self.state.setdefault("phase_times", {}).setdefault(name, {})
        if "started" in times:
            since = f"resumed; first started {times['started']}"
        else:
            times["started"] = _now()
            since = f"started {times['started']}"
        self.banner(self.PHASE_TITLES[name], *details, since)
        self._save_state()

    def end_phase(self, name: str) -> None:
        """Leave a phase: record the finish and print the elapsed time —
        wall clock since the first start (pauses included) and the hours
        its stage subprocesses actually ran."""
        times = self.state["phase_times"][name]
        if "finished" in times:
            # A resume passing through a phase it found complete: keep the
            # recorded finish (re-closing it would count the time since as
            # wall clock).
            self.log(
                f"↷ {self.PHASE_TITLES[name]}: finished {times['finished']} "
                f"({_fmt_hours(times['wall_hours'])} wall clock)"
            )
            return
        times["finished"] = _now()
        times["wall_hours"] = _hours_since(times["started"])
        self.log(
            f"✔ {self.PHASE_TITLES[name]} complete: "
            f"{_fmt_hours(times['wall_hours'])} wall clock since {times['started']}"
            f" (stages ran {_fmt_hours(times.get('stage_hours', 0.0))})"
        )
        self._save_state()

    def phase_time_lines(self) -> list[str]:
        """One line per recorded phase for the closing banner / report."""
        lines = []
        for name in self.PHASE_TITLES:
            times = self.state.get("phase_times", {}).get(name)
            if not times or "started" not in times:
                continue
            wall = times.get("wall_hours")
            wall_s = _fmt_hours(wall) if wall is not None else "in progress"
            lines.append(
                f"{name:17s} {wall_s:>16s} wall   stages {_fmt_hours(times.get('stage_hours', 0.0)):>12s}"
                f"   {times['started']} -> {times.get('finished', '…')}"
            )
        started = self.state.get("started")
        if started:
            lines.append(
                f"{'program':17s} {_fmt_hours(_hours_since(started)):>16s} wall   since {started}"
            )
        return lines

    def _state_path(self) -> str:
        return os.path.join(self.program_dir, "state.json")

    def _load_state(self) -> dict:
        if os.path.exists(self._state_path()):
            with open(self._state_path()) as f:
                return json.load(f)
        return {
            "version": 1,
            "status": "running",
            "phase": "bootstrap",
            "league": {"generations": {}, "step_generation": None, "handoff": None},
            "policy_iteration": {"iterations": {}, "theta": None},
            "final": {},
            "tripwires": {},
            "oracle_gates": {},
            "events": [],
            "started": _now(),
            "phase_times": {},
        }

    def _config_path(self) -> str:
        return os.path.join(self.program_dir, "config.json")

    def config_changes(self) -> list[str]:
        """How the configuration being launched differs from the one this
        run last saved, one "path: old -> new" per changed field. A
        relaunch rebuilds the config from the code's defaults, so a default
        edited between launches changes the run without anyone asking."""
        if not os.path.exists(self._config_path()):
            return []
        with open(self._config_path()) as f:
            before = json.load(f)
        after = json.loads(self.cfg.to_json())

        def walk(a, b, where):
            if isinstance(a, dict) and isinstance(b, dict):
                for key in sorted(a.keys() | b.keys()):
                    yield from walk(
                        a.get(key, "<absent>"), b.get(key, "<absent>"), f"{where}{key}."
                    )
            elif a != b:
                yield f"{where.rstrip('.')}: {a!r} -> {b!r}"

        # stop_after and smoke are per-launch switches, not the recipe.
        return [c for c in walk(before, after, "") if not c.startswith("stop_after:")]

    def _save_state(self) -> None:
        tmp = self._state_path() + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=2)
        os.replace(tmp, self._state_path())
        with open(self._config_path(), "w") as f:
            f.write(self.cfg.to_json())

    def _event(
        self, msg: str, log_msg: str | None = None, decision: bool = False
    ) -> None:
        """Record ``msg`` in the state's event list (plain, what report.md
        shows) and write ``log_msg`` (default ``msg``) to program.log;
        ``decision`` marks a line the operator would look for first."""
        self.state["events"].append({"time": _now(), "msg": msg})
        rendered = log_msg if log_msg is not None else msg
        self.log(f"★ {rendered}" if decision else rendered)
        self._save_state()

    def _lock_path(self) -> str:
        return os.path.join(self.program_dir, "orchestrator.lock")

    def _acquire_lock(self) -> None:
        """One writer per run directory. The flock is held by the
        orchestrator and inherited by each stage child (``_run``), so it
        stays held while either lives, a stage orphaned by a killed
        orchestrator included, and the kernel drops it when both are gone
        (no stale pidfile, no pid reuse)."""
        fd = os.open(self._lock_path(), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = os.read(fd, 4096).decode(errors="replace").strip()
            os.close(fd)
            raise SystemExit(
                f"{self._lock_path()} is held: another orchestrator for "
                f"{self.cfg.run_name}, or a stage it launched, is still running "
                f"(stop it, or wait for it to exit, before relaunching)\n{holder}"
            ) from None
        self._lock_fd = fd
        self._note_lock_holder()

    def _note_lock_holder(self, stage: str | None = None) -> None:
        """Record who holds the lock, for the refusal message."""
        if self._lock_fd is None:
            return
        text = f"orchestrator pid {os.getpid()} since {_now()}\n"
        if stage:
            text += f"stage {stage} since {_now()}\n"
        os.ftruncate(self._lock_fd, 0)
        os.pwrite(self._lock_fd, text.encode(), 0)

    def _release_lock(self) -> None:
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None

    def _run(self, label: str, cmd: list[str], log_name: str) -> None:
        log_path = os.path.join(self.program_dir, log_name)
        self._event(
            f"{label}: {' '.join(cmd)} [log: {log_path}]",
            log_msg=f"▶ {label}  (stdout -> {log_path})\n    $ {' '.join(cmd)}",
        )
        t0 = time.time()
        with open(log_path, "a") as logf:
            proc = subprocess.Popen(
                cmd,
                stdout=logf,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONPATH="."),
                pass_fds=() if self._lock_fd is None else (self._lock_fd,),
            )
            self._note_lock_holder(f"{label!r} pid {proc.pid}")
            proc.wait()
        self._note_lock_holder()
        hours = (time.time() - t0) / 3600.0
        times = self.state.setdefault("phase_times", {}).setdefault(
            self.state["phase"], {}
        )
        times["stage_hours"] = times.get("stage_hours", 0.0) + hours
        if proc.returncode != 0:
            raise NeedsReview(f"{label} exited rc={proc.returncode}; see {log_path}")
        self._event(
            f"{label}: done in {hours:.2f} h",
            log_msg=f"✔ {label}: done in {hours:.2f} h",
        )

    def _py(self, module: str, *args: str) -> list[str]:
        return [sys.executable, "-m", module, *args]

    def _worker_flags(
        self, device: str | None = None, compile_: str | None = None
    ) -> list[str]:
        """Worker-pool flags; a phase may override the program-level device
        and compile setting (the league generations run on MPS + compile)."""
        cfg = self.cfg
        flags = ["--num-workers", str(cfg.num_workers), "--seed", str(cfg.seed)]
        device = device or cfg.worker_device
        compile_ = compile_ or cfg.worker_compile
        if device:
            flags += ["--worker-device", device]
        if compile_:
            flags += ["--worker-compile", compile_]
        return flags

    def _tripwire(
        self,
        name: str,
        value: float | None,
        floor: float,
        what: str,
        why: str = "a full stage behind 1.0's curve",
    ):
        """Read a tripwire once: record it, and halt for review when
        ``value`` is below ``floor``. One already read (an operator
        relaunch after a trip, or a resume) is passed without re-reading;
        ``value = None`` (the instrument did not run) is recorded as
        unread and never trips."""
        seen = self.state.setdefault("tripwires", {})
        if name in seen:
            if seen[name].get("tripped"):
                self.log(
                    f"↷ tripwire {name}: tripped at {seen[name]['value']:+.4f} "
                    f"(floor {seen[name]['floor']:+.4f}); continuing on the "
                    "operator's relaunch"
                )
            return
        if value is None:
            self.log(f"tripwire {name}: not read ({what} unavailable)")
            return
        tripped = bool(value < floor)
        seen[name] = {
            "value": float(value),
            "floor": float(floor),
            "tripped": tripped,
            "time": _now(),
        }
        self._event(
            f"tripwire {name}: {what} {value:+.4f} against floor {floor:+.4f} -> "
            + ("TRIPPED" if tripped else "clear"),
            decision=True,
        )
        if tripped:
            raise NeedsReview(
                f"tripwire {name}: {what} {value:+.4f} is below {floor:+.4f} "
                f"({why}); relaunch to continue"
            )

    @staticmethod
    def _composite(rec: dict) -> float | None:
        """Per-deal PANEL-A and PANEL-B mean of a record holding both reads
        (the two are read on the same deals, so it is their plain mean)."""
        panel, panel_b = rec.get("panel"), rec.get("panel_b")
        if not panel or not panel_b:
            return None
        return (panel["mean"] + panel_b["mean"]) / 2.0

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
        if missing:
            raise SystemExit(
                "missing before launch: "
                + "; ".join(missing)
                + " (uv run python -m sheepshead.eval.fetch_models)"
            )

    # ------------------------------------------------------------------ #
    # Paths
    # ------------------------------------------------------------------ #
    @property
    def bootstrap_dir(self) -> str:
        return os.path.join(self.run_dir, "bootstrap")

    @property
    def bootstrap_final(self) -> str:
        return os.path.join(self.bootstrap_dir, "final.pt")

    @property
    def seeds_dir(self) -> str:
        return os.path.join(self.run_dir, "seeds")

    @property
    def oracle_init(self) -> str:
        return os.path.join(self.run_dir, "oracle", "oracle_init.pt")

    @property
    def league_dir(self) -> str:
        return os.path.join(self.run_dir, "league")

    @property
    def league_ckpt_dir(self) -> str:
        return os.path.join(self.league_dir, "checkpoints")

    def boundary(self, g: int) -> int:
        return g * self.cfg.league.generation_episodes

    def boundary_ckpt(self, g: int) -> str:
        return os.path.join(self.league_ckpt_dir, f"checkpoint_{self.boundary(g)}.pt")

    def iter_dir(self, k: int) -> str:
        return os.path.join(self.run_dir, "pi", f"iter{k}")

    # ------------------------------------------------------------------ #
    # Phase 0: bootstrap
    # ------------------------------------------------------------------ #
    def _latest_checkpoint_below(self, ckpt_dir: str, limit: int) -> Optional[str]:
        best_ep, best = -1, None
        for p in glob.glob(os.path.join(ckpt_dir, "checkpoint_*.pt")):
            ep = episode_of(p)
            if ep < limit and ep > best_ep:
                best_ep, best = ep, p
        return best

    def ensure_bootstrap(self) -> None:
        cfg = self.cfg
        if os.path.exists(self.bootstrap_final):
            self.skip("bootstrap", self.bootstrap_final)
            return
        cmd = self._py(
            "sheepshead.training.train_ppo",
            "--phase",
            "bootstrap",
            "--arch",
            cfg.arch,
            "--run-name",
            f"{cfg.run_name}/bootstrap",
            "--until",
            str(cfg.bootstrap.episodes),
            "--save-interval",
            str(cfg.bootstrap.save_interval),
            "--greedy-eval-interval",
            str(cfg.bootstrap.greedy_eval_interval),
            "--greedy-eval-games",
            str(cfg.bootstrap.greedy_eval_games),
            *self._worker_flags(),
        )
        if cfg.bootstrap.update_interval:
            cmd += ["--update-interval", str(cfg.bootstrap.update_interval)]
        resume = self._latest_checkpoint_below(
            os.path.join(self.bootstrap_dir, "checkpoints"), cfg.bootstrap.episodes
        )
        if resume:
            cmd += ["--resume", resume]
        self._run("bootstrap", cmd, "bootstrap.log")
        if not os.path.exists(self.bootstrap_final):
            raise NeedsReview("bootstrap finished without final.pt")
        # Health gate only (§3.4): the attractor must have been escaped.
        greedy = os.path.join(self.bootstrap_dir, "checkpoints", "greedy_health.csv")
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
                self.bootstrap_dir,
                "checkpoints",
                f"checkpoint_{episodes - back * step}.pt",
            )
            ckpts.append(path if os.path.exists(path) else self.bootstrap_final)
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
            self._composite(rec),
            cfg.gates.bootstrap_composite_min,
            "bootstrap-end composite",
        )

    @property
    def seeds_glob(self) -> str:
        return os.path.join(self.seeds_dir, "*.pt")

    def ensure_seeds(self) -> str:
        """Materialize the generation-1 population seeds (copies of the
        bootstrap final); called right before generation 1 trains, never
        while merely rendering its command (--dry-run)."""
        os.makedirs(self.seeds_dir, exist_ok=True)
        for i in range(self.cfg.league.seed_copies):
            dst = os.path.join(self.seeds_dir, f"seed_{i}.pt")
            if not os.path.exists(dst):
                shutil.copyfile(self.bootstrap_final, dst)
        return self.seeds_glob

    # ------------------------------------------------------------------ #
    # Phase 1: oracle pretraining
    # ------------------------------------------------------------------ #
    def ensure_oracle(self) -> None:
        cfg = self.cfg
        if os.path.exists(self.oracle_init):
            self.skip("oracle pretraining", self.oracle_init)
            return
        dataset = os.path.join(self.run_dir, "oracle", "dataset.pt")
        if not os.path.exists(dataset):
            self._run(
                "oracle generate",
                self._py(
                    "sheepshead.training.pretrain_oracle",
                    "generate",
                    "--ckpt",
                    self.bootstrap_final,
                    "--episodes",
                    str(cfg.oracle.episodes),
                    "--workers",
                    str(cfg.num_workers),
                    "--gamma",
                    str(cfg.oracle.gamma),
                    "--seed",
                    str(cfg.seed),
                    "--out",
                    dataset,
                ),
                "oracle.log",
            )
        ora = cfg.oracle
        if not ora.control_arch:
            self._run(
                "oracle pretrain",
                self._py(
                    "sheepshead.training.pretrain_oracle",
                    "pretrain",
                    "--dataset",
                    dataset,
                    "--arch",
                    cfg.arch,
                    "--max-epochs",
                    str(ora.max_epochs),
                    "--patience",
                    str(ora.patience),
                    "--seed",
                    str(cfg.seed),
                    "--out",
                    self.oracle_init,
                ),
                "oracle.log",
            )
            return
        # The offline oracle gate: both layouts at every seed. Its fits are
        # reused on a relaunch, so an interrupted gate resumes.
        gate_json = os.path.join(self.oracle_gate_dir, "gate.json")
        if not os.path.exists(gate_json):
            self._run(
                "oracle offline gate",
                self._py(
                    "sheepshead.training.oracle_gate",
                    "offline",
                    "--dataset",
                    dataset,
                    "--out-dir",
                    self.oracle_gate_dir,
                    "--arch",
                    cfg.arch,
                    "--control-arch",
                    ora.control_arch,
                    "--seeds",
                    ",".join(str(s) for s in ora.gate_seeds),
                    "--dev-max",
                    str(ora.offline_dev_max),
                    "--max-epochs",
                    str(ora.max_epochs),
                    "--patience",
                    str(ora.patience),
                ),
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
                f"({gate_json}). To continue on the control oracle: "
                f"`python -m sheepshead.training.oracle_gate adopt-control --ckpt "
                f"{self.bootstrap_final} --control-arch {ora.control_arch}` and "
                f"copy {self._gate_fit('control')} to {self.oracle_init}. To keep "
                f"the run's own oracle: copy {self._gate_fit('candidate')} to "
                f"{self.oracle_init}. Then relaunch"
            )
        # The first seed's fit, not the better of the seeds (plan D9).
        shutil.copyfile(self._gate_fit("candidate"), self.oracle_init)

    @property
    def oracle_gate_dir(self) -> str:
        return os.path.join(self.run_dir, "oracle", "gate")

    def _gate_fit(self, role: str) -> str:
        """The offline gate's first-seed fit of ``role`` (candidate/control)."""
        return os.path.join(
            self.oracle_gate_dir, f"{role}_s{self.cfg.oracle.gate_seeds[0]}.pt"
        )

    def _online_gate(self) -> Optional[dict]:
        path = os.path.join(self.league_ckpt_dir, "shadow_gate.json")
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
                self.league_ckpt_dir, f"checkpoint_{gate['episode']}.pt"
            )
            raise NeedsReview(
                f"online oracle gate FAILED at episode {gate['episode']:,}: "
                + "; ".join(gate["failures"])
                + ". To continue on the control oracle: `python -m "
                f"sheepshead.training.oracle_gate adopt-control --ckpt {ckpt} "
                f"--control-arch {self.cfg.oracle.control_arch}`, then "
                "relaunch. To keep the run's own oracle: relaunch"
            )

    # ------------------------------------------------------------------ #
    # Phase 2: league
    # ------------------------------------------------------------------ #
    def league_trainer_cmd(self, g: int, resume: str) -> list[str]:
        cfg = self.cfg
        cmd = self._py(
            "sheepshead.training.train_ppo",
            "--phase",
            "league",
            "--resume",
            resume,
            "--run-name",
            f"{cfg.run_name}/league",
            "--league-dir",
            os.path.join(self.league_dir, "league"),
            "--until",
            str(self.boundary(g)),
            "--save-interval",
            str(cfg.league.save_interval),
            "--snapshot-interval",
            str(cfg.league.snapshot_interval),
            "--greedy-eval-interval",
            str(cfg.league.greedy_eval_interval),
            "--greedy-eval-games",
            str(cfg.league.greedy_eval_games),
            "--entropy-play-floor",
            str(cfg.league.entropy_play_floor),
            *self._worker_flags(cfg.league.worker_device, cfg.league.worker_compile),
        )
        if cfg.league.update_interval:
            cmd += ["--update-interval", str(cfg.league.update_interval)]
        if g == 1:
            # Generation 1: seeded population, fixed entropy coefficients
            # (the controller attaches at the boundary), and the pretrained
            # oracle when starting from the bootstrap. A relaunch from one of
            # the generation's own checkpoints carries a trained oracle,
            # which --oracle-init would overwrite with the pretrain fit (and
            # could not load at all after adopt-control changed the layout).
            cmd += ["--seed-checkpoints", self.seeds_glob, "--no-entropy-controller"]
            if episode_of(resume) == 0:
                cmd += ["--oracle-init", self.oracle_init]
            ora = cfg.oracle
            if ora.control_arch and ora.shadow_until > 0:
                # The online oracle gate: the control oracle as a shadow
                # critic from the offline gate's fit, dropped at its end
                # episode (a restart past it attaches none).
                cmd += [
                    "--shadow-arch",
                    ora.control_arch,
                    "--shadow-init",
                    self._gate_fit("control"),
                    "--shadow-until",
                    str(ora.shadow_until),
                    "--shadow-window",
                    str(ora.shadow_window),
                    "--shadow-ev-margin",
                    str(ora.shadow_ev_margin),
                    "--shadow-sigma-margin",
                    str(ora.shadow_sigma_margin),
                ]
        return cmd

    def _gen_record(self, g: int) -> dict:
        return self.state["league"]["generations"].setdefault(str(g), {})

    def _prev_ckpt(self, g: int) -> str:
        return self.bootstrap_final if g == 1 else self.boundary_ckpt(g - 1)

    def ensure_generation_trained(self, g: int) -> None:
        if os.path.exists(self.boundary_ckpt(g)):
            self.skip(f"league gen {g} training", self.boundary_ckpt(g))
            return
        resume = self._latest_checkpoint_below(
            self.league_ckpt_dir, self.boundary(g)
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
                self.league_trainer_cmd(g, resume),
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
        if not os.path.exists(self.boundary_ckpt(g)):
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
            self.boundary_ckpt(g),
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
            ep = self.boundary(g) - back * self.cfg.league.save_interval
            p = os.path.join(self.league_ckpt_dir, f"checkpoint_{ep}.pt")
            out.append(p if os.path.exists(p) else self.boundary_ckpt(g))
        return out

    def _panel_read(
        self, ckpts: list[str], members: list[str], label: str, npz_name: str
    ) -> Optional[dict]:
        """Anchored-gauntlet endpoint of ``ckpts`` (a 3-checkpoint composite)
        on the ``members`` field; cached in program/<npz_name>."""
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
        panel = cfg.panel or sorted(glob.glob(os.path.join(self.seeds_dir, "*.pt")))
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
        """Convention battery: greedy probes on fixed seeds, means across
        seeds (single reads are luck-of-phase)."""
        path = os.path.join(self.program_dir, f"conventions_{label}.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        from sheepshead.agent.ppo import load_agent
        from sheepshead.eval.health_probe import greedy_health_probe

        cfg = self.cfg.league
        agent = load_agent(ckpt)
        probes = [
            greedy_health_probe(agent, n_games=cfg.convention_probe_games, seed=s)
            for s in CONVENTION_SEEDS[: cfg.convention_probe_seeds]
        ]
        keys = (
            "pick_rate",
            "alone_rate",
            "leaster_rate",
            "t0_trump_lead_rate",
            "partner_trump_lead_rate",
            "called_suit_lead_rate",
            "play_logit_spread_med",
        )
        out: dict = {k: float(np.mean([p[k] for p in probes])) for k in keys}
        # The deterministic aux heads' reads (§5.4): means across seeds, the
        # per-trick series elementwise (what aux_readiness reads).
        for k in AUX_SCALAR_KEYS:
            out[k] = float(np.mean([p[k] for p in probes]))
        for k in AUX_TRICK_KEYS:
            out[k] = [float(np.mean([p[k][t] for p in probes])) for t in range(6)]
        out["probes"] = probes
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        self.log(
            f"conventions {label}: " + "  ".join(f"{k} {out[k]:.1f}" for k in keys)
        )
        return out

    def _health(self, g: int) -> None:
        """Leaster-trend halt on the generation's progress rows (the
        PASS-collapse attractor); greedy-gate streaks are warnings."""
        progress = os.path.join(self.league_ckpt_dir, "training_progress.csv")
        if not os.path.exists(progress):
            return
        lo, hi = self.boundary(g - 1), self.boundary(g)
        leasters = []
        with open(progress) as f:
            for row in csv.DictReader(f):
                if lo < int(row["episode"]) <= hi:
                    leasters.append(float(row["leaster_rate"]))
        if len(leasters) >= 40:
            start = float(np.mean(leasters[:20]))
            end = float(np.mean(leasters[-20:]))
            if end > 0.30 and end > start + 0.10:
                raise NeedsReview(
                    f"gen {g}: leaster rate climbing toward PASS-collapse "
                    f"({start:.2f} -> {end:.2f})"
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
        rec["conventions"] = self._conventions(self.boundary_ckpt(g), f"gen{g}")
        conv = rec["conventions"]
        if conv["partner_trump_lead_rate"] < cfg.partner_trump_lead_min:
            raise NeedsReview(
                f"gen {g}: partner trump lead {conv['partner_trump_lead_rate']:.1f}% "
                f"below the B2 bound {cfg.partner_trump_lead_min}"
            )
        if conv["t0_trump_lead_rate"] > cfg.defender_t0_trump_lead_max:
            raise NeedsReview(
                f"gen {g}: defender t0 trump lead {conv['t0_trump_lead_rate']:.1f}% "
                f"above the B2 bound {cfg.defender_t0_trump_lead_max}"
            )
        if g == 2:
            self._save_state()
            self._tripwire(
                "generation_2",
                self._composite(rec),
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
        decision = decide_handoff(
            history, g, self.state["league"]["step_generation"], rule, aux_ready=ready
        )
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
            raise NeedsReview(f"gen {g}: {decision.reason}: {'; '.join(failures)}")
        return decision.action

    def _entropy_step(self, g: int) -> None:
        path = os.path.join(self.league_ckpt_dir, "entropy_controller.json")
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
        cols = [
            "generation",
            "boundary_episode",
            "h2h_edge",
            "h2h_se",
            "confirm_edge",
            "confirm_se",
            "improving",
            "panel_mean",
            "panel_lo",
            "panel_hi",
            "panel_b_mean",
            "panel_b_lo",
            "panel_b_hi",
            "partner_trump_lead",
            "t0_trump_lead",
            "called_suit_lead",
            "pick_rate",
            "leaster_rate",
            "seen_trump_acc",
            "seen_trump_false_seen",
            "aux_unseen_higher_acc",
            "aux_points_mae",
            "aux_points_exact",
            "aux_secret_acc",
            "aux_ready",
            "decision",
            "train_hours",
        ]
        gens = self.state["league"]["generations"]
        with open(
            os.path.join(self.program_dir, "generations.csv"), "w", newline=""
        ) as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for g in sorted(int(k) for k in gens):
                rec = gens[str(g)]
                if "decision" not in rec:
                    continue
                conv = rec.get("conventions") or {}
                panel = rec.get("panel") or {}
                panel_b = rec.get("panel_b") or {}
                confirm = rec.get("h2h_confirm") or {}
                w.writerow(
                    {
                        "generation": g,
                        "boundary_episode": self.boundary(g),
                        "h2h_edge": f"{rec['h2h']['edge']:.4f}",
                        "h2h_se": f"{rec['h2h']['se']:.4f}",
                        "confirm_edge": f"{confirm['edge']:.4f}" if confirm else "",
                        "confirm_se": f"{confirm['se']:.4f}" if confirm else "",
                        "improving": rec["improving"],
                        "panel_mean": f"{panel['mean']:.4f}" if panel else "",
                        "panel_lo": f"{panel['lo']:.4f}" if panel else "",
                        "panel_hi": f"{panel['hi']:.4f}" if panel else "",
                        "panel_b_mean": f"{panel_b['mean']:.4f}" if panel_b else "",
                        "panel_b_lo": f"{panel_b['lo']:.4f}" if panel_b else "",
                        "panel_b_hi": f"{panel_b['hi']:.4f}" if panel_b else "",
                        "partner_trump_lead": f"{conv.get('partner_trump_lead_rate', 0):.1f}",
                        "t0_trump_lead": f"{conv.get('t0_trump_lead_rate', 0):.2f}",
                        "called_suit_lead": f"{conv.get('called_suit_lead_rate', 0):.1f}",
                        "pick_rate": f"{conv.get('pick_rate', 0):.1f}",
                        "leaster_rate": f"{conv.get('leaster_rate', 0):.1f}",
                        "seen_trump_acc": f"{conv.get('seen_trump_acc', 0):.2f}",
                        "seen_trump_false_seen": f"{conv.get('seen_trump_false_seen', 0):.2f}",
                        "aux_unseen_higher_acc": f"{conv.get('aux_unseen_higher_acc', 0):.2f}",
                        "aux_points_mae": f"{conv.get('aux_points_mae', 0):.3f}",
                        "aux_points_exact": f"{conv.get('aux_points_exact', 0):.2f}",
                        "aux_secret_acc": f"{conv.get('aux_secret_acc', 0):.2f}",
                        "aux_ready": rec.get("aux_ready", ""),
                        "decision": rec["decision"]["action"],
                        "train_hours": f"{rec.get('train_hours', 0.0):.2f}",
                    }
                )

    def run_league(self) -> str:
        """Generations until handoff; returns theta_0 (the handoff checkpoint)."""
        league = self.state["league"]
        if league.get("handoff"):
            return league["handoff"]["checkpoint"]
        g = 1
        while True:
            self.section(
                f"league generation {g}: train to episode {self.boundary(g):,}"
            )
            self.ensure_generation_trained(g)
            action = self.judge_generation(g)
            if action == "handoff":
                settled = settled_generation(g, league["step_generation"])
                ckpt = self.boundary_ckpt(settled)
                league["handoff"] = {"generation": settled, "checkpoint": ckpt}
                self._event(
                    f"HANDOFF after gen {g}: theta_0 = gen {settled} ({ckpt})",
                    decision=True,
                )
                self._save_state()
                self._tripwire(
                    "handoff",
                    self._composite(self._gen_record(settled)),
                    self.cfg.gates.handoff_composite_min,
                    f"handoff (generation {settled}) composite",
                )
                return ckpt
            g += 1

    # ------------------------------------------------------------------ #
    # Phase 3: policy iteration
    # ------------------------------------------------------------------ #
    def _pi_stage_flags(self) -> list[str]:
        pi = self.cfg.policy_iteration
        flags = [
            "--trunk-epochs",
            str(pi.trunk_epochs),
            "--lr",
            str(pi.lr),
            "--lambda-ret",
            str(pi.lambda_ret),
            "--head-epochs",
            str(
                pi.head_epochs if pi.head_epochs is not None else pi.head_epochs_default
            ),
        ]
        for name, val in (
            ("--holdout-frac", pi.holdout_frac),
            ("--buffer-episodes", pi.buffer_episodes),
            ("--batch-segments", pi.batch_segments),
            ("--probe-games", pi.probe_games),
            ("--eta", pi.eta),
        ):
            if val is not None:
                flags += [name, str(val)]
        return flags

    def _cert_flags(self, routed: bool) -> list[str]:
        pi = self.cfg.policy_iteration
        flags = [
            "--cert-games",
            str(pi.cert_games),
            "--cert-seeds",
            str(pi.cert_seeds),
            "--h2h-deals",
            str(pi.cert_h2h_deals),
        ]
        if not (routed and pi.routed_reads):
            flags.append("--no-routed-reads")
        if self.cfg.smoke:
            flags.append("--no-bars")
        return flags

    def run_iteration(self, k: int, theta_k: str) -> tuple[str, dict]:
        """One iteration from theta_k; returns (theta_{k+1}, record)."""
        pi = self.cfg.policy_iteration
        it_dir = self.iter_dir(k)
        corpus_dir = os.path.join(it_dir, "corpus")
        os.makedirs(it_dir, exist_ok=True)
        rec = self.state["policy_iteration"]["iterations"].setdefault(str(k), {})
        rec["theta_k"] = theta_k
        self.section(f"policy iteration {k}: theta_{k - 1} = {theta_k}")
        if not os.path.exists(os.path.join(corpus_dir, "manifest.json")) or (
            self._corpus_incomplete(corpus_dir, pi.games)
        ):
            # --resume continues a partial corpus (an interrupted run) at the
            # games its flushed shards lack, and starts fresh without one.
            cmd = self._py(
                "sheepshead.training.distill_corpus",
                "--resume",
                "--ckpt",
                theta_k,
                "--out-dir",
                corpus_dir,
                "--games",
                str(pi.games),
                "--workers",
                str(self.cfg.num_workers),
                "--seed",
                str(pi.corpus_seed_base + k),
                "--p-base",
                str(pi.p_base),
                "--boost-lead",
                str(pi.boost_lead),
                "--boost-cs",
                str(pi.boost_cs),
                "--p-min",
                str(pi.p_min),
                "--p-max",
                str(pi.p_max),
                "--iters",
                str(pi.iters),
                "--replicates",
                str(pi.replicates),
                "--node-telemetry",
                os.path.join(corpus_dir, "nodes.jsonl"),
            )
            if pi.iters_schedule:
                cmd += ["--iters-schedule", pi.iters_schedule]
            if pi.search_leasters:
                cmd.append("--search-leasters")
            if pi.routed_encoder:
                cmd += ["--routed-encoder", pi.routed_encoder]
            self._run(f"iter {k} corpus", cmd, f"pi_iter{k}.log")
        else:
            self.skip(f"iter {k} corpus", os.path.join(corpus_dir, "manifest.json"))
        self._check_stop(k, "corpus")
        if os.path.exists(os.path.join(it_dir, "distill_best.json")):
            self.skip(
                f"iter {k} target/distill",
                os.path.join(it_dir, "distill_best.json"),
            )
        else:
            self._run(
                f"iter {k} target/distill",
                self._py(
                    "sheepshead.training.policy_iteration",
                    "all",
                    "--corpus-dir",
                    corpus_dir,
                    "--ckpt",
                    theta_k,
                    "--out-dir",
                    it_dir,
                    *self._pi_stage_flags(),
                ),
                f"pi_iter{k}.log",
            )
        self._check_stop(k, "distill")
        cert_path = os.path.join(it_dir, "cert.json")
        if os.path.exists(cert_path):
            self.skip(f"iter {k} cert", cert_path)
        else:
            self._run(
                f"iter {k} cert",
                self._py(
                    "sheepshead.training.policy_iteration",
                    "cert",
                    "--ckpt",
                    theta_k,
                    "--out-dir",
                    it_dir,
                    *self._cert_flags(routed=True),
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
        # fall behind theta_k; and at iteration 1, the play-only tripwire.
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
        if k == 1:
            play_only = cert.get("routed", {}).get("play_only")
            self._tripwire(
                "iter1_play_only",
                play_only["edge"] if play_only else None,
                self.cfg.gates.iter1_play_only_min,
                "iteration-1 play-only gain",
            )
        self._check_stop(k, "cert")
        candidate = cert["candidate"]
        theta_next = self.run_bidding_phase(k, candidate, it_dir, rec)
        self._save_state()
        self._check_stop(k, "bidding")
        rec["theta_next"] = theta_next
        self._save_state()
        return theta_next, rec

    def bidding_trainer_cmd(self, k: int, candidate: str) -> list[str]:
        """The bidding-only PG phase's trainer command (§4.4 step 6): resume
        from ``candidate`` with the play path frozen, league cadence, one
        checkpoint at the end and no population snapshots. The league's
        greedy health probe runs here too (decision log 10-02): with fixed
        coefficients and no controller the bidding heads sharpen as far as
        reward pushes them, and the probe's PICK / ALONE / leaster rates and
        per-head entropy are the telemetry on that rate during the phase,
        not only at the certificate."""
        pi = self.cfg.policy_iteration
        cmd = self._py(
            "sheepshead.training.train_ppo",
            "--phase",
            "bidding",
            "--resume",
            candidate,
            "--run-name",
            f"{self.cfg.run_name}/pi/iter{k}/bidding",
            "--league-dir",
            pi.league_dir or os.path.join(self.league_dir, "league"),
            "--until",
            str(pi.bidding_episodes),
            "--save-interval",
            str(max(pi.bidding_episodes, 1)),
            "--snapshot-interval",
            "0",
            "--greedy-eval-interval",
            str(self.cfg.league.greedy_eval_interval),
            "--greedy-eval-games",
            str(self.cfg.league.greedy_eval_games),
            *self._worker_flags(),
        )
        if self.cfg.league.update_interval:
            cmd += ["--update-interval", str(self.cfg.league.update_interval)]
        return cmd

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
            cmd = self.bidding_trainer_cmd(k, candidate)
            self._run(f"iter {k} bidding phase", cmd, f"pi_iter{k}.log")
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
                    self._py(
                        "sheepshead.training.policy_iteration",
                        "cert",
                        "--ckpt",
                        candidate,
                        "--out-dir",
                        bcert_dir,
                        "--candidate",
                        bidding_final,
                        *self._cert_flags(routed=False),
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
        panel = cfg.panel or sorted(glob.glob(os.path.join(self.seeds_dir, "*.pt")))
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
            it0 = self.iter_dir(0)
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
            shutil.copyfile(theta, release)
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
                "exploitability audit",
                self._py(
                    "sheepshead.training.exploitability_audit",
                    "--main-ckpt",
                    release,
                    "--run-name",
                    f"{cfg.run_name}/final/exploit",
                    "--episodes",
                    str(cfg.final.exploit_episodes),
                    "--gate-deals",
                    str(cfg.final.exploit_gate_deals),
                    "--num-workers",
                    str(cfg.num_workers),
                    "--seed",
                    str(cfg.seed),
                ),
                "final.log",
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
        """The release criterion's reads (operator, 2026-11-22): strength
        against the release reference (clean when not statistically worse:
        edge above -2 SE) and the three convention probes against 1.0's
        final reads (clean within the probe's noise). The third read, the
        called-suit over-trump scan, is a research instrument the operator
        runs on the release; its command is recorded here. All three clean
        means release; anything else is the operator's call. Recorded, not
        enforced."""
        final = self.cfg.final
        review: dict = {"reference": final.release_reference}
        strength = rec.get(f"h2h_vs_{final.release_reference}")
        if strength:
            review["strength"] = {
                **strength,
                "clean": bool(strength["edge"] + 2.0 * strength["se"] >= 0.0),
            }
        conv = rec.get("conventions") or {}
        conventions = {}
        for key, ref in final.convention_references.items():
            if key not in conv:
                continue
            # Lower is better only for the defender's trump lead.
            worse_by = (
                conv[key] - ref if key == "t0_trump_lead_rate" else ref - conv[key]
            )
            conventions[key] = {
                "value": conv[key],
                "reference": ref,
                "clean": bool(worse_by <= final.convention_tolerance),
            }
        if conventions:
            review["conventions"] = conventions
        sampled = rec.get("h2h_sampled_vs_reference")
        if sampled:
            # Not part of the criterion: the deployed comparison awaits a
            # temperature sweep on the release.
            review["sampled_lower_bound"] = dict(sampled)
        review["overtrump_scan"] = (
            "uv run python -m sheepshead.research.scan_called_suit_overtrumps "
            f"--model {release} --num-seeds 4000"
        )
        reads = [review["strength"]["clean"]] if "strength" in review else []
        reads += [c["clean"] for c in conventions.values()]
        review["automated_reads_clean"] = bool(reads) and all(reads)
        if "strength" in review:
            s = review["strength"]
            self._event(
                f"release read, strength vs {final.release_reference}: "
                f"{s['edge']:+.4f}±{s['se']:.4f} -> "
                + ("clean" if s["clean"] else "NOT clean (worse at 2 SE)"),
                decision=True,
            )
        for key, c in conventions.items():
            self._event(
                f"release read, {key}: {c['value']:.2f} against 1.0's "
                f"{c['reference']:.2f} -> " + ("clean" if c["clean"] else "NOT clean"),
                decision=True,
            )
        self._event(
            "release read, called-suit over-trump: run "
            f"`{review['overtrump_scan']}` (hoped no higher than 21.9% overall, "
            "9.5% at trick 0)"
        )
        return review

    def _write_report(self) -> None:
        s = self.state
        lines = [
            f"# Training program report — {self.cfg.run_name}",
            "",
            f"*Regenerated {_now()} — status: **{s['status']}***",
            "",
            "## League generations",
            "",
            "| gen | h2h vs prev | confirm | improving | panel A | panel B | partner | t0 trump | called-suit | seen-trump acc / false-seen | aux ready | decision |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for g in sorted(int(k) for k in s["league"]["generations"]):
            rec = s["league"]["generations"][str(g)]
            if "decision" not in rec:
                continue
            conv = rec.get("conventions") or {}
            panel = rec.get("panel")
            panel_b = rec.get("panel_b")
            confirm = rec.get("h2h_confirm")
            lines.append(
                f"| {g} | {rec['h2h']['edge']:+.4f}±{rec['h2h']['se']:.4f} "
                f"| {(f'{confirm["edge"]:+.4f}±{confirm["se"]:.4f}') if confirm else '—'} "
                f"| {rec['improving']} "
                f"| {(f'{panel["mean"]:+.4f}') if panel else '—'} "
                f"| {(f'{panel_b["mean"]:+.4f}') if panel_b else '—'} "
                f"| {conv.get('partner_trump_lead_rate', 0):.1f} "
                f"| {conv.get('t0_trump_lead_rate', 0):.2f} "
                f"| {conv.get('called_suit_lead_rate', 0):.1f} "
                f"| {conv.get('seen_trump_acc', 0):.2f} / {conv.get('seen_trump_false_seen', 0):.2f} "
                f"| {rec.get('aux_ready', '—')} "
                f"| {rec['decision']['action']} |"
            )
        if s["league"].get("handoff"):
            lines += [
                "",
                f"Handoff: generation {s['league']['handoff']['generation']} "
                f"(`{s['league']['handoff']['checkpoint']}`)",
            ]
        lines += [
            "",
            "## Policy iteration",
            "",
            "| iter | cert h2h vs theta_k | called-suit | bidding phase | panel A | panel B | theta_next |",
            "|---|---|---|---|---|---|---|",
        ]
        for k in sorted(int(x) for x in s["policy_iteration"]["iterations"]):
            rec = s["policy_iteration"]["iterations"][str(k)]
            cert = rec.get("cert")
            if not cert:
                continue
            b = rec.get("bidding_cert")
            lines.append(
                f"| {k} | {cert['h2h']['edge']:+.4f}±{cert['h2h']['se']:.4f} "
                f"| {cert['probe_means']['called_suit_lead_rate']:.1f} "
                f"| {(f'{b["h2h"]["edge"]:+.4f}±{b["h2h"]["se"]:.4f} ' + ('adopted' if rec.get('bidding_adopted') else 'not adopted')) if b else '—'} "
                f"| {(f'{panel["mean"]:+.4f}') if (panel := rec.get('panel')) else '—'} "
                f"| {(f'{panel_b["mean"]:+.4f}') if (panel_b := rec.get('panel_b')) else '—'} "
                f"| `{rec.get('theta_next', '')}` |"
            )
        gates = s.get("oracle_gates") or {}
        if gates:
            lines += ["", "## Oracle gates", ""]
            offline = gates.get("offline")
            if offline:
                lines.append(
                    "- offline: "
                    + (
                        "PASS"
                        if offline["passed"]
                        else f"FAIL {offline['failed_strata']}"
                    )
                    + "; dEV "
                    + ", ".join(f"{k} {v:+.4f}" for k, v in offline["mean_dev"].items())
                )
            online = gates.get("online")
            if online and online.get("evaluated", True):
                lines.append(
                    f"- online (episode {online['episode']:,}): "
                    + ("PASS" if online["passed"] else "FAIL")
                    + f"; EV {online['ev_oracle']:.4f} vs shadow "
                    f"{online['ev_shadow']:.4f}; "
                    + ", ".join(
                        f"{head} adv SD ratio {cell['ratio']:.3f}"
                        for head, cell in online["heads"].items()
                    )
                )
            elif online:
                lines.append(f"- online: not evaluated ({online.get('why')})")
        if s.get("tripwires"):
            lines += [
                "",
                "## Tripwires",
                "",
                "| tripwire | value | floor | |",
                "|---|---|---|---|",
            ]
            for name, t in s["tripwires"].items():
                lines.append(
                    f"| {name} | {t['value']:+.4f} | {t['floor']:+.4f} "
                    f"| {'TRIPPED' if t['tripped'] else 'clear'} |"
                )
        lines += ["", "## Phase times", "", "```"]
        lines += self.phase_time_lines()
        lines += ["```", "", "## Final", ""]
        for key, val in s["final"].items():
            if key.startswith("h2h_vs_"):
                lines.append(f"- {key}: {val['edge']:+.4f}±{val['se']:.4f}")
        for key, label in (("panel", "PANEL-A"), ("panel_b", "PANEL-B")):
            val = s["final"].get(key)
            if val:
                lines.append(
                    f"- {label}: {val['mean']:+.4f} [{val['lo']:+.4f}, {val['hi']:+.4f}]"
                )
        conv = s["final"].get("conventions")
        if conv:
            lines.append(
                "- conventions (4 x 1000 greedy games): "
                f"called-suit {conv.get('called_suit_lead_rate', 0):.1f}, "
                f"partner trump {conv.get('partner_trump_lead_rate', 0):.1f}, "
                f"t0 trump {conv.get('t0_trump_lead_rate', 0):.2f}, "
                f"pick {conv.get('pick_rate', 0):.1f}, "
                f"leaster {conv.get('leaster_rate', 0):.1f}"
            )
        review = s["final"].get("release_review")
        if review:
            strength = review.get("strength")
            if strength:
                lines.append(
                    f"- release read, strength vs {review['reference']}: "
                    f"{strength['edge']:+.4f}±{strength['se']:.4f} "
                    f"({'clean' if strength['clean'] else 'NOT clean'})"
                )
            for key, c in (review.get("conventions") or {}).items():
                lines.append(
                    f"- release read, {key}: {c['value']:.2f} vs 1.0's "
                    f"{c['reference']:.2f} ({'clean' if c['clean'] else 'NOT clean'})"
                )
            lines.append(
                f"- release read, over-trump scan (operator): `{review['overtrump_scan']}`"
            )
            sampled = review.get("sampled_lower_bound")
            if sampled:
                lines.append(
                    f"- sampled h2h vs {review['reference']}, both under its "
                    f"deployed sampling (lower bound, informational): "
                    f"{sampled['edge']:+.4f}±{sampled['se']:.4f}"
                )
        if s["final"].get("release"):
            lines.append(f"- release: `{s['final']['release']}`")
        if "exploit_audit" in s["final"]:
            a = s["final"]["exploit_audit"]
            lines.append(
                f"- exploitability audit: {a['edge']:+.4f}±{a['se']:.4f} "
                f"({'exploitable' if a['passed'] else 'gate not cleared'})"
            )
        if s["events"]:
            lines += ["", "## Event log", ""]
            lines += [f"- {e['time']}: {e['msg']}" for e in s["events"][-60:]]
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
                    f"{cfg.bootstrap.episodes:,} episodes -> {self.bootstrap_final}",
                )
                self.ensure_bootstrap()
                self.bootstrap_tripwire()
                self.end_phase("bootstrap")
                self._check_phase_stop("bootstrap")
                self.begin_phase(
                    "oracle",
                    f"{cfg.oracle.episodes:,} episodes -> {self.oracle_init}",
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
                f"{pi.games:,} policy-sampled games/iteration ("
                + (
                    "leasters searched"
                    if pi.search_leasters
                    else "leasters on retention"
                )
                + f", eta {pi.eta:g}) at {pi.iters} iters"
                + (f" ({pi.iters_schedule})" if pi.iters_schedule else "")
                + f", {pi.trunk_epochs} trunk epochs @ {pi.lr:g}, lambda_ret {pi.lambda_ret:g}",
                f"stop: play-only gain < {pi.stop_se_multiple:g} SE for "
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
        metavar="bootstrap|oracle|iter<k>.<stage>",
        help="pause after the bootstrap, after oracle pretraining and its "
        "offline gate, or after a phase-3 boundary (corpus, distill, cert, "
        "bidding) for operator work; re-run without it to resume",
    )
    return p.parse_args(argv)


STOP_STAGES = ("corpus", "distill", "cert", "bidding")
STOP_PHASES = ("bootstrap", "oracle")


def _validate_stop_after(value: str | None) -> str | None:
    if value is None or value in STOP_PHASES:
        return value
    head, _, stage = value.partition(".")
    if not (head.startswith("iter") and head[4:].isdigit() and stage in STOP_STAGES):
        raise SystemExit(
            f"--stop-after must be {'|'.join(STOP_PHASES)} or "
            f"iter<k>.<{'|'.join(STOP_STAGES)}>, got {value!r}"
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
                + " ".join(program.league_trainer_cmd(1, "<bootstrap final>"))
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
