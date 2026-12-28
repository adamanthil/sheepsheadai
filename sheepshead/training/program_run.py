"""A training program's run directory and the bookkeeping every phase
shares: where each artifact lives, the atomic state file and event list,
program.log, the single-writer lock, launching a stage subprocess, phase
timing, and tripwires. Nothing here knows what a phase does.
"""

from __future__ import annotations

import fcntl
import glob
import json
import os
import shutil
import subprocess
import time

from sheepshead.training.program_config import ProgramConfig
from sheepshead.training.train_ppo import episode_of

# The tree this module was imported from. Stages run its code, whatever the
# working directory or the environment's editable install names.
_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


class StopAfter(Exception):
    """The ``stop_after`` boundary was reached: pause for operator work."""


def copy_atomically(src: str, dst: str) -> None:
    """Copy ``src`` to ``dst`` so that ``dst`` is never a partial file: the
    run reads a file's existence as its stage being done."""
    tmp = dst + ".tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


class NeedsReview(Exception):
    """The run must halt for operator judgment."""


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def hours_since(stamp: str) -> float:
    return (
        time.time() - time.mktime(time.strptime(stamp, "%Y-%m-%d %H:%M:%S"))
    ) / 3600.0


def fmt_hours(hours: float) -> str:
    if hours < 1.0:
        return f"{hours * 60:.0f} min"
    if hours < 48.0:
        return f"{hours:.1f} h"
    return f"{hours / 24:.1f} d ({hours:.0f} h)"


def latest_checkpoint_below(ckpt_dir: str, limit: int) -> str | None:
    """The trainer checkpoint in ``ckpt_dir`` with the highest episode
    below ``limit``: where an interrupted stage resumes."""
    best_ep, best = -1, None
    for p in glob.glob(os.path.join(ckpt_dir, "checkpoint_*.pt")):
        ep = episode_of(p)
        if ep < limit and ep > best_ep:
            best_ep, best = ep, p
    return best


class RunPaths:
    """Where a run keeps each artifact, under ``runs/<run-name>/``."""

    def __init__(self, cfg: ProgramConfig):
        self._cfg = cfg
        self.run_dir = os.path.join("runs", cfg.run_name)
        self.program_dir = os.path.join(self.run_dir, "program")
        self.bootstrap_dir = os.path.join(self.run_dir, "bootstrap")
        self.bootstrap_ckpt_dir = os.path.join(self.bootstrap_dir, "checkpoints")
        self.bootstrap_final = os.path.join(self.bootstrap_dir, "final.pt")
        self.seeds_dir = os.path.join(self.run_dir, "seeds")
        self.seeds_glob = os.path.join(self.seeds_dir, "*.pt")
        self.oracle_dataset = os.path.join(self.run_dir, "oracle", "dataset.pt")
        self.oracle_init = os.path.join(self.run_dir, "oracle", "oracle_init.pt")
        self.oracle_gate_dir = os.path.join(self.run_dir, "oracle", "gate")
        self.league_dir = os.path.join(self.run_dir, "league")
        self.league_ckpt_dir = os.path.join(self.league_dir, "checkpoints")
        self.league_members_dir = os.path.join(self.league_dir, "league")
        self.final_dir = os.path.join(self.run_dir, "final")

    def boundary(self, g: int) -> int:
        """The episode at which league generation ``g`` ends."""
        return g * self._cfg.league.generation_episodes

    def boundary_ckpt(self, g: int) -> str:
        return os.path.join(self.league_ckpt_dir, f"checkpoint_{self.boundary(g)}.pt")

    def iter_dir(self, k: int) -> str:
        return os.path.join(self.run_dir, "pi", f"iter{k}")

    def update_dir(self, k: int, j: int) -> str:
        """Update ``j`` of iteration ``k``: its corpus, targets and training."""
        return os.path.join(self.iter_dir(k), f"update{j}")

    def gate_fit(self, role: str) -> str:
        """The offline gate's first-seed fit of ``role`` (candidate/control)."""
        return os.path.join(
            self.oracle_gate_dir, f"{role}_s{self._cfg.oracle.gate_seeds[0]}.pt"
        )


class ProgramRun:
    def __init__(self, cfg: ProgramConfig):
        self.cfg = cfg
        self.paths = RunPaths(cfg)
        self.run_dir = self.paths.run_dir
        self.program_dir = self.paths.program_dir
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
        stamp = now()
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
            times["started"] = now()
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
                f"({fmt_hours(times['wall_hours'])} wall clock)"
            )
            return
        times["finished"] = now()
        times["wall_hours"] = hours_since(times["started"])
        self.log(
            f"✔ {self.PHASE_TITLES[name]} complete: "
            f"{fmt_hours(times['wall_hours'])} wall clock since {times['started']}"
            f" (stages ran {fmt_hours(times.get('stage_hours', 0.0))})"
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
            wall_s = fmt_hours(wall) if wall is not None else "in progress"
            lines.append(
                f"{name:17s} {wall_s:>16s} wall   stages {fmt_hours(times.get('stage_hours', 0.0)):>12s}"
                f"   {times['started']} -> {times.get('finished', '…')}"
            )
        started = self.state.get("started")
        if started:
            lines.append(
                f"{'program':17s} {fmt_hours(hours_since(started)):>16s} wall   since {started}"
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
            "started": now(),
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
        tmp = self._config_path() + ".tmp"
        with open(tmp, "w") as f:
            f.write(self.cfg.to_json())
        os.replace(tmp, self._config_path())

    def _event(
        self, msg: str, log_msg: str | None = None, decision: bool = False
    ) -> None:
        """Record ``msg`` in the state's event list (plain, what report.md
        shows) and write ``log_msg`` (default ``msg``) to program.log;
        ``decision`` marks a line the operator would look for first."""
        self.state["events"].append({"time": now(), "msg": msg})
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
        text = f"orchestrator pid {os.getpid()} since {now()}\n"
        if stage:
            text += f"stage {stage} since {now()}\n"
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
                env=dict(os.environ, PYTHONPATH=_REPO_ROOT),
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
            "time": now(),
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

    def _halt_once(self, name: str, message: str):
        """Halt for review on a condition a relaunch would only find
        again: the first time it is recorded and raised, and the
        operator's relaunch continues past it with the halt on record."""
        seen = self.state.setdefault("halts", {})
        if name in seen:
            self.log(f"↷ {message}; continuing on the operator's relaunch")
            return
        seen[name] = {"message": message, "time": now()}
        self._save_state()
        raise NeedsReview(f"{message}; relaunch to continue")
