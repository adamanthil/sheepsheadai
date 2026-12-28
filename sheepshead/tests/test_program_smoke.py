"""The smoke program end to end (a few minutes each): every phase runs,
policy iteration as updates over a two-update window, and a run stopped
inside each of an update's five steps resumes to the same artifacts."""

import glob
import hashlib
import os

import numpy as np
import pytest

from sheepshead.rl.corpus_rows import load_shard
from sheepshead.training.program_config import ProgramConfig
from sheepshead.training.program_run import NeedsReview
from sheepshead.training.run_training_program import Program

pytestmark = pytest.mark.slow

STEPS = ("corpus", "targets", "check", "distill", "sharpness")


def _sha(paths: list[str]) -> str:
    h = hashlib.sha256()
    for path in sorted(paths):
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def _canonical(x):
    """``x`` in a form whose repr depends only on its content: pickling
    does not (a set's layout follows its insertion history)."""
    if isinstance(x, dict):
        return tuple((str(k), _canonical(v)) for k, v in sorted(x.items(), key=str))
    if isinstance(x, (list, tuple)):
        return tuple(_canonical(v) for v in x)
    if isinstance(x, (set, frozenset)):
        return tuple(sorted(x))
    if isinstance(x, np.ndarray):
        return (str(x.dtype), x.shape, x.tobytes())
    return x


def _corpus_sha(paths: list[str]) -> str:
    """A corpus's games by content, in game order: the shards hold them in
    the order the workers finished them, which a rerun need not repeat."""
    games = {}
    for path in paths:
        shard = load_shard(path)
        for i, meta in enumerate(shard["games"]):
            episodes = shard["episodes"][5 * i : 5 * i + 5]
            games[meta["game"]] = _canonical(episodes)
    return hashlib.sha256(repr(sorted(games.items())).encode()).hexdigest()


def _digest(up_dir: str, step: str) -> str:
    paths = _outputs(up_dir, step)
    return _corpus_sha(paths) if step in ("corpus", "targets") else _sha(paths)


def _outputs(up_dir: str, step: str) -> list[str]:
    """The files a step leaves that a resume must rebuild the same."""
    return {
        "corpus": glob.glob(os.path.join(up_dir, "corpus", "corpus_*.pt")),
        "targets": glob.glob(os.path.join(up_dir, "targeted", "corpus_*.pt")),
        "check": [os.path.join(up_dir, "check.json")],
        "distill": glob.glob(os.path.join(up_dir, "distill_epoch*.pt")),
        "sharpness": [os.path.join(up_dir, "sharpness.json")],
    }[step]


def _cut_short(up_dir: str, step: str) -> None:
    """What an interruption inside ``step`` leaves: its done-marker gone."""
    if step == "corpus":
        for path in glob.glob(os.path.join(up_dir, "corpus", "corpus_*.pt")):
            os.remove(path)
        os.remove(os.path.join(up_dir, "corpus", "manifest.json"))
    elif step == "targets":
        os.remove(os.path.join(up_dir, "targeted", "manifest.json"))
    elif step == "distill":
        os.remove(os.path.join(up_dir, "distill_best.json"))
    else:
        os.remove(os.path.join(up_dir, f"{step}.json"))


def _smoke(tmp_path, monkeypatch) -> ProgramConfig:
    monkeypatch.chdir(tmp_path)
    os.makedirs("models", exist_ok=True)
    return ProgramConfig.smoke_config("smoke")


def _distill_log(cfg: ProgramConfig, k: int, j: int) -> str:
    path = os.path.join("runs", cfg.run_name, "pi", f"iter{k}", f"update{j}")
    with open(os.path.join(path, "policy_iteration.log")) as f:
        return f.read()


def test_the_smoke_program_trains_each_update_on_its_window(tmp_path, monkeypatch):
    cfg = _smoke(tmp_path, monkeypatch)
    assert Program(cfg).run() == 0
    # iter2/update1 replays iter1/update1, without its held-out games, its
    # retention anchors refreshed from the update's starting network.
    log = _distill_log(cfg, 2, 1)
    assert "replay runs/smoke/pi/iter1/update1/targeted" in log
    assert "held-out games left out" in log
    assert "refreshed the replayed retention anchors from --ckpt" in log
    # iter2/update2 replays iter2/update1, and iter1/update1 has left the
    # two-update window.
    log = _distill_log(cfg, 2, 2)
    assert "replay runs/smoke/pi/iter2/update1/targeted" in log
    assert "iter1/update1" not in log
    state = Program(cfg).state
    updates = state["policy_iteration"]["iterations"]["2"]["updates"]
    assert [updates[j]["u"] for j in ("1", "2")] == [2, 3]
    assert all(updates[j]["check"] and updates[j]["sharpness"] for j in ("1", "2"))
    assert state["status"] == "finished"


def test_a_smoke_run_stopped_inside_every_step_resumes_to_the_same_artifacts(
    tmp_path, monkeypatch
):
    """Each of the five steps is cut short once, in iteration 2's first
    update (where the window and the check's previous policy both exist):
    it runs, its done-marker is removed as an interruption would leave it,
    and the run halts. Each relaunch rebuilds that step's outputs the same:
    byte for byte, or for a corpus game for game. The run is 2.0's network
    with its oracle gates on, which the default program leaves off."""
    cfg = _smoke(tmp_path, monkeypatch)
    cfg.arch = "perceiver-recall-v2"
    cfg.oracle.control_arch = "perceiver-recall-v2-gru-oracle"
    up_dir = os.path.join("runs", cfg.run_name, "pi", "iter2", "update1")
    pending = list(STEPS)
    built: dict[str, str] = {}

    def interrupting(program):
        real = program._run

        def run(label, cmd, log_name):
            real(label, cmd, log_name)
            step = label.rsplit(" ", 1)[-1]
            if label.startswith("iter 2 update 1 ") and pending and step == pending[0]:
                pending.pop(0)
                built[step] = _digest(up_dir, step)
                _cut_short(up_dir, step)
                raise NeedsReview(f"simulated interruption inside {step}")

        program._run = run
        return program

    launches = 0
    while True:
        launches += 1
        assert launches <= len(STEPS) + 1
        rc = interrupting(Program(cfg)).run()
        if rc == 0:
            break
        assert rc == 2
    assert pending == [] and launches == len(STEPS) + 1
    for step, sha in built.items():
        assert _digest(up_dir, step) == sha, step
