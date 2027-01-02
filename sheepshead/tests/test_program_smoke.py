"""The smoke program end to end: every phase runs, policy iteration as
updates over a two-update window, and a run stopped inside each of an
update's steps resumes to the same artifacts. Both tests continue one run
of the default program, paused after iteration 1, so the phases before
iteration 2 run once for the module."""

import glob
import hashlib
import os
import shutil

import numpy as np
import pytest

from sheepshead.rl.corpus_rows import TARGETED_SUBDIR, load_shard
from sheepshead.training.program_config import ProgramConfig
from sheepshead.training.program_run import NeedsReview
from sheepshead.training.run_training_program import UPDATE_STEPS, Program

pytestmark = pytest.mark.slow

RUN = "smoke"

# The files each update step leaves that a resume must rebuild the same,
# as globs under the update's directory.
OUTPUTS = {
    "corpus": os.path.join("corpus", "corpus_*.pt"),
    "targets": os.path.join(TARGETED_SUBDIR, "corpus_*.pt"),
    "check": "check.json",
    "distill": "distill_epoch*.pt",
    "sharpness": "sharpness.json",
}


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
    paths = glob.glob(os.path.join(up_dir, OUTPUTS[step]))
    assert paths, f"{step} left no {OUTPUTS[step]}"
    return _corpus_sha(paths) if step in ("corpus", "targets") else _sha(paths)


def _cut_short(up_dir: str, step: str) -> None:
    """What an interruption inside ``step`` leaves: its done-marker gone,
    and for the corpus, whose finished shards a resume keeps, no shards."""
    if step == "corpus":
        for path in glob.glob(os.path.join(up_dir, OUTPUTS["corpus"])):
            os.remove(path)
    os.remove(os.path.join(up_dir, UPDATE_STEPS[step]))


@pytest.fixture(scope="module")
def paused_run(tmp_path_factory) -> str:
    """The default smoke run, paused after iteration 1's bidding phase
    (bootstrap, oracle, league and all of iteration 1), kept aside for
    each test to restore."""
    root = tmp_path_factory.mktemp("smoke")
    work = root / "work"
    work.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(work)
        os.makedirs("models")
        cfg = ProgramConfig.smoke_config(RUN)
        cfg.stop_after = "iter1.bidding"
        assert Program(cfg).run() == 0
        assert Program(cfg).state["status"] == "paused"
    shutil.copytree(work, root / "paused", symlinks=True)
    return str(root)


def _continue(paused_run: str, monkeypatch) -> ProgramConfig:
    """The paused run, restored to the directory it ran in, as the working
    directory. Not a copy elsewhere: the run records real paths (an
    update's held-out games name their corpus by one), so a relocated run
    would not leave those games out."""
    work = os.path.join(paused_run, "work")
    shutil.rmtree(work)
    shutil.copytree(os.path.join(paused_run, "paused"), work, symlinks=True)
    monkeypatch.chdir(work)
    return ProgramConfig.smoke_config(RUN)


def _distill_log(cfg: ProgramConfig, k: int, j: int) -> str:
    path = os.path.join("runs", cfg.run_name, "pi", f"iter{k}", f"update{j}")
    with open(os.path.join(path, "policy_iteration.log")) as f:
        return f.read()


def test_the_smoke_program_trains_each_update_on_its_window(paused_run, monkeypatch):
    cfg = _continue(paused_run, monkeypatch)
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
    paused_run, monkeypatch
):
    """Each update step is cut short once, in iteration 2's first update
    (where the window and the check's previous policy both exist): it
    runs, its done-marker is removed as an interruption would leave it,
    and the run halts. Each relaunch rebuilds that step's outputs the same:
    byte for byte, or for a corpus game for game."""
    assert list(OUTPUTS) == list(UPDATE_STEPS), "name each update step's outputs"
    cfg = _continue(paused_run, monkeypatch)
    prefix = "iter 2 update 1 "
    up_dir = os.path.join("runs", cfg.run_name, "pi", "iter2", "update1")
    pending = list(UPDATE_STEPS)
    seen: set[str] = set()
    built: dict[str, str] = {}

    def interrupting(program):
        real = program._run

        def run(label, cmd, log_name):
            real(label, cmd, log_name)
            if not label.startswith(prefix):
                return
            step = label.removeprefix(prefix)
            seen.add(step)
            if pending and step == pending[0]:
                pending.pop(0)
                built[step] = _digest(up_dir, step)
                _cut_short(up_dir, step)
                raise NeedsReview(f"simulated interruption inside {step}")

        program._run = run
        return program

    launches = 0
    while True:
        launches += 1
        assert launches <= len(UPDATE_STEPS) + 1
        rc = interrupting(Program(cfg)).run()
        if rc == 0:
            break
        assert rc == 2
    # Every step the update ran was cut short once: a step missing from
    # UPDATE_STEPS would show here as seen but never interrupted.
    assert seen == set(UPDATE_STEPS)
    assert pending == [] and launches == len(UPDATE_STEPS) + 1
    for step, sha in built.items():
        assert _digest(up_dir, step) == sha, step
