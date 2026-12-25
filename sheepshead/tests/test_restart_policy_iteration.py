"""The one-off restart script's pure parts: which games it researches and
what it changes in state.json and config.json."""

import json
import os
import pathlib
import shutil

import numpy as np
import pytest
import torch

from sheepshead.devtools import restart_policy_iteration as rpi
from sheepshead.game import ACTION_IDS, DECK_IDS
from sheepshead.training.program_config import ProgramConfig


def _call_game(hand: list[str], call: str) -> list[list[dict]]:
    """Five episodes whose seat-1 picker makes ``call`` holding ``hand``."""
    ids = np.zeros(8, dtype=np.uint8)
    ids[: len(hand)] = [DECK_IDS[c] for c in hand]
    valid = {ACTION_IDS["ALONE"], ACTION_IDS["CALL 10C"], ACTION_IDS["CALL AS"]}
    picker = [
        {
            "kind": "action",
            "action": ACTION_IDS["PICK"],
            "valid_actions": {1, 2},
            "state": {},
        },
        {
            "kind": "action",
            "action": ACTION_IDS[call],
            "valid_actions": valid,
            "state": {"hand_ids": ids},
        },
    ]
    return [picker] + [[] for _ in range(4)]


def test_scan_finds_alone_hands_and_three_ace_calls(tmp_path):
    games = [
        (1, "called", ["QC", "AC", "7S", "8H"], "ALONE"),
        (2, "called", ["AC", "AS", "AH", "7S"], "CALL 10C"),
        (3, "called", ["AC", "AS", "AH", "10C"], "ALONE"),
        (4, "called", ["QC", "7C", "7S", "8H"], "CALL AS"),
        (5, "jd", ["QC", "AC", "7S", "8H"], "ALONE"),  # JD: no call to redo
    ]
    episodes, meta = [], []
    for number, mode, hand, call in games:
        episodes += _call_game(hand, call)
        meta.append({"game": number, "mode": mode})
    torch.save({"episodes": episodes, "games": meta}, tmp_path / "corpus_0000.pt")
    found = rpi.scan(str(tmp_path))
    assert found["called_alone"] == [1, 3]
    assert found["three_aces_at_call"] == [2, 3]
    assert found["held_a_ten"] == [3]
    assert found["research"] == [1, 2, 3]


def test_the_state_keeps_everything_but_the_policy_iteration():
    state = {
        "status": "running",
        "phase": "policy_iteration",
        "league": {"handoff": {"checkpoint": "theta0.pt"}},
        "policy_iteration": {"iterations": {"1": {"cert": {}}}, "theta": None},
        "tripwires": {
            "handoff": {"value": 0.1},
            "iter1_leaster": {},
            "iter2_leaster": {},
        },
        "phase_times": {"league": {}, "policy_iteration": {}},
        "events": [{"msg": "kept"}],
    }
    after = rpi.cleared_state(state)
    assert after["policy_iteration"] == {"iterations": {}, "theta": None}
    assert after["tripwires"] == {"handoff": {"value": 0.1}}
    assert after["phase_times"] == {"league": {}}
    assert after["status"] == "paused"
    assert after["league"] == state["league"] and after["events"] == state["events"]
    assert state["policy_iteration"]["iterations"]  # the input is not changed
    lines = "\n".join(rpi.state_changes(state, after))
    assert "remove tripwires iter1_leaster, iter2_leaster" in lines


def test_the_config_gets_this_codes_policy_iteration_section():
    old = json.loads(ProgramConfig(run_name="r").to_json())
    old["recipe"] = "2.0"  # the paused run's
    old["policy_iteration"] = {"games": 8000, "trunk_epochs": 6, "theta_0": None}
    old["league"]["max_generations"] = 7
    after = rpi.new_config(old)
    assert after["league"]["max_generations"] == 7  # other sections untouched
    assert after["recipe"] == "2.1"
    assert '+  "recipe": "2.1",' in rpi._diff(old, after, "config.json")
    pi = after["policy_iteration"]
    assert "games" not in pi and "trunk_epochs" not in pi
    assert pi["update_games"] == 7000 and pi["replicates"] == 1
    assert ProgramConfig.from_dict(after).policy_iteration.window_games == 84_000


def _fake_run(tmp_path, research=True):
    """A run with two policy iterations, an experiment linking into its
    pi/, and a corpus ready to adopt."""
    runs = tmp_path / "runs"
    run = runs / "adopt_test_run"
    (run / "program").mkdir(parents=True)
    theta0 = run / "league" / "checkpoints" / "checkpoint_8.pt"
    theta0.parent.mkdir(parents=True)
    theta0.write_bytes(b"theta0")
    targeted = run / "pi" / "iter1" / "targeted"
    targeted.mkdir(parents=True)
    (targeted / "corpus_0000.pt").write_bytes(b"old targets")
    (run / "program" / "pi_iter1.log").write_text("old log")
    state = {
        "status": "running",
        "phase": "policy_iteration",
        "league": {"handoff": {"checkpoint": str(theta0)}},
        "policy_iteration": {"iterations": {"1": {}, "2": {}}, "theta": None},
        "tripwires": {"handoff": {}, "iter1_leaster": {}},
        "phase_times": {"policy_iteration": {}},
        "events": [],
    }
    (run / "program" / "state.json").write_text(json.dumps(state))
    config = json.loads(ProgramConfig(run_name="adopt_test_run").to_json())
    config["recipe"] = "2.0"  # as the paused run's
    (run / "program" / "config.json").write_text(json.dumps(config))
    experiment = runs / "experiment"
    experiment.mkdir()
    (experiment / "targeted").symlink_to(targeted)
    corpus = tmp_path / "researched"
    corpus.mkdir()
    (corpus / "corpus_0000.pt").write_bytes(b"new corpus")
    cfg = ProgramConfig().policy_iteration
    manifest = {
        "ckpt_sha256_16": rpi.file_sha16(str(theta0)),
        "kept_games": cfg.update_games,
        "config": {"seed": cfg.corpus_seed_base + 1}
        | {key: getattr(cfg, key) for key in rpi.SEARCH_SETTINGS},
    }
    if research:
        manifest["research"] = {
            "complete": True,
            "researched": [1],
            "sampled_from_call": [],
        }
    (corpus / "manifest.json").write_text(json.dumps(manifest))
    return runs, run, corpus


def _adopted(run, runs):
    archive = run / "pi_archive_2.0"
    assert (archive / "pi" / "iter1" / "targeted" / "corpus_0000.pt").exists()
    assert (archive / "program" / "pi_iter1.log").exists()
    assert not (run / "program" / "pi_iter1.log").exists()
    link = runs / "experiment" / "targeted"
    assert os.path.realpath(link) == os.path.realpath(
        archive / "pi" / "iter1" / "targeted"
    )
    assert (link / "corpus_0000.pt").read_bytes() == b"old targets"
    update = run / "pi" / "iter1" / "update1"
    assert (update / "corpus" / "corpus_0000.pt").read_bytes() == b"new corpus"
    record = json.loads((update / "corpus.inputs.json").read_text())
    assert record["data"]["seed"] == 20260903
    state = json.loads((run / "program" / "state.json").read_text())
    assert state["policy_iteration"]["iterations"] == {}
    assert set(state["tripwires"]) == {"handoff"}
    config = json.loads((run / "program" / "config.json").read_text())
    assert config["policy_iteration"]["update_games"] == 7000
    assert config["recipe"] == "2.1"
    assert (
        json.loads((archive / "program" / "config.json").read_text())["recipe"] == "2.0"
    )
    adopted = json.loads((update / "ADOPTED.json").read_text())
    assert adopted["recipes"] == {"through_handoff": "2.0", "policy_iteration": "2.1"}
    assert adopted["archived_paths_note"].startswith(
        f"files in pi_archive_2.0/ that name runs/{run.name}/pi/... mean "
        "pi_archive_2.0/pi/..."
    )
    journal = json.loads((archive / "journal.json").read_text())
    assert journal["done"] == list(rpi.STEPS)
    assert journal["links"][0][0] == str(link)


def test_a_dry_run_changes_nothing_and_lists_the_links(tmp_path):
    runs, run, corpus = _fake_run(tmp_path)
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    lines = rpi.adopt(str(run), str(corpus), apply=False, runs_root=str(runs))
    assert lines[0].startswith("DRY RUN")
    assert not [line for line in lines if line.startswith("BLOCKER")]
    assert any("repoint 1 symlinks" in line for line in lines)
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before


def test_an_unresearched_corpus_is_a_blocker_not_a_crash(tmp_path):
    runs, run, corpus = _fake_run(tmp_path, research=False)
    lines = rpi.adopt(str(run), str(corpus), apply=False, runs_root=str(runs))
    assert (
        "BLOCKER: the corpus was not researched in full (run research first)" in lines
    )


def test_adopt_applies_and_a_second_apply_is_a_no_op(tmp_path):
    runs, run, corpus = _fake_run(tmp_path)
    assert (
        rpi.adopt(str(run), str(corpus), apply=True, runs_root=str(runs))[0]
        == "ADOPTED"
    )
    _adopted(run, runs)
    again = rpi.adopt(str(run), str(corpus), apply=True, runs_root=str(runs))
    assert again[0].startswith("already adopted")


def test_an_apply_cut_short_after_the_moves_finishes_on_the_next(tmp_path, monkeypatch):
    runs, run, corpus = _fake_run(tmp_path)

    def stop(step):
        if step == "moves":
            raise KeyboardInterrupt

    monkeypatch.setattr(rpi, "_after_step", stop)
    with pytest.raises(KeyboardInterrupt):
        rpi.adopt(str(run), str(corpus), apply=True, runs_root=str(runs))
    assert not (run / "pi").exists()  # moved, nothing installed yet
    dry = rpi.adopt(str(run), str(corpus), apply=False, runs_root=str(runs))
    assert "finishes corpus, records, state, config, panels" in dry[0]
    monkeypatch.setattr(rpi, "_after_step", lambda step: None)
    assert (
        rpi.adopt(str(run), str(corpus), apply=True, runs_root=str(runs))[0]
        == "ADOPTED"
    )
    _adopted(run, runs)


def test_an_apply_cut_short_inside_the_corpus_copy_finishes_on_the_next(
    tmp_path, monkeypatch
):
    runs, run, corpus = _fake_run(tmp_path)
    real = shutil.copytree

    def partial(src, dst, **kwargs):
        os.makedirs(dst)
        (pathlib.Path(dst) / "half.pt").write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(rpi.shutil, "copytree", partial)
    with pytest.raises(KeyboardInterrupt):
        rpi.adopt(str(run), str(corpus), apply=True, runs_root=str(runs))
    assert not (run / "pi" / "iter1" / "update1" / "corpus").exists()
    monkeypatch.setattr(rpi.shutil, "copytree", real)
    assert (
        rpi.adopt(str(run), str(corpus), apply=True, runs_root=str(runs))[0]
        == "ADOPTED"
    )
    _adopted(run, runs)
    assert not (run / "pi" / "iter1" / "update1" / "corpus.partial").exists()
    assert not (run / "pi" / "iter1" / "update1" / "corpus" / "half.pt").exists()


def test_finishing_a_part_done_adoption_checks_the_run_is_free_again(
    tmp_path, monkeypatch
):
    runs, run, corpus = _fake_run(tmp_path)

    def stop(step):
        if step == "moves":
            raise KeyboardInterrupt

    monkeypatch.setattr(rpi, "_after_step", stop)
    with pytest.raises(KeyboardInterrupt):
        rpi.adopt(str(run), str(corpus), apply=True, runs_root=str(runs))
    monkeypatch.setattr(rpi, "_after_step", lambda step: None)
    monkeypatch.setattr(
        rpi, "_readers", lambda run_dir: ["123 a process using the run"]
    )
    with pytest.raises(SystemExit, match="cannot finish the adoption"):
        rpi.adopt(str(run), str(corpus), apply=True, runs_root=str(runs))
    state = json.loads((run / "program" / "state.json").read_text())
    assert state["policy_iteration"]["iterations"]  # not rewritten


def test_adopting_through_a_worktrees_runs_link_records_only_real_paths(
    tmp_path, monkeypatch
):
    """Run from a worktree whose runs/ links to the main clone's, adopt
    writes and links nothing through the worktree: removing it later must
    not break a link or a record. theta_0 is stored relative to the repo
    root, as the orchestrator stores it."""
    runs, run, corpus = _fake_run(tmp_path)
    state_path = run / "program" / "state.json"
    state = json.loads(state_path.read_text())
    state["league"]["handoff"]["checkpoint"] = (
        "runs/adopt_test_run/league/checkpoints/checkpoint_8.pt"
    )
    state_path.write_text(json.dumps(state))
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / "runs").symlink_to(runs)
    monkeypatch.chdir(worktree)
    rpi.adopt("runs/adopt_test_run", str(corpus), apply=True)
    _adopted(run, runs)
    archive = run / "pi_archive_2.0"
    update = run / "pi" / "iter1" / "update1"
    written = "\n".join(
        path.read_text()
        for path in (
            archive / "journal.json",
            update / "ADOPTED.json",
            update / "corpus.inputs.json",
        )
    )
    assert "worktree" not in written
    for link in (runs / "experiment").iterdir():
        assert "worktree" not in os.readlink(link)
    journal = json.loads((archive / "journal.json").read_text())
    assert journal["run"] == os.path.realpath(run)
    assert journal["links"][0][2].startswith(os.path.realpath(run))
    adopted = json.loads((update / "ADOPTED.json").read_text())
    assert (
        adopted["theta_0"] == "runs/adopt_test_run/league/checkpoints/checkpoint_8.pt"
    )
    assert adopted["theta_0_sha16"] == rpi.file_sha16(
        str(run / "league" / "checkpoints" / "checkpoint_8.pt")
    )


def test_adopting_no_corpus_leaves_iteration_1_to_the_run(tmp_path):
    """The archive, the cleared state and the new config as with a corpus,
    but nothing in iteration 1's update directory the orchestrator would
    take for a finished or partial corpus: it searches the update itself."""
    runs, run, _ = _fake_run(tmp_path)
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    lines = rpi.adopt(str(run), None, apply=False, runs_root=str(runs))
    assert lines[0].startswith("DRY RUN")
    assert not [line for line in lines if line.startswith("BLOCKER")]
    assert any(line.startswith("no corpus: the run searches") for line in lines)
    assert not any(line.startswith("researched games") for line in lines)
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before

    assert rpi.adopt(str(run), None, apply=True, runs_root=str(runs))[0] == "ADOPTED"
    update = run / "pi" / "iter1" / "update1"
    assert sorted(p.name for p in update.iterdir()) == ["ADOPTED.json"]
    adopted = json.loads((update / "ADOPTED.json").read_text())
    assert adopted["corpus"] is None and adopted["research"] is None
    assert adopted["recipes"] == {"through_handoff": "2.0", "policy_iteration": "2.1"}
    assert "searches iteration 1 update 1 itself" in adopted["note"]
    archive = run / "pi_archive_2.0"
    assert (archive / "pi" / "iter1" / "targeted" / "corpus_0000.pt").exists()
    state = json.loads((run / "program" / "state.json").read_text())
    assert state["policy_iteration"]["iterations"] == {}
    config = json.loads((run / "program" / "config.json").read_text())
    assert config["recipe"] == "2.1"
    journal = json.loads((archive / "journal.json").read_text())
    assert journal["corpus"] is None and journal["done"] == list(rpi.STEPS)
    again = rpi.adopt(str(run), None, apply=True, runs_root=str(runs))
    assert again[0].startswith("already adopted")


def test_adopt_takes_a_corpus_or_no_corpus_but_not_both(tmp_path):
    for argv in (
        ["adopt", "--run", "r"],
        ["adopt", "--run", "r", "--corpus", "c", "--no-corpus"],
    ):
        with pytest.raises(SystemExit):
            rpi.main(argv)
