"""The one-off restart script's pure parts: which games it researches and
what it changes in state.json and config.json."""

import json

import numpy as np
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
    old["policy_iteration"] = {"games": 8000, "trunk_epochs": 6, "theta_0": None}
    old["league"]["max_generations"] = 7
    after = rpi.new_config(old)
    assert after["league"]["max_generations"] == 7  # other sections untouched
    pi = after["policy_iteration"]
    assert "games" not in pi and "trunk_epochs" not in pi
    assert pi["update_games"] == 7000 and pi["replicates"] == 1
    assert ProgramConfig.from_dict(after).policy_iteration.window_games == 84_000
