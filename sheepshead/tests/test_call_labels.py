"""Search labels for the partner call: renaming the fail suits, replaying a
labeled deal, and what the stage searches."""

import json

import numpy as np
import pytest

from sheepshead.game import ACTION_IDS, ACTIONS, DECK, TRUMP
from sheepshead.search.decisions import infer_head
from sheepshead.tests.distill_test_helpers import fresh_agent, worker_state
from sheepshead.training import call_labels
from sheepshead.training.call_labels import (
    FAIL_SUIT_RENAMINGS,
    label_deal,
    rename_action,
    rename_card,
    replay_to_call,
)
from sheepshead.training.distill_corpus import clear_worker_state

SEED = 7


@pytest.fixture(scope="module")
def labeled():
    """An untrained agent and the calls it reached in a few dealt hands."""
    agent = fresh_agent()
    agent.stash_action_probs = True
    worker_state(agent)
    labels = [x for x in (label_deal((SEED, d)) for d in range(40)) if x]
    clear_worker_state()
    assert len(labels) >= 8
    return agent, labels


def test_renamings_permute_the_deck_and_the_actions():
    assert len(FAIL_SUIT_RENAMINGS) == 6
    assert all(a == b for a, b in FAIL_SUIT_RENAMINGS[0].items())
    for renaming in FAIL_SUIT_RENAMINGS:
        assert {rename_card(c, renaming) for c in DECK} == set(DECK)
        assert all(rename_card(c, renaming) == c for c in TRUMP)
        ids = {rename_action(a, renaming) for a in range(1, len(ACTIONS) + 1)}
        assert ids == set(range(1, len(ACTIONS) + 1))


def test_rename_action_moves_only_fail_suits():
    swap = {"C": "S", "S": "C", "H": "H"}
    for before, after in (
        ("CALL AC UNDER", "CALL AS UNDER"),
        ("CALL 10S", "CALL 10C"),
        ("UNDER QC", "UNDER QC"),
        ("PLAY UNDER", "PLAY UNDER"),
        ("ALONE", "ALONE"),
    ):
        assert rename_action(ACTION_IDS[before], swap) == ACTION_IDS[after]


def test_labels_are_searched_calls(labeled):
    _, labels = labeled
    for label in labels:
        valid = label["valid_actions"]
        assert infer_head(valid) == "partner" and len(valid) >= 2
        assert len(label["search_q"]) == len(label["anchor_probs"]) == len(valid)
        assert sum(label["anchor_probs"]) == pytest.approx(1.0)
        assert label["public"][-1] == (label["picker"], ACTION_IDS["PICK"])
        json.dumps(label)


def test_replay_reaches_the_labeled_decision(labeled):
    """The replayed opening offers the stored legal calls, and gives the
    policy back its act-time probabilities."""
    agent, labels = labeled
    for label in labels:
        steps = replay_to_call(SEED, label, agent)
        assert steps[-1][1] == label["valid_actions"]
        agent.reset_recurrent_state()
        for state, valid in steps:
            agent.act(state, set(valid), 1)
        got = np.array([agent.last_action_probs[a - 1] for a in steps[-1][1]])
        assert got / got.sum() == pytest.approx(label["anchor_probs"], abs=1e-5)


def test_renamed_replay_renames_the_legal_calls(labeled):
    agent, labels = labeled
    for label in labels:
        for renaming in FAIL_SUIT_RENAMINGS:
            steps = replay_to_call(SEED, label, agent, renaming)
            assert steps[-1][1] == sorted(
                rename_action(a, renaming) for a in label["valid_actions"]
            )


def test_labels_do_not_depend_on_the_order_of_deals(labeled):
    agent, labels = labeled
    worker_state(agent)
    again = label_deal((SEED, labels[-1]["deal"]))
    clear_worker_state()
    assert again == labels[-1]


def test_refuses_to_overwrite(tmp_path):
    (tmp_path / call_labels.LABELS_FILE).write_text("")
    with pytest.raises(SystemExit, match="exists"):
        call_labels.main(["--ckpt", "x", "--out-dir", str(tmp_path), "--deals", "1"])
