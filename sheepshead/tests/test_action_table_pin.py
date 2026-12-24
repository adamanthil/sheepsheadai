"""The action table only grows at its end.

Checkpoints and stored corpora name actions by id: a corpus stores each
decision's legal ids and its targets over them, and a checkpoint's call
and pointer heads are indexed through the table. So ids 1-110 are pinned
by their exact names. The King calls added after them (111-113) must leave
a trained policy's scores on every older action unchanged, and a stored
row must densify to the same entries.
"""

import hashlib
import json
import os

import pytest
import torch

from sheepshead.agent.ppo import load_agent
from sheepshead.agent.rollout import episode_records
from sheepshead.eval.blunder_battery.game_walk import walk
from sheepshead.game import ACTION_IDS, ACTIONS, KING_CALL_ACTIONS
from sheepshead.rl.corpus_rows import sorted_valid_to_dense

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "action_pin_deploy.json")
DEPLOY = os.path.join(ROOT, "models", "sheepsheadai-1.1-202611.pt")

# sha256 of "\n".join(ACTIONS[:110]) as of 2026-12-24.
FIRST_110_SHA256 = "8e1f9a4a52599506b0a0f031a358d70033d5a471be34c80745cc290d695da928"


def test_ids_1_to_110_keep_their_names():
    digest = hashlib.sha256("\n".join(ACTIONS[:110]).encode()).hexdigest()
    assert digest == FIRST_110_SHA256


def test_king_calls_take_ids_111_to_113():
    assert KING_CALL_ACTIONS == ["CALL KC", "CALL KS", "CALL KH"]
    assert ACTIONS[110:] == KING_CALL_ACTIONS
    assert [ACTION_IDS[a] for a in KING_CALL_ACTIONS] == [111, 112, 113]


def test_a_stored_row_densifies_to_the_same_entries():
    valid = [78, 90, 104, 110]  # PLAY ids and PLAY UNDER, as a corpus stores them
    probs = [0.1, 0.2, 0.3, 0.4]
    width = len(ACTIONS)
    dense = sorted_valid_to_dense(probs, valid, width)
    assert len(dense) == width == 113
    assert [dense[a - 1] for a in valid] == probs
    assert sum(dense) == pytest.approx(1.0)
    assert dense[110:] == [0.0, 0.0, 0.0]

    def mask(valid_actions, size):
        m = torch.zeros(size, dtype=torch.bool)
        for a in valid_actions:
            m[a - 1] = True
        return m

    event = {
        "kind": "action",
        "state": {},
        "action": 90,
        "log_prob": 0.0,
        "value": 0.0,
        "reward": 0.0,
        "valid_actions": set(valid),
        "has_search_target": True,
        "search_target": probs,
    }
    (record,) = episode_records([event], width, mask)
    assert record["mask"].nonzero().flatten().tolist() == [a - 1 for a in valid]
    assert record["search_target"] == dense
    assert record["action"] == 89


@pytest.mark.skipif(not os.path.exists(DEPLOY), reason="deploy checkpoint not present")
def test_the_deploy_model_scores_every_older_action_as_before():
    """Probabilities over the legal actions along argmax walks, captured at
    67cdb52a (110 actions) with the same checkpoint. The tolerance covers
    BLAS drift between machines, not a change of id."""
    with open(FIXTURE) as f:
        pinned = json.load(f)
    agent = load_agent(DEPLOY)
    assert pinned["checkpoint"] == os.path.basename(DEPLOY)
    for deal in pinned["deals"]:
        n = 0
        # Read each step before the walk acts on it.
        for step, want in zip(
            walk(agent, deal["mode"], deal["seed"], deal["trace"]), deal["probs"]
        ):
            n += 1
            valid = sorted(step.actor.get_valid_action_ids())
            assert valid == sorted(int(a) for a in want)
            probs = step.inference.action_probs[0]
            for a, p in want.items():
                assert float(probs[int(a) - 1]) == pytest.approx(p, abs=1e-5)
        assert n == len(deal["trace"])
