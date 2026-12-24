"""The reads around each policy-iteration update (update_reads)."""

import math

import numpy as np
import pytest
import torch

from sheepshead.rl.corpus_rows import TARGETED_SUBDIR
from sheepshead.tests.distill_test_helpers import (
    as_targeted,
    fresh_agent,
    generate_game,
)
from sheepshead.training import update_reads as ur


def _chunk(tmp_path, agent, games, name="chunk"):
    """A targeted corpus of ``games`` played by ``agent``, saved as one."""
    episodes, meta = [], []
    for g in games:
        res = generate_game(agent, game_idx=g)
        episodes += as_targeted(res["episodes"])
        meta.append({"game": g, "mode": res["mode"]})
    out = tmp_path / name / TARGETED_SUBDIR
    out.mkdir(parents=True)
    torch.save({"episodes": episodes, "games": meta}, out / "corpus_0000.pt")
    ckpt = tmp_path / f"{name}.pt"
    agent.save(str(ckpt))
    return str(out), str(ckpt)


def test_the_player_reads_back_its_own_act_time_policy(tmp_path):
    """Read along a corpus it played, a policy gives the probabilities it
    stored as each row's anchor: rows, memory and order line up."""
    agent = fresh_agent()
    targeted, ckpt = _chunk(tmp_path, agent, [3, 4, 5])
    episodes, _ = ur._flatten(targeted)
    read = ur.policy_rows(ckpt, episodes, lambda ev: ev.get("anchor_probs") is not None)
    assert len(read) > 50
    for (e_idx, n), probs in read.items():
        ev = [x for x in episodes[e_idx] if x["kind"] == "action"][n]
        np.testing.assert_allclose(probs, ev["anchor_probs"], atol=1e-5)


def test_the_check_reads_each_policy_and_their_paired_difference(tmp_path):
    agent = fresh_agent()
    targeted, ckpt = _chunk(tmp_path, agent, [3, 4, 5, 6])
    same = ur.check(targeted, ckpt, ckpt)
    assert same["rows"] > 0
    assert same["all"]["in"]["mean"] == pytest.approx(same["all"]["prev"]["mean"])
    assert same["all"]["in_minus_prev"]["mean"] == pytest.approx(0.0, abs=1e-12)
    assert same["all"]["in"]["games"] == 4
    alone = ur.check(targeted, ckpt, None)
    assert "prev" not in alone["all"] and "in_minus_prev" not in alone["all"]


def test_sharpness_of_an_unchanged_policy_is_zero_kl(tmp_path):
    agent = fresh_agent()
    targeted, ckpt = _chunk(tmp_path, agent, [3, 4])
    holdout = tmp_path / "holdout_games.json"
    holdout.write_text('{"targeted": "x", "games": [3]}')
    out = ur.sharpness(targeted, ckpt, ckpt, ckpt, targeted, str(holdout))
    assert out["all"]["rows"] > 0
    assert out["all"]["kl_out_in"] == pytest.approx(0.0, abs=1e-9)
    assert out["fixed"]["all"]["kl_out_theta0"] == pytest.approx(0.0, abs=1e-9)
    assert out["fixed"]["all"]["rows"] < out["all"]["rows"]  # game 3 only
    assert set(out["bidding_kl_out_in"]) <= {"pick", "partner", "bury"}
    assert out["bidding_kl_out_in"]["pick"]["rows"] > 0


def test_clustered_standard_error():
    # Two games: one row of 1, and two rows of 0 and 2 (sums 1 and 2).
    stats = ur.clustered_mean([1.0, 0.0, 2.0], [7, 8, 8])
    assert stats["mean"] == pytest.approx(1.0)
    # Residuals by game: 1 - 1*1 = 0 and 2 - 1*2 = 0.
    assert stats["se"] == pytest.approx(0.0)
    stats = ur.clustered_mean([3.0, 0.0, 0.0], [7, 8, 8])
    resid = (3 - 1) ** 2 + (0 - 2) ** 2
    assert stats["se"] == pytest.approx(math.sqrt(2 * resid) / 3)
    assert ur.clustered_mean([], [])["rows"] == 0
