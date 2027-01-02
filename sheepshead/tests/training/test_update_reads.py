"""The reads around each policy-iteration update (update_reads)."""

import math

import numpy as np
import pytest
import torch

from sheepshead.game import ACTION_IDS
from sheepshead.rl.corpus_rows import TARGETED_SUBDIR
from sheepshead.tests.distill_test_helpers import (
    as_targeted,
    fresh_agent,
    generate_game,
)
from sheepshead.tests.game_test_utils import decision_row, run_script
from sheepshead.tests.scenario_deals import scenario_a_after_the_bury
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


def test_the_called_suit_miss_leaves_going_alone_out():
    aces = [ACTION_IDS[f"CALL A{suit}"] for suit in "CS"]
    order = sorted([ACTION_IDS["ALONE"], *aces])
    q = {ACTION_IDS["ALONE"]: -1.0, aces[0]: 0.2, aces[1]: 0.1}
    ev = {"valid_actions": set(order), "search_q": [q[a] for a in order]}
    for alone in (0.0, 0.6):
        p = {ACTION_IDS["ALONE"]: alone, **dict.fromkeys(aces, (1 - alone) / 2)}
        got = ur.called_suit_miss(np.array([p[a] for a in order]), ev)
        assert got == pytest.approx(ur.SCORE_PER_Q * 0.05)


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


def _void_row(game_idx=0):
    """Scenario A after 8C, AC: seat 3, void in clubs with trump and fail,
    two defenders behind it. Legal plays, sorted: QH QD JS 9D KS 7S, the
    last two fail."""
    game = scenario_a_after_the_bury()
    run_script(game, [(1, "PLAY 8C"), (2, "PLAY AC")])
    ev = decision_row(game, 3) | {
        "kind": "action",
        "valid_actions": sorted(game.players[2].get_valid_action_ids()),
        "search_target": [0.5, 0.2, 0.1, 0.1, 0.05, 0.05],
        "search_q": [0.1, 0.1, 0.1, 0.1, -0.2, 0.0],
    }
    return (game_idx, 0), game_idx, ev


def test_a_void_follow_reads_its_class_with_a_hand_computed_fail_off():
    key, game, ev = _void_row()
    probs = np.array([0.1, 0.2, 0.3, 0.05, 0.25, 0.1])
    out = ur.void_follow_check([(key, game, ev)], {"in": {key: probs}})
    assert set(out) == set(ur.VOID_FOLLOW_CLASSES)
    behind = out["called_trick/defender_behind"]
    assert behind["rows"] == 1 and behind["games"] == 1
    assert behind["fail_off"]["in"]["mean"] == pytest.approx(0.25 + 0.1)
    assert behind["fail_off"]["target"]["mean"] == pytest.approx(0.05 + 0.05)
    assert behind["in_minus_target"]["mean"] == pytest.approx(0.35 - 0.10)
    # Missed: 12 * sum p (Q_max - Q) = 12 * (0.25 * 0.3 + 0.1 * 0.1).
    assert behind["miss"]["in"]["mean"] == pytest.approx(12 * (0.075 + 0.01))
    # The other classes are empty and read as such.
    last = out["called_trick/last_defender"]
    assert last["rows"] == 0 and last["fail_off"]["in"]["mean"] is None
    shift = ur.void_follow_shift([(key, game, ev)], {key: probs}, {key: probs / 2})
    assert shift["called_trick/defender_behind"]["fail_off_out"] == pytest.approx(0.175)
    assert shift["other/teammate/untrumped"] == {
        "rows": 0,
        "fail_off_in": None,
        "fail_off_out": None,
    }


def test_the_reads_carry_every_class_even_when_none_has_rows(tmp_path):
    """Corpora collected without oracle states have no void-follow class:
    every class is there, empty, and nothing fails."""
    agent = fresh_agent()
    targeted, ckpt = _chunk(tmp_path, agent, [3, 4])
    checked = ur.check(targeted, ckpt, ckpt)
    assert {v["rows"] for v in checked["void_follows"].values()} == {0}
    holdout = tmp_path / "holdout_games.json"
    holdout.write_text('{"targeted": "x", "games": [3]}')
    sharp = ur.sharpness(targeted, ckpt, ckpt, ckpt, targeted, str(holdout))
    assert set(sharp["void_follows"]) == set(ur.VOID_FOLLOW_CLASSES)
    assert set(sharp["fixed"]["void_follows"]) == set(ur.VOID_FOLLOW_CLASSES)
