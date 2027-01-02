"""Oracle leaf evaluation in the ISMCTS teacher (default-on, 2026-08-10).

Truncated rollout leaves are evaluated by the privileged OracleValueNetwork
on the observer's full-information event stream (legitimate inside a
determinized world). These tests cover the arming logic, the fallback for
agents without an oracle critic, terminal-depth gating, and determinism.
"""

import random

from sheepshead.search.ismcts import ISMCTSTeacher
from sheepshead.tests.ismcts_test_helpers import (
    seeded_agent,
    small_config,
    to_first_play_node,
)


def _search(agent, config, d_rollout=None, game_seed=11):
    game, obs, forced = to_first_play_node(agent, game_seed)
    teacher = ISMCTSTeacher(agent, config)
    res = teacher.search(game, obs, forced, random.Random(7), d_rollout=d_rollout)
    return teacher, res


def test_oracle_leaves_default_on_for_oracleseeded_agent():
    agent = seeded_agent("oracle")
    teacher, res = _search(agent, small_config())
    assert teacher.oracle_leaves()
    assert res["pi"].sum() > 0.99
    assert res["pi_gumbel"] is not None
    assert all(v == v for v in res["root_q"].values())  # finite


def test_limited_agent_falls_back_silently():
    agent = seeded_agent("limited")
    teacher, res = _search(agent, small_config())
    assert not teacher.oracle_leaves()
    assert res["pi"].sum() > 0.99


def test_explicit_limited_override():
    agent = seeded_agent("oracle")
    teacher, res = _search(agent, small_config(leaf_evaluator="limited"))
    assert not teacher.oracle_leaves()
    assert res["pi"].sum() > 0.99


def test_terminal_depth_skips_capture():
    agent = seeded_agent("oracle")
    teacher, res = _search(agent, small_config(), d_rollout=99)
    assert not teacher.oracle_leaves(99)  # no critic leaves possible
    assert res["pi"].sum() > 0.99


def test_oracle_leaf_search_is_deterministic():
    agent = seeded_agent("oracle")
    _, res1 = _search(agent, small_config())
    _, res2 = _search(agent, small_config())
    assert res1["root_q"] == res2["root_q"]
    assert res1["root_n"] == res2["root_n"]


def test_oracle_and_limited_leaves_differ():
    # Same tree seed, different leaf evaluator: values should diverge for a
    # freshly initialized (uncalibrated) pair of critics. Guards against the
    # oracle path silently routing back to the limited critic.
    agent = seeded_agent("oracle")
    _, res_o = _search(agent, small_config())
    _, res_l = _search(agent, small_config(leaf_evaluator="limited"))
    assert res_o["root_q"] != res_l["root_q"]
