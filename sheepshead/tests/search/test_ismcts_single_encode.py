"""Every decision in a search simulation is encoded once.

The recurrent memory advances once per decision in a real game. A tree leaf
used to be encoded for its priors and then again for the rollout's first
action, from the memory the first encode had already advanced, so that
action was sampled from a memory state no game produces.
"""

import random

import pytest
import torch

from sheepshead.search.ismcts import ISMCTSTeacher, TreeSearch
from sheepshead.tests.ismcts_test_helpers import (
    seeded_agent,
    small_config,
    to_first_play_node,
)


def _recorded_search(d_rollout, critic_mode="oracle"):
    """Run a search and return one row per encode request:
    (simulation, kind, seat, decision fingerprint, memory going in)."""
    agent = seeded_agent(critic_mode)
    game, observer, forced = to_first_play_node(agent)
    teacher = ISMCTSTeacher(agent, small_config(d_rollout=d_rollout))
    rows = []

    class Recording(TreeSearch):
        def _run_network_round(self, requests):
            for req in requests:
                sim = req.sim
                player = sim.world.players[sim.seat - 1]
                decision = (
                    tuple(player.hand),
                    sim.world.cards_played,
                    tuple(sim.valid),
                )
                # The simulation itself, not its id: ids are reused once a
                # finished simulation is collected.
                memory = sim.mem[sim.seat - 1].clone()
                rows.append((sim, req.kind, sim.seat, decision, memory))
            return super()._run_network_round(requests)

    teacher.search_class = Recording
    teacher.search(game, observer, forced, random.Random(7))
    return rows


@pytest.mark.parametrize("d_rollout", [1, 99])
def test_a_rollout_does_not_encode_its_leaf_again(d_rollout):
    rows = _recorded_search(d_rollout)
    seen = set()
    for sim, _kind, seat, decision, _mem in rows:
        assert (id(sim), seat, decision) not in seen
        seen.add((id(sim), seat, decision))
    assert any(kind == "tree" for _, kind, *_ in rows)
    assert any(kind == "world" for _, kind, *_ in rows)


def test_a_leaf_that_bootstraps_hands_its_memory_back():
    """At rollout depth 0 the leaf goes straight to the critic, which encodes
    the same decision: it must start from the memory the leaf started from."""
    rows = _recorded_search(0, critic_mode="limited")
    last_tree = {}
    checked = 0
    for sim, kind, seat, decision, mem in rows:
        if kind == "tree":
            last_tree[id(sim)] = (seat, decision, mem)
        elif kind == "critic" and id(sim) in last_tree:
            tree_seat, tree_decision, tree_mem = last_tree[id(sim)]
            if (tree_seat, tree_decision) == (seat, decision):
                assert torch.equal(mem, tree_mem)
                checked += 1
    assert checked
