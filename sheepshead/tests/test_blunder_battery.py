"""The blunder battery's frozen node set and a checkpoint's read on it, on
small random networks (sheepshead/eval/blunder_battery)."""

import pytest
import torch

from sheepshead.agent.ppo import PPOAgent
from sheepshead.eval.blunder_battery.families import FAMILIES
from sheepshead.eval.blunder_battery.node_set import NodeSet, Scan, build
from sheepshead.eval.blunder_battery.policy_read import Read, read
from sheepshead.game import ACTIONS, PARTNER_BY_CALLED_ACE, PARTNER_BY_JD

SCANS = [Scan(PARTNER_BY_CALLED_ACE, 0, 30), Scan(PARTNER_BY_JD, 0, 30)]


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> tuple[str, str]:
    paths = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        path = tmp_path_factory.mktemp("battery") / f"agent{seed}.pt"
        PPOAgent(len(ACTIONS)).save(str(path))
        paths.append(str(path))
    return paths[0], paths[1]


@pytest.fixture(scope="module")
def node_set(checkpoints) -> NodeSet:
    return build(checkpoints[0], SCANS, workers=1)


def test_nodes_are_named_decisions_inside_the_trace(node_set):
    cells = {(f.name, c.name) for f in FAMILIES for c in f.cells}
    assert len(node_set.nodes()) > 20
    assert {d.mode for d in node_set.deals} == {PARTNER_BY_CALLED_ACE, PARTNER_BY_JD}
    for deal, node in node_set.nodes():
        assert (node.family, node.cell) in cells
        assert node.named and node.step < len(deal.trace)
        assert len(deal.trace) == deal.nodes[-1].step + 1


def test_a_node_set_survives_its_file(node_set, tmp_path):
    path = tmp_path / "nodes.jsonl"
    node_set.save(path)
    loaded = NodeSet.load(path)
    assert loaded == node_set and loaded.digest() == node_set.digest()
    assert loaded.deals_played() == 60


def test_the_driver_read_on_its_own_nodes_reproduces_its_play(node_set, checkpoints):
    own = read(checkpoints[0], node_set, workers=1)
    assert own.argmax == [node.driver_named for _, node in node_set.nodes()]
    assert all(0.0 <= p <= 1.0 + 1e-9 for p in own.deployed + own.raw)


def test_another_network_reads_differently_on_the_same_nodes(
    node_set, checkpoints, tmp_path
):
    own = read(checkpoints[0], node_set, workers=1)
    other = read(checkpoints[1], node_set, workers=1)
    assert len(other.raw) == len(own.raw) and other.raw != own.raw
    other.save(tmp_path / "read.json")
    assert Read.load(tmp_path / "read.json") == other


@pytest.mark.slow
def test_worker_processes_give_the_serial_result(node_set, checkpoints):
    assert build(checkpoints[0], SCANS, workers=2) == node_set
    assert read(checkpoints[1], node_set, workers=2) == read(
        checkpoints[1], node_set, workers=1
    )
