"""The blunder battery's frozen node set and a checkpoint's read on it, on
small random networks (sheepshead/eval/blunder_battery). Slow throughout:
every test reads the node set, which plays real games to build."""

import pytest
import torch

from sheepshead.agent.ppo import PPOAgent
from sheepshead.eval.blunder_battery.families import FAMILIES
from sheepshead.eval.blunder_battery.game_walk import cached_agent, play_out
from sheepshead.eval.blunder_battery.node_set import NodeSet, Scan, build
from sheepshead.eval.blunder_battery.policy_read import Read, read
from sheepshead.eval.blunder_battery.value_read import (
    ValueRead,
    cell_values,
    sample_rows,
    value_read,
)
from sheepshead.game import ACTION_LOOKUP, ACTIONS, PARTNER_BY_CALLED_ACE, PARTNER_BY_JD

pytestmark = pytest.mark.slow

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


def test_sampling_caps_every_cell(node_set):
    rows = sample_rows(node_set, per_cell=3)
    nodes = node_set.nodes()
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        key = (nodes[row][1].family, nodes[row][1].cell)
        counts[key] = counts.get(key, 0) + 1
    assert rows == sorted(set(rows)) and max(counts.values()) == 3
    assert set(counts) == {(n.family, n.cell) for _, n in nodes}


def test_the_drivers_own_arm_scores_its_own_game(node_set, checkpoints, tmp_path):
    driver = checkpoints[0]
    rows = sample_rows(node_set, per_cell=2)
    values = value_read(driver, driver, node_set, rows, workers=1)
    nodes = node_set.nodes()
    for i, row in enumerate(values.rows):
        deal, node = nodes[row]
        assert values.named_card[i] in node.named
        assert values.other_card[i] not in node.named
        # The driver's own card is one of the two arms, and that arm is
        # the game the driver plays by itself.
        own_card = ACTION_LOOKUP[deal.trace[node.step]][5:]
        own_game = play_out(cached_agent(driver), deal.mode, deal.seed, [])
        own_score = own_game.players[values.seat[i] - 1].get_score()
        if own_card == values.named_card[i]:
            assert values.named_score[i] == own_score
        else:
            assert own_card == values.other_card[i]
            assert values.other_score[i] == own_score
    values.save(tmp_path / "value.json")
    assert ValueRead.load(tmp_path / "value.json") == values
    cells = cell_values(node_set, values)
    assert sum(c.nodes for c in cells) == len(rows)
    assert all(c.lower <= c.value <= c.upper for c in cells if c.nodes > 1)


def test_worker_processes_give_the_serial_result(node_set, checkpoints):
    assert build(checkpoints[0], SCANS, workers=2) == node_set
    assert read(checkpoints[1], node_set, workers=2) == read(
        checkpoints[1], node_set, workers=1
    )
