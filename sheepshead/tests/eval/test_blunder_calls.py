"""The battery's suit-call read and its one-command report
(sheepshead/eval/blunder_battery: call_preference, battery)."""

import json

import pytest
import torch

from sheepshead.agent.ppo import PPOAgent
from sheepshead.eval.blunder_battery.__main__ import main
from sheepshead.eval.blunder_battery.call_preference import (
    RENAMINGS,
    CallHand,
    call_hands,
    lone_holdings,
    read_calls,
    summarize,
)
from sheepshead.eval.blunder_battery.node_set import Scan, build
from sheepshead.game import ACTIONS, PARTNER_BY_CALLED_ACE

TRUMPS = ["QC", "QS", "JD", "AD", "9D"]


def test_lone_holdings_need_one_low_and_one_point_card():
    assert lone_holdings([*TRUMPS, "7C", "10S", "AH"]) == ("C", "S")
    assert lone_holdings([*TRUMPS, "KH", "9S", "8D"]) == ("S", "H")
    assert lone_holdings([*TRUMPS, "7C", "8S", "AH"]) is None
    assert lone_holdings([*TRUMPS, "7C", "8C", "10S"]) is None
    assert lone_holdings([*TRUMPS, "7C", "10S", "KH"]) is None


def _shares(prefer):
    """A policy's low-suit shares where ``prefer`` scores (name, is low)."""
    rows = []
    hands = (CallHand(1, 1, "C", "S"), CallHand(2, 1, "H", "C"))
    for hand in hands:
        rows.append([])
        for names in RENAMINGS:
            low = prefer(names[hand.low_suit], True)
            point = prefer(names[hand.point_suit], False)
            rows[-1].append(float(low > point) if low != point else 0.5)
    return summarize(hands, rows)


def test_a_policy_with_a_favorite_suit_ignores_its_holding():
    read = _shares(lambda name, low: "CSH".index(name))
    assert read.low_suit == 0.5
    assert read.suit_order == {"H over C": 1.0, "H over S": 1.0, "S over C": 1.0}


def test_a_policy_that_reads_its_holding_has_no_favorite_suit():
    read = _shares(lambda name, low: low)
    assert read.low_suit == 1.0
    assert set(read.suit_order.values()) == {0.5}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("calls") / "agent.pt"
    PPOAgent(len(ACTIONS)).save(str(path))
    return str(path)


def test_a_network_is_read_on_every_hand(checkpoint):
    read = read_calls(checkpoint, 4, workers=1)
    assert len(call_hands(4)) == 4 and read.hands <= 4
    assert 0.0 <= read.low_suit <= 1.0


@pytest.mark.slow
def test_run_reports_every_part_and_keeps_its_reads(
    checkpoint, tmp_path, capsys, monkeypatch
):
    monkeypatch.setattr("sheepshead.eval.blunder_battery.battery.CALL_HANDS", 4)
    nodes = build(checkpoint, [Scan(PARTNER_BY_CALLED_ACE, 0, 30)], workers=1)
    nodes.save(tmp_path / "nodes.jsonl")
    cells = sorted({(n.family, n.cell) for _, n in nodes.nodes()})
    prices = {"cells": [[f, c, -1.0] for f, c in cells], "wrong_call": 2.0}
    (tmp_path / "prices.json").write_text(json.dumps(prices))
    command = ["run", "--battery", str(tmp_path), "--workers", "1"]
    main([*command, f"a={checkpoint}"])
    first = capsys.readouterr().out
    assert "**total**" in first and "wrong_suit_call" in first and "S over C" in first
    monkeypatch.setattr("sheepshead.eval.blunder_battery.battery.read", None)
    main([*command, f"a={checkpoint}"])
    assert capsys.readouterr().out == first
    with pytest.raises(ValueError, match="is a read of"):
        main([*command, "a=other.pt"])
