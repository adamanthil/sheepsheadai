"""The battery's search-gain read (sheepshead/eval/blunder_battery/search_gain)."""

import numpy as np
import pytest
import torch

from sheepshead.agent.ppo import PPOAgent
from sheepshead.eval.blunder_battery import search_gain
from sheepshead.eval.blunder_battery.battery import Battery, search_report
from sheepshead.eval.blunder_battery.node_set import NodeSet
from sheepshead.eval.blunder_battery.search_gain import (
    DECISIONS,
    Gain,
    cross_priced_gain,
    read_search_gain,
)
from sheepshead.game import ACTIONS


def test_searches_that_agree_gain_what_the_policy_misses():
    policy, values = np.array([0.75, 0.25]), np.array([0.0, 2.0])
    assert cross_priced_gain(policy, values, values) == pytest.approx(1.5)


def test_a_lucky_search_earns_nothing():
    """Searches whose best actions the other prices low lose to the policy."""
    policy = np.array([1.0, 0.0, 0.0])
    first, second = np.array([0.0, 1.0, -1.0]), np.array([0.0, -1.0, 1.0])
    assert cross_priced_gain(policy, first, second) == pytest.approx(-1.0)


def test_noise_alone_never_gains():
    rng = np.random.default_rng(0)
    policy = np.full(4, 0.25)
    gains = [cross_priced_gain(policy, *rng.normal(size=(2, 4))) for _ in range(4000)]
    assert np.mean(gains) == pytest.approx(0.0, abs=0.05)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("gain") / "agent.pt"
    PPOAgent(len(ACTIONS), critic_mode="oracle").save(str(path))
    return str(path)


@pytest.mark.slow
def test_read_covers_the_bidding_decisions_and_repeats(checkpoint, monkeypatch):
    monkeypatch.setattr(search_gain, "ITERS", 32)
    assert set(read_search_gain(checkpoint, 6, workers=1)) == set(DECISIONS)
    first, again = (read_search_gain(checkpoint, 2, workers=1) for _ in range(2))
    assert first and first == again


def test_reads_are_kept_and_shown(checkpoint, tmp_path, monkeypatch):
    (tmp_path / "reads").mkdir()
    battery = Battery(tmp_path, NodeSet("driver.pt", (), ()), {}, 0.0)
    assert battery.read_search("a", checkpoint, workers=0) is None
    made = {DECISIONS[0]: Gain(5, 0.25, 0.1)}
    monkeypatch.setattr(
        "sheepshead.eval.blunder_battery.battery.read_search_gain", lambda *_: made
    )
    assert battery.read_search("a", checkpoint, workers=1) == made
    assert battery.read_search("a", checkpoint, workers=0) == made
    with pytest.raises(ValueError, match="is a read of"):
        battery.read_search("a", "other.pt", workers=0)
    text = search_report({"a": made, "b": None})
    assert "+0.250 ± 0.100" in text and "–" in text
