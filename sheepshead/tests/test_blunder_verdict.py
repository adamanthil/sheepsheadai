"""The blunder battery's comparison of two reads and its family verdicts
(sheepshead/eval/blunder_battery/verdict.py)."""

import numpy as np
import pytest

from sheepshead.eval.blunder_battery.families import FAMILIES, Kind
from sheepshead.eval.blunder_battery.node_set import Deal, Node, NodeSet, Scan
from sheepshead.eval.blunder_battery.policy_read import Read
from sheepshead.eval.blunder_battery.verdict import (
    Verdict,
    cell_rates,
    compare,
    family_verdicts,
)
from sheepshead.game import PARTNER_BY_CALLED_ACE


def _schmear_set(deals: int) -> NodeSet:
    """``deals`` deals, each with one wrong-cell and one control-cell node."""
    family = next(f for f in FAMILIES if f.name == "schmear")
    wrong = next(c for c in family.cells if c.kind is Kind.WRONG)
    control = next(c for c in family.cells if c.kind is Kind.CONTROL)
    return NodeSet(
        "driver.pt",
        (Scan(PARTNER_BY_CALLED_ACE, 0, deals),),
        tuple(
            Deal(
                PARTNER_BY_CALLED_ACE,
                seed,
                (1, 2, 3),
                (
                    Node(1, "schmear", wrong.name, ("AH",), {}, True),
                    Node(2, "schmear", control.name, ("AH",), {}, True),
                ),
            )
            for seed in range(deals)
        ),
    )


def _read(node_set: NodeSet, wrong: float, control: float, seed: int) -> Read:
    """A read whose wrong and control nodes scatter around exactly the
    given means."""
    rng = np.random.default_rng(seed)
    n = len(node_set.deals)
    noise = rng.normal(0.0, 0.05, size=(n, 2))
    noise -= noise.mean(axis=0)
    p = np.clip(np.array([wrong, control]) + noise, 0.0, 1.0).ravel().tolist()
    return Read("probe.pt", node_set.digest(), p, p, [x > 0.5 for x in p])


@pytest.mark.parametrize(
    "arm, verdict",
    [
        ((0.20, 0.80), Verdict.GAINING),
        ((0.20, 0.60), Verdict.BLANKET_PUSH),
        ((0.40, 0.60), Verdict.CONTROL_LOST),
        ((0.60, 0.80), Verdict.WORSE),
        ((0.40, 0.80), Verdict.FLAT),
    ],
)
def test_family_verdicts(arm, verdict):
    node_set = _schmear_set(200)
    base = _read(node_set, 0.40, 0.80, seed=1)
    changes = compare(node_set, base, _read(node_set, *arm, seed=2))
    assert family_verdicts(changes) == {"schmear": verdict}
    wrong = next(c for c in changes if c.kind is Kind.WRONG)
    assert wrong.nodes == wrong.deals == 200
    assert wrong.lower <= wrong.change <= wrong.upper
    assert wrong.change == pytest.approx(arm[0] - 0.40)


def test_a_read_of_another_node_set_is_refused():
    node_set = _schmear_set(10)
    stranger = _read(_schmear_set(11), 0.4, 0.8, seed=0)
    with pytest.raises(ValueError, match="another node set"):
        compare(node_set, _read(node_set, 0.4, 0.8, seed=0), stranger)


def test_cell_rates_cover_every_node():
    node_set = _schmear_set(50)
    rates = cell_rates(node_set, _read(node_set, 0.4, 0.8, seed=0))
    assert {n for n, _, _ in rates.values()} == {50}
    assert sorted(round(p, 6) for _, p, _ in rates.values()) == [0.4, 0.8]
