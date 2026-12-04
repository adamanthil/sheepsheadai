"""The blunder battery's comparison of two reads and its family verdicts
(sheepshead/eval/blunder_battery/verdict.py)."""

import numpy as np
import pytest

from sheepshead.eval.blunder_battery.families import FAMILIES, Kind
from sheepshead.eval.blunder_battery.node_set import Deal, Node, NodeSet, Scan
from sheepshead.eval.blunder_battery.points import cell_prices, points_missed
from sheepshead.eval.blunder_battery.policy_read import Read
from sheepshead.eval.blunder_battery.value_read import ValueRead
from sheepshead.eval.blunder_battery.verdict import (
    FamilyChange,
    Verdict,
    cell_rates,
    compare,
    family_changes,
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


PRICES = {("schmear", "partner_wins"): -2.0, ("schmear", "defenders_winning"): 1.0}


@pytest.mark.parametrize(
    "arm, points, verdict",
    [
        ((0.20, 0.80), +0.4, Verdict.BETTER),  # the mistake fell
        ((0.20, 0.40), 0.0, Verdict.FLAT),  # so did the control, as much in points
        ((0.40, 0.60), -0.2, Verdict.WORSE),  # only the control fell
        ((0.60, 0.80), -0.4, Verdict.WORSE),
        ((0.38, 0.80), +0.04, Verdict.FLAT),  # real, but under the tolerance
    ],
)
def test_a_family_changes_by_its_cells_in_points(arm, points, verdict):
    node_set = _schmear_set(200)
    base = _read(node_set, 0.40, 0.80, seed=1)
    read = _read(node_set, *arm, seed=2)
    (change,) = family_changes(node_set, base, read, PRICES)
    assert change.family == "schmear"
    assert change.points == pytest.approx(points, abs=1e-6)
    assert change.verdict is verdict


def test_a_noisy_change_is_flat():
    assert FamilyChange("schmear", 0.30, 0.10).verdict is Verdict.BETTER
    assert FamilyChange("schmear", 0.30, 0.20).verdict is Verdict.FLAT


def test_a_familys_error_counts_deals_not_nodes():
    """Two cells that always move together are one draw per deal: the error is
    that of their sum, not of independent parts."""
    node_set = _schmear_set(400)
    noise = np.random.default_rng(0).normal(0.0, 0.1, size=400)
    moved = np.repeat(noise, 2).tolist()  # both nodes of a deal alike
    base = Read("a.pt", node_set.digest(), [0.0] * 800, [0.0] * 800, [False] * 800)
    arm = Read("b.pt", node_set.digest(), moved, moved, [False] * 800)
    prices = {key: 1.0 for key in PRICES}
    (change,) = family_changes(node_set, base, arm, prices)
    assert change.error == pytest.approx(2 * noise.std() / 20, rel=1e-6)


def test_cells_compare_in_probability():
    node_set = _schmear_set(200)
    base = _read(node_set, 0.40, 0.80, seed=1)
    changes = compare(node_set, base, _read(node_set, 0.20, 0.80, seed=2))
    wrong = next(c for c in changes if c.kind is Kind.WRONG)
    assert wrong.fell and wrong.nodes == wrong.deals == 200
    assert wrong.lower <= wrong.change <= wrong.upper
    assert wrong.change == pytest.approx(-0.20)


def test_cells_are_priced_by_how_often_they_come_up():
    """100 deals with one node per cell each: 100 decisions per 100 deals."""
    node_set = _schmear_set(100)
    rows = list(range(200))
    scores = [-2.0 if row % 2 == 0 else 1.0 for row in rows]  # wrong, control
    values = ValueRead(
        "a.pt", "b.pt", node_set.digest(), rows, [1] * 200, ["AH"] * 200,
        ["7H"] * 200, scores, [0.0] * 200,
    )  # fmt: skip
    prices = cell_prices(node_set, values)
    assert prices == pytest.approx({key: 100 * v for key, v in PRICES.items()})


def test_points_missed():
    schmear = next(f for f in FAMILIES if f.name == "schmear")
    rates = {key: 0.25 for key in PRICES}
    # Best: never the mistake (0), always the control (+1). Played a quarter of
    # the time, the two come to -0.5 + 0.25.
    assert points_missed(schmear, PRICES, rates) == pytest.approx(1.25)
    gamble = next(f for f in FAMILIES if f.name == "speculative_schmear")
    prices = {
        (gamble.name, "beater_behind"): 3.0,
        (gamble.name, "no_beater_behind"): -1.0,
    }
    half = {key: 0.5 for key in prices}
    # The seat cannot tell the cells apart: always (+2) is the best it can do.
    assert points_missed(gamble, prices, half) == pytest.approx(1.0)
    assert points_missed(gamble, {}, half) is None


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
