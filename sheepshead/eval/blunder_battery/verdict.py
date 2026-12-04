"""Two reads of one node set compared: each cell's change in probability, and
each family's change in points.

A cell's change is the mean, over its nodes, of the arm's deployed
probability of the named play minus the base's. Nodes of one deal share
its cards, so the interval comes from resampling whole deals. A cell FELL
when the interval's upper end is below zero and ROSE when its lower end
is above zero (each a one-sided 95% test).

A family's change adds its cells up at their prices (``points``), so a
control that falls with its wrong cell counts against it, and a rare mistake
weighs little. It is BETTER or WORSE when it is larger than TOLERANCE and its
90% interval excludes zero, and FLAT otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from sheepshead.eval.blunder_battery.deal_bootstrap import mean_interval
from sheepshead.eval.blunder_battery.families import FAMILIES, Kind
from sheepshead.eval.blunder_battery.node_set import NodeSet
from sheepshead.eval.blunder_battery.points import Prices
from sheepshead.eval.blunder_battery.policy_read import Read

# Points per 100 deals. The smallest at which three node sets never gave
# opposite verdicts on one step (Blunder_Battery_202612 section 10).
TOLERANCE = 0.05
# A 90% interval is this many standard errors either side.
Z_90 = 1.645


class Verdict(Enum):
    BETTER = "better"
    WORSE = "worse"
    FLAT = "flat"


@dataclass(frozen=True)
class CellChange:
    family: str
    cell: str
    kind: Kind
    nodes: int
    deals: int
    base: float
    arm: float
    lower: float
    upper: float

    @property
    def change(self) -> float:
        return self.arm - self.base

    @property
    def fell(self) -> bool:
        return self.upper < 0.0

    @property
    def rose(self) -> bool:
        return self.lower > 0.0


def cell_rates(
    node_set: NodeSet, read: Read
) -> dict[tuple[str, str], tuple[int, float, float]]:
    """(nodes, mean deployed probability, argmax rate) of the named play
    per (family, cell)."""
    _check(node_set, read)
    index = _cell_index(node_set)
    deployed, argmax = np.array(read.deployed), np.array(read.argmax, dtype=float)
    return {
        key: (len(rows), float(deployed[rows].mean()), float(argmax[rows].mean()))
        for key, rows in index.items()
    }


def compare(
    node_set: NodeSet, base: Read, arm: Read, seed: int = 0
) -> list[CellChange]:
    """Each cell's change from ``base`` to ``arm``, in family order."""
    _check(node_set, base)
    _check(node_set, arm)
    index = _cell_index(node_set)
    deal_of = np.array(
        [i for i, deal in enumerate(node_set.deals) for _ in deal.nodes], dtype=int
    )
    p_base, p_arm = np.array(base.deployed), np.array(arm.deployed)
    rng = np.random.default_rng(seed)
    changes = []
    for family in FAMILIES:
        for cell in family.cells:
            rows = index.get((family.name, cell.name))
            if rows is None:
                continue
            diff = p_arm[rows] - p_base[rows]
            lower, upper = mean_interval(diff, deal_of[rows], rng)
            changes.append(
                CellChange(
                    family=family.name,
                    cell=cell.name,
                    kind=cell.kind,
                    nodes=len(rows),
                    deals=len(np.unique(deal_of[rows])),
                    base=float(p_base[rows].mean()),
                    arm=float(p_arm[rows].mean()),
                    lower=lower,
                    upper=upper,
                )
            )
    return changes


@dataclass(frozen=True)
class FamilyChange:
    """The family's change from one read to another, in points per 100 deals."""

    family: str
    points: float
    error: float  # standard error; the prices count as exact

    @property
    def verdict(self) -> Verdict:
        if abs(self.points) <= TOLERANCE or abs(self.points) < Z_90 * self.error:
            return Verdict.FLAT
        return Verdict.BETTER if self.points > 0 else Verdict.WORSE


def family_changes(
    node_set: NodeSet, base: Read, arm: Read, prices: Prices
) -> list[FamilyChange]:
    """Every priced family's change from ``base`` to ``arm``."""
    _check(node_set, base)
    _check(node_set, arm)
    diff = np.array(arm.deployed) - np.array(base.deployed)
    deal_of = np.array(
        [i for i, deal in enumerate(node_set.deals) for _ in deal.nodes], dtype=int
    )
    index = _cell_index(node_set)
    changes = []
    for family in FAMILIES:
        total = 0.0
        # Each deal's pull on the total: deals are the independent units.
        pull = np.zeros(len(node_set.deals))
        cells = [k for k in index if k[0] == family.name and k in prices]
        for key in cells:
            rows = index[key]
            mean = diff[rows].mean()
            total += prices[key] * mean
            share = prices[key] * (diff[rows] - mean) / len(rows)
            pull += np.bincount(deal_of[rows], weights=share, minlength=len(pull))
        if cells:
            error = float(np.sqrt(np.square(pull).sum()))
            changes.append(FamilyChange(family.name, float(total), error))
    return changes


def _check(node_set: NodeSet, read: Read) -> None:
    if read.node_set_digest != node_set.digest():
        raise ValueError(f"the read of {read.probe} was taken on another node set")


def _cell_index(node_set: NodeSet) -> dict[tuple[str, str], np.ndarray]:
    rows: dict[tuple[str, str], list[int]] = {}
    for i, (_, node) in enumerate(node_set.nodes()):
        rows.setdefault((node.family, node.cell), []).append(i)
    return {key: np.array(r, dtype=int) for key, r in rows.items()}
