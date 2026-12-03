"""Two reads of one node set compared cell by cell, and what the
comparison says about each family.

A cell's change is the mean, over its nodes, of the arm's deployed
probability of the named play minus the base's. Nodes of one deal share
its cards, so the interval comes from resampling whole deals. A cell FELL
when the interval's upper end is below zero and ROSE when its lower end
is above zero (each a one-sided 95% test).

A family is then one of:

- GAINING: the wrong cell fell and the control did not.
- BLANKET_PUSH: both fell. The policy plays the named card less
  everywhere, which is rigidity and not the distinction the family asks
  for.
- CONTROL_LOST: the control fell and the wrong cell did not.
- WORSE: the wrong cell rose.
- FLAT: none of these.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from sheepshead.eval.blunder_battery.deal_bootstrap import mean_interval
from sheepshead.eval.blunder_battery.families import FAMILIES, Kind
from sheepshead.eval.blunder_battery.node_set import NodeSet
from sheepshead.eval.blunder_battery.policy_read import Read


class Verdict(Enum):
    GAINING = "gaining"
    BLANKET_PUSH = "blanket push"
    CONTROL_LOST = "control lost"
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


def family_verdicts(changes: list[CellChange]) -> dict[str, Verdict]:
    """The verdict of every family that has a wrong cell among ``changes``."""
    verdicts = {}
    for family in FAMILIES:
        by_kind = {c.kind: c for c in changes if c.family == family.name}
        wrong, control = by_kind.get(Kind.WRONG), by_kind.get(Kind.CONTROL)
        if wrong is None:
            continue
        control_fell = control is not None and control.fell
        if wrong.rose:
            verdict = Verdict.WORSE
        elif wrong.fell:
            verdict = Verdict.BLANKET_PUSH if control_fell else Verdict.GAINING
        else:
            verdict = Verdict.CONTROL_LOST if control_fell else Verdict.FLAT
        verdicts[family.name] = verdict
    return verdicts


def _check(node_set: NodeSet, read: Read) -> None:
    if read.node_set_digest != node_set.digest():
        raise ValueError(f"the read of {read.probe} was taken on another node set")


def _cell_index(node_set: NodeSet) -> dict[tuple[str, str], np.ndarray]:
    rows: dict[tuple[str, str], list[int]] = {}
    for i, (_, node) in enumerate(node_set.nodes()):
        rows.setdefault((node.family, node.cell), []).append(i)
    return {key: np.array(r, dtype=int) for key, r in rows.items()}
