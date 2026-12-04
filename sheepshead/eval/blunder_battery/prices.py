"""What each cell is worth, so reads compare in score and not only in
probabilities. Score is what a seat wins or loses in a hand, not card points.

A cell's PRICE is how often its decision comes up times what the named play
scores against the alternative (``value_read``): score per 100 deals for the
acting seat if it always made the play. Policies differ in how often they make
it, so a policy collects the price times its probability.
"""

from __future__ import annotations

import numpy as np

from sheepshead.eval.blunder_battery.families import Family
from sheepshead.eval.blunder_battery.node_set import NodeSet
from sheepshead.eval.blunder_battery.value_read import ValueRead, cell_values

Prices = dict[tuple[str, str], float]


def cell_prices(node_set: NodeSet, values: ValueRead) -> Prices:
    """Score per 100 deals from always making the named play, by (family,
    cell). Cells with no valued node have no price."""
    nodes: dict[tuple[str, str], int] = {}
    for _, node in node_set.nodes():
        nodes[node.family, node.cell] = nodes.get((node.family, node.cell), 0) + 1
    per_100 = 100.0 / node_set.deals_played()
    return {
        (v.family, v.cell): nodes[v.family, v.cell] * per_100 * v.value
        for v in cell_values(node_set, values)
    }


def score_missed(
    family: Family, prices: Prices, rates: dict[tuple[str, str], float]
) -> float | None:
    """Score per 100 deals the policy leaves on the table in ``family``,
    against making the named play exactly where it pays. Where the seat cannot
    see which cell it is in, against the better of always and never. None if
    the family has no price."""
    keys = [(family.name, cell.name) for cell in family.cells]
    keys = [key for key in keys if key in prices]
    if not keys:
        return None
    price = np.array([prices[key] for key in keys])
    rate = np.array([rates[key] for key in keys])
    best = max(price.sum(), 0.0) if family.hidden_split else price.clip(0.0).sum()
    return float(best - price @ rate)
