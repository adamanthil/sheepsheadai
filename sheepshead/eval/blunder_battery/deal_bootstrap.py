"""The interval of a mean over nodes when nodes of one deal move together.

Nodes of a deal share its cards, so the deal is the independent unit and
whole deals are resampled.
"""

from __future__ import annotations

import numpy as np

BOOTSTRAP_RESAMPLES = 2000
# The interval's ends are one-sided 95% bounds.
INTERVAL = (0.05, 0.95)


def mean_interval(
    values: np.ndarray, deals: np.ndarray, rng: np.random.Generator
) -> tuple[float, float]:
    """The INTERVAL quantiles of the mean of ``values`` over resampled
    deals; ``deals`` gives each value's deal (any integer labels)."""
    _, groups = np.unique(deals, return_inverse=True)
    n = int(groups.max()) + 1
    sums = np.bincount(groups, weights=values, minlength=n)
    counts = np.bincount(groups, minlength=n)
    picks = rng.integers(0, n, size=(BOOTSTRAP_RESAMPLES, n))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    lower, upper = np.quantile(means, INTERVAL)
    return float(lower), float(upper)
