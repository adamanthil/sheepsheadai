"""Reading a search corpus (``distill_corpus.py`` shards) and laying a
row's per-legal-action values out over the full action vector."""

from __future__ import annotations

import os

import torch

# Where a policy-iteration target stage writes its targeted corpus, under
# the iteration's output directory.
TARGETED_SUBDIR = "targeted"


def sorted_valid_to_dense(
    values, valid_actions, action_size: int, fill: float = 0.0
) -> list[float]:
    """Values given over ``sorted(valid_actions)`` (1-indexed action ids) as
    a dense ``action_size`` list, ``fill`` off the legal set."""
    dense = [float(fill)] * action_size
    for a, v in zip(sorted(valid_actions), values):
        dense[a - 1] = float(v)
    return dense


def load_shard(path: str) -> dict:
    """One corpus shard: ``{"episodes": [...], "games": [...]}``. Shards
    carry numpy scalars/arrays in their event dicts, so the weights-only
    unpickler is off."""
    return torch.load(path, map_location="cpu", weights_only=False)


def shard_paths(corpus_dir: str) -> list[str]:
    paths = sorted(
        os.path.join(corpus_dir, f)
        for f in os.listdir(corpus_dir)
        if f.startswith("corpus_") and f.endswith(".pt")
    )
    if not paths:
        raise SystemExit(f"no corpus shards in {corpus_dir}")
    return paths
