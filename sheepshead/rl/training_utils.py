#!/usr/bin/env python3
"""
Training utilities shared across training scripts.
"""

import csv
import multiprocessing
import os
import random
from typing import List

import numpy as np
import torch


def results_within(results, count: int, timeout_s: float, what: str):
    """The ``count`` results of a ``multiprocessing.Pool`` ``imap`` /
    ``imap_unordered`` iterator, each awaited at most ``timeout_s``.

    A worker that dies hard (a memory kill, a Metal abort, a segfault) is
    replaced by the pool, but the task it held is never returned and an
    untimed wait holds the stage, and the run behind it, forever. This
    raises instead, so the stage exits and the run halts for a relaunch."""
    for _ in range(count):
        try:
            yield results.next(timeout=timeout_s)
        except multiprocessing.TimeoutError:
            raise RuntimeError(
                f"no {what} came back from the worker pool in {timeout_s:.0f} s "
                "(a worker died?)"
            ) from None


def set_all_seeds(seed: int) -> None:
    """Seed ``random``, ``numpy``, and ``torch`` with the same value.

    Consolidates the copy-pasted ``random.seed(s); np.random.seed(s);
    torch.manual_seed(s)`` triple that recurred across the trainers and
    research scripts. Order matters for exact reproducibility
    with existing runs: random, then numpy, then torch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def truncate_csv_rows_past_episode(
    path: str, episode: int, column: str = "episode"
) -> int:
    """Drop telemetry rows recorded past ``episode``; return the count dropped.

    Crash-resume dedupe: a trainer resumed from checkpoint_N replays episodes
    N+1.. and appends them again, so any rows the crashed run wrote past N
    would duplicate episode numbers. Called at trainer startup with the
    resume episode; a clean (non-crash) start finds nothing to drop. Rows
    with a malformed ``column`` value are kept. Atomic rewrite.
    """
    if episode <= 0 or not os.path.exists(path):
        return 0
    with open(path, newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
    if len(rows) <= 1:
        return 0
    header, body = rows[0], rows[1:]
    try:
        col = header.index(column)
    except ValueError:
        return 0

    def keep(row: List[str]) -> bool:
        try:
            return float(row[col]) <= episode
        except ValueError, IndexError:
            return True

    kept = [r for r in body if keep(r)]
    dropped = len(body) - len(kept)
    if dropped == 0:
        return 0
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(kept)
    os.replace(tmp, path)
    return dropped


def ensure_csv_columns(path: str, header: List[str]) -> int:
    """Migrate a telemetry CSV to a wider schema; return columns added.

    Schemas are append-only (columns added at the end, never renamed): when
    an existing file's header is a strict prefix of ``header``, rewrite it
    with the new header and pad old rows with empty fields so positional
    writers stay aligned. A missing file, an up-to-date file, or a header
    that is not a prefix (foreign/newer schema) is left untouched. Atomic
    rewrite.
    """
    if not os.path.exists(path):
        return 0
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return 0
    old_header = rows[0]
    if old_header == header or old_header != header[: len(old_header)]:
        return 0
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(r + [""] * max(0, len(header) - len(r)) for r in rows[1:])
    os.replace(tmp, path)
    return len(header) - len(old_header)
