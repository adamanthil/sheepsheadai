"""Seeding for tests: Python's, numpy's and torch's generators at once.
It imports nothing from the package, so a test that needs only this stays
within the layers it tests."""

import random

import numpy as np
import torch


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
