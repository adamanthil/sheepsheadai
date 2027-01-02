"""Model artifacts from ``models/manifest.json``, for tests that load one.

CI fetches them (``fetch_models --key ...`` in the job that runs the test),
so there a missing file fails the test; a local checkout that has not
fetched it skips instead. Reads the manifest itself rather than importing
``sheepshead.eval.fetch_models``, so a test of lower layers that loads a
checkpoint keeps its ``core_agent`` mark.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def model_file(key: str) -> str:
    """Path of artifact ``key``: skips the test if it has not been fetched,
    and fails it in CI, whose job must fetch it."""
    with (MODELS_DIR / "manifest.json").open() as f:
        asset = json.load(f)["artifacts"][key]["asset"]
    path = MODELS_DIR / asset
    if not path.exists():
        fetch = f"uv run python -m sheepshead.eval.fetch_models --key {key}"
        if os.environ.get("CI"):
            pytest.fail(f"{path} is missing: the CI job must run `{fetch}`")
        pytest.skip(f"{path} not fetched; run `{fetch}`")
    return str(path)
