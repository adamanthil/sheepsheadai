"""Training/research test suite for the sheepshead package.

Scope: game engine rules and invariants, agent architectures, league/PPO
training runtime, ISMCTS search, and instruments. Product/server tests
live in app/server/tests and run against the FastAPI app.

Conventions:
  * Long-running files carry a module-level ``pytestmark = pytest.mark.slow``
    (registered in pyproject.toml); ``-m "not slow"`` gives a fast local run.
  * ``shipped`` is not written by hand: the hook below marks every test
    whose file reaches only the layers the app ships (core and agent),
    directly or through the test helpers it imports. ``-m shipped`` is the
    suite deploys wait on; ``-m "not shipped"`` covers the training
    pipeline, which never reaches the image.
  * Shared game-driving helpers live in ``sheepshead.tests.game_test_utils``.
  * The structural architecture fixture is ``fixtures/arch_structure.json``
    (``sheepshead.devtools.capture_arch_goldens --write-structure``); bit
    identity is checked commit-against-commit by
    ``sheepshead.devtools.check_goldens``.
"""

from pathlib import Path

import pytest

from sheepshead.tests.layering import ships


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark ``shipped`` before ``-m`` selects on it."""
    verdicts: dict[Path, bool] = {}
    for item in items:
        if item.path not in verdicts:
            verdicts[item.path] = ships(item.path)
        if verdicts[item.path]:
            item.add_marker(pytest.mark.shipped)
