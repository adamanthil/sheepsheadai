"""Training/research test suite for the sheepshead package.

Scope: game engine rules and invariants, agent architectures, league/PPO
training runtime, ISMCTS search, and instruments. Product/server tests
live in app/server/tests and run against the FastAPI app.

Conventions:
  * A test over about 2 s is marked ``slow`` (registered in pyproject.toml),
    or its whole file when a shared module fixture is the cost;
    ``-m "not slow"`` gives a fast local run.
  * ``core_agent`` is not written by hand: the hook below marks every
    test whose file reaches only core and agent, the layers the app may
    import, directly or through the test helpers it imports.
    ``-m core_agent`` is the part of this suite deploys wait on;
    ``-m "not core_agent"`` covers the model-building pipeline, which
    never reaches the image.
  * Shared game-driving helpers live in ``sheepshead.tests.game_test_utils``.
  * The structural architecture fixture is ``fixtures/arch_structure.json``
    (``sheepshead.devtools.capture_arch_goldens --write-structure``); bit
    identity is checked commit-against-commit by
    ``sheepshead.devtools.check_goldens``.
"""

from pathlib import Path

import pytest

from sheepshead.tests.layering import within_core_and_agent


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark ``core_agent`` before ``-m`` selects on it."""
    verdicts: dict[Path, bool] = {}
    for item in items:
        if item.path not in verdicts:
            verdicts[item.path] = within_core_and_agent(item.path)
        if verdicts[item.path]:
            item.add_marker(pytest.mark.core_agent)
