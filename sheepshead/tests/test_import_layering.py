#!/usr/bin/env python3
"""The import layering of the sheepshead package and the app, checked on
the source; the layers themselves are described in
``sheepshead.tests.layering``."""

import ast

from sheepshead.tests.layering import (
    APP_MAX_RANK,
    LEAVES,
    MODULES,
    PACKAGE,
    RANKS,
    imports,
    layer,
    within_core_and_agent,
)

APP = PACKAGE.parent / "app"


GRAPH = {name: imports(path) for name, path in MODULES.items()}


def test_every_package_has_a_layer():
    unranked = sorted({layer(m) for m in MODULES} - set(RANKS) - set(LEAVES))
    assert unranked == [], f"rank these packages in RANKS or LEAVES: {unranked}"


def test_ranked_layers_import_only_downward():
    upward = sorted(
        f"{module} imports {dep}"
        for module, deps in GRAPH.items()
        if layer(module) in RANKS
        for dep in deps
        if layer(dep) not in RANKS or RANKS[layer(dep)] > RANKS[layer(module)]
    )
    assert upward == []


def test_leaves_import_no_other_leaf():
    crossing = sorted(
        f"{module} imports {dep}"
        for module, deps in GRAPH.items()
        if layer(module) in LEAVES
        for dep in deps
        if layer(dep) in LEAVES and layer(dep) != layer(module)
    )
    assert crossing == []


def test_app_imports_only_core_and_agent():
    too_high = sorted(
        f"{path.relative_to(APP)} imports {dep}"
        for path in APP.rglob("*.py")
        if "node_modules" not in path.parts
        for dep in imports(path)
        if RANKS.get(layer(dep), len(RANKS)) > APP_MAX_RANK
    )
    assert too_high == []


def test_package_never_imports_the_app():
    app_packages = {p.name for p in APP.iterdir() if (p / "__init__.py").exists()}
    found = sorted(
        f"{module} imports {name}"
        for module, path in MODULES.items()
        for node in ast.walk(ast.parse(path.read_text()))
        for name in (
            [a.name for a in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
            if isinstance(node, ast.ImportFrom)
            else []
        )
        if name.split(".")[0] in app_packages
    )
    assert found == []


def test_core_agent_follows_the_test_helpers_a_test_imports(tmp_path):
    """conftest marks a test ``core_agent`` from every layer it reaches,
    through the test helpers it imports as well as directly."""
    cases = {
        "from sheepshead.agent.ppo import PPOAgent\n": True,
        "from sheepshead.tests.game_test_utils import make_game\n": True,
        "from sheepshead.tests.distill_test_helpers import generate_game\n": False,
        "def f():\n    from sheepshead.training import league\n": False,
        "import sheepshead.research\n": False,
    }
    for i, (source, within) in enumerate(cases.items()):
        path = tmp_path / f"test_case{i}.py"
        path.write_text(source)
        assert within_core_and_agent(path) is within, source
