"""The sheepshead package's import layers, read from the source. Shared by
test_import_layering, which checks the layering, and conftest, which marks
``core_agent`` the tests whose imports stay within core and agent, the
layers the app may import.

Each package is one layer and imports only from its own layer or below:

  0 core       game, rewards, scripted_agent, views
  1 agent      networks, PPO, observation, deploy sampling, traced games
  2 search     the ISMCTS teacher
  3 rl         RL building blocks: episode runtime, corpus plumbing, the
               search-advantage model, entropy controller, watchdog
  4 eval       maintained instruments and model artifacts
  5 training   trainers, league, drivers, the program orchestrator

``research`` and ``devtools`` are leaves: they may import any ranked layer
and nothing imports them. The app (app/) imports only core and agent, and
nothing in the package imports the app.

Every import counts, including function-local ones: a lazy import hides a
dependency from a casual reader, not from these checks.
"""

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
TESTS = PACKAGE / "tests"
RANKS = {"core": 0, "agent": 1, "search": 2, "rl": 3, "eval": 4, "training": 5}
LEAVES = ("research", "devtools")
APP_MAX_RANK = RANKS["agent"]


def _module_name(path: Path) -> str:
    parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def layer(module: str) -> str:
    parts = module.split(".")
    if len(parts) > 2 or (len(parts) == 2 and (PACKAGE / parts[1]).is_dir()):
        return parts[1]
    return "core"


MODULES = {
    _module_name(p): p
    for p in PACKAGE.rglob("*.py")
    if "tests" not in p.relative_to(PACKAGE).parts
}


def imports(path: Path) -> set[str]:
    """Every sheepshead module ``path`` imports, at any nesting depth.
    ``from pkg import name`` also counts ``pkg.name`` when that is a module."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names if a.name.startswith("sheepshead")}
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.startswith("sheepshead")
        ):
            found.add(node.module)
            for alias in node.names:
                candidate = f"{node.module}.{alias.name}"
                if candidate in MODULES:
                    found.add(candidate)
    return found


def _reached_layers(path: Path) -> set[str]:
    """The package layers a test file imports from, directly or through
    the test helpers and other test modules it imports."""
    layers: set[str] = set()
    seen: set[Path] = set()
    todo = [path]
    while todo:
        current = todo.pop()
        if current in seen:
            continue
        seen.add(current)
        for dep in imports(current):
            if dep == "sheepshead.tests":
                continue
            if dep.startswith("sheepshead.tests."):
                helper = TESTS.joinpath(*dep.split(".")[2:]).with_suffix(".py")
                if helper.exists():
                    todo.append(helper)
                continue
            layers.add(layer(dep))
    return layers


def within_core_and_agent(path: Path) -> bool:
    """Whether a test file reaches only core and agent, the layers the app
    may import."""
    return all(
        RANKS.get(name, len(RANKS)) <= APP_MAX_RANK for name in _reached_layers(path)
    )
