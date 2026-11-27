"""Typed arguments for a training stage, shared by the stage and whoever
launches it.

A stage declares its arguments once, as a dataclass, and builds its
``argparse`` parser beside it. ``parse`` turns a command line into that
dataclass; ``command`` turns the dataclass back into the command line that
launches the stage as a subprocess. The orchestrator fills in the dataclass,
so a misspelled or mistyped argument is a type error when the code is
checked, not a stage that dies at launch weeks into a run.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, fields
from typing import Any, TypeVar

T = TypeVar("T")


def parse(parser: argparse.ArgumentParser, cls: type[T], argv=None) -> T:
    """``argv`` (default: the process's) parsed by ``parser`` into ``cls``.
    The parser's destinations must be exactly the dataclass's fields."""
    return cls(**vars(parser.parse_args(argv)))


def default_of(cls: type, name: str) -> Any:
    """The declared default of dataclass field ``name``: what the parser
    passes as its ``default=``, so the two cannot disagree."""
    for f in fields(cls):
        if f.name == name:
            return f.default
    raise KeyError(name)


def _option_args(action: argparse.Action, value: Any) -> list[str]:
    """The tokens that set optional ``action`` to ``value`` (not None)."""
    if isinstance(action, argparse.BooleanOptionalAction):
        positive = [s for s in action.option_strings if not s.startswith("--no-")]
        negative = [s for s in action.option_strings if s.startswith("--no-")]
        return [(positive if value else negative)[0]]
    flag = action.option_strings[0]
    if action.nargs == 0:  # store_true / store_false
        return [flag] if value != action.default else []
    return [flag, str(value)]


def _tokens(parser: argparse.ArgumentParser, values: dict) -> list[str]:
    argv: list[str] = []
    for action in parser._actions:
        if action.dest not in values:
            continue
        value = values[action.dest]
        if isinstance(action, argparse._SubParsersAction):
            # A subcommand: its name, then that subparser's own arguments.
            argv += [value, *_tokens(action.choices[value], values)]
        elif not action.option_strings:
            argv.append(str(value))
        elif value is not None:
            argv += _option_args(action, value)
    return argv


def argv_of(parser: argparse.ArgumentParser, args: Any) -> list[str]:
    """The command line from which ``parser`` produces the dataclass
    ``args``. Every value is spelled out, defaults included, so the
    command records the whole configuration of the stage it launches; only
    ``None`` (unset) is left out. The result is parsed back and compared,
    so a field the parser cannot express fails here rather than silently at
    launch."""
    values = asdict(args)
    argv = _tokens(parser, values)
    back = vars(parser.parse_args(argv))
    if back != values:
        differing = sorted(
            k for k in values.keys() | back.keys() if back.get(k) != values.get(k)
        )
        raise ValueError(
            f"{type(args).__name__} does not survive its own command line: "
            + ", ".join(f"{k}: {values.get(k)!r} -> {back.get(k)!r}" for k in differing)
        )
    return argv


def command(module: str, parser: argparse.ArgumentParser, args: Any) -> list[str]:
    """The subprocess command that runs ``module`` with ``args``."""
    return [sys.executable, "-m", module, *argv_of(parser, args)]
