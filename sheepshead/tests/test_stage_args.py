"""Typed stage arguments: a dataclass and its command line are two forms
of the same thing."""

import argparse
import sys
from dataclasses import dataclass

import pytest

from sheepshead.training.stage_args import argv_of, command, default_of, parse
from sheepshead.training.train_ppo import TrainArgs, build_arg_parser


@dataclass
class _Args:
    cmd: str
    out: str
    games: int = 5
    fast: bool = False
    bars: bool = True
    note: str | None = None


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "check"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--games", type=int, default=default_of(_Args, "games"))
        p.add_argument("--fast", action="store_true")
        p.add_argument("--bars", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--note", default=None)
    return ap


def test_a_dataclass_survives_its_command_line():
    args = _Args(cmd="check", out="o", games=9, fast=True, bars=False)
    argv = argv_of(_parser(), args)
    assert argv == ["check", "--out", "o", "--games", "9", "--fast", "--no-bars"]
    assert parse(_parser(), _Args, argv) == args


def test_defaults_are_spelled_out_and_unset_values_left_out():
    argv = argv_of(_parser(), _Args(cmd="build", out="o"))
    assert argv == ["build", "--out", "o", "--games", "5", "--bars"]


def test_a_value_the_parser_cannot_express_is_refused():
    with pytest.raises(ValueError, match="games: '9' -> 9"):
        argv_of(_parser(), _Args(cmd="build", out="o", games="9"))  # pyright: ignore[reportArgumentType]


def test_the_trainer_parser_and_dataclass_agree():
    base = ["--phase", "league", "--run-name", "x", "--until", "10"]
    args = parse(build_arg_parser(), TrainArgs, base)
    assert args == TrainArgs(phase="league", run_name="x", until=10)
    cmd = command("sheepshead.training.train_ppo", build_arg_parser(), args)
    assert cmd[:3] == [sys.executable, "-m", "sheepshead.training.train_ppo"]
    assert parse(build_arg_parser(), TrainArgs, cmd[3:]) == args
