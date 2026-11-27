"""Typed stage arguments: a dataclass and its command line are two forms
of the same thing."""

import argparse
import sys
from dataclasses import dataclass

import pytest

from sheepshead.training.distill_corpus import CorpusArgs
from sheepshead.training.distill_corpus import build_parser as corpus_parser
from sheepshead.training.exploitability_audit import AuditArgs
from sheepshead.training.exploitability_audit import build_parser as audit_parser
from sheepshead.training.oracle_gate import OfflineGateArgs
from sheepshead.training.oracle_gate import build_parser as gate_parser
from sheepshead.training.policy_iteration import PolicyIterationArgs
from sheepshead.training.policy_iteration import build_parser as iteration_parser
from sheepshead.training.pretrain_oracle import GenerateArgs, PretrainArgs
from sheepshead.training.pretrain_oracle import build_parser as oracle_parser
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


def _round_trip(build_parser, args):
    argv = argv_of(build_parser(), args)
    assert parse(build_parser(), type(args), argv) == args


def test_the_corpus_parser_and_dataclass_agree():
    _round_trip(corpus_parser, CorpusArgs(ckpt="c.pt", out_dir="o", games=3))


def test_the_policy_iteration_parser_and_dataclass_agree():
    _round_trip(
        iteration_parser, PolicyIterationArgs(stage="cert", ckpt="c.pt", out_dir="o")
    )


def test_the_oracle_parser_and_dataclasses_agree():
    _round_trip(oracle_parser, GenerateArgs(ckpt="c.pt", out="o"))
    _round_trip(oracle_parser, PretrainArgs(dataset="d.pt", out="o"))


def test_the_offline_gate_parser_and_dataclass_agree():
    _round_trip(
        gate_parser,
        OfflineGateArgs(dataset="d.pt", out_dir="o", arch="a", control_arch="b"),
    )


def test_the_audit_parser_and_dataclass_agree():
    _round_trip(audit_parser, AuditArgs(main_ckpt="m.pt"))
