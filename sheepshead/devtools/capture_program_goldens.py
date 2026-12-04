#!/usr/bin/env python3
"""Fingerprint of the training program run end to end at toy scale: every
stage the orchestrator launches, chained on each other's outputs, seeded,
on CPU with one worker.

  bootstrap  -> oracle dataset -> offline oracle gate (four fits)
  -> league generation 1 with the shadow critic and its online gate
  -> league generation 2 under the entropy controller
  -> search corpus (leasters searched) -> label-only targets and distill
  -> cert -> bidding phase

The architecture and search goldens pin single forward passes and single
searches. This pins what a refactor of the trainer, the update, the corpus
generator or the projection can break without touching either: the order
random numbers are drawn in, which rows reach which loss, what a
checkpoint carries from one stage to the next. ``check_goldens`` captures
it at the baseline commit and at the working tree and requires the two to
be bit-identical (unit ``program``).

Deals are made reproducible here, not in the program: ``Game()`` without a
seed draws from OS entropy, which the bootstrap, the oracle dataset and
the greedy probes all do, so this script gives every unseeded ``Game`` a
seed from a counter. Stages that seed their own deals are untouched.

Usage:
  uv run python -m sheepshead.devtools.capture_program_goldens --fixture-dir /tmp/x
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import io
import json
import os
import random
import shutil
import sys
import tempfile

import numpy as np
import torch

ARCH = "perceiver-recall-v2"
CONTROL_ARCH = "perceiver-recall-v2-gru-oracle"
FIXTURE = "program.json"
SEED = 20261127


def fixture_path(fixture_dir: str) -> str:
    return os.path.join(fixture_dir, FIXTURE)


# --------------------------------------------------------------------------- #
# Hashing
# --------------------------------------------------------------------------- #
def _digest(chunks) -> str:
    h = hashlib.sha256()
    for chunk in chunks:
        h.update(chunk)
    return h.hexdigest()[:20]


def hash_state(state: dict) -> str:
    """Hash of a state_dict's tensors, by key."""
    return _digest(
        part
        for key in sorted(state)
        for part in (key.encode(), state[key].detach().cpu().numpy().tobytes())
    )


def hash_checkpoint(path: str) -> dict:
    """Per-network hashes of a training checkpoint (optimizer state left
    out: its layout is an implementation detail of the update)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    out = {"arch": ckpt.get("arch"), "critic_mode": ckpt.get("critic_mode")}
    for key in (
        "encoder_state_dict",
        "actor_state_dict",
        "critic_state_dict",
        "oracle_state_dict",
        "shadow_state_dict",
    ):
        if ckpt.get(key) is not None:
            out[key.removesuffix("_state_dict")] = hash_state(ckpt[key])
    return out


def hash_file(path: str) -> str:
    with open(path, "rb") as f:
        return _digest([f.read()])


def _canon(value):
    """JSON-ready, order-stable form of a corpus row's value."""
    if isinstance(value, (set, frozenset)):
        return sorted(_canon(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [_canon(v) for v in value]
    if isinstance(value, (np.ndarray, torch.Tensor)):
        return np.asarray(value).tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, float):
        return repr(value)
    return value


def hash_corpus(corpus_dir: str) -> dict:
    """Hash of every action row's decision and distill annotations, and the
    counts by partition."""
    keys = (
        "action",
        "valid_actions",
        "distill_set",
        "node_class",
        "search_q",
        "search_target",
        "search_weight",
        "anchor_probs",
        "reward",
    )
    counts: dict[str, int] = {}
    rows = []
    for path in sorted(glob.glob(os.path.join(corpus_dir, "corpus_*.pt"))):
        shard = torch.load(path, weights_only=False)
        for episode in shard["episodes"]:
            for event in episode:
                if event.get("kind") != "action":
                    continue
                counts[event["distill_set"]] = counts.get(event["distill_set"], 0) + 1
                rows.append([_canon(event.get(k)) for k in keys])
    return {"rows": _digest([json.dumps(rows).encode()]), "counts": counts}


# --------------------------------------------------------------------------- #
# Deterministic deals
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def seeded_deals():
    """Give every ``Game`` built without a seed one from a counter."""
    from sheepshead.game import Game

    original = Game.__init__
    counter = {"n": 0}

    def seeded_init(self, *args, **kwargs):
        if kwargs.get("seed") is None:
            counter["n"] += 1
            kwargs["seed"] = SEED + counter["n"]
        original(self, *args, **kwargs)

    Game.__init__ = seeded_init
    try:
        yield
    finally:
        Game.__init__ = original


def _seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #
def _train(*argv: str) -> None:
    from sheepshead.training import train_ppo

    rc = train_ppo.main(
        [
            *argv,
            "--num-workers",
            "1",
            "--seed",
            "7",
            "--greedy-eval-interval",
            "0",
            "--no-leaster-watchdog",
        ]
    )
    if rc != 0:
        raise SystemExit(f"train_ppo {argv[:4]} exited {rc}")


def stage_bootstrap() -> dict:
    _train(
        "--phase",
        "bootstrap",
        "--arch",
        ARCH,
        "--run-name",
        "g/bootstrap",
        "--until",
        "24",
        "--update-interval",
        "250",
        "--save-interval",
        "24",
    )
    return hash_checkpoint("runs/g/bootstrap/final.pt")


def stage_oracle() -> dict:
    from sheepshead.training import oracle_gate, pretrain_oracle

    # ``pretrain_oracle generate`` plays in a spawned pool, out of reach of
    # the deal seeding above; its worker functions are run here instead.
    pretrain_oracle._worker_init(("runs/g/bootstrap/final.pt", 1.0))
    episodes = pretrain_oracle._worker_episodes((0, 60, 42 * 1_000_003))
    os.makedirs("runs/g/oracle", exist_ok=True)
    torch.save(
        {
            "ckpt": "runs/g/bootstrap/final.pt",
            "arch": ARCH,
            "gamma": 1.0,
            "episodes": episodes,
        },
        "runs/g/oracle/dataset.pt",
    )
    rc = oracle_gate.main(
        [
            "offline",
            "--dataset",
            "runs/g/oracle/dataset.pt",
            "--out-dir",
            "runs/g/oracle/gate",
            "--arch",
            ARCH,
            "--control-arch",
            CONTROL_ARCH,
            "--seeds",
            "42,43",
            "--max-epochs",
            "1",
            "--batch-size",
            "8",
        ]
    )
    if rc != 0:
        raise SystemExit(f"oracle_gate offline exited {rc}")
    with open("runs/g/oracle/gate/gate.json") as f:
        gate = json.load(f)
    return {
        "dataset_rows": sum(sum(ep["is_action"]) for ep in episodes),
        "fits": {
            os.path.basename(p): hash_state(torch.load(p, weights_only=True))
            for p in sorted(glob.glob("runs/g/oracle/gate/*_s*.pt"))
        },
        "passed": gate["passed"],
        "mean_dev": {s: repr(c["mean_dev"]) for s, c in gate["strata"].items()},
    }


def stage_league() -> dict:
    os.makedirs("runs/g/seeds", exist_ok=True)
    for i in range(4):
        shutil.copyfile("runs/g/bootstrap/final.pt", f"runs/g/seeds/seed_{i}.pt")
    common = (
        "--phase",
        "league",
        "--run-name",
        "g/league",
        "--league-dir",
        "runs/g/league/league",
        "--update-interval",
        "150",
        "--save-interval",
        "16",
        "--snapshot-interval",
        "16",
    )
    # Generation 1: pretrained oracle, fixed coefficients, the shadow
    # critic to episode 16 (margins wide open: the gate's verdict on a toy
    # run is not the point, its numbers are).
    _train(
        *common,
        "--resume",
        "runs/g/bootstrap/final.pt",
        "--until",
        "32",
        "--seed-checkpoints",
        "runs/g/seeds/*.pt",
        "--oracle-init",
        "runs/g/oracle/gate/candidate_s42.pt",
        "--no-entropy-controller",
        "--shadow-arch",
        CONTROL_ARCH,
        "--shadow-init",
        "runs/g/oracle/gate/control_s42.pt",
        "--shadow-until",
        "16",
        "--shadow-window",
        "16",
        "--shadow-ev-margin",
        "1000",
        "--shadow-sigma-margin",
        "1000",
    )
    out = {
        "gen1": hash_checkpoint("runs/g/league/checkpoints/checkpoint_32.pt"),
        "at_gate": hash_checkpoint("runs/g/league/checkpoints/checkpoint_16.pt"),
        "shadow_csv": hash_file("runs/g/league/checkpoints/shadow_gate.csv"),
    }
    with open("runs/g/league/checkpoints/shadow_gate.json") as f:
        gate = json.load(f)
    out["online_gate"] = {
        k: repr(gate[k]) for k in ("ev_oracle", "ev_shadow", "rows", "updates")
    }
    # Generation 2: the entropy controller attaches.
    _train(
        *common,
        "--resume",
        "runs/g/league/checkpoints/checkpoint_32.pt",
        "--until",
        "48",
    )
    out["gen2"] = hash_checkpoint("runs/g/league/checkpoints/checkpoint_48.pt")
    out["entropy_controller"] = hash_file(
        "runs/g/league/checkpoints/entropy_controller.json"
    )
    out["progress_csv_rows"] = sum(
        1 for _ in open("runs/g/league/checkpoints/training_progress.csv")
    )
    return out


def stage_policy_iteration() -> dict:
    from sheepshead.training import distill_corpus, policy_iteration

    theta = "runs/g/league/checkpoints/checkpoint_48.pt"
    argv = sys.argv
    sys.argv = [
        "distill_corpus",
        "--ckpt",
        theta,
        "--out-dir",
        "runs/g/pi/corpus",
        "--games",
        "6",
        "--workers",
        "1",
        "--seed",
        "3",
        "--p-base",
        "1.0",
        "--boost-lead",
        "1.0",
        "--boost-cs",
        "1.5",
        "--p-min",
        "0.05",
        "--p-max",
        "1.0",
        "--iters",
        "8",
        "--replicates",
        "2",
        "--iters-schedule",
        "t0-lead:16",
        "--search-leasters",
        "--play-weight-exponent",
        "0.25",
        "--pool-ess-fraction",
        "0.25",
        "--policy-discards",
    ]
    try:
        if distill_corpus.main() != 0:
            raise SystemExit("distill_corpus failed")
    finally:
        sys.argv = argv
    out: dict = {"corpus": hash_corpus("runs/g/pi/corpus")}
    stage_args = [
        "--corpus-dir",
        "runs/g/pi/corpus",
        "--ckpt",
        theta,
        "--out-dir",
        "runs/g/pi",
        "--eta",
        "0.014",
        "--trunk-epochs",
        "1",
        "--head-epochs",
        "1",
        "--lr",
        "1e-4",
        "--lambda-ret",
        "10.0",
        "--holdout-frac",
        "0.34",
        "--buffer-episodes",
        "10",
        "--batch-segments",
        "4",
        "--probe-games",
        "0",
    ]
    if policy_iteration.main(["all", *stage_args]) != 0:
        raise SystemExit("policy_iteration all failed")
    out["targeted"] = hash_corpus("runs/g/pi/targeted")
    with open("runs/g/pi/target_report.json") as f:
        report = json.load(f)
    out["target_kl_p50"] = repr(report["kl_target_prior_p50"])
    out["distill"] = hash_checkpoint("runs/g/pi/distill_epoch2.pt")
    # The cert's probes play unseeded deals in this process (seeded above);
    # its head-to-heads seed their own.
    rc = policy_iteration.main(
        [
            "cert",
            "--ckpt",
            theta,
            "--out-dir",
            "runs/g/pi",
            "--cert-games",
            "6",
            "--cert-seeds",
            "1",
            "--h2h-deals",
            "2",
            "--no-bars",
        ]
    )
    if rc != 0:
        raise SystemExit("policy_iteration cert failed")
    with open("runs/g/pi/cert.json") as f:
        cert = json.load(f)
    out["cert"] = {
        "probe_means": {k: repr(v) for k, v in cert["probe_means"].items()},
        "theta_k_probe_means": {
            k: repr(v) for k, v in cert["theta_k_probe_means"].items()
        },
        "h2h": repr(cert["h2h"]["edge"]),
        "routed": {k: repr(v["edge"]) for k, v in cert["routed"].items()},
        "jd_reveal": cert["jd_reveal"]["candidate"]["jd_reveal_trick_counts"],
    }
    _train(
        "--phase",
        "bidding",
        "--resume",
        "runs/g/pi/distill_epoch2.pt",
        "--run-name",
        "g/pi/bidding",
        "--league-dir",
        "runs/g/league/league",
        "--until",
        "16",
        "--update-interval",
        "150",
        "--save-interval",
        "16",
        "--snapshot-interval",
        "0",
    )
    out["bidding"] = hash_checkpoint("runs/g/pi/bidding/final.pt")
    return out


STAGES = (
    ("bootstrap", stage_bootstrap),
    ("oracle", stage_oracle),
    ("league", stage_league),
    ("policy_iteration", stage_policy_iteration),
)


def capture(verbose: bool = False) -> dict:
    """Run the toy program in a scratch directory and return its
    fingerprint. Nothing is written outside the scratch directory."""
    torch.set_num_threads(1)
    cwd = os.getcwd()
    scratch = tempfile.mkdtemp(prefix="program-goldens-")
    fingerprint: dict = {}
    try:
        os.chdir(scratch)
        _seed_everything()
        with seeded_deals():
            for name, stage in STAGES:
                log = io.StringIO()
                try:
                    with contextlib.redirect_stdout(sys.stdout if verbose else log):
                        fingerprint[name] = stage()
                except BaseException:
                    sys.stderr.write(log.getvalue()[-4000:])
                    raise
    finally:
        os.chdir(cwd)
        shutil.rmtree(scratch, ignore_errors=True)
    return fingerprint


def _flatten(value, prefix="") -> dict:
    if isinstance(value, dict):
        out = {}
        for key, inner in value.items():
            out.update(_flatten(inner, f"{prefix}{key}."))
        return out
    return {prefix.rstrip("."): value}


def compare(golden: dict, current: dict) -> list[str]:
    """Human-readable differences between two fingerprints (empty = equal)."""
    a, b = _flatten(golden), _flatten(current)
    return [
        f"{key}: {a.get(key, '<absent>')} -> {b.get(key, '<absent>')}"
        for key in sorted(a.keys() | b.keys())
        if a.get(key) != b.get(key)
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fixture-dir", required=True)
    ap.add_argument("--verbose", action="store_true", help="show the stages' output")
    args = ap.parse_args(argv)
    fingerprint = capture(args.verbose)
    os.makedirs(args.fixture_dir, exist_ok=True)
    with open(fixture_path(args.fixture_dir), "w") as f:
        json.dump(fingerprint, f, indent=2, sort_keys=True)
    print(f"wrote {fixture_path(args.fixture_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
