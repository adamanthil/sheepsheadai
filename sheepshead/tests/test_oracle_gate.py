"""The oracle gates (training/oracle_gate.py): the shadow critic that
trains beside the oracle without touching the run, the online verdict read
off its statistics, the offline four-fit gate, and the conversion that
continues a run on the control oracle."""

import csv
import json
import os
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sheepshead.agent.oracle import HistoryOracleValueNetwork, OracleValueNetwork
from sheepshead.agent.ppo import PPOAgent, load_agent
from sheepshead.game import ACTIONS
from sheepshead.tests.ppo_test_helpers import seed_all
from sheepshead.training import oracle_gate, pretrain_oracle, train_ppo
from sheepshead.training.league import League
from sheepshead.training.oracle_gate import (
    SHADOW_CSV_HEADER,
    adopt_control,
    offline_verdict,
    online_verdict,
)

pytestmark = pytest.mark.slow

V2 = "perceiver-recall-v2"
V2_GRU = "perceiver-recall-v2-gru-oracle"
NEVER = 1_000_000_000


def _args(run_name, **overrides):
    base = dict(
        phase="league",
        seed=13,
        run_name=run_name,
        num_workers=1,
        update_interval=30,
        until=16,
        save_interval=NEVER,
        snapshot_interval=0,
        greedy_eval_interval=0,
        greedy_eval_games=0,
        leaster_watchdog=False,
        entropy_controller=False,
        entropy_play_floor=0.28,
        resume=None,
        shadow_arch=None,
        shadow_init=None,
        shadow_until=0,
        shadow_window=8,
        shadow_ev_margin=10.0,
        shadow_sigma_margin=10.0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _league_agent():
    random.seed(3)
    torch.manual_seed(3)
    spec = train_ppo.PHASE_SPECS["league"]
    agent = PPOAgent(
        len(ACTIONS), critic_mode=spec.critic_mode, arch=V2, oracle_aux_heads=True
    )
    agent.gamma = spec.gamma
    return agent


def _run(tmp_path, name, **overrides):
    """A 16-episode league phase from one fixed starting agent; returns the
    agent and its checkpoint directory."""
    ckpt_dir = tmp_path / name / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    args = _args(name, **overrides)
    agent = _league_agent()
    train_ppo.set_all_seeds(args.seed)
    train_ppo.attach_shadow(agent, args, 0)
    league = League(str(tmp_path / name / "league"))
    ratings = {mode: league.rating_model.rating() for mode in (0, 1)}
    train_ppo.run_phase(agent, league, ratings, args, 0, args.until, str(ckpt_dir))
    return agent, ckpt_dir


def _states(agent):
    return {
        f"{name}.{key}": value
        for name in ("encoder", "actor", "critic", "oracle_critic")
        for key, value in getattr(agent, name).state_dict().items()
    }


def test_a_shadowed_run_is_the_run_without_a_shadow(tmp_path, monkeypatch):
    """The shadow trains on the same minibatches and is dropped at its end
    episode; every network of the run, the history oracle included, ends
    bit-identical to a run that never had one."""
    monkeypatch.chdir(tmp_path)
    plain, _ = _run(tmp_path, "plain")
    shadowed, ckpt_dir = _run(tmp_path, "shadowed", shadow_arch=V2_GRU, shadow_until=8)
    assert shadowed.shadow_critic is None and shadowed.shadow_optimizer is None
    a, b = _states(plain), _states(shadowed)
    assert list(a) == list(b)
    assert [k for k in a if not torch.equal(a[k], b[k])] == []
    assert plain.optimizer_steps_total == shadowed.optimizer_steps_total > 0

    with open(ckpt_dir / "shadow_gate.csv") as f:
        rows = list(csv.DictReader(f))
    assert rows and list(rows[0]) == SHADOW_CSV_HEADER
    assert all(int(r["episode"]) <= 8 for r in rows)  # nothing after the drop
    assert all(float(r["rows"]) > 0 and float(r["se_shadow"]) > 0 for r in rows)
    gate = json.loads((ckpt_dir / "shadow_gate.json").read_text())
    assert gate["passed"] and gate["episode"] == 8
    assert set(gate["heads"]) == {"pick", "play"}


def test_the_shadow_trains_and_survives_a_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seed_all(0)
    init = OracleValueNetwork(use_aux_heads=True)
    init_path = tmp_path / "control_s42.pt"
    torch.save(init.state_dict(), init_path)
    agent, ckpt_dir = _run(
        tmp_path,
        "kept",
        shadow_arch=V2_GRU,
        shadow_init=str(init_path),
        shadow_until=NEVER,
        save_interval=16,
    )
    shadow = agent.shadow_critic
    assert isinstance(shadow, OracleValueNetwork)
    moved = [
        k
        for k, v in shadow.state_dict().items()
        if not torch.equal(v, init.state_dict()[k])
    ]
    assert moved  # trained from the given init
    ckpt = ckpt_dir / "checkpoint_16.pt"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert "shadow_state_dict" in payload and "shadow_optimizer" in payload

    # A restart inside the gate window resumes the shadow, not the init.
    args = _args(
        "kept", shadow_arch=V2_GRU, shadow_init=str(init_path), shadow_until=NEVER
    )
    args.resume = str(ckpt)
    resumed = load_agent(str(ckpt), load_optimizers=True)
    train_ppo.attach_shadow(resumed, args, 16)
    for key, value in shadow.state_dict().items():
        assert torch.equal(value, resumed.shadow_critic.state_dict()[key])
    # ... and one that starts past the end episode builds none.
    late = load_agent(str(ckpt), load_optimizers=True)
    args.shadow_until = 16
    train_ppo.attach_shadow(late, args, 16)
    assert late.shadow_critic is None


def test_a_failed_online_gate_stops_the_phase_with_the_shadow_saved(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(train_ppo.ShadowGateFailed):
        _run(
            tmp_path,
            "failed",
            shadow_arch=V2_GRU,
            shadow_until=8,
            shadow_ev_margin=-10.0,  # no oracle can clear this
        )
    ckpt_dir = tmp_path / "failed" / "checkpoints"
    gate = json.loads((ckpt_dir / "shadow_gate.json").read_text())
    assert not gate["passed"] and gate["failures"]
    ckpt = ckpt_dir / "checkpoint_8.pt"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    shadow_state = payload["shadow_state_dict"]

    # Continuing on the control oracle: the shadow becomes the oracle.
    adopt_control(str(ckpt), V2_GRU)
    assert os.path.exists(str(ckpt) + ".before-adopt-control")
    adopted = load_agent(str(ckpt), load_optimizers=True)
    assert adopted.arch_name == V2_GRU
    assert isinstance(adopted.oracle_critic, OracleValueNetwork)
    for key, value in shadow_state.items():
        assert torch.equal(value, adopted.oracle_critic.state_dict()[key])
    original = load_agent(str(ckpt) + ".before-adopt-control")
    assert isinstance(original.oracle_critic, HistoryOracleValueNetwork)
    for name in ("encoder", "actor", "critic"):
        a = getattr(original, name).state_dict()
        b = getattr(adopted, name).state_dict()
        assert all(torch.equal(a[k], b[k]) for k in a)


def test_adopt_control_on_a_pre_oracle_checkpoint(tmp_path):
    seed_all(1)
    path = str(tmp_path / "bootstrap_final.pt")
    PPOAgent(len(ACTIONS), arch=V2).save(path)
    adopt_control(path, V2_GRU)
    agent = load_agent(path)
    assert agent.arch_name == V2_GRU and agent.oracle_critic is None
    with pytest.raises(SystemExit):
        adopt_control(path, V2_GRU)


# --------------------------------------------------------------------------- #
# Verdicts
# --------------------------------------------------------------------------- #
def _shadow_csv(path, updates):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SHADOW_CSV_HEADER)
        writer.writeheader()
        for row in updates:
            writer.writerow(row)


def _update(episode, se_oracle, se_shadow, pick_sd=(1.0, 1.0), play_sd=(0.5, 0.5)):
    n = 1000.0
    row = {
        "episode": episode,
        "rows": n,
        "g_sum": 0.0,
        "g_sumsq": n,  # return variance 1
        "se_oracle": se_oracle * n,
        "se_shadow": se_shadow * n,
        "diff_sum": (se_oracle - se_shadow) * n,
        "diff_sumsq": 0.0,
    }
    for head, (sd_oracle, sd_shadow) in (("pick", pick_sd), ("play", play_sd)):
        row[f"{head}_rows"] = n
        for name, sd in (("oracle", sd_oracle), ("shadow", sd_shadow)):
            row[f"{head}_adv_sum_{name}"] = 0.0
            row[f"{head}_adv_sumsq_{name}"] = sd * sd * n
    return row


def test_online_verdict_reads_the_window_and_both_bars(tmp_path):
    path = str(tmp_path / "shadow_gate.csv")
    # Before the window the candidate is far behind; inside it they tie.
    _shadow_csv(
        path,
        [
            _update(50_000, 0.9, 0.4),
            _update(150_000, 0.40, 0.40),
            _update(200_000, 0.41, 0.40),
        ],
    )
    result = online_verdict(path, until=200_000, window=100_000)
    assert result["passed"] and result["updates"] == 2
    assert result["ev_oracle"] == pytest.approx(1 - 0.405)
    assert result["ev_shadow"] == pytest.approx(0.6)

    _shadow_csv(path, [_update(200_000, 0.42, 0.40)])
    result = online_verdict(path, until=200_000, window=100_000)
    assert not result["passed"] and "explained variance" in result["failures"][0]

    _shadow_csv(path, [_update(200_000, 0.40, 0.40, play_sd=(0.515, 0.5))])
    result = online_verdict(path, until=200_000, window=100_000)
    assert not result["passed"] and result["failures"][0].startswith("play")
    assert result["heads"]["play"]["ratio"] == pytest.approx(1.03)

    _shadow_csv(path, [_update(200_000, 0.40, 0.40, pick_sd=(1.015, 1.0))])
    assert online_verdict(path, until=200_000, window=100_000)["passed"]

    with pytest.raises(ValueError):
        online_verdict(path, until=50_000, window=10_000)


def _pairings(dmse_by_pairing):
    return {
        f"p{i}": {s: {"n": 500, "dmse": d} for s, d in cell.items()}
        for i, cell in enumerate(dmse_by_pairing)
    }


def test_offline_verdict_needs_a_deficit_in_every_seed_pairing():
    var = {"all": 0.1, "pick": 0.1, "play_t3plus": 0.1, "leaster": 0.1}
    # dEV 0.01 in every pairing of a gated stratum: fail.
    bad = offline_verdict(_pairings([{"all": 0.0, "pick": 0.001}] * 4), var)
    assert not bad["passed"] and bad["failed_strata"] == ["pick"]
    assert bad["strata"]["pick"]["mean_dev"] == pytest.approx(0.01)
    # The same mean with one pairing favoring the candidate: seed noise.
    mixed = offline_verdict(
        _pairings(
            [{"pick": 0.002}, {"pick": 0.002}, {"pick": 0.001}, {"pick": -0.001}]
        ),
        var,
    )
    assert mixed["passed"] and mixed["strata"]["pick"]["mean_dev"] == pytest.approx(
        0.01
    )
    # Worse everywhere but under the bar.
    small = offline_verdict(_pairings([{"play_t3plus": 0.0004}] * 4), var)
    assert small["passed"]
    # The leaster stratum is reported, never gated.
    leaster = offline_verdict(_pairings([{"leaster": 0.01}] * 4), var)
    assert leaster["passed"] and not leaster["strata"]["leaster"]["gated"]


def test_offline_gate_fits_both_layouts_and_resumes(tmp_path):
    torch.manual_seed(0)
    ckpt = tmp_path / "seed.pt"
    PPOAgent(len(ACTIONS), arch=V2).save(str(ckpt))
    dataset = tmp_path / "dataset.pt"
    pretrain_oracle.main(
        [
            "generate",
            "--ckpt",
            str(ckpt),
            "--episodes",
            "24",
            "--workers",
            "1",
            "--out",
            str(dataset),
        ]
    )
    out_dir = tmp_path / "gate"
    argv = [
        "offline",
        "--dataset",
        str(dataset),
        "--out-dir",
        str(out_dir),
        "--arch",
        V2,
        "--control-arch",
        V2_GRU,
        "--seeds",
        "42,43",
        "--max-epochs",
        "1",
        "--batch-size",
        "8",
    ]
    assert oracle_gate.main(argv) == 0
    report = json.loads((out_dir / "gate.json").read_text())
    assert set(report["fits"]) == {
        "candidate_s42",
        "candidate_s43",
        "control_s42",
        "control_s43",
    }
    assert len(report["pairings"]) == 4 and isinstance(report["passed"], bool)
    assert report["fits"]["candidate_s42"]["oracle"] == "HistoryOracleValueNetwork"
    assert report["fits"]["control_s42"]["oracle"] == "OracleValueNetwork"
    history = HistoryOracleValueNetwork(use_aux_heads=True)
    history.load_state_dict(
        torch.load(out_dir / "candidate_s42.pt", weights_only=True), strict=True
    )
    # The seed-42 candidate is the fit `pretrain_oracle pretrain` produces.
    single = tmp_path / "oracle_init.pt"
    pretrain_oracle.main(
        [
            "pretrain",
            "--dataset",
            str(dataset),
            "--seed",
            "42",
            "--max-epochs",
            "1",
            "--batch-size",
            "8",
            "--out",
            str(single),
        ]
    )
    alone = torch.load(single, weights_only=True)
    for key, value in history.state_dict().items():
        assert torch.equal(value, alone[key]), key
    # A second invocation reuses every fit.
    stamp = (out_dir / "control_s43.pt").stat().st_mtime_ns
    assert oracle_gate.main(argv) == 0
    assert (out_dir / "control_s43.pt").stat().st_mtime_ns == stamp
    preds = np.load(out_dir / "candidate_s42.preds.npy")
    assert len(preds) == report["test_rows"]
