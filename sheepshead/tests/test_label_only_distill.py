"""The 2.0 distillation recipe (Sheepshead_2.0_Plan_202611 section 5):
targets from the search labels alone, and a distill that trains the history
oracle."""

import json
import os

import pytest
import torch

from sheepshead.agent.oracle import HistoryOracleValueNetwork
from sheepshead.agent.ppo import PPOAgent
from sheepshead.game import ACTIONS
from sheepshead.rl.search_advantage import (
    AdvantageModel,
    RowTable,
    targets_for_table,
)
from sheepshead.tests.distill_test_helpers import always_pass, generate_game
from sheepshead.tests.ppo_test_helpers import seed_all
from sheepshead.training import policy_iteration as tpi
from sheepshead.training.distill_corpus import ROW_SCHEMA_VERSION

pytestmark = pytest.mark.slow

ETA = 0.014
TILT_MAX = 8.0


def _v2_agent():
    seed_all(0)
    agent = PPOAgent(
        len(ACTIONS),
        critic_mode="oracle",
        arch="perceiver-recall-v2",
        oracle_aux_heads=True,
    )
    agent.stash_action_probs = True
    return agent


def _write_corpus(tmp_path, agent, games):
    """A scripted-committee corpus with oracle states and leaster search;
    ``games`` maps a game index to whether the deal is forced to a leaster."""
    episodes, meta = [], []
    for game_idx, leaster in games.items():
        acting = always_pass(_v2_agent()) if leaster else agent
        res = generate_game(
            acting, game_idx=game_idx, collect_oracle=True, search_leasters=True
        )
        assert res["is_leaster"] or not leaster
        episodes.extend(res["episodes"])
        meta.append(
            {
                "game": game_idx,
                "mode": res["mode"],
                "is_leaster": res["is_leaster"],
                "alone_called": res["alone_called"],
            }
        )
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    torch.save({"episodes": episodes, "games": meta}, corpus_dir / "corpus_0000.pt")
    ckpt = tmp_path / "theta_k.pt"
    agent.save(str(ckpt))
    (corpus_dir / "manifest.json").write_text(
        json.dumps(
            {
                "row_schema": ROW_SCHEMA_VERSION,
                "ckpt": str(ckpt),
                "shards": [{"path": "corpus_0000.pt"}],
            }
        )
    )
    return corpus_dir, ckpt


def _stage_args(corpus_dir, ckpt, out_dir, *extra):
    return [
        "all",
        "--corpus-dir",
        str(corpus_dir),
        "--ckpt",
        str(ckpt),
        "--out-dir",
        str(out_dir),
        "--blend",
        "search",
        "--eta",
        str(ETA),
        "--batch-rows",
        "32",
        "--buffer-episodes",
        "10",
        "--batch-segments",
        "4",
        "--holdout-frac",
        "0.25",
        "--probe-games",
        "0",
        "--trunk-epochs",
        "1",
        "--head-epochs",
        "0",
        *extra,
    ]


def test_label_only_stages_fit_no_model_and_train_the_history_oracle(tmp_path):
    agent = _v2_agent()
    corpus_dir, ckpt = _write_corpus(
        tmp_path, agent, {3: False, 4: False, 5: True, 6: False}
    )
    out_dir = tmp_path / "iter1"
    assert tpi.main(_stage_args(corpus_dir, ckpt, out_dir)) == 0

    fit = json.loads((out_dir / "fit_report.json").read_text())
    assert fit["selected"] is None and fit["rows"] == fit["rows_with_q"] > 0
    assert not os.path.exists(out_dir / "advantage_model.pt")
    report = json.loads((out_dir / "target_report.json").read_text())
    assert report["blend"] == "search" and report["eta"] == ETA
    assert report["model_diagnostics"] is None and report["sigma_u2_by_class"] == {}

    # Every searched row's target is the tilt of theta_k's prior by its own
    # centered Q at one temperature: t ∝ p * exp(clip(q~ / eta, ±8)).
    targeted = torch.load(out_dir / "targeted" / "corpus_0000.pt", weights_only=False)
    rows = leaster_rows = 0
    for ep in targeted["episodes"]:
        for e in ep:
            if e.get("kind") != "action" or "pi_target_source" not in e:
                continue
            rows += 1
            leaster_rows += int(e["node_class"].startswith("leaster|"))
            assert e["pi_target_source"] == "search" and e["distill_set"] == "targeted"
            assert e["pi_gamma"] == 1.0
            q = torch.tensor(e["search_q"], dtype=torch.float64)
            z = ((q - q.mean()) / ETA).clamp(-TILT_MAX, TILT_MAX)
            prior = torch.tensor(e["anchor_probs"], dtype=torch.float64)
            expected = torch.softmax(prior.clamp(min=1e-12).log() + z, dim=0)
            assert torch.allclose(
                torch.tensor(e["search_target"], dtype=torch.float64),
                expected,
                atol=1e-5,
            )
    assert rows == fit["rows"]
    # Leaster play is targeted like any other play row, not held to theta_k.
    assert leaster_rows > 0

    # The distill epoch trained the history oracle (its states sit on the
    # action rows only; a skipped oracle step would raise no error).
    log = [
        json.loads(line)
        for line in (out_dir / "distill_log.jsonl").read_text().splitlines()
    ]
    train = next(r for r in log if r["kind"] == "train")
    assert train["target_rows"] > 0 and train["retention_rows"] > 0
    assert train["oracle_loss"] > 0.0
    before = agent.oracle_critic.state_dict()
    after = torch.load(out_dir / "distill_epoch1.pt", weights_only=False)
    assert after["arch"] == "perceiver-recall-v2"
    trained = HistoryOracleValueNetwork(use_aux_heads=True)
    trained.load_state_dict(after["oracle_state_dict"], strict=True)
    moved = [
        k for k, v in trained.state_dict().items() if not torch.equal(v, before[k])
    ]
    assert len(moved) > len(before) // 2


def test_the_model_free_target_is_the_ablation_arm_on_rows_with_q(tmp_path):
    """Dropping the advantage model changes nothing on a searched row: the
    search blend gave the model weight zero there already."""
    agent = _v2_agent()
    corpus_dir, ckpt = _write_corpus(tmp_path, agent, {3: False, 4: False})
    out_dir = tmp_path / "iter1"
    assert tpi.main(_stage_args(corpus_dir, ckpt, out_dir)) == 0
    table = RowTable.load(str(out_dir / "row_table.pt"))
    torch.manual_seed(1)
    model = AdvantageModel(agent, "adapter", heteroscedastic=True, bilinear=True)

    def targets(model, blend):
        return targets_for_table(
            model,
            table,
            sigma_u2=1e-3,
            kappa=1.0,
            tilt_max=TILT_MAX,
            eta=ETA,
            blend=blend,
        )

    assert bool(table.has_q.all())
    assert torch.equal(
        targets(model, "search")["target"], targets(None, "search")["target"]
    )
    with pytest.raises(ValueError):
        targets(None, "fay-herriot")
