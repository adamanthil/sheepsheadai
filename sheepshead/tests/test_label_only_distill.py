"""The distillation recipe on the 2.0 architecture
(Sheepshead_2.0_Plan_202611 section 5): targets from the search labels
alone, leaster rows among them, and a distill that trains the history
oracle."""

import json

import pytest
import torch

from sheepshead.agent.oracle import HistoryOracleValueNetwork
from sheepshead.agent.ppo import PPOAgent
from sheepshead.game import ACTIONS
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
        "--eta",
        str(ETA),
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

    report = json.loads((out_dir / "target_report.json").read_text())
    assert report["eta"] == ETA and report["rows"] > 0

    # Every searched row's target is the tilt of theta_k's prior by its own
    # centered Q at one temperature: t ∝ p * exp(clip(q~ / eta, ±8)).
    targeted = torch.load(out_dir / "targeted" / "corpus_0000.pt", weights_only=False)
    rows = leaster_rows = 0
    for ep in targeted["episodes"]:
        for e in ep:
            if e.get("kind") != "action" or e["distill_set"] != "targeted":
                continue
            rows += 1
            leaster_rows += int(e["node_class"].startswith("leaster|"))
            q = torch.tensor(e["search_q"], dtype=torch.float64)
            z = ((q - q.mean()) / ETA).clamp(-TILT_MAX, TILT_MAX)
            prior = torch.tensor(e["anchor_probs"], dtype=torch.float64)
            expected = torch.softmax(prior.clamp(min=1e-12).log() + z, dim=0)
            assert torch.allclose(
                torch.tensor(e["search_target"], dtype=torch.float64),
                expected,
                atol=1e-5,
            )
    assert rows == report["rows"]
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
