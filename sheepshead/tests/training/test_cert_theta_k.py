"""The cert's reads of theta_k (Sheepshead_2.0_Plan_202611 section 5): the
play-logit-spread bar relative to theta_k's spread on the same seeds, and
the informational JD reveal reads for both checkpoints."""

import json
import os

import pytest

from sheepshead.training import policy_iteration as tpi


def _fake_probe(spreads):
    def probe(agent, n_games, seed):
        return {
            "called_suit_lead_rate": 95.0,
            "t0_called_suit_lead_rate": 99.0,
            "t0_trump_lead_rate": 1.0,
            "t0_trump_lead_rate_jd": 2.0,
            "partner_trump_lead_rate": 99.0,
            "pick_rate": 30.0,
            "leaster_rate": 8.0,
            "alone_rate": 13.0,
            "play_logit_spread_med": spreads[agent.tag],
            "play_top_prob_med": 0.97,
            "play_top2_gap_med": 3.5,
            "play_band_multi_rate": 12.0,
            "jd_reveal_trick_counts": [1, 2, 3, 2, 1, 1],
            "jd_reveals_forced": 4,
            "jd_t0_choice_nodes": 10,
            "jd_t0_choice_jd": 2,
            "jd_t0_lead_nodes": 5,
            "jd_t0_lead_jd": 1,
        }

    return probe


@pytest.mark.parametrize(
    "candidate_spread, theta_spread, passes",
    [
        (3.12, 3.22, True),  # a label-only student: under the old 3.6, fine
        (2.93, 3.22, True),  # 0.29 below
        (2.12, 3.56, False),  # the collapse the bar guards against
        (4.10, 3.60, True),  # sharper than theta_k
    ],
)
def test_the_spread_bar_is_relative_to_theta_k(
    tmp_path, monkeypatch, candidate_spread, theta_spread, passes
):
    import sheepshead.eval.league_progress_eval as lpe

    spreads = {"cand.pt": candidate_spread, "theta.pt": theta_spread}

    def fake_load(path):
        agent = type("A", (), {})()
        agent.tag = os.path.basename(path)
        return agent

    monkeypatch.setattr(tpi, "load_agent", fake_load)
    monkeypatch.setattr(tpi, "greedy_health_probe", _fake_probe(spreads))
    monkeypatch.setattr(
        lpe,
        "h2h_duplicate",
        lambda *a, **k: {
            "edge": 0.01,
            "se": 0.003,
            "modes": {"called": {"edge": 0.01}, "jd": {"edge": 0.01}},
            "leaster": {"edge": 0.0, "se": 0.01, "n": 10},
        },
    )
    out_dir = tmp_path / "iter"
    argv = [
        "cert",
        "--ckpt",
        str(tmp_path / "theta.pt"),
        "--out-dir",
        str(out_dir),
        "--candidate",
        str(tmp_path / "cand.pt"),
        "--cert-seeds",
        "2",
        "--no-routed-reads",
    ]
    assert tpi.main(argv) == 0
    cert = json.loads((out_dir / "cert.json").read_text())
    assert cert["passed"] is passes
    assert cert["play_logit_spread_drop"] == pytest.approx(
        theta_spread - candidate_spread
    )
    assert cert["bars"]["play_logit_spread_drop_max"] == 0.3
    assert ("play logit spread" in " ".join(cert["failures"])) is (not passes)
    # The JD reads are pooled over the seeds for both checkpoints and gate
    # nothing.
    for label in ("candidate", "theta_k"):
        jd = cert["jd_reveal"][label]
        assert jd["jd_reveals"] == 20 and jd["jd_reveals_forced"] == 8
        assert jd["jd_reveal_trick_mean"] == pytest.approx(23 / 10)
        assert jd["jd_t0_jd_rate"] == pytest.approx(20.0)
        assert jd["jd_t0_lead_jd_rate"] == pytest.approx(20.0)
        assert sum(jd["jd_reveal_trick_share"]) == pytest.approx(100.0)
