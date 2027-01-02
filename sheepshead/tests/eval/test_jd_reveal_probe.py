"""The greedy probe's JD reveal reads (JD_Concealment_202611 section 5):
when a non-picker JD holder gives the hidden partner away."""

import pytest

from sheepshead.agent.ppo import PPOAgent
from sheepshead.eval.health_probe import greedy_health_probe, pooled_jd_reveal
from sheepshead.game import ACTIONS
from sheepshead.tests.seeding import seed_all


@pytest.mark.slow
def test_the_probe_counts_jd_reveals_consistently():
    seed_all(0)
    agent = PPOAgent(len(ACTIONS), arch="perceiver-recall-v2")
    probes = [greedy_health_probe(agent, n_games=40, seed=s) for s in (1, 2)]
    for probe in probes:
        assert len(probe["jd_reveal_trick_counts"]) == 6
        assert probe["jd_reveals"] == sum(probe["jd_reveal_trick_counts"])
        assert 0 <= probe["jd_reveals_forced"] <= probe["jd_reveals"]
        assert probe["jd_t0_choice_jd"] <= probe["jd_t0_choice_nodes"]
        assert probe["jd_t0_lead_nodes"] <= probe["jd_t0_choice_nodes"]
        assert probe["jd_t0_lead_jd"] <= probe["jd_t0_choice_jd"]
        # Half the games are JD-partner; a seat reveals at most once a game.
        assert probe["jd_reveals"] <= probe["games"] // 2
        assert 0.0 <= probe["jd_reveal_trick_mean"] <= 5.0
        # Sharpness at multi-legal play nodes.
        assert probe["play_nodes"] > 0
        assert 1.0 / 8 <= probe["play_top_prob_med"] <= 1.0
        assert 0.0 <= probe["play_top2_gap_med"] <= probe["play_logit_spread_med"]
        assert 0.0 <= probe["play_band_multi_rate"] <= 100.0
        # The trick-0 splits are subsets of the reads they split.
        assert probe["t0_called_leads"] <= probe["called_leads"]
        assert probe["t0_def_leads_jd"] <= probe["t0_def_leads"]
        assert 0.0 <= probe["t0_called_suit_lead_rate"] <= 100.0
        assert 0.0 <= probe["t0_trump_lead_rate_jd"] <= 100.0
    pooled = pooled_jd_reveal(probes)
    assert pooled["jd_reveals"] == sum(p["jd_reveals"] for p in probes) > 0
    assert sum(pooled["jd_reveal_trick_share"]) == pytest.approx(100.0)
