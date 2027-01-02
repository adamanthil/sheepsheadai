"""h2h_duplicate's sharded evaluation must be bit-identical to the serial
loop (CE_Teacher_Design §20.13: 8000-deal certs are the standard read)."""

from __future__ import annotations

import pytest
import torch

from sheepshead.agent.ppo import PPOAgent
from sheepshead.agent.sampling import HEAD_GROUPS, DeploySampling
from sheepshead.eval.league_progress_eval import h2h_duplicate
from sheepshead.game import ACTIONS


@pytest.mark.slow
def test_sharded_reads_match_the_serial_one_under_a_sampler(tmp_path):
    """With a deployment sampler on both sides the sharded evaluation
    matches the serial one in every deal and every statistic built from
    them, and the read differs from the argmax field's."""
    paths = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        path = str(tmp_path / f"agent{seed}.pt")
        PPOAgent(len(ACTIONS), arch="perceiver-recall-v2").save(path)
        paths.append(path)
    cand, anchor = paths

    def sampler():
        return DeploySampling(temperature={h: 1.0 for h in HEAD_GROUPS}, band=None)

    def read(workers, field):
        return h2h_duplicate(
            cand,
            anchor,
            n_deals_per_mode=6,
            n_boot=20,
            workers=workers,
            hero_sampling=sampler(),
            field_sampling=sampler() if field else None,
        )

    serial, par = read(1, True), read(2, True)
    assert serial["per_deal"] == par["per_deal"]
    assert serial["per_deal_leaster_hands"] == par["per_deal_leaster_hands"]
    assert serial["edge"] == par["edge"] and serial["se"] == par["se"]
    for key in ("leaster", "non_leaster"):
        a, b = serial[key], par[key]
        assert a["hands"] == b["hands"]
        if a["hands"]:
            assert a["edge"] == b["edge"] and a["se"] == b["se"]
    assert serial["per_deal"] != read(1, False)["per_deal"]
