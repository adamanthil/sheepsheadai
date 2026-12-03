"""A checkpoint's read on a frozen node set: at every node, the
probability it puts on the family's named play.

The probe replays each kept deal along the driver's trace, so it sees the
same cards and the same history as the driver did while building its own
recurrent memory. The headline number is the probability under the
deployed play sampler (the manifest's play temperature and logit band),
since that is what a player at the table meets; the raw policy
probability and the argmax are kept beside it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from sheepshead.agent.sampling import DeploySampling
from sheepshead.agent.traced_game import StepInference
from sheepshead.eval.blunder_battery.game_walk import cached_agent, map_chunks, walk
from sheepshead.eval.blunder_battery.node_set import Deal, NodeSet
from sheepshead.game import ACTION_IDS

# The deployed play sampler (models/manifest.json, 1.0 and 1.1).
PLAY_SAMPLER = DeploySampling(temperature={"play": 0.5}, band=1.0)


@dataclass(frozen=True)
class Read:
    """One probe on one node set; the lists follow ``NodeSet.nodes()``."""

    probe: str
    node_set_digest: str
    deployed: list[float]
    raw: list[float]
    argmax: list[bool]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path: str | Path) -> Read:
        return cls(**json.loads(Path(path).read_text()))


def named_play_probability(
    inference: StepInference, named: tuple[str, ...]
) -> tuple[float, float, bool]:
    """(deployed probability, raw probability, argmax is named) of playing
    one of the ``named`` cards at this decision."""
    probs = inference.action_probs[0].detach().cpu()
    ids = [ACTION_IDS[f"PLAY {card}"] - 1 for card in named]
    log_probs = torch.log(probs.clamp(min=1e-30)).numpy()
    deployed = PLAY_SAMPLER.distribution(log_probs, sorted(inference.valid_actions))
    return (
        float(deployed[ids].sum()),
        float(probs[ids].sum()),
        int(np.argmax(log_probs)) in ids,
    )


def read_deal(probe: str, deal: Deal) -> list[tuple[float, float, bool]]:
    """The probe's named-play probabilities at the deal's nodes, in order."""
    out: dict[tuple[int, str], tuple[float, float, bool]] = {}
    for step in walk(cached_agent(probe), deal.mode, deal.seed, deal.trace):
        for node in deal.nodes:
            if node.step != step.index:
                continue
            out[node.step, node.family] = named_play_probability(
                step.inference, node.named
            )
    return [out[node.step, node.family] for node in deal.nodes]


def read(probe: str, node_set: NodeSet, workers: int) -> Read:
    """Replay every kept deal with ``probe``."""
    jobs = [(probe, deal) for deal in node_set.deals]
    rows = [
        r for deal_rows in map_chunks(_read_chunk, jobs, workers) for r in deal_rows
    ]
    return Read(
        probe=probe,
        node_set_digest=node_set.digest(),
        deployed=[r[0] for r in rows],
        raw=[r[1] for r in rows],
        argmax=[r[2] for r in rows],
    )


def _read_chunk(jobs: list[tuple[str, Deal]]) -> list[list[tuple[float, float, bool]]]:
    return [read_deal(probe, deal) for probe, deal in jobs]
