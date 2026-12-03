"""What the named play is worth at a node: the deal played out twice from
the node, once with the named play and once with the alternative.

A cell's label (the named play loses here, wins there) is a claim about
score, and this is its test. A CHOOSER checkpoint fixes the two cards at
each node: its most probable card of the named play and its most probable
other card. A CONTINUATION checkpoint then replays the deal to the node,
plays one of the two cards, and plays every seat to the end on its argmax.
The node's value is the acting seat's score with the named play minus its
score with the alternative.

One node is one draw of the hidden cards and is noisy; a cell's mean says
which play scores more at decisions like these, when the rest of the hand
is played the way the continuation plays. Reading the same nodes under a
second continuation shows whether the answer depends on that.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from sheepshead.eval.blunder_battery.deal_bootstrap import mean_interval
from sheepshead.eval.blunder_battery.game_walk import (
    cached_agent,
    map_chunks,
    play_out,
    walk,
)
from sheepshead.eval.blunder_battery.node_set import Deal, Node, NodeSet
from sheepshead.game import ACTION_IDS, ACTION_LOOKUP


@dataclass(frozen=True)
class ValueRead:
    """Both arms' scores at some of a node set's nodes. ``rows`` indexes
    ``NodeSet.nodes()``; the other lists follow ``rows``."""

    chooser: str
    continuation: str
    node_set_digest: str
    rows: list[int]
    seat: list[int]
    named_card: list[str]
    other_card: list[str]
    named_score: list[float]
    other_score: list[float]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path: str | Path) -> ValueRead:
        return cls(**json.loads(Path(path).read_text()))


@dataclass(frozen=True)
class CellValue:
    """The mean of named-play score minus alternative score over one
    group of nodes, with one-sided 95% bounds."""

    family: str
    cell: str
    group: str
    nodes: int
    value: float
    lower: float
    upper: float


def sample_rows(node_set: NodeSet, per_cell: int, seed: int = 0) -> list[int]:
    """At most ``per_cell`` nodes of every cell, drawn at random, as sorted
    indices into ``NodeSet.nodes()``."""
    by_cell: dict[tuple[str, str], list[int]] = {}
    for i, (_, node) in enumerate(node_set.nodes()):
        by_cell.setdefault((node.family, node.cell), []).append(i)
    rng = np.random.default_rng(seed)
    rows: list[int] = []
    for key in sorted(by_cell):
        cell_rows = by_cell[key]
        if len(cell_rows) > per_cell:
            cell_rows = rng.choice(cell_rows, size=per_cell, replace=False).tolist()
        rows.extend(cell_rows)
    return sorted(rows)


def value_deal(
    chooser: str, continuation: str, deal: Deal, nodes: list[Node]
) -> list[tuple[int, str, str, float, float]]:
    """(acting seat, named card, other card, named score, other score) at
    each of ``nodes``, which belong to ``deal``."""
    wanted = {(n.step, n.family): n for n in nodes}
    arms: dict[tuple[int, str], tuple[int, str, str]] = {}
    for step in walk(cached_agent(chooser), deal.mode, deal.seed, deal.trace):
        probs = step.inference.action_probs[0]
        legal = [
            ACTION_LOOKUP[a][5:]
            for a in step.inference.valid_actions
            if ACTION_LOOKUP[a].startswith("PLAY ")
        ]
        for (index, family), node in wanted.items():
            if index != step.index:
                continue
            named = _likeliest(probs, [c for c in legal if c in node.named])
            other = _likeliest(probs, [c for c in legal if c not in node.named])
            arms[index, family] = (step.actor.position, named, other)
    out = []
    agent = cached_agent(continuation)
    for node in nodes:
        seat, named, other = arms[node.step, node.family]
        scores = []
        for card in (named, other):
            opening = [*deal.trace[: node.step], ACTION_IDS[f"PLAY {card}"]]
            game = play_out(agent, deal.mode, deal.seed, opening)
            scores.append(float(game.players[seat - 1].get_score()))
        out.append((seat, named, other, scores[0], scores[1]))
    return out


def value_read(
    chooser: str,
    continuation: str,
    node_set: NodeSet,
    rows: list[int],
    workers: int,
) -> ValueRead:
    """Play both arms at the nodes ``rows`` names."""
    rows = sorted(rows)
    all_nodes = node_set.nodes()
    by_deal: dict[int, tuple[Deal, list[Node]]] = {}
    for row in rows:
        deal, node = all_nodes[row]
        by_deal.setdefault(id(deal), (deal, []))[1].append(node)
    jobs = [(chooser, continuation, deal, nodes) for deal, nodes in by_deal.values()]
    results = [r for deal in map_chunks(_value_chunk, jobs, workers) for r in deal]
    return ValueRead(
        chooser=chooser,
        continuation=continuation,
        node_set_digest=node_set.digest(),
        rows=rows,
        seat=[r[0] for r in results],
        named_card=[r[1] for r in results],
        other_card=[r[2] for r in results],
        named_score=[r[3] for r in results],
        other_score=[r[4] for r in results],
    )


def cell_values(
    node_set: NodeSet, read: ValueRead, by: str | None = None, seed: int = 0
) -> list[CellValue]:
    """The value of the named play per cell, or per value of the node
    detail ``by`` within each cell."""
    if read.node_set_digest != node_set.digest():
        raise ValueError("the value read was taken on another node set")
    all_nodes = node_set.nodes()
    deal_index = {id(deal): i for i, deal in enumerate(node_set.deals)}
    diff = np.array(read.named_score) - np.array(read.other_score)
    groups: dict[tuple[str, str, str], list[int]] = {}
    deal_of = []
    for i, row in enumerate(read.rows):
        deal, node = all_nodes[row]
        deal_of.append(deal_index[id(deal)])
        label = "" if by is None else str(node.detail.get(by, ""))
        groups.setdefault((node.family, node.cell, label), []).append(i)
    deals = np.array(deal_of)
    rng = np.random.default_rng(seed)
    out = []
    for (family, cell, label), members in sorted(groups.items()):
        idx = np.array(members)
        lower, upper = mean_interval(diff[idx], deals[idx], rng)
        out.append(
            CellValue(
                family, cell, label, len(idx), float(diff[idx].mean()), lower, upper
            )
        )
    return out


def _likeliest(probs: torch.Tensor, cards: list[str]) -> str:
    return max(cards, key=lambda c: float(probs[ACTION_IDS[f"PLAY {c}"] - 1]))


def _value_chunk(
    jobs: list[tuple[str, str, Deal, list[Node]]],
) -> list[list[tuple[int, str, str, float, float]]]:
    return [value_deal(*job) for job in jobs]
