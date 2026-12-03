"""The frozen node set: the decisions the families name on a driver
checkpoint's own games.

The driver plays seeded deals on its argmax. Each deal that contains a
named decision is kept with the driver's action trace up to its last node,
so any checkpoint can later be put in front of exactly the same decisions
(``policy_read``). The set is built once and every checkpoint is read on
it: differences between two reads are then differences between networks
on identical states, without the deal-to-deal noise of fresh scans.

File format (JSON lines): a header, then one line per kept deal.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from sheepshead.eval.blunder_battery.families import Detail, classify
from sheepshead.eval.blunder_battery.game_walk import cached_agent, map_chunks, walk
from sheepshead.eval.blunder_battery.trick_context import trick_context
from sheepshead.game import ACTION_LOOKUP


@dataclass(frozen=True)
class Node:
    """One named decision. ``named`` holds the cards of the family's named
    play; ``driver_named`` says whether the driver played one of them."""

    step: int
    family: str
    cell: str
    named: tuple[str, ...]
    detail: Detail
    driver_named: bool


@dataclass(frozen=True)
class Deal:
    mode: int
    seed: int
    # The driver's action ids through the deal's last node.
    trace: tuple[int, ...]
    nodes: tuple[Node, ...]


@dataclass(frozen=True)
class Scan:
    """A run of consecutive seeds played in one partner mode."""

    mode: int
    seed_start: int
    num_seeds: int


@dataclass(frozen=True)
class NodeSet:
    driver: str
    scans: tuple[Scan, ...]
    deals: tuple[Deal, ...]

    def nodes(self) -> list[tuple[Deal, Node]]:
        """Every node with its deal, in file order: the order reads use."""
        return [(deal, node) for deal in self.deals for node in deal.nodes]

    def deals_played(self) -> int:
        return sum(s.num_seeds for s in self.scans)

    def digest(self) -> str:
        """Identifies the node list a read was taken on."""
        key = [
            (d.mode, d.seed, n.step, n.family, n.cell, n.named) for d, n in self.nodes()
        ]
        return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]

    def save(self, path: str | Path) -> None:
        with open(path, "w") as f:
            header = {"driver": self.driver, "scans": [asdict(s) for s in self.scans]}
            f.write(json.dumps(header) + "\n")
            for deal in self.deals:
                f.write(json.dumps(asdict(deal)) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> NodeSet:
        with open(path) as f:
            header = json.loads(f.readline())
            deals = tuple(_deal_from_json(json.loads(line)) for line in f)
        scans = tuple(Scan(**s) for s in header["scans"])
        return cls(header["driver"], scans, deals)


def scan_deal(driver: str, mode: int, seed: int) -> Deal | None:
    """Play one deal with the driver; the deal when a family names one of
    its decisions."""
    nodes: list[Node] = []
    trace: list[int] = []
    for step in walk(cached_agent(driver), mode, seed):
        trace.append(step.argmax)
        ctx = trick_context(step.game, step.actor)
        if ctx is None:
            continue
        played = ACTION_LOOKUP[step.argmax][5:]
        for family, hit in classify(ctx):
            nodes.append(
                Node(
                    step=step.index,
                    family=family.name,
                    cell=hit.cell,
                    named=hit.named,
                    detail=hit.detail,
                    driver_named=played in hit.named,
                )
            )
    if not nodes:
        return None
    return Deal(mode, seed, tuple(trace[: nodes[-1].step + 1]), tuple(nodes))


def build(driver: str, scans: list[Scan], workers: int) -> NodeSet:
    """Play every scan's deals with ``driver`` and keep the named ones."""
    jobs = [
        (driver, s.mode, seed)
        for s in scans
        for seed in range(s.seed_start, s.seed_start + s.num_seeds)
    ]
    deals = map_chunks(_scan_chunk, jobs, workers)
    return NodeSet(driver, tuple(scans), tuple(d for d in deals if d is not None))


def _scan_chunk(jobs: list[tuple[str, int, int]]) -> list[Deal | None]:
    return [scan_deal(driver, mode, seed) for driver, mode, seed in jobs]


def _deal_from_json(raw: dict) -> Deal:
    nodes = tuple(Node(**{**n, "named": tuple(n["named"])}) for n in raw["nodes"])
    return Deal(raw["mode"], raw["seed"], tuple(raw["trace"]), nodes)
