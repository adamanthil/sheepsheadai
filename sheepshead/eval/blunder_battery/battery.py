"""One battery for any checkpoint: every family's nodes and prices in one
directory, with the reads taken on them kept beside.

    DIR/nodes.jsonl    the node set
    DIR/prices.json    what each cell and the wrong call are worth
    DIR/reads/LABEL.json, DIR/reads/LABEL.calls.json
    DIR/reads/LABEL.search.json    with --search: what searching bids gains

Prices are stored, not derived from the nodes: the standard families keep
every fourth deal of the set they were priced on, which is enough for a
rate but would lose precision in a price.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from sheepshead.eval.blunder_battery.call_preference import CallRead, read_calls
from sheepshead.eval.blunder_battery.families import FAMILIES
from sheepshead.eval.blunder_battery.node_set import NodeSet
from sheepshead.eval.blunder_battery.policy_read import Read, read
from sheepshead.eval.blunder_battery.prices import Prices, score_missed
from sheepshead.eval.blunder_battery.search_gain import (
    DECISIONS,
    Gain,
    read_search_gain,
)
from sheepshead.eval.blunder_battery.verdict import cell_rates

# Read on called-ace deals only, so its scores are per 100 of those and stay
# out of the total over the other families.
CALLED_ACE_ONLY = frozenset({"called_trick_fail", "called_trick_point_fail"})
CALL_HANDS = 400
SEARCH_DEALS = 600


@dataclass(frozen=True)
class Battery:
    path: Path
    nodes: NodeSet
    prices: Prices
    # Score lost per 100 called-ace deals by always calling the point card's
    # suit where the low card's suit is open.
    wrong_call: float

    @classmethod
    def load(cls, path: str | Path) -> Battery:
        path = Path(path)
        raw = json.loads((path / "prices.json").read_text())
        prices = {(family, cell): price for family, cell, price in raw["cells"]}
        return cls(path, NodeSet.load(path / "nodes.jsonl"), prices, raw["wrong_call"])

    def read(self, label: str, checkpoint: str, workers: int) -> tuple[Read, CallRead]:
        """The checkpoint's reads, from disk when already taken."""
        checkpoint = str(Path(checkpoint).resolve())
        at = self.path / "reads" / f"{label}.json"
        calls_at = at.with_suffix(".calls.json")
        at.parent.mkdir(exist_ok=True)
        if not at.exists():
            read(checkpoint, self.nodes, workers).save(at)
        plays = Read.load(at)
        if plays.probe != checkpoint:
            raise ValueError(f"{at} is a read of {plays.probe}, not {checkpoint}")
        if not calls_at.exists():
            calls = read_calls(checkpoint, CALL_HANDS, workers)
            calls_at.write_text(json.dumps(asdict(calls)))
        return plays, CallRead(**json.loads(calls_at.read_text()))

    def read_search(
        self, label: str, checkpoint: str, workers: int
    ) -> dict[str, Gain] | None:
        """What searching its bids gains the checkpoint, from disk when
        already taken; with no workers, only from disk."""
        checkpoint = str(Path(checkpoint).resolve())
        at = self.path / "reads" / f"{label}.search.json"
        if not at.exists():
            if not workers:
                return None
            gains = read_search_gain(checkpoint, SEARCH_DEALS, workers)
            rows = {name: asdict(gain) for name, gain in gains.items()}
            at.write_text(json.dumps({"probe": checkpoint, "gains": rows}))
        raw = json.loads(at.read_text())
        if raw["probe"] != checkpoint:
            raise ValueError(f"{at} is a read of {raw['probe']}, not {checkpoint}")
        return {name: Gain(**row) for name, row in raw["gains"].items()}


def _table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def report(battery: Battery, reads: dict[str, tuple[Read, CallRead]]) -> str:
    """Markdown: score missed by family, calls, then every cell's rate."""
    rates = [cell_rates(battery.nodes, plays) for plays, _ in reads.values()]
    calls = [c for _, c in reads.values()]
    missed: dict[str, list[float]] = {}
    for family in FAMILIES:
        row = [
            score_missed(family, battery.prices, {k: p for k, (_, p, _) in r.items()})
            for r in rates
        ]
        if None not in row:
            missed[family.name] = [m for m in row if m is not None]
    standard = [row for name, row in missed.items() if name not in CALLED_ACE_ONLY]
    score_rows = [
        *(
            [n, *(f"{m:.2f}" for m in row)]
            for n, row in missed.items()
            if n not in CALLED_ACE_ONLY
        ),
        ["**total**", *(f"**{sum(column):.2f}**" for column in zip(*standard))],
        *(
            [f"{n} †", *(f"{m:.2f}" for m in row)]
            for n, row in missed.items()
            if n in CALLED_ACE_ONLY
        ),
        [
            "wrong_suit_call †",
            *(f"{battery.wrong_call * (1 - c.low_suit):.2f}" for c in calls),
        ],
    ]
    call_rows = [
        [
            "low card's suit over the 10 or King's (want 100)",
            *(f"{100 * c.low_suit:.1f} ± {100 * c.low_suit_error:.1f}" for c in calls),
        ],
        *(
            [f"{pair} (want 50)", *(f"{100 * c.suit_order[pair]:.0f}" for c in calls)]
            for pair in calls[0].suit_order
        ),
    ]
    cell_rows = [
        [
            family.name,
            cell.name,
            cell.kind.value,
            f"{rates[0][key][0]:,}",
            *(f"{100 * r[key][1]:.1f}" for r in rates),
        ]
        for family in FAMILIES
        for cell in family.cells
        if (key := (family.name, cell.name)) in rates[0]
    ]
    labels = list(reads)
    return "\n\n".join(
        [
            "Score missed per 100 deals, lower is better († per 100 called-ace deals, not in the total)",
            _table(["Family", *labels], score_rows),
            "Which suit is called, %",
            _table(["Call", *labels], call_rows),
            "Probability of the named play, %",
            _table(["Family", "Cell", "Kind", "Decisions", *labels], cell_rows),
        ]
    )


def search_report(gains: dict[str, dict[str, Gain] | None]) -> str:
    """Markdown: what search gains per decision, for the labels read."""

    def cell(read: dict[str, Gain] | None, name: str) -> str:
        if read is None or name not in read:
            return "–"
        return f"{read[name].gain:+.3f} ± {read[name].error:.3f}"

    rows = [
        [name, *(cell(read, name) for read in gains.values())] for name in DECISIONS
    ]
    return "\n\n".join(
        [
            "Score per decision gained by taking the network's own search's choice "
            "(above 0: search has something to teach; below 0: it picks worse)",
            _table(["Decision", *gains], rows),
        ]
    )
