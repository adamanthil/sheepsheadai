"""The blunder battery from the command line.

    # Read any checkpoints on the whole battery and print one report. Reads
    # are kept by label, so a second run only reads what is new.
    uv run python -m sheepshead.eval.blunder_battery run \
        --battery runs/blunder_battery \
        1.1=models/sheepsheadai-1.1-202611.pt theta1=runs/NAME/theta1.pt

    # Add --search for what the network's own search gains at each bidding
    # decision: about an hour of one core per checkpoint.

The rest builds and prices a node set for it.

    # 1. Freeze the decisions a driver checkpoint reaches (once).
    uv run python -m sheepshead.eval.blunder_battery build \
        --driver models/sheepsheadai-1.0-202610.pt --deals 100000 \
        --out runs/blunder_battery/nodes.jsonl

    # 2. Read a checkpoint on them.
    uv run python -m sheepshead.eval.blunder_battery read \
        --nodes runs/blunder_battery/nodes.jsonl \
        --probe runs/202609_recall_rc/pi/iter5/bidding/final.pt \
        --out runs/blunder_battery/theta5.json

    # 3. Price the cells: what the named play scores against the alternative
    #    when a checkpoint plays the hand out both ways (once per node set).
    uv run python -m sheepshead.eval.blunder_battery value \
        --nodes runs/blunder_battery/nodes.jsonl \
        --continuation models/sheepsheadai-1.0-202610.pt \
        --out runs/blunder_battery/value.json
    uv run python -m sheepshead.eval.blunder_battery value-report \
        --nodes runs/blunder_battery/nodes.jsonl runs/blunder_battery/value.json

    # 4. One or more reads side by side: rates, score missed, and the change
    #    between consecutive reads with each family's verdict.
    uv run python -m sheepshead.eval.blunder_battery report \
        --nodes runs/blunder_battery/nodes.jsonl \
        --value runs/blunder_battery/value.json \
        theta5=runs/blunder_battery/theta5.json \
        theta6=runs/blunder_battery/theta6.json
"""

from __future__ import annotations

import argparse

from sheepshead.eval.blunder_battery.battery import Battery, report, search_report
from sheepshead.eval.blunder_battery.families import FAMILIES
from sheepshead.eval.blunder_battery.node_set import NodeSet, Scan, build
from sheepshead.eval.blunder_battery.policy_read import Read, read
from sheepshead.eval.blunder_battery.prices import cell_prices, score_missed
from sheepshead.eval.blunder_battery.value_read import (
    ValueRead,
    cell_values,
    sample_rows,
    value_read,
)
from sheepshead.eval.blunder_battery.verdict import (
    cell_rates,
    compare,
    family_changes,
)
from sheepshead.game import PARTNER_BY_CALLED_ACE, PARTNER_BY_JD

MODES = (PARTNER_BY_CALLED_ACE, PARTNER_BY_JD)


def _run(args: argparse.Namespace) -> None:
    battery = Battery.load(args.battery)
    probes = dict(p.split("=", 1) for p in args.probes)
    reads = {k: battery.read(k, path, args.workers) for k, path in probes.items()}
    print(report(battery, reads))
    gains = {
        k: battery.read_search(k, path, args.workers if args.search else 0)
        for k, path in probes.items()
    }
    if any(gains.values()):
        print("\n" + search_report(gains))


def _build(args: argparse.Namespace) -> None:
    scans = [Scan(mode, args.seed_start, args.deals) for mode in MODES]
    node_set = build(args.driver, scans, args.workers)
    node_set.save(args.out)
    print(
        f"{len(node_set.nodes())} nodes in {len(node_set.deals)} of "
        f"{node_set.deals_played()} deals -> {args.out}"
    )


def _read(args: argparse.Namespace) -> None:
    node_set = NodeSet.load(args.nodes)
    read(args.probe, node_set, args.workers).save(args.out)
    print(f"{args.probe}: {len(node_set.nodes())} nodes -> {args.out}")


def _report(args: argparse.Namespace) -> None:
    node_set = NodeSet.load(args.nodes)
    reads = {
        label: Read.load(path) for label, path in (r.split("=", 1) for r in args.reads)
    }
    labels = list(reads)
    rates = {label: cell_rates(node_set, r) for label, r in reads.items()}
    per_100 = 100.0 / node_set.deals_played()
    print(
        f"deployed probability of the named play, % "
        f"({node_set.deals_played()} deals played by {node_set.driver})"
    )
    print(
        f"{'':44s}{'nodes':>7s}{'/100 deals':>11s}"
        + "".join(f"{x:>9s}" for x in labels)
    )
    for family in FAMILIES:
        # A node set built before a family existed holds none of its nodes.
        cells = [c for c in family.cells if (family.name, c.name) in rates[labels[0]]]
        if not cells:
            continue
        print(f"{family.name}: {family.named_play}")
        for cell in cells:
            key = (family.name, cell.name)
            n = rates[labels[0]][key][0]
            row = "".join(f"{100 * rates[x][key][1]:9.1f}" for x in labels)
            print(
                f"  {cell.kind.value:9s}{cell.name:33s}{n:7d}{n * per_100:11.2f}{row}"
            )
    prices = cell_prices(node_set, ValueRead.load(args.value))
    print("\nscore missed per 100 deals, against the best play in each decision")
    for family in FAMILIES:
        missed = [
            score_missed(family, prices, {k: p for k, (_, p, _) in rates[x].items()})
            for x in labels
        ]
        if None not in missed:
            row = "".join(f"{m:9.2f}" for m in missed)
            print(f"  {family.name:60s}{row}")
    for base, arm in zip(labels, labels[1:]):
        print(f"\n{base} -> {arm}: change in probability, with one-sided 95% bounds")
        for c in compare(node_set, reads[base], reads[arm]):
            mark = "fell" if c.fell else "rose" if c.rose else ""
            print(
                f"  {c.family:21s}{c.kind.value:9s}{c.cell:33s}"
                f"{100 * c.change:+7.1f}  [{100 * c.lower:+6.1f}, {100 * c.upper:+6.1f}]  {mark}"
            )
        print("  in score per 100 deals, with standard errors")
        for f in family_changes(node_set, reads[base], reads[arm], prices):
            print(f"  {f.family:21s}{f.score:+7.2f} ± {f.error:.2f}  {f.verdict.value}")


def _value(args: argparse.Namespace) -> None:
    node_set = NodeSet.load(args.nodes)
    rows = sample_rows(node_set, args.per_cell)
    chooser = args.chooser or node_set.driver
    value_read(chooser, args.continuation, node_set, rows, args.workers).save(args.out)
    print(f"{args.continuation}: {len(rows)} nodes -> {args.out}")


def _value_report(args: argparse.Namespace) -> None:
    node_set = NodeSet.load(args.nodes)
    read = ValueRead.load(args.read)
    kinds = {(f.name, c.name): c.kind.value for f in FAMILIES for c in f.cells}
    print(
        f"score with the named play minus score with the alternative, "
        f"continued by {read.continuation} (one-sided 95% bounds)"
    )
    for v in cell_values(node_set, read, args.by):
        group = f"{args.by}={v.group}" if args.by else ""
        print(
            f"  {v.family:20s}{kinds[v.family, v.cell]:9s}{v.cell:30s}{group:28s}"
            f"{v.nodes:6d}{v.value:+8.3f}  [{v.lower:+.3f}, {v.upper:+.3f}]"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="blunder_battery", description=(__doc__ or "").split("\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    a = commands.add_parser("run", help="the whole battery on any checkpoints")
    a.add_argument("--battery", required=True, help="battery directory")
    a.add_argument("--workers", type=int, default=8)
    a.add_argument(
        "--search",
        action="store_true",
        help="also read what searching each bidding decision gains (minutes per "
        "checkpoint); without it, reads already taken are still shown",
    )
    a.add_argument("probes", nargs="+", metavar="LABEL=CHECKPOINT")
    a.set_defaults(run=_run)
    b = commands.add_parser("build", help="freeze a driver's named decisions")
    b.add_argument("--driver", required=True, help="checkpoint that plays the deals")
    b.add_argument("--deals", type=int, required=True, help="deals per partner mode")
    b.add_argument("--seed-start", type=int, default=0)
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--out", required=True, help="node set file to write")
    b.set_defaults(run=_build)
    r = commands.add_parser("read", help="read a checkpoint on a node set")
    r.add_argument("--nodes", required=True, help="node set file")
    r.add_argument("--probe", required=True, help="checkpoint to read")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--out", required=True, help="read file to write")
    r.set_defaults(run=_read)
    p = commands.add_parser("report", help="rates, score missed and changes of reads")
    p.add_argument("--nodes", required=True, help="node set file")
    p.add_argument("--value", required=True, help="value read file that prices cells")
    p.add_argument("reads", nargs="+", metavar="LABEL=READ", help="in order")
    p.set_defaults(run=_report)
    v = commands.add_parser("value", help="score the named play against the rest")
    v.add_argument("--nodes", required=True, help="node set file")
    v.add_argument("--continuation", required=True, help="checkpoint that plays on")
    v.add_argument("--chooser", help="checkpoint that picks each arm's card (driver)")
    v.add_argument("--per-cell", type=int, default=4000, help="nodes sampled per cell")
    v.add_argument("--workers", type=int, default=8)
    v.add_argument("--out", required=True, help="value read file to write")
    v.set_defaults(run=_value)
    w = commands.add_parser("value-report", help="a value read cell by cell")
    w.add_argument("--nodes", required=True, help="node set file")
    w.add_argument("read", help="value read file")
    w.add_argument("--by", help="split each cell by this node detail")
    w.set_defaults(run=_value_report)
    args = parser.parse_args(argv)
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
