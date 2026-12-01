#!/usr/bin/env python3
"""Does a model's offense rely on its own copies defending?
(notebooks/Human_Pair_Defense_202611.md §5)

Every deal is bid (pick, call, under, bury) by the model R in all five
seats, so every arm plays the same contract. Then, from that post-bid
position, the card play is played out in several arms that differ only in
who plays which seat:

  offense (picker + partner): R, or a reference agent Y
  defense (three seats):      R R R, or X X R (one R defender, chosen by
                              the deal seed: two outsiders and one R, as at
                              a live table of two people and one AI)

For each foreign defender X and reference offense Y (two different keys)
the self-reliance interaction is

  I = [R offense: XXR - RRR] - [Y offense: XXR - RRR]

Y's change is what swapping two defenders from R to X does to an outside
offense (X's defensive strength against R's); R's change is that plus
whatever R's offense loses from no longer facing its own copies. I < 0
means R's offense leans on R defenders. The outcome is the picker's score.

Every agent observes every seat's every decision and trick end, so the
agent that plays a seat after the bid holds that seat's full memory. R
plays with the deploy artifact's sampling (or argmax with --argmax); the
foreign agents play argmax. R's sampler is reseeded per deal for the bid
and again for the play, so every arm of a deal shares its uniforms.

One JSON line per deal; a rerun with the same --out resumes.

Usage (from repo root):

    uv run python -m sheepshead.research.crossplay_offense \\
        --out runs/human_pair_defense_202611/crossplay_1.1.jsonl --deals 6000
    uv run python -m sheepshead.research.crossplay_offense \\
        --summary runs/human_pair_defense_202611/crossplay_1.1.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch

from sheepshead.agent.observation import last_trick_observation_for, observation_for
from sheepshead.agent.ppo import PPOAgent, load_agent
from sheepshead.agent.sampling import HEAD_GROUPS, DeploySampling, head_of
from sheepshead.eval.fetch_models import load_manifest, select, verify
from sheepshead.game import Game, Player, get_partner_selection_mode

DEFAULT_FOREIGN = ("v2-release", "pfsp-swish-30m")
SEED_BASE = 20261130
R = "R"
RRR = "RRR"

Row = dict[str, Any]


def resolve_model(name: str) -> Path:
    """A manifest key (verified against its pin) or a checkpoint path."""
    manifest = load_manifest()
    if name in manifest["artifacts"]:
        return verify(name, manifest)
    path = Path(name)
    if not path.exists():
        raise SystemExit(f"{name}: not a manifest key or an existing file")
    return path


def deploy_sampling() -> DeploySampling:
    """The deploy artifact's sampling (per-head temperature and band)."""
    manifest = load_manifest()
    (key,) = select(manifest, None, ["deploy"])
    s = manifest["artifacts"][key]["sampling"]
    return DeploySampling(
        temperature={h: float(s[h]) for h in HEAD_GROUPS}, band=float(s["band"])
    )


def arm_labels(foreign: list[str]) -> list[tuple[str, str, str | None]]:
    """(label, offense, foreign defender or None for R R R). Labels read
    ``offense|defense``: ``R|RRR``, ``R|<x>``, ``<y>|RRR``, ``<y>|<x>``."""
    arms: list[tuple[str, str, str | None]] = [(f"{R}|{RRR}", R, None)]
    arms += [(f"{R}|{x}", R, x) for x in foreign]
    for y in foreign:
        arms.append((f"{y}|{RRR}", y, None))
        arms += [(f"{y}|{x}", y, x) for x in foreign if x != y]
    return arms


def find_actor(game: Game) -> tuple[Player, list[int]] | None:
    for player in game.players:
        valid = player.get_valid_action_ids()
        if valid:
            return player, valid
    return None


class Crossplay:
    def __init__(
        self, agents: dict[str, PPOAgent], sampling: DeploySampling | None
    ) -> None:
        self.agents = agents
        self.sampling = sampling
        self.arms = arm_labels([k for k in agents if k != R])

    def step(
        self, game: Game, at: dict[int, str], player: Player, valid: list[int]
    ) -> None:
        """``at[seat]`` acts for ``player``; every other agent takes the same
        decision as a memory update for that seat; then the trick end."""
        actor = self.agents[at[player.position]]
        for agent in self.agents.values():
            if agent is not actor:
                agent.observe(observation_for(player, agent), player_id=player.position)
        action, _, _ = actor.act(
            observation_for(player, actor), valid, player.position, deterministic=True
        )
        player.act(action)
        if game.was_trick_just_completed and not game.is_done():
            for agent in self.agents.values():
                for seat in game.players:
                    agent.observe(
                        last_trick_observation_for(seat, agent), player_id=seat.position
                    )

    def reseed(self, seed: int) -> None:
        if self.sampling is not None:
            self.sampling.reseed(seed)

    def deal(self, d: int) -> Row:
        mode = get_partner_selection_mode(d)
        seed = SEED_BASE * 1000 + d
        game = Game(partner_selection_mode=mode, seed=seed)
        for agent in self.agents.values():
            agent.reset_recurrent_state()
        self.reseed(seed)
        everyone_r = {p: R for p in range(1, 6)}
        while (turn := find_actor(game)) is not None and head_of(turn[1]) != "play":
            self.step(game, everyone_r, *turn)
        if game.is_leaster or not game.picker:
            return {"deal": d, "mode": mode, "leaster": True}
        picker = game.picker
        partner = next(
            (
                p.position
                for p in game.players
                if p.is_secret_partner and p.position != picker
            ),
            None,
        )
        offense = {picker} | ({partner} if partner else set())
        defenders = [p for p in range(1, 6) if p not in offense]
        r_defender = random.Random(seed).choice(defenders)

        memories = {k: a.snapshot_player_memories() for k, a in self.agents.items()}
        scores: dict[str, float] = {}
        for label, off_key, x_key in self.arms:
            branch = copy.deepcopy(game)
            for k, a in self.agents.items():
                a.restore_player_memories(memories[k])
            self.reseed(seed + 1)
            at = {
                p: off_key
                if p in offense
                else R
                if x_key is None or p == r_defender
                else x_key
                for p in range(1, 6)
            }
            while (turn := find_actor(branch)) is not None:
                self.step(branch, at, *turn)
            scores[label] = branch.players[picker - 1].get_score()
        return {
            "deal": d,
            "mode": mode,
            "leaster": False,
            "alone": partner is None,
            "picker": picker,
            "partner": partner,
            "r_defender": r_defender,
            "picker_score": scores,
        }


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    agents = {R: load_agent(str(resolve_model(args.model)))}
    for key in args.foreign:
        agents[key] = load_agent(str(resolve_model(key)))
    sampling = None if args.argmax else deploy_sampling()
    agents[R].deploy_sampling = sampling
    xp = Crossplay(agents, sampling)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[int] = set()
    if out.exists():
        with out.open() as f:
            done = {json.loads(line)["deal"] for line in f}
    started, n = time.time(), 0
    with out.open("a") as f, torch.no_grad():
        for d in range(args.deals):
            if d in done:
                continue
            f.write(json.dumps(xp.deal(d)) + "\n")
            f.flush()
            n += 1
            if n % 100 == 0:
                rate = (time.time() - started) / n
                left = args.deals - len(done) - n
                print(
                    f"{len(done) + n}/{args.deals}  {rate:.2f}s/deal  "
                    f"eta {rate * left / 60:.0f} min",
                    flush=True,
                )


def mean_ci(xs: list[float]) -> tuple[float, float]:
    """Mean and its 95% half-width."""
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, 1.96 * sd / math.sqrt(n)


def summary(path: str) -> None:
    rows = [json.loads(line) for line in open(path)]
    played = [r for r in rows if not r["leaster"]]
    print(f"deals={len(rows)} played={len(played)} leasters={len(rows) - len(played)}")
    labels = sorted(played[0]["picker_score"])
    foreign = sorted({lab.split("|")[1] for lab in labels} - {RRR})
    for subset, alone in (("partnered", False), ("alone", True)):
        hands = [r["picker_score"] for r in played if r["alone"] == alone]
        print(f"\n{subset} hands: n={len(hands)}")
        for arm in labels:
            m, e = mean_ci([h[arm] for h in hands])
            won = sum(h[arm] > 0 for h in hands) / len(hands)
            print(f"  {arm:32} picker score {m:+.3f} ± {e:.3f}   won {won:.3f}")
        for x in foreign:
            for y in (k for k in foreign if k != x):
                r_change = [h[f"{R}|{x}"] - h[f"{R}|{RRR}"] for h in hands]
                y_change = [h[f"{y}|{x}"] - h[f"{y}|{RRR}"] for h in hands]
                inter = [a - b for a, b in zip(r_change, y_change)]
                (rm, re), (ym, ye), (im, ie) = (
                    mean_ci(r_change),
                    mean_ci(y_change),
                    mean_ci(inter),
                )
                print(
                    f"  X={x} Y={y}: R offense change {rm:+.3f}±{re:.3f}  "
                    f"Y offense change {ym:+.3f}±{ye:.3f}  "
                    f"interaction {im:+.3f}±{ie:.3f}"
                )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="JSON lines to write (resumes if present)")
    ap.add_argument("--summary", metavar="JSONL", help="summarize a finished run")
    ap.add_argument(
        "--model",
        default=None,
        help="R: a manifest key or checkpoint path (default: the deploy artifact)",
    )
    ap.add_argument(
        "--foreign",
        nargs="+",
        default=list(DEFAULT_FOREIGN),
        help="manifest keys or paths for X and Y (at least two)",
    )
    ap.add_argument("--deals", type=int, default=6000)
    ap.add_argument("--argmax", action="store_true", help="R plays argmax too")
    ap.add_argument("--threads", type=int, default=1, help="torch threads")
    args = ap.parse_args(argv)
    if args.summary:
        summary(args.summary)
        return
    if not args.out:
        ap.error("--out or --summary is required")
    if len(args.foreign) < 2:
        ap.error("--foreign needs at least two agents: each is X for the others' Y")
    if args.model is None:
        (args.model,) = select(load_manifest(), None, ["deploy"])
    run(args)


if __name__ == "__main__":
    main()
