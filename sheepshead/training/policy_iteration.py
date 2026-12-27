#!/usr/bin/env python3
"""Search-Q policy iteration (Training_Program_Redesign §4.4;
Sheepshead_2.0_Plan_202611 section 5): one offline iteration from a frozen
theta_k corpus to a certified candidate.

    target   On every searched row, tilt theta_k's act-time policy by the
             row's own search Q, measured from its best action, at one
             temperature eta:
             t ∝ p * exp(max((q - max q) / eta, -tilt_max)). Writes the TARGETED
             CORPUS (search_target on every searched row) and
             target_report.json.
    distill  PG-off supervised projection: --trunk-epochs at --lr
             (everything trains), then --head-epochs bilinear-only epochs
             at --head-lr with the encoder frozen. An epoch is a pass over
             the current corpus's training episodes; with --replay-dirs
             each phase draws that many episodes from the whole window,
             in full shuffles back to back, the last cut short
             (``pass_slices``). Retention KL to theta_k
             on the rows search did not label (bidding decisions), the
             replayed chunks' anchors refreshed from --ckpt in memory
             (``refresh_retention_anchors``); value /
             aux / oracle regression on every row. Checkpoints + greedy
             probes per epoch; the candidate is the LAST epoch of the
             schedule (distill_best.json) — held-out target KL is logged
             as a fidelity check and selects nothing (CE_Teacher_Design
             §20.13 add. 31: the KL-best epoch left +0.003 of certified
             play on the table).
    cert     The adoption battery: n=1000 greedy probes on 4 fixed seeds
             (of the candidate, and of theta_k for the relative
             play-logit-spread bar), duplicate h2h vs theta_k (with the
             leaster-hand paired score), the pre-registered bars, and the
             informational JD reveal reads; writes cert.json.
    all      target -> distill (cert is run on the chosen epoch).

The target is the search label alone. The 1.0 recipe pooled the labels
through an advantage model fit on theta_k's features and tilted by a
Fay-Herriot blend of the two; the pooling ablation found it added nothing
measurable at a matched step size (Pooling_Ablation_202611), and that code
is retired (tag ``pipeline-1.0``).

Literature: Vieillard et al. 2020, Peng et al. 2019, Nair et al. 2020,
Abdolmaleki et al. 2018 (the advantage-weighted, KL-regularized
improvement step of the target); Anthony et al. 2017 and Silver et al.
2017/2018 (the phase-pure expert-iteration loop and its CE projection);
Li & Hoiem 2016 (retention KL on heads search cannot speak to); Kumar et
al. 2022 (separating trunk and head epochs).

Usage:
  uv run python -m sheepshead.training.policy_iteration all \\
      --corpus-dir runs/rc/pi/iter1/corpus --ckpt runs/rc/league/final.pt \\
      --out-dir runs/rc/pi/iter1
  uv run python -m sheepshead.training.policy_iteration cert \\
      --ckpt runs/rc/league/final.pt --out-dir runs/rc/pi/iter1 \\
      --candidate runs/rc/pi/iter1/distill_epoch6.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from sheepshead.agent import ppo as ppo_module
from sheepshead.agent.ppo import load_agent
from sheepshead.eval.health_probe import greedy_health_probe, pooled_jd_reveal
from sheepshead.game import ACTIONS, TRUMP
from sheepshead.rewards import RETURN_SCALE
from sheepshead.rl.atomic_files import write_json_atomically
from sheepshead.rl.corpus_rows import (
    TARGETED_SUBDIR,
    load_shard,
    shard_paths,
    sorted_valid_to_dense,
)
from sheepshead.search.decisions import infer_head
from sheepshead.search.seat_models import masked_actor_probs
from sheepshead.training.distill_corpus import file_sha16
from sheepshead.training.stage_args import default_of, parse
from sheepshead.training.suit_renaming import (
    FAIL_SUIT_RENAMINGS,
    rename_action,
    rename_episode,
)

# Rows per tilt batch in the target stage.
TARGET_BATCH_ROWS = 2048

# Partition codes for the per-row policy-loss channel (0 = no policy loss).
# targeted  = searched rows with a Stage-2 target (CE toward it): plays, and
#             under their own code searched bidding decisions, which the
#             loss averages on their own. A corpus has some forty searched
#             plays to each searched call, so one average over both would
#             give a call's decision a fortieth of a play's.
# retention = unsearched bidding rows, and leaster-play rows of a corpus that
#             did not search leasters (KL to theta_k's act-time policy — search
#             does not speak there, so the projection must not move them:
#             Learning without Forgetting, Li & Hoiem 2016).
SET_CODES = {"none": 0, "targeted": 1, "targeted_bidding": 2, "retention": 3}
# The targeted codes, and what each one's telemetry is named after.
TARGETED_GROUPS = (("targeted", "target"), ("targeted_bidding", "bid"))
MISS_KEYS = {"target": "expected_miss", "bid": "bid_miss"}
# The means a group logs, each over the group's rows.
TARGETED_STATS = tuple(
    (key, f"{prefix}_rows")
    for _, prefix in TARGETED_GROUPS
    for key in (f"{prefix}_ce", f"{prefix}_kl", f"{prefix}_weight", MISS_KEYS[prefix])
)

# Adoption bars for ``cert`` (Training_Program_Redesign §4.4 / §20.9).
CERT_SEEDS = (98765, 98766, 98767, 98768)
CERT_GAMES = 1000
CERT_H2H_DEALS = 8000
CERT_BARS = {
    "partner_trump_lead_min": 96.5,
    # Operator decision 2026-10-09: the D8k lineage certified at 0.0-0.6%
    # because its theta_0 was already there; the recall lineage's theta_0
    # leads trump at trick 0 in 3.4-4.1% of greedy defender leads and its
    # first distill read 1.7%, trending down. The bar guards against a
    # regression toward the seed's 7%, not for the finished-run value.
    "t0_trump_lead_max": 4.0,
    # Operator decision 2026-11-26 (Sheepshead_2.0_Plan_202611 section 5):
    # the candidate's median play-logit spread may sit at most this far
    # below theta_k's, read in the same cert on the same seeds. The bar
    # was an absolute 3.6, one lineage's starting spread; label-only
    # students read 3.1-3.3 at iteration 1 while gaining +0.015 to +0.022,
    # and the collapse the bar guards against (3.56 -> 2.12) still fails.
    "play_logit_spread_drop_max": 0.3,
    # pick-and-bury route (§20.14 step 6): flag the iteration if the bidding
    # heads drifted below this at 2 SE.
    "bidding_route_min": -0.003,
}


def _log_to(path: str):
    f = open(path, "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        f.write(msg + "\n")
        f.flush()

    return log


# --------------------------------------------------------------------------- #
# Corpus loading
# --------------------------------------------------------------------------- #
def load_corpus(corpus_dir: str) -> tuple[list[dict], dict]:
    """(shards, manifest); each shard is ``{"episodes", "games"}``."""
    shards = [load_shard(p) for p in shard_paths(corpus_dir)]
    with open(os.path.join(corpus_dir, "manifest.json")) as f:
        manifest = json.load(f)
    return shards, manifest


def game_indices_of(shard: dict) -> list[int]:
    games = shard["games"]
    if len(shard["episodes"]) != 5 * len(games):
        raise SystemExit("shard episode count is not 5 x games")
    return [g["game"] for g in games for _ in range(5)]


def load_games(corpus_dir: str) -> list[tuple[int, list]]:
    """Every game of a corpus in shard order: its number and its five
    per-seat episodes."""
    games = []
    for p in shard_paths(corpus_dir):
        shard = load_shard(p)
        numbers = game_indices_of(shard)[::5]
        episodes = shard["episodes"]
        games.extend((n, episodes[5 * i : 5 * i + 5]) for i, n in enumerate(numbers))
    return games


def held_out_games(paths: str) -> dict[str, set[int]]:
    """The games each earlier distillation held out, by the real path of
    the targeted corpus they came from (``holdout_games.json`` files,
    separated like PATH)."""
    held: dict[str, set[int]] = {}
    for path in filter(None, paths.split(os.pathsep)):
        with open(path) as f:
            rec = json.load(f)
        held.setdefault(os.path.realpath(rec["targeted"]), set()).update(rec["games"])
    return held


def window_episodes(corpus_dir: str, skip: dict[str, set[int]]) -> tuple[list, int]:
    """A window corpus's episodes without the games ``skip`` names for it,
    and how many games were left out."""
    games = load_games(corpus_dir)
    left_out = skip.get(os.path.realpath(corpus_dir), set())
    kept = [ep for n, eps in games if n not in left_out for ep in eps]
    return kept, len(games) - len(kept) // 5


# Episodes refreshed per batch: one batch over a full window's 420,000
# episodes peaked at a 39 GB footprint, for a step of about 40 s.
REFRESH_CHUNK_EPISODES = 20_000


def refresh_retention_anchors(
    agent, episodes: list, chunk: int = REFRESH_CHUNK_EPISODES
) -> dict:
    """Recompute, in memory, the retention anchors of replayed episodes
    from ``agent``: the network an update starts from. A replayed chunk was
    played by an earlier policy, and the bidding heads have moved since
    (a bidding phase between iterations, the updates' own drift); refreshed,
    its retention rows hold bidding where it is now instead of pulling it
    back. Files on disk and every other row are untouched.

    Retention rows are bidding decisions (pick, partner, bury: leasters are
    searched, and a called-ace call may be), which come before a seat's
    first play and first trick observation, so each episode's prefix up to
    its last retention row is encoded from zero memory, batched by step
    across up to ``chunk`` episodes at a time (each prefix starts from zero
    memory, so the chunks are independent). A retention row after a play or
    observation row (a corpus made without searched leasters) is refused,
    before any anchor is rewritten. Returns per-head row counts and the mean
    KL(refreshed || stored) per head over every row."""
    prefixes = []
    for ep in episodes:
        last = max(
            (
                i
                for i, ev in enumerate(ep)
                if ev["kind"] == "action" and ev.get("distill_set") == "retention"
            ),
            default=-1,
        )
        if last < 0:
            continue
        for ev in ep[: last + 1]:
            if ev["kind"] != "action" or infer_head(ev["valid_actions"]) == "play":
                raise SystemExit(
                    "a retention row comes after a play or trick observation: only "
                    "bidding rows can be refreshed from an episode's opening (was "
                    "the corpus made without --search-leasters?)"
                )
        prefixes.append(ep[: last + 1])
    stats: dict[str, list[float]] = {}
    for start in range(0, len(prefixes), chunk):
        _refresh_prefixes(agent, prefixes[start : start + chunk], stats)
    return {
        head: {"rows": len(kls), "kl_refreshed_stored": float(np.mean(kls))}
        for head, kls in sorted(stats.items())
    }


def _refresh_prefixes(agent, prefixes: list, stats: dict[str, list[float]]) -> None:
    """Refresh the retention anchors of ``prefixes`` (episode openings) in
    one batch per step, appending each row's KL(refreshed || stored) to
    ``stats`` under its head."""
    for _, _, ev, new in _prefix_policies(agent, prefixes):
        if ev.get("distill_set") != "retention":
            continue
        old = torch.tensor(ev["anchor_probs"], dtype=torch.float64).clamp(min=1e-12)
        kl = float((new * (new.log() - old.log())).sum())
        stats.setdefault(infer_head(ev["valid_actions"]), []).append(kl)
        ev["anchor_probs"] = [float(x) for x in new]


def _prefix_policies(agent, prefixes: list):
    """(prefix index, step, event, policy) for every event of ``prefixes``
    (episode openings of bidding decisions, each from zero memory), encoded
    in one batch per step. The policy is over the event's legal actions in
    ascending order."""
    device = ppo_module.device
    memory = torch.zeros(len(prefixes), agent.state_size, device=device)
    with torch.no_grad():
        for step in range(max((len(p) for p in prefixes), default=0)):
            live = [i for i, p in enumerate(prefixes) if len(p) > step]
            events = [prefixes[i][step] for i in live]
            states = [ev["state"] for ev in events]
            encoded = agent.encoder.encode_batch(
                states, memory_in=memory[live], device=device
            )
            memory[live] = encoded["memory_out"]
            valid = [ev["valid_actions"] for ev in events]
            probs = masked_actor_probs(
                agent, encoded, states, valid, agent.action_size, device
            ).cpu()
            for row, (i, ev) in enumerate(zip(live, events)):
                legal = sorted(ev["valid_actions"])
                policy = probs[row, [a - 1 for a in legal]].double().clamp(min=1e-12)
                yield i, step, ev, policy / policy.sum()


def name_free_policies(
    agent, prefixes: list, chunk: int = REFRESH_CHUNK_EPISODES
) -> list[list[float]]:
    """``agent``'s policy at the last decision of each prefix (an episode's
    opening, bidding decisions only), averaged over every naming of the fail
    suits, so it prefers no suit for its name. Over the legal actions in
    ascending order."""
    out: list[list[float]] = []
    for start in range(0, len(prefixes), chunk):
        part = prefixes[start : start + chunk]
        total = [np.zeros(len(p[-1]["valid_actions"])) for p in part]
        for renaming in FAIL_SUIT_RENAMINGS:
            renamed = [rename_episode(p, renaming) for p in part]
            for i, step, _, policy in _prefix_policies(agent, renamed):
                if step == len(part[i]) - 1:
                    legal = sorted(part[i][-1]["valid_actions"])
                    names = [rename_action(a, renaming) for a in legal]
                    order = sorted(names)
                    total[i] += policy.numpy()[[order.index(a) for a in names]]
        out += [(t / len(FAIL_SUIT_RENAMINGS)).tolist() for t in total]
    return out


def split_by_game(episodes: list, holdout_frac: float, seed: int) -> tuple[list, list]:
    """(train, holdout) split at GAME granularity: every corpus game
    contributes five per-seat episodes (contiguous in shard order) that
    share one deal and one outcome, so the shuffle and the cut both happen
    over 5-episode groups. Seed-deterministic."""
    if len(episodes) % 5 != 0:
        raise SystemExit(
            f"corpus episode count {len(episodes)} is not a multiple of 5 "
            "(all-seat collection guarantees 5 per game)"
        )
    games = [episodes[i : i + 5] for i in range(0, len(episodes), 5)]
    random.Random(seed).shuffle(games)
    n_holdout_games = int(len(games) * holdout_frac)
    holdout = [ep for game in games[:n_holdout_games] for ep in game]
    train = [ep for game in games[n_holdout_games:] for ep in game]
    return train, holdout


# --------------------------------------------------------------------------- #
# target
# --------------------------------------------------------------------------- #


def tilt_target(
    prior: torch.Tensor,
    advantage: torch.Tensor,
    legal: torch.Tensor,
    *,
    eta: float,
    tilt_max: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(target, z): t ∝ prior * exp(z) over the legal set, with
    z = clip(advantage / eta, ±tilt_max). ``eta`` is one temperature in
    advantage units for every row (the KL-regularized improvement step,
    MPO / AWR form), so a row's target moves by how much its decision is
    worth. Identities: a zero advantage gives the prior back exactly; a
    large edge on one action gives nearly one-hot; a constant added to every
    advantage changes nothing the clip does not touch. ``searched_rows``
    measures advantages from the best action, so the clip only bounds how
    far a bad action is pushed down and never ties the good ones."""
    z = (advantage / eta).clamp(-tilt_max, tilt_max)
    z = torch.where(legal, z, torch.zeros_like(z))
    logits = torch.log(prior.clamp(min=1e-12)) + z
    logits = torch.where(legal, logits, torch.full_like(logits, -1e9))
    return F.softmax(logits, dim=-1), z


def searched_rows(shards: list[dict], action_size: int) -> dict:
    """Every searched row of a corpus as dense ``action_size`` tensors:
    theta_k's act-time policy (``prior``), the committee's pooled Q less the
    row's best (``advantage``, at most zero), the legal mask, with the row's
    class and its (shard, episode, event) reference.

    From the best action rather than the mean: one disastrous option (going
    alone on a hand that cannot) drags the mean so far down that the clip
    tied the two calls above it in 40% of the hands where the choice between
    them matters (Suit_Bias_202612 section 7)."""
    prior, advantage, legal, classes, refs = [], [], [], [], []
    for shard_idx, shard in enumerate(shards):
        for ep_idx, episode in enumerate(shard["episodes"]):
            for ev_idx, event in enumerate(episode):
                if (
                    event.get("kind") != "action"
                    or event.get("distill_set") != "searched"
                ):
                    continue
                if event.get("search_q") is None or event.get("anchor_probs") is None:
                    raise SystemExit(
                        "a searched corpus row carries no search_q or anchor_probs "
                        f"(shard {shard_idx}, episode {ep_idx}, event {ev_idx})"
                    )
                valid = event["valid_actions"]
                q = np.asarray(event["search_q"], dtype=np.float64)
                prior.append(
                    sorted_valid_to_dense(event["anchor_probs"], valid, action_size)
                )
                advantage.append(sorted_valid_to_dense(q - q.max(), valid, action_size))
                mask = [False] * action_size
                for action_id in valid:
                    mask[action_id - 1] = True
                legal.append(mask)
                classes.append(str(event.get("node_class", "")))
                refs.append((shard_idx, ep_idx, ev_idx))
    return {
        "prior": torch.tensor(prior),
        "advantage": torch.tensor(advantage),
        "legal": torch.tensor(legal, dtype=torch.bool),
        "node_class": classes,
        "refs": refs,
    }


def _name_free_bidding_priors(rows: dict, shards: list[dict], args) -> int:
    """Replace the prior of every searched bidding row with the player's
    policy averaged over the fail suits' names; returns how many.

    A player that calls by name puts nearly everything on its favorite
    suit, which outweighed the search's preference in 30% of the pairs of
    calls it was given. Training renames the suits at every draw, so what
    is left of the favorite in a target is noise there
    (Suit_Bias_202612 section 7). Plays lean on names far less and would
    need whole games replayed, so they keep the act-time policy."""
    picked, prefixes = [], []
    for r, (shard_idx, ep_idx, ev_idx) in enumerate(rows["refs"]):
        episode = shards[shard_idx]["episodes"][ep_idx]
        if infer_head(episode[ev_idx]["valid_actions"]) != "play":
            picked.append(r)
            prefixes.append(episode[: ev_idx + 1])
    if not picked:
        return 0
    policies = name_free_policies(load_agent(args.ckpt), prefixes)
    for r, prefix, policy in zip(picked, prefixes, policies):
        rows["prior"][r] = torch.tensor(
            sorted_valid_to_dense(policy, prefix[-1]["valid_actions"], len(ACTIONS))
        )
    return len(picked)


def stage_target(args: PolicyIterationArgs) -> dict:
    """Write the targeted corpus: on every searched row, the tilt of
    theta_k's act-time policy by the row's own search Q; on bidding rows, of
    that policy averaged over the fail suits' names."""
    log = _log_to(os.path.join(args.out_dir, "policy_iteration.log"))
    corpus_dir = args.corpus_dir
    assert corpus_dir is not None  # main() requires it for this stage
    shards, manifest = load_corpus(corpus_dir)
    if manifest.get("row_schema", 1) < 4:
        raise SystemExit(
            "corpus needs row schema 4 (searched rows labeled 'searched'); an "
            "older corpus is read by the code at the tag pipeline-1.0"
        )
    rows = searched_rows(shards, len(ACTIONS))
    n_rows = len(rows["refs"])
    if n_rows == 0:
        raise SystemExit(
            "the corpus has no searched rows (the search schedule never "
            "fired) — nothing to target"
        )
    player = manifest.get("ckpt_sha256_16")
    if player is not None and player != file_sha16(args.ckpt):
        raise SystemExit(
            f"the corpus was played by {player}, not by --ckpt "
            f"({file_sha16(args.ckpt)}): its targets start from its player"
        )
    name_free = _name_free_bidding_priors(rows, shards, args)
    targets, z_parts = [], []
    for start in range(0, n_rows, TARGET_BATCH_ROWS):
        chunk = slice(start, start + TARGET_BATCH_ROWS)
        target, z = tilt_target(
            rows["prior"][chunk],
            rows["advantage"][chunk],
            rows["legal"][chunk],
            eta=args.eta,
            tilt_max=args.tilt_max,
        )
        targets.append(target)
        z_parts.append(z)
    target = torch.cat(targets)
    z_abs = torch.cat(z_parts).abs().amax(dim=1)
    kl_prior = (
        target
        * (
            torch.log(target.clamp(min=1e-12))
            - torch.log(rows["prior"].clamp(min=1e-12))
        )
    ).sum(dim=1)
    for r, (shard_idx, ep_idx, ev_idx) in enumerate(rows["refs"]):
        event = shards[shard_idx]["episodes"][ep_idx][ev_idx]
        valid = sorted(event["valid_actions"])
        event["search_target"] = [float(target[r][a - 1]) for a in valid]
        event["has_search_target"] = True
        event["distill_set"] = "targeted"
        event["pi_z_max"] = float(z_abs[r])
        event["pi_kl_to_prior"] = float(kl_prior[r])
        event["search_weight"] = 1.0

    out_dir = os.path.join(args.out_dir, TARGETED_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)
    for shard_idx, shard in enumerate(shards):
        path = os.path.join(out_dir, f"corpus_{shard_idx:04d}.pt")
        torch.save(shard, path + ".tmp")
        os.replace(path + ".tmp", path)
    report: dict = {
        "rows": n_rows,
        "name_free_priors": name_free,
        "eta": args.eta,
        "tilt_max": args.tilt_max,
        "kl_target_prior_p50": float(kl_prior.median()),
        "kl_target_prior_p90": float(kl_prior.quantile(0.9)),
        "z_max_p50": float(z_abs.median()),
        "z_max_p90": float(z_abs.quantile(0.9)),
        "frac_z_clipped": float((z_abs >= args.tilt_max - 1e-6).float().mean()),
        "per_class": {},
    }
    by_class: dict[str, list] = {}
    for r, cls in enumerate(rows["node_class"]):
        by_class.setdefault(cls, []).append(r)
    for cls, idx in by_class.items():
        if len(idx) >= 50:
            sub = torch.tensor(idx)
            report["per_class"][cls] = {
                "n": len(idx),
                "kl_p50": float(kl_prior[sub].median()),
                "z_max_p50": float(z_abs[sub].median()),
            }
    write_json_atomically(
        os.path.join(out_dir, "manifest.json"),
        {
            **manifest,
            "targeted_from": os.path.abspath(corpus_dir),
            "policy_iteration_target": report,
        },
    )
    with open(os.path.join(args.out_dir, "target_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    log(
        f"[target] {n_rows} searched rows, eta {args.eta:g}, tilt_max "
        f"{args.tilt_max:g}: KL(target||prior) p50 "
        f"{report['kl_target_prior_p50']:.4f} p90 {report['kl_target_prior_p90']:.4f}; "
        f"|z| p50 {report['z_max_p50']:.2f} p90 {report['z_max_p90']:.2f}; "
        f"clipped {100 * report['frac_z_clipped']:.1f}%"
    )
    return report


# --------------------------------------------------------------------------- #
# distill: rows, channels, losses
# --------------------------------------------------------------------------- #
def fmt_probe(probe: dict) -> str:
    """One log line of a greedy_health_probe dict: scalars to one decimal,
    the per-trick lists (seen-trump recall / false-seen, 763237e) joined
    with slashes."""
    parts = []
    for k, v in sorted(probe.items()):
        if isinstance(v, (list, tuple)):
            parts.append(f"{k} " + "/".join(f"{x:.0f}" for x in v))
        else:
            parts.append(f"{k} {v:.1f}")
    return "  ".join(parts)


def densify(probs, valid_actions, action_size: int) -> list:
    """Distribution over sorted(valid) -> fixed-width vector (zeros off the
    legal set), mirroring the target densification in store_episode_events."""
    dense = [0.0] * action_size
    if probs is not None:
        for action_id, p in zip(sorted(valid_actions), probs):
            dense[action_id - 1] = float(p)
    return dense


def store_episodes(agent, episodes: list) -> None:
    """Store corpus episodes into the agent's event buffer and annotate the
    stored action records with the distill channels (partition code, CE
    weight, act-time anchor, search Q, telemetry class) and the supervised
    value targets: return = final_score / RETURN_SCALE at every action row
    (MC target, terminal gamma = 1)."""
    for ep in episodes:
        start = len(agent.events)
        agent.store_episode_events(ep)
        src_actions = iter([e for e in ep if e["kind"] == "action"])
        for rec in agent.events[start:]:
            if rec["kind"] != "action":
                continue
            src = next(src_actions)
            dset = src.get("distill_set", "none")
            if dset == "targeted" and infer_head(src["valid_actions"]) != "play":
                dset = "targeted_bidding"
            rec["distill_set"] = SET_CODES.get(dset, 0)
            rec["search_weight"] = src.get("search_weight")
            rec["node_class"] = src.get("node_class", "")
            rec["conv_cs_ids"] = src.get("conv_cs_ids")
            rec["anchor_probs"] = densify(
                src.get("anchor_probs"), src["valid_actions"], agent.action_size
            )
            rec["search_q"] = densify(
                src.get("search_q"), src["valid_actions"], agent.action_size
            )
            ret = rec["final_return"] / RETURN_SCALE
            rec["return"] = ret
            rec["advantage"] = 0.0
            rec["return_oracle"] = ret
            rec["value_oracle"] = 0.0


class DistillChannels(NamedTuple):
    """The per-row distill channels, aligned with ``_flatten_action_steps``.

    set: partition code; weight: the row's CE weight (``search_weight``, 1
    if absent); anchor: theta_k's act-time policy, dense; search_q: the
    committee's pooled Q, dense (zero off the legal set and on unsearched
    rows)."""

    set: torch.Tensor
    weight: torch.Tensor
    anchor: torch.Tensor
    search_q: torch.Tensor


def flat_channels(agent, batch, kinds) -> DistillChannels:
    """The distill channels aligned with the agent's ``_flatten_action_steps``
    row order (same per-segment padding, same is-action selection). Rows
    without an explicit weight get 1."""
    device = ppo_module.device
    zeros = [0.0] * agent.action_size
    lengths = []
    set_list, weight_list, anchor_list, q_list, is_act_list = [], [], [], [], []
    for seg_start, seg_end in batch:
        ev_range = range(seg_start, seg_end + 1)
        lengths.append(seg_end - seg_start + 1)
        sets, weights, anchors, qs, is_act = [], [], [], [], []
        for i in ev_range:
            ev = agent.events[i]
            action = kinds[i] == "action"
            is_act.append(action)
            sets.append(float(ev.get("distill_set", 0)) if action else 0.0)
            w = ev.get("search_weight") if action else None
            weights.append(float(w) if w is not None else 1.0)
            anchor = ev.get("anchor_probs") if action else None
            anchors.append(
                torch.tensor(anchor or zeros, dtype=torch.float32, device=device)
            )
            q = ev.get("search_q") if action else None
            qs.append(torch.tensor(q or zeros, dtype=torch.float32, device=device))
        set_list.append(torch.tensor(sets, dtype=torch.float32, device=device))
        weight_list.append(torch.tensor(weights, dtype=torch.float32, device=device))
        anchor_list.append(torch.stack(anchors, dim=0))
        q_list.append(torch.stack(qs, dim=0))
        is_act_list.append(torch.tensor(is_act, dtype=torch.bool, device=device))
    pad = agent._pad_to_bt
    flat_mask = pad(is_act_list, lengths, False).view(-1)

    def per_row(tensors: list, fill: float) -> torch.Tensor:
        bt = pad(tensors, lengths, fill)
        if bt.dim() == 3:
            return bt.view(-1, bt.size(-1))[flat_mask]
        return bt.view(-1)[flat_mask]

    return DistillChannels(
        set=per_row(set_list, 0.0),
        weight=per_row(weight_list, 1.0),
        anchor=per_row(anchor_list, 0.0),
        search_q=per_row(q_list, 0.0),
    )


def student_regret(logits_flat: torch.Tensor, q_flat: torch.Tensor) -> torch.Tensor:
    """Per row, the score the student's own policy expects to miss,
    sum_a pi(a) (Q_max - Q(a)) over the legal set, read off the masked
    logits: illegal actions sit at -1e8, so pi gives them nothing and they
    never set Q_max."""
    legal = logits_flat > -1e7
    pi = F.softmax(logits_flat, dim=-1)
    q_max = q_flat.masked_fill(~legal, float("-inf")).amax(dim=-1, keepdim=True)
    return (pi * (q_max - q_flat)).masked_fill(~legal, 0.0).sum(dim=-1)


_IS_PLAY = [name.startswith("PLAY ") for name in ACTIONS]
_IS_TRUMP_PLAY = [name.startswith("PLAY ") and name[5:] in TRUMP for name in ACTIONS]


def convention_rows(agent, batch, kinds):
    """Per-action-row convention-telemetry annotations in flatten order: a
    list of ``(conv_name, trick, tracked_action_id_set)`` tuples per row
    (empty when ineligible). def_trump_lead: standard-game defender lead
    holding both classes, tracked = trump leads (lower = better);
    partner_trump_lead: partner lead holding both, tracked = trump;
    called_suit_lead: the adherent ids the generator stored."""
    rows = []
    for seg_start, seg_end in batch:
        for i in range(seg_start, seg_end + 1):
            if kinds[i] != "action":
                continue
            ev = agent.events[i]
            cls = ev.get("node_class", "") or ""
            entries = []
            if cls.startswith("std|") and cls.endswith("-lead"):
                trick = int(cls.split("|")[1].split("-")[0][1:])
                mask = ev["mask"]
                valid = [a + 1 for a in range(len(mask)) if bool(mask[a])]
                trump_plays = {a for a in valid if _IS_TRUMP_PLAY[a - 1]}
                fail_plays = {a for a in valid if _IS_PLAY[a - 1]} - trump_plays
                both = bool(trump_plays and fail_plays)
                if "-defender-" in cls:
                    if both:
                        entries.append(("def_trump_lead", trick, trump_plays))
                    if ev.get("conv_cs_ids"):
                        entries.append(
                            ("called_suit_lead", trick, set(ev["conv_cs_ids"]))
                        )
                elif "-partner-" in cls and both:
                    entries.append(("partner_trump_lead", trick, trump_plays))
            rows.append(entries)
    return rows


def accumulate_conventions(conv_counts, conv_rows, logits_flat):
    """Fold one minibatch's greedy convention behavior into
    ``conv_counts[(name, trick)] = [eligible, led_tracked_class]``."""
    greedy = logits_flat.argmax(dim=-1)
    for row_idx, entries in enumerate(conv_rows):
        for name, trick, tracked in entries:
            bin_ = conv_counts.setdefault((name, trick), [0, 0])
            bin_[0] += 1
            bin_[1] += int(int(greedy[row_idx].item()) + 1 in tracked)


def convention_report(conv_counts) -> dict:
    out = {}
    for name in ("def_trump_lead", "partner_trump_lead", "called_suit_lead"):
        pooled = [0, 0]
        t0 = [0, 0]
        for (n, trick), (elig, led) in conv_counts.items():
            if n != name:
                continue
            pooled[0] += elig
            pooled[1] += led
            if trick == 0:
                t0[0] += elig
                t0[1] += led
        if pooled[0]:
            out[f"{name}_rate"] = 100.0 * pooled[1] / pooled[0]
            out[f"{name}_n"] = pooled[0]
        if t0[0]:
            out[f"t0_{name}_rate"] = 100.0 * t0[1] / t0[0]
            out[f"t0_{name}_n"] = t0[0]
    return out


def kd_kl(anchor_flat: torch.Tensor, logits_flat: torch.Tensor) -> torch.Tensor:
    """Per-row KL(anchor || pi) over the legal set. The anchor is a masked
    probability vector (zeros off-legal); its softmax over the legal set
    equals the reference's masked-logit softmax, so storing probabilities
    loses nothing (Hinton et al. 2015)."""
    legal = anchor_flat > 0.0
    log_a = torch.where(
        legal,
        torch.log(anchor_flat.clamp(min=1e-12)),
        torch.full_like(anchor_flat, -1e9),
    )
    p_ref = F.softmax(log_a, dim=-1)
    logp_cur = F.log_softmax(logits_flat, dim=-1)
    log_p_ref = torch.log(p_ref.clamp(min=1e-12))
    return (p_ref * (log_p_ref - logp_cur)).sum(dim=-1)


def distill_losses(agent, minibatch, forward, flat, dchan, args: PolicyIterationArgs):
    """Total loss + telemetry for one minibatch: weighted CE on targeted
    rows, plays and bidding decisions each averaged over their own, retention
    KL on retention rows, value / aux / oracle regression on every row."""
    set_flat, weight_flat, anchor_flat, q_flat = dchan
    stats = {}
    logp = F.log_softmax(flat.logits_flat, dim=-1)
    zero = flat.logits_flat.new_zeros(())

    target_loss = zero
    for code, prefix in TARGETED_GROUPS:
        tg = set_flat == SET_CODES[code]
        stats[f"{prefix}_rows"] = int(tg.sum())
        if not tg.any():
            continue
        target = flat.search_target_flat[tg]
        ce = -(target * logp[tg]).sum(dim=-1)
        row_loss = ce
        if args.q_weight:
            # The expected score missed under the search's Q, at the target's
            # own temperature (Blunder_Battery_202612 §12.20.6). Cross-entropy
            # toward the tilt is forward KL(t || pi): its logit gradient pi - t
            # weighs a probability error alike whether the card costs nothing
            # or a point, so what the student cannot fit is left by
            # probability. This term, E_pi[Q_max - Q] / eta, is the expected-Q
            # part of the reverse KL(pi || t) and places that error by score
            # instead, with the target as the regulariser beside it (Muesli's
            # shape, Hessel et al. 2021). The sum's minimiser is not the tilt
            # but t(a) / (mu + (q_weight / eta) (Q_max - Q(a))), sharper
            # toward the best card; CE toward a sharper target does not do
            # the same (§12.20.7). Each student is the next prior, so watch
            # the entropy and the KL to the prior across updates.
            miss = student_regret(flat.logits_flat[tg], q_flat[tg])
            row_loss = ce + (args.q_weight / args.eta) * miss
            stats[MISS_KEYS[prefix]] = float(miss.detach().mean())
        target_loss = target_loss + (weight_flat[tg] * row_loss).mean()
        with torch.no_grad():
            ent = -(target.clamp(min=1e-12) * target.clamp(min=1e-12).log()).sum(-1)
            stats[f"{prefix}_ce"] = float(ce.mean())
            stats[f"{prefix}_kl"] = float((ce - ent).mean())
            stats[f"{prefix}_weight"] = float(weight_flat[tg].mean())

    rt = set_flat == SET_CODES["retention"]
    if rt.any():
        retention_loss = kd_kl(anchor_flat[rt], flat.logits_flat[rt]).mean()
        stats["retention_kl"] = float(retention_loss.detach())
    else:
        retention_loss = zero
    stats["retention_rows"] = int(rt.sum())

    value_loss = F.mse_loss(flat.values_flat, flat.returns_flat)
    stats["value_mse"] = float(value_loss.detach())
    total = (
        args.lambda_ce * target_loss
        + args.lambda_ret * retention_loss
        + agent.value_loss_coeff * value_loss
    )
    if agent.critic.has_aux_heads:
        aux = agent.aux_head_losses(flat, forward.points_pred_bt, minibatch)
        coeffs = agent.aux_loss_coeffs()
        heads = list(coeffs)
        aux_total = coeffs[heads[0]] * aux[heads[0]]
        for head in heads[1:]:
            aux_total = aux_total + coeffs[head] * aux[head]
        total = total + aux_total
    return total, stats


def oracle_loss_for_batch(agent, batch, kinds, minibatch):
    """Plain-MSE oracle value regression toward the MC return (+ oracle aux
    losses); None when the agent has no oracle or the rows carry no oracle
    states."""
    if agent.oracle_critic is None:
        return None
    if any(
        "oracle_state" not in agent.events[i] for s, e in batch for i in range(s, e + 1)
    ):
        return None
    oracle_seqs, returns_oracle_bt, _ = agent._build_oracle_minibatch(batch, kinds)
    values_bt, trunk_bt = agent.oracle_critic.forward_sequences_full(
        oracle_seqs, device=ppo_module.device
    )
    flat_idx = minibatch.is_action_bt.view(-1)
    loss = F.mse_loss(
        values_bt.reshape(-1)[flat_idx], returns_oracle_bt.reshape(-1)[flat_idx]
    )
    if agent.oracle_critic.has_aux_heads:
        membership, points = agent.oracle_critic.aux_losses(
            trunk_bt, oracle_seqs, minibatch.is_action_bt
        )
        loss = loss + (
            agent.oracle_membership_coeff * membership
            + agent.oracle_points_coeff * points
        )
    return loss


def cosine_scale(progress: float) -> float:
    """The cosine schedule's multiplier on the learning rate, 1 at the start
    of the distillation and 0 at its end (Loshchilov & Hutter 2017, without
    restarts)."""
    return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def pass_slices(budget: int, window: int) -> list[int]:
    """Episodes per training pass to draw ``budget`` episodes from a
    ``window`` of them: full shuffles back to back, the last one cut short.
    Without replay the budget is whole passes over the window, so every
    slice is a full one."""
    if window <= 0:
        raise ValueError("an empty window has nothing to draw")
    full, rest = divmod(budget, window)
    return [window] * full + ([rest] if rest else [])


def run_epoch(
    agent,
    episodes,
    args: PolicyIterationArgs,
    train: bool,
    lr_at: Callable[[float], None] | None = None,
    limit: int | None = None,
):
    """One pass over ``episodes`` in buffer-sized chunks; returns the
    row-weighted mean telemetry and the step count. ``lr_at``, when given,
    is called before every optimizer step with the fraction of the pass's
    episodes already passed, in [0, 1). ``limit`` cuts a training pass to
    the first ``limit`` episodes of its shuffle. With ``args.rename_suits``
    a training pass draws each episode under a random naming of the fail
    suits (``suit_renaming``); a held-out read keeps the names dealt."""
    totals: dict[str, float] = {}
    weights: dict[str, float] = {}
    conv_counts: dict = {}
    steps = 0
    order = list(range(len(episodes)))
    if train:
        random.shuffle(order)
        if limit is not None:
            order = order[:limit]
    for chunk_start in range(0, len(order), args.buffer_episodes):
        chunk = [
            episodes[i] for i in order[chunk_start : chunk_start + args.buffer_episodes]
        ]
        if train and args.rename_suits:
            chunk = [
                rename_episode(ep, random.choice(FAIL_SUIT_RENAMINGS)) for ep in chunk
            ]
        agent.reset_storage()
        store_episodes(agent, chunk)
        states, masks_t, kinds = agent._prepare_training_views()
        segments = agent._segments_from_events(kinds)
        seg_order = list(range(len(segments)))
        if train:
            random.shuffle(seg_order)
        for mb_start in range(0, len(seg_order), args.batch_segments):
            batch = [
                segments[i]
                for i in seg_order[mb_start : mb_start + args.batch_segments]
            ]
            minibatch = agent._build_minibatch_tensors(batch, states, masks_t, kinds)
            with torch.set_grad_enabled(train):
                forward = agent._forward_vectorized(
                    minibatch.states_seqs, minibatch.masks_bt
                )
                flat = agent._flatten_action_steps(minibatch, forward)
                if flat is None:
                    continue
                dchan = flat_channels(agent, batch, kinds)
                accumulate_conventions(
                    conv_counts,
                    convention_rows(agent, batch, kinds),
                    flat.logits_flat.detach(),
                )
                total, stats = distill_losses(
                    agent, minibatch, forward, flat, dchan, args
                )
                o_loss = (
                    oracle_loss_for_batch(agent, batch, kinds, minibatch)
                    if args.train_oracle
                    else None
                )
                if o_loss is not None:
                    total = total + agent.oracle_value_loss_coeff * o_loss
                    stats["oracle_loss"] = float(o_loss.detach())
            if train:
                if lr_at is not None:
                    done = mb_start / max(len(seg_order), 1) * len(chunk)
                    lr_at((chunk_start + done) / len(order))
                agent.actor_optimizer.zero_grad()
                agent.critic_optimizer.zero_grad()
                if agent.oracle_optimizer is not None:
                    agent.oracle_optimizer.zero_grad()
                total.backward()
                torch.nn.utils.clip_grad_norm_(
                    agent.actor.parameters(), agent.max_grad_norm
                )
                torch.nn.utils.clip_grad_norm_(
                    agent.encoder.parameters(), agent.max_grad_norm
                )
                torch.nn.utils.clip_grad_norm_(
                    agent.critic.parameters(), agent.max_grad_norm
                )
                agent.actor_optimizer.step()
                agent.critic_optimizer.step()
                if o_loss is not None and agent.oracle_optimizer is not None:
                    torch.nn.utils.clip_grad_norm_(
                        agent.oracle_critic.parameters(), agent.max_grad_norm
                    )
                    agent.oracle_optimizer.step()
                agent.optimizer_steps_total += 1
            steps += 1
            row_weights = {key: stats[rows] for key, rows in TARGETED_STATS}
            row_weights["retention_kl"] = stats["retention_rows"]
            for key in (*row_weights, "value_mse", "oracle_loss"):
                if key in stats:
                    w = row_weights.get(key, 1)
                    if w:
                        totals[key] = totals.get(key, 0.0) + stats[key] * w
                        weights[key] = weights.get(key, 0.0) + w
            for key in ("target_rows", "bid_rows", "retention_rows"):
                totals[key] = totals.get(key, 0.0) + stats[key]
                weights[key] = 1.0
    agent.reset_storage()
    out = {k: totals[k] / max(weights.get(k, 1.0), 1e-9) for k in totals}
    out.update(convention_report(conv_counts))
    return out, steps


def fmt_stats(stats: dict) -> str:
    parts = []
    for k in (
        *(key for key, _ in TARGETED_STATS),
        "retention_kl",
        "value_mse",
        "oracle_loss",
    ):
        if k in stats:
            parts.append(f"{k} {stats[k]:.4f}")
    parts.append(
        "rows tg/bid/rt {:.0f}/{:.0f}/{:.0f}".format(
            *(stats.get(f"{k}_rows", 0) for k in ("target", "bid", "retention"))
        )
    )
    for k in (
        "t0_def_trump_lead_rate",
        "def_trump_lead_rate",
        "partner_trump_lead_rate",
        "t0_called_suit_lead_rate",
        "called_suit_lead_rate",
    ):
        if k in stats:
            parts.append(f"{k} {stats[k]:.1f} (n={stats[k[:-5] + '_n']:.0f})")
    return "  ".join(parts)


def stage_distill(args: PolicyIterationArgs) -> list[str]:
    log = _log_to(os.path.join(args.out_dir, "policy_iteration.log"))
    targeted_dir = os.path.join(args.out_dir, TARGETED_SUBDIR)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    agent = load_agent(args.ckpt)
    if not getattr(agent.actor, "bilinear_pointer", False):
        raise SystemExit(
            "the standing projection trains the play pointer's bilinear term; "
            f"{args.ckpt} ({agent.arch_name}) has none"
        )
    games = load_games(targeted_dir)
    episodes = [ep for _, eps in games for ep in eps]
    frac = args.holdout_frac
    train_eps, holdout = split_by_game(episodes, frac, args.seed)
    log(
        f"[distill] {len(train_eps)} train / {len(holdout)} holdout episodes "
        f"(holdout {100 * frac:.1f}%; the held-out target KL is a fidelity read, "
        "it selects nothing)"
    )
    if holdout:
        # Later updates replay this corpus without these games, so they
        # stay unseen: the fixed positions of the sharpening read.
        held = {id(ep) for ep in holdout}
        write_json_atomically(
            os.path.join(args.out_dir, "holdout_games.json"),
            {
                "targeted": os.path.realpath(targeted_dir),
                "games": sorted(n for n, eps in games if id(eps[0]) in held),
            },
        )
    n_new = len(train_eps)
    skip = held_out_games(args.exclude_games)
    replay_dirs = list(filter(None, args.replay_dirs.split(os.pathsep)))
    replayed_all = []
    for replay_dir in replay_dirs:
        # Earlier corpora train every row, the holdout's games left out:
        # the holdout stays the current corpus's, against this prior.
        replayed, left_out = window_episodes(replay_dir, skip)
        replayed_all += replayed
        log(
            f"[distill] replay {replay_dir}: {len(replayed)} train episodes"
            + (f" ({left_out} held-out games left out)" if left_out else "")
        )
    refresh = None
    if replay_dirs:
        # The current chunk's anchors are already this network's: it played
        # the chunk. The replayed chunks' are refreshed from it.
        with open(os.path.join(targeted_dir, "manifest.json")) as f:
            player = json.load(f).get("ckpt_sha256_16")
        if player != file_sha16(args.ckpt):
            raise SystemExit(
                f"the current chunk was played by {player}, not by --ckpt "
                f"({file_sha16(args.ckpt)}): its stored retention anchors would "
                "not be the network the replayed chunks are refreshed from"
            )
        t0 = time.time()
        refresh = refresh_retention_anchors(agent, replayed_all)
        log(
            f"[distill] refreshed the replayed retention anchors from --ckpt in "
            f"{time.time() - t0:.1f} s: "
            + ", ".join(
                f"{head} {v['rows']} rows (KL refreshed||stored {v['kl_refreshed_stored']:.4f})"
                for head, v in refresh.items()
            )
        )
        train_eps = train_eps + replayed_all
    log_path = os.path.join(args.out_dir, "distill_log.jsonl")
    saved = []
    with open(log_path, "a") as log_f:

        def log_row(row: dict) -> None:
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()

        log_row({"kind": "config", **{k: str(v) for k, v in vars(args).items()}})
        if refresh is not None:
            log_row({"kind": "refresh", "heads": refresh})
        best_kl, best_epoch = float("inf"), 0
        if holdout:
            init_stats, _ = run_epoch(agent, holdout, args, train=False)
            best_kl = float(init_stats.get("target_kl", float("inf")))
            log(f"[distill epoch 0] holdout: {fmt_stats(init_stats)}")
            log_row({"kind": "holdout", "epoch": 0, **init_stats})
        # Each phase draws its epochs' worth of the current corpus's
        # episodes from the whole window (the corpus and any replay), so a
        # replayed corpus adds variety, not steps. Progress is counted in
        # passes over the window: without replay every slice is one, and
        # the schedule is the plain epoch loop.
        window = len(train_eps)
        plan = [
            (head_phase, n)
            for head_phase, epochs in (
                (False, args.trunk_epochs),
                (True, args.head_epochs),
            )
            for n in pass_slices(epochs * n_new, window)
        ]
        n_epochs = len(plan)
        total_passes = sum(n for _, n in plan) / window
        passes_before = 0.0
        for epoch, (head_phase, n_draw) in enumerate(plan, start=1):
            # Trunk epochs: everything trains at --lr. Head epochs: encoder
            # frozen and only the bilinear pointer tensors train, at
            # --head-lr (the §20.9 recipe: EV from the trunk pass, the
            # target realization from the head phase, in that order so
            # nothing erodes the head's work).
            share = n_draw / window
            for prm in agent.encoder.parameters():
                prm.requires_grad_(not head_phase)
            for name, prm in agent.actor.named_parameters():
                prm.requires_grad_(
                    (not head_phase) or name.startswith(("pointer_U", "pointer_V"))
                )
            actor_lr = args.head_lr if head_phase else args.lr
            agent.set_learning_rates(actor_lr=actor_lr, critic_lr=args.lr)
            lr_at: Callable[[float], None] | None = None
            if args.lr_schedule == "cosine":
                # One cosine over the whole distillation, scaling each
                # phase's rates, stepped at every optimizer step.
                def cosine_step(
                    frac: float, before=passes_before, share=share, actor_lr=actor_lr
                ) -> None:
                    scale = cosine_scale((before + frac * share) / total_passes)
                    agent.set_learning_rates(
                        actor_lr=actor_lr * scale, critic_lr=args.lr * scale
                    )

                lr_at = cosine_step

            log(
                f"[distill epoch {epoch}] "
                + (
                    f"bilinear head only, lr {args.head_lr}"
                    if head_phase
                    else f"trunk, lr {args.lr}"
                )
                + ("" if n_draw == window else f", {n_draw} of {window} episodes")
            )
            t0 = time.time()
            train_stats, steps = run_epoch(
                agent,
                train_eps,
                args,
                train=True,
                lr_at=lr_at,
                limit=None if n_draw == window else n_draw,
            )
            passes_before += share
            log(
                f"[distill epoch {epoch}] train ({steps} steps, "
                f"{(time.time() - t0) / 60:.1f} min): {fmt_stats(train_stats)}"
            )
            log_row({"kind": "train", "epoch": epoch, **train_stats})
            if holdout:
                hold_stats, _ = run_epoch(agent, holdout, args, train=False)
                log(f"[distill epoch {epoch}] holdout: {fmt_stats(hold_stats)}")
                log_row({"kind": "holdout", "epoch": epoch, **hold_stats})
                kl = float(hold_stats.get("target_kl", float("inf")))
                if kl < best_kl:
                    best_kl, best_epoch = kl, epoch
            if args.probe_games:
                probe = greedy_health_probe(agent, n_games=args.probe_games, seed=0)
                log(f"[distill epoch {epoch}] probe: " + fmt_probe(probe))
                log_row({"kind": "probe", "epoch": epoch, **probe})
            ckpt_path = os.path.join(args.out_dir, f"distill_epoch{epoch}.pt")
            agent.save(ckpt_path)
            saved.append(ckpt_path)
            log(f"[distill epoch {epoch}] saved {ckpt_path}")
        # The candidate is the last epoch of the pinned schedule (§20.14
        # step 4, amended add. 31). Held-out target KL is a fidelity
        # average over every targeted row and does not track EV (add. 14,
        # 20); selecting on it dropped the epochs that carried the gain.
        chosen = n_epochs
        write_json_atomically(
            os.path.join(args.out_dir, "distill_best.json"),
            {
                "best_epoch": chosen,
                "best_epoch_by_kl": best_epoch,
                "holdout_target_kl": best_kl,
                "checkpoint": os.path.join(args.out_dir, f"distill_epoch{chosen}.pt"),
            },
        )
        log(
            f"[distill] candidate epoch {chosen} "
            f"(holdout target KL best: {best_epoch} at {best_kl:.4f})"
        )
    return saved


# --------------------------------------------------------------------------- #
# cert
# --------------------------------------------------------------------------- #
def stage_cert(args: PolicyIterationArgs) -> dict:
    """The adoption battery on ``--candidate`` (default: distill_best.json's
    epoch) against theta_k (``--ckpt``): greedy probes at n=CERT_GAMES on
    the fixed CERT_SEEDS, the duplicate h2h vs theta_k with its leaster-hand
    paired score, and the pre-registered bars. Writes cert.json."""
    from sheepshead.eval.league_progress_eval import h2h_duplicate

    log = _log_to(os.path.join(args.out_dir, "policy_iteration.log"))
    candidate = args.candidate
    if candidate is None:
        with open(os.path.join(args.out_dir, "distill_best.json")) as f:
            candidate = json.load(f)["checkpoint"]
    if not candidate:
        raise SystemExit("no candidate checkpoint (distill_best.json names none)")
    probe_keys = (
        "called_suit_lead_rate",
        "t0_called_suit_lead_rate",
        "t0_trump_lead_rate",
        "t0_trump_lead_rate_jd",
        "partner_trump_lead_rate",
        "pick_rate",
        "leaster_rate",
        "alone_rate",
        "play_logit_spread_med",
        "play_top_prob_med",
        "play_top2_gap_med",
        "play_band_multi_rate",
    )

    def probe_battery(ckpt: str, label: str) -> tuple[list, dict]:
        agent = load_agent(ckpt)
        probes = []
        for seed in CERT_SEEDS[: args.cert_seeds]:
            t0 = time.time()
            probe = greedy_health_probe(agent, n_games=args.cert_games, seed=seed)
            probes.append(probe)
            log(
                f"[cert] {label} probe seed {seed} ({(time.time() - t0) / 60:.0f} min): "
                + "  ".join(f"{k} {probe[k]:.2f}" for k in probe_keys)
            )
        return probes, {k: float(np.mean([p[k] for p in probes])) for k in probe_keys}

    probes, means = probe_battery(candidate, "candidate")
    # theta_k on the same seeds: the referent of the relative spread bar.
    theta_probes, theta_means = probe_battery(args.ckpt, "theta_k")
    spread_drop = theta_means["play_logit_spread_med"] - means["play_logit_spread_med"]
    # Informational only (operator, 2026-11-26): when a non-picker JD holder
    # gives the partner away. No bar, no rule reads these.
    jd_reveal = {
        "candidate": pooled_jd_reveal(probes),
        "theta_k": pooled_jd_reveal(theta_probes),
    }
    for label, jd in jd_reveal.items():
        log(
            f"[cert] JD reveal ({label}, informational): mean trick "
            f"{jd['jd_reveal_trick_mean']:.2f} over {jd['jd_reveals']} reveals "
            f"({jd['jd_reveal_forced_rate']:.1f}% forced), by trick "
            + "/".join(f"{x:.0f}" for x in jd["jd_reveal_trick_share"])
            + f"; trick-0 JD rate {jd['jd_t0_jd_rate']:.1f}% of "
            f"{jd['jd_t0_choice_nodes']} choice nodes "
            f"({jd['jd_t0_lead_jd_rate']:.1f}% of {jd['jd_t0_lead_nodes']} leads)"
        )
    t0 = time.time()
    h2h = h2h_duplicate(candidate, args.ckpt, n_deals_per_mode=args.h2h_deals)
    log(
        f"[cert] h2h vs theta_k ({(time.time() - t0) / 60:.0f} min): edge "
        f"{h2h['edge']:+.4f} se {h2h['se']:.4f} (called "
        f"{h2h['modes']['called']['edge']:+.4f} / jd {h2h['modes']['jd']['edge']:+.4f}); "
        f"leaster hands {h2h['leaster']['edge']:+.4f} se {h2h['leaster']['se']:.4f} "
        f"(n={h2h['leaster']['n']})"
    )
    routed = {}
    if args.routed_reads:
        from sheepshead.eval.head_routed_h2h import routed_h2h

        # §20.14 step 5: the route that takes only the decisions search
        # teaches (plays and the partner choice; pick and bury from theta_k)
        # is the compounding statistic — it strips the variance the trunk
        # epochs add to the rest — and the pick-and-bury route is the drift
        # guard on that rest.
        for name, bid, play in (
            ("searched_only", args.ckpt, candidate),
            ("pick_bury_only", candidate, args.ckpt),
        ):
            t0 = time.time()
            res = routed_h2h(
                bid, play, args.ckpt, n_deals_per_mode=args.h2h_deals, lead_ckpt=play
            )
            routed[name] = {
                k: res[k] for k in ("edge", "se", "modes", "per_deal") if k in res
            }
            log(
                f"[cert] routed {name} vs theta_k ({(time.time() - t0) / 60:.0f} min): "
                f"{res['edge']:+.4f} se {res['se']:.4f}"
            )
    failures = []
    # Adoption gate (operator decision 2026-09-12): NON-INFERIORITY on the
    # full checkpoint — the per-iteration gain (~+0.003) sits inside the
    # 8000-deal SE, so positivity at 2 SE would reject every real step;
    # compounding is judged by the program-level slope of the searched-only
    # route (stop_rules.iteration_stop), conventions are guards.
    if h2h["edge"] + 2.0 * h2h["se"] < 0.0:
        failures.append(f"h2h vs theta_k inferior at 2 SE ({h2h['edge']:+.4f})")
    if "pick_bury_only" in routed:
        b = routed["pick_bury_only"]
        if b["edge"] + 2.0 * b["se"] < CERT_BARS["bidding_route_min"]:
            failures.append(f"pick and bury drift {b['edge']:+.4f} (route guard)")
    if means["partner_trump_lead_rate"] < CERT_BARS["partner_trump_lead_min"]:
        failures.append(f"partner trump lead {means['partner_trump_lead_rate']:.1f}")
    if means["t0_trump_lead_rate"] > CERT_BARS["t0_trump_lead_max"]:
        failures.append(f"t0 defender trump lead {means['t0_trump_lead_rate']:.1f}")
    if spread_drop > CERT_BARS["play_logit_spread_drop_max"]:
        failures.append(
            f"play logit spread {means['play_logit_spread_med']:.2f} is "
            f"{spread_drop:.2f} below theta_k's "
            f"{theta_means['play_logit_spread_med']:.2f}"
        )
    # --no-bars (validation runs only): record the battery, enforce nothing.
    enforced = not args.no_bars
    result = {
        "candidate": candidate,
        "theta_k": args.ckpt,
        "passed": (not failures) or not enforced,
        "bars_enforced": enforced,
        "failures": failures,
        "probes": probes,
        "probe_means": means,
        "theta_k_probes": theta_probes,
        "theta_k_probe_means": theta_means,
        "play_logit_spread_drop": spread_drop,
        "jd_reveal": jd_reveal,
        "h2h": h2h,
        "routed": routed,
        # The compounding statistic for stop_rules: searched-only route when
        # read, else the full h2h.
        "compounding": {
            "edge": routed["searched_only"]["edge"]
            if "searched_only" in routed
            else h2h["edge"],
            "se": routed["searched_only"]["se"]
            if "searched_only" in routed
            else h2h["se"],
            "source": "searched_only" if "searched_only" in routed else "h2h",
        },
        "bars": CERT_BARS,
    }
    with open(os.path.join(args.out_dir, "cert.json"), "w") as f:
        json.dump(result, f, indent=2)
    log(
        "[cert] "
        + ("PASS" if not failures else "FAIL: " + "; ".join(failures))
        + ("" if enforced else " (bars not enforced)")
    )
    return result


@dataclass
class PolicyIterationArgs:
    """The iteration's arguments; ``build_parser`` documents each."""

    stage: str
    ckpt: str
    out_dir: str
    corpus_dir: str | None = None
    seed: int = 0
    holdout_frac: float = 0.10
    buffer_episodes: int = 250
    batch_segments: int = 32
    eta: float = 0.014
    tilt_max: float = 16.0
    trunk_epochs: int = 6
    head_epochs: int = 4
    lr: float = 3e-5
    head_lr: float = 1e-3
    lr_schedule: str = "constant"
    lambda_ce: float = 1.0
    lambda_ret: float = 10.0
    q_weight: float = 0.0
    rename_suits: bool = False
    replay_dirs: str = ""
    exclude_games: str = ""
    train_oracle: bool = True
    probe_games: int = 500
    candidate: str | None = None
    cert_seeds: int = len(CERT_SEEDS)
    cert_games: int = CERT_GAMES
    h2h_deals: int = CERT_H2H_DEALS
    routed_reads: bool = True
    no_bars: bool = False


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("target", "distill", "cert", "all"))
    ap.add_argument(
        "--corpus-dir",
        default=default_of(PolicyIterationArgs, "corpus_dir"),
        help="schema-4 corpus",
    )
    ap.add_argument("--ckpt", required=True, help="theta_k, the corpus's generator")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=default_of(PolicyIterationArgs, "seed"))
    ap.add_argument(
        "--holdout-frac",
        type=float,
        default=default_of(PolicyIterationArgs, "holdout_frac"),
        help="game-level holdout of the distill; its target KL is a fidelity "
        "read and selects nothing",
    )
    ap.add_argument(
        "--buffer-episodes",
        type=int,
        default=default_of(PolicyIterationArgs, "buffer_episodes"),
    )
    ap.add_argument(
        "--batch-segments",
        type=int,
        default=default_of(PolicyIterationArgs, "batch_segments"),
    )
    tgt = ap.add_argument_group("target")
    tgt.add_argument(
        "--eta",
        type=float,
        default=default_of(PolicyIterationArgs, "eta"),
        help="tilt temperature in advantage units, one value for every row "
        "(0.014: the label-only step matched to the 1.0 recipe's target KL)",
    )
    tgt.add_argument(
        "--tilt-max",
        type=float,
        default=default_of(PolicyIterationArgs, "tilt_max"),
        help="the furthest an action is pushed below the best one (nats)",
    )
    dst = ap.add_argument_group("distill")
    # §20.14 step 4 (pinned 2026-09-12): six trunk epochs at 3e-5, then
    # bilinear-only head epochs at 1e-3; retention KL x10.
    dst.add_argument(
        "--trunk-epochs",
        type=int,
        default=default_of(PolicyIterationArgs, "trunk_epochs"),
        help="trunk-phase passes over the current corpus's training episodes, "
        "drawn from the whole window when corpora are replayed",
    )
    dst.add_argument(
        "--head-epochs",
        type=int,
        default=default_of(PolicyIterationArgs, "head_epochs"),
        help="head-phase passes, counted as --trunk-epochs",
    )
    dst.add_argument("--lr", type=float, default=default_of(PolicyIterationArgs, "lr"))
    dst.add_argument(
        "--lr-schedule",
        choices=("constant", "cosine"),
        default=default_of(PolicyIterationArgs, "lr_schedule"),
        help="constant: each phase at its rate; cosine: both phases' rates "
        "scaled by one cosine from 1 to 0 over the whole distillation, "
        "stepped at every optimizer step",
    )
    dst.add_argument(
        "--head-lr", type=float, default=default_of(PolicyIterationArgs, "head_lr")
    )
    dst.add_argument(
        "--lambda-ce", type=float, default=default_of(PolicyIterationArgs, "lambda_ce")
    )
    dst.add_argument(
        "--lambda-ret",
        type=float,
        default=default_of(PolicyIterationArgs, "lambda_ret"),
    )
    dst.add_argument(
        "--q-weight",
        type=float,
        default=default_of(PolicyIterationArgs, "q_weight"),
        help="add q_weight * E_pi[Q_max - Q] / eta to each targeted row's CE: "
        "the student's expected score missed under the search's Q, at the "
        "target's temperature (0 = off, 1 = the target's own)",
    )
    dst.add_argument(
        "--rename-suits",
        action="store_true",
        default=default_of(PolicyIterationArgs, "rename_suits"),
        help="draw each episode under a random naming of the fail suits, "
        "along with everything recorded for it",
    )
    dst.add_argument(
        "--replay-dirs",
        default=default_of(PolicyIterationArgs, "replay_dirs"),
        help="earlier targeted corpora to train on beside this one, separated "
        "like PATH: every row trains, their retention anchors refreshed from "
        "--ckpt in memory, and the holdout stays this corpus's",
    )
    dst.add_argument(
        "--exclude-games",
        default=default_of(PolicyIterationArgs, "exclude_games"),
        help="holdout_games.json files of earlier distillations, separated "
        "like PATH: their held-out games are left out of the replayed corpora",
    )
    dst.add_argument(
        "--no-oracle",
        dest="train_oracle",
        action="store_false",
        default=default_of(PolicyIterationArgs, "train_oracle"),
    )
    dst.add_argument(
        "--probe-games",
        type=int,
        default=default_of(PolicyIterationArgs, "probe_games"),
    )
    crt = ap.add_argument_group("cert")
    crt.add_argument(
        "--candidate", default=default_of(PolicyIterationArgs, "candidate")
    )
    crt.add_argument(
        "--cert-seeds", type=int, default=default_of(PolicyIterationArgs, "cert_seeds")
    )
    crt.add_argument(
        "--cert-games", type=int, default=default_of(PolicyIterationArgs, "cert_games")
    )
    crt.add_argument(
        "--h2h-deals", type=int, default=default_of(PolicyIterationArgs, "h2h_deals")
    )
    crt.add_argument(
        "--no-routed-reads",
        dest="routed_reads",
        action="store_false",
        default=default_of(PolicyIterationArgs, "routed_reads"),
        help="skip the head-routed searched-only / pick-and-bury-only h2h reads",
    )
    crt.add_argument(
        "--no-bars",
        action="store_true",
        default=default_of(PolicyIterationArgs, "no_bars"),
        help="record the battery without enforcing the adoption bars "
        "(pipeline validation only — never for a real iteration)",
    )
    return ap


def main(argv=None) -> int:
    args = parse(build_parser(), PolicyIterationArgs, argv)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.stage in ("target", "distill", "all") and not args.corpus_dir:
        raise SystemExit(f"stage {args.stage} needs --corpus-dir")
    if args.stage in ("target", "all"):
        stage_target(args)
    if args.stage in ("distill", "all"):
        stage_distill(args)
    if args.stage == "cert":
        stage_cert(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
