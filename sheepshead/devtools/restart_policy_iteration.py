#!/usr/bin/env python3
"""One-off: restart a run's policy iteration on the rolling-update recipe,
either adopting a corpus already searched as its first update (the restart
plan of 2026-12-24, section 5) or, with adopt --no-corpus, leaving the run
to search its first update itself.

  scan      List the corpus games the current rules would search
            differently: every called-ace hand the picker played alone (an
            alone call leaves the picker's eight cards free, so some worlds
            give it all three aces, where the callable-card fix changed the
            legal calls, the call's probability and the world's weight), and
            every hand whose picker held all three fail aces at the call.
            Among those, the ones whose picker also held a 10 had another
            legal call set.
  research  Write a copy of the corpus to a new directory with those games
            searched again by this code along their stored plays: every
            decision takes its stored action and must reproduce its stored
            anchor. Where the picker held three aces and a 10 the stored
            actions are kept up to the call, then the policy samples, as a
            fresh game would. Selecting games by their hand is upstream of
            that draw. The source corpus is not touched.
  adopt     Archive the run's policy iteration (pi/, its logs and panel
            reads, state.json and config.json) into pi_archive_2.0/,
            clear the policy-iteration part of state.json and its
            iteration tripwires, rewrite config.json's policy_iteration
            section to this code's defaults and its recipe to this
            code's (2.1), and install the researched
            corpus as pi/iter1/update1/corpus with the record the
            orchestrator checks it by. With --no-corpus it installs none,
            and the run searches iteration 1 itself, as any update. Prints
            the plan and the diffs and changes nothing without --apply.
            Refuses while any process has a file open under the run, or
            names it on its command line.

Usage:
  python -m sheepshead.devtools.restart_policy_iteration scan --corpus DIR
  python -m sheepshead.devtools.restart_policy_iteration research \\
      --corpus DIR --out NEW_DIR --workers 8
  python -m sheepshead.devtools.restart_policy_iteration adopt \\
      --run runs/202611_recall_v2 (--corpus NEW_DIR | --no-corpus) [--apply]
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import torch

from sheepshead.game import (
    ACTION_LOOKUP,
    CALLED_10S,
    CALLED_ACES,
    DECK,
    PARTNER_BY_CALLED_ACE,
)
from sheepshead.rl.atomic_files import write_json_atomically
from sheepshead.rl.corpus_rows import load_shard, shard_paths
from sheepshead.search.decisions import infer_head
from sheepshead.training import distill_corpus
from sheepshead.training.distill_corpus import file_sha16
from sheepshead.training.program_config import RECIPE, PolicyIterationConfig
from sheepshead.training.run_training_program import SEARCH_SETTINGS

# The recipe the archived policy iteration ran under; everything before
# the handoff (bootstrap, oracle, league, theta_0) is shared with it.
ARCHIVED_RECIPE = "2.0"
PI_ARCHIVE = f"pi_archive_{ARCHIVED_RECIPE}"


# --------------------------------------------------------------------------- #
# scan
# --------------------------------------------------------------------------- #
def _call_row(episodes: list) -> tuple[int, dict] | None:
    """(seat, event) of the game's partner decision, if it had one."""
    for seat, ep in enumerate(episodes, start=1):
        for ev in ep:
            if ev["kind"] == "action" and infer_head(ev["valid_actions"]) == "partner":
                return seat, ev
    return None


def scan(corpus_dir: str) -> dict:
    """The games to search again, by reason (see the module docstring)."""
    alone, three_aces, held_ten = [], [], []
    games = 0
    for path in shard_paths(corpus_dir):
        shard = load_shard(path)
        for i, meta in enumerate(shard["games"]):
            games += 1
            if meta["mode"] != "called":
                continue
            call = _call_row(shard["episodes"][5 * i : 5 * i + 5])
            if call is None:
                continue
            _, ev = call
            hand = {DECK[c - 1] for c in ev["state"]["hand_ids"] if c}
            if ACTION_LOOKUP[ev["action"]] == "ALONE":
                alone.append(meta["game"])
            if set(CALLED_ACES) <= hand:
                three_aces.append(meta["game"])
                if hand & set(CALLED_10S):
                    held_ten.append(meta["game"])
    research = sorted(set(alone) | set(three_aces))
    return {
        "corpus": os.path.realpath(corpus_dir),
        "games": games,
        "called_alone": sorted(alone),
        "three_aces_at_call": sorted(three_aces),
        "held_a_ten": sorted(held_ten),
        "research": research,
    }


# --------------------------------------------------------------------------- #
# research
# --------------------------------------------------------------------------- #
def _git_rev() -> str:
    """The code's commit, for the adoption record."""
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    return out.stdout.strip() or "unknown"


def _research_game(task: tuple) -> dict:
    """One stored game played again by this code: its stored actions, up to
    the partner call when ``sample_from_call``, then the policy's own."""
    game_idx, mode, seats, sample_from_call = task
    agent = distill_corpus._W["agent"]
    queues = [iter(rows) for rows in seats]
    act = type(agent).act
    worst = [0.0]
    sampling = [False]

    def replayed_act(state, valid_actions, player_id: int, deterministic=False):
        action, log_prob, value = act(
            agent, state, valid_actions, player_id, deterministic
        )
        if sample_from_call and infer_head(valid_actions) == "partner":
            sampling[0] = True
        if sampling[0]:
            return action, log_prob, value
        stored = next(queues[player_id - 1])
        anchor = stored["anchor_probs"]
        if anchor is not None:
            probs = agent.last_action_probs
            legal = sorted(valid_actions)
            got = [float(probs[a - 1]) for a in legal]
            total = sum(max(p, 1e-12) for p in got)
            gap = max(abs(max(p, 1e-12) / total - q) for p, q in zip(got, anchor))
            worst[0] = max(worst[0], gap)
        if stored["action"] not in valid_actions:
            raise RuntimeError(f"game {game_idx}: a stored action is not legal")
        return stored["action"], log_prob, value

    agent.act = replayed_act
    try:
        result = distill_corpus.play_corpus_game((game_idx, mode))
    finally:
        del agent.act
    result["anchor_gap"] = worst[0]
    return result


def research(
    corpus_dir: str, out_dir: str, workers: int, only: set[int] | None = None
) -> dict:
    """Write the researched copy of ``corpus_dir`` to ``out_dir``; ``only``
    restricts the research to those games (a check, not an adoption)."""
    found = scan(corpus_dir)
    redo = set(found["research"])
    if only is not None:
        redo &= only
    sample = set(found["held_a_ten"]) & redo
    with open(os.path.join(corpus_dir, "manifest.json")) as f:
        manifest = json.load(f)
    tasks, where = [], {}
    shards = {path: load_shard(path) for path in shard_paths(corpus_dir)}
    for path, shard in shards.items():
        for i, meta in enumerate(shard["games"]):
            if meta["game"] not in redo:
                continue
            where[meta["game"]] = (path, i)
            seats = [
                [
                    {"action": ev["action"], "anchor_probs": ev.get("anchor_probs")}
                    for ev in ep
                    if ev["kind"] == "action"
                ]
                for ep in shard["episodes"][5 * i : 5 * i + 5]
            ]
            mode = PARTNER_BY_CALLED_ACE  # every game researched is called-ace
            tasks.append((meta["game"], mode, seats, meta["game"] in sample))
    init_args = {**manifest["config"], "node_telemetry": None}
    with get_context("spawn").Pool(
        workers, initializer=distill_corpus.worker_init, initargs=(init_args,)
    ) as pool:
        results = list(pool.imap_unordered(_research_game, tasks, chunksize=1))
    worst = max((r["anchor_gap"] for r in results), default=0.0)
    if worst > 1e-4:
        raise SystemExit(
            f"a replayed game's policy left its stored anchor by {worst:.2e}"
        )
    os.makedirs(out_dir, exist_ok=False)
    telemetry = []
    for res in results:
        path, i = where[res["game"]]
        shard = shards[path]
        shard["episodes"][5 * i : 5 * i + 5] = res["episodes"]
        meta = shard["games"][i]
        meta.update(is_leaster=res["is_leaster"], alone_called=res["alone_called"])
        telemetry += res["telemetry"]
    for path, shard in shards.items():
        dst = os.path.join(out_dir, os.path.basename(path))
        torch.save(shard, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    src_nodes = os.path.join(corpus_dir, "nodes.jsonl")
    if os.path.exists(src_nodes):
        with open(src_nodes) as f, open(os.path.join(out_dir, "nodes.jsonl"), "w") as g:
            for line in f:
                if json.loads(line).get("game") not in redo:
                    g.write(line)
            for row in telemetry:
                g.write(json.dumps(row) + "\n")
    record = {
        "source": os.path.realpath(corpus_dir),
        "source_git_rev": manifest.get("git_rev"),
        "research_git_rev": _git_rev(),
        "researched": sorted(redo),
        "complete": only is None,
        "sampled_from_call": sorted(sample),
        "max_anchor_gap": worst,
        "reasons": {
            k: found[k] for k in ("called_alone", "three_aces_at_call", "held_a_ten")
        },
        "note": "classes and gap_percentiles are the source's; nodes.jsonl has "
        "the researched games' rows in place of theirs",
    }
    manifest["research"] = record
    write_json_atomically(os.path.join(out_dir, "manifest.json"), manifest)
    return record


# --------------------------------------------------------------------------- #
# adopt
# --------------------------------------------------------------------------- #
def cleared_state(state: dict) -> dict:
    """``state`` with its policy iteration cleared: the iterations, their
    tripwires (each is read once, so the new iterations would skip theirs)
    and the phase's time; bootstrap, oracle and league stay."""
    out = json.loads(json.dumps(state))
    out["policy_iteration"] = {"iterations": {}, "theta": None}
    out["tripwires"] = {
        k: v for k, v in state.get("tripwires", {}).items() if not k.startswith("iter")
    }
    out.get("phase_times", {}).pop("policy_iteration", None)
    if out.get("status") == "running":
        out["status"] = "paused"
    return out


def new_config(config: dict) -> dict:
    """``config`` with its policy_iteration section set to this code's
    defaults, keeping the fields that start the phase, and naming this
    code's recipe (the relaunch refuses the archived one's)."""
    out = json.loads(json.dumps(config))
    out["recipe"] = RECIPE
    defaults = asdict(PolicyIterationConfig())
    old = config.get("policy_iteration", {})
    for key in ("theta_0", "league_dir", "bidding_first"):
        if key in old:
            defaults[key] = old[key]
    out["policy_iteration"] = defaults
    return out


def state_changes(before: dict, after: dict) -> list[str]:
    """What clearing the policy iteration removes from state.json, in
    lines (the iterations' certs carry per-deal arrays, too long to diff)."""
    lines = []
    iterations = sorted(before["policy_iteration"]["iterations"], key=int)
    lines.append(
        f"state.json: remove policy_iteration iterations {', '.join(iterations) or 'none'}"
        f" (theta {before['policy_iteration'].get('theta')!r})"
    )
    gone = sorted(set(before.get("tripwires", {})) - set(after["tripwires"]))
    lines.append(f"state.json: remove tripwires {', '.join(gone) or 'none'}")
    if "policy_iteration" in before.get("phase_times", {}):
        lines.append("state.json: remove phase_times.policy_iteration")
    if before.get("status") != after.get("status"):
        lines.append(
            f"state.json: status {before.get('status')} -> {after.get('status')}"
        )
    kept = [
        k
        for k in before
        if k not in ("policy_iteration", "tripwires", "phase_times", "status")
    ]
    lines.append(f"state.json: keep {', '.join(kept)}")
    return lines


def _diff(before: dict, after: dict, name: str) -> list[str]:
    return list(
        difflib.unified_diff(
            json.dumps(before, indent=2, sort_keys=True).splitlines(),
            json.dumps(after, indent=2, sort_keys=True).splitlines(),
            f"{name} (now)",
            f"{name} (after adopt)",
            lineterm="",
        )
    )


def _readers(run_dir: str) -> list[str]:
    """Processes with a file open under the run, or naming it."""
    found = []
    lsof = subprocess.run(["lsof", "+D", run_dir], capture_output=True, text=True)
    found += lsof.stdout.splitlines()[1:]
    ps = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True)
    name = os.path.basename(os.path.normpath(run_dir))
    found += [
        line
        for line in ps.stdout.splitlines()
        if name in line and "restart_policy_iteration" not in line
    ]
    return found


def links_into(root: str, target_dir: str) -> list[str]:
    """Every symlink under ``root`` that resolves into ``target_dir``."""
    inside = os.path.realpath(target_dir) + os.sep
    found = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in dirnames + filenames:
            path = os.path.join(dirpath, name)
            if os.path.islink(path) and (os.path.realpath(path) + os.sep).startswith(
                inside
            ):
                found.append(path)
    return sorted(found)


STEPS = ("copies", "links", "moves", "corpus", "records", "state", "config", "panels")

_ADOPTED_NOTE = (
    "equal in distribution, not draw-identical, to what this "
    "code would search from scratch: the action table's widening "
    "changes torch's sampled plays; every search along the stored "
    "plays reproduces (Blunder_Battery_202612 section 12.20)"
)


def _after_step(step: str) -> None:
    """Called once each adopt step is done (a seam for the interruption tests)."""


def _plan_adoption(
    run_dir: str, corpus_dir: str | None, runs_root: str
) -> tuple[dict, list[str]]:
    """The adoption's journal (every path it moves, copies or repoints) and
    the problems that block it. Without ``corpus_dir`` nothing is installed
    for iteration 1, and the run searches it."""
    pi_dir = os.path.join(run_dir, "pi")
    program = os.path.join(run_dir, "program")
    archive = os.path.join(run_dir, PI_ARCHIVE)
    with open(os.path.join(program, "state.json")) as f:
        state = json.load(f)
    theta0 = state["league"]["handoff"]["checkpoint"]
    # The orchestrator stores paths relative to the repo root it runs in,
    # the parent of the run's runs/; read them there, not from the cwd.
    theta0_file = os.path.join(os.path.dirname(os.path.dirname(run_dir)), theta0)
    cfg = PolicyIterationConfig()
    seed = cfg.corpus_seed_base + cfg.update_number(1, 1)
    search = {key: getattr(cfg, key) for key in SEARCH_SETTINGS}
    problems, manifest = [], {}
    if corpus_dir is not None:
        with open(os.path.join(corpus_dir, "manifest.json")) as f:
            manifest = json.load(f)
        problems += _corpus_problems(manifest, theta0, theta0_file, seed, search)
    problems += [f"in use: {line}" for line in _readers(run_dir)]

    moves = [[pi_dir, os.path.join(archive, "pi")]]
    for name in sorted(os.listdir(program)):
        if name.startswith(("pi_iter", "panel_iter", "panelB_iter")):
            moves.append(
                [os.path.join(program, name), os.path.join(archive, "program", name)]
            )
    copies = [
        [os.path.join(program, name), os.path.join(archive, "program", name)]
        for name in ("state.json", "config.json", "panel_reads.csv", "report.md")
        if os.path.exists(os.path.join(program, name))
    ]
    real_pi = os.path.realpath(pi_dir)
    links = []
    for link in links_into(runs_root, pi_dir):
        old = os.readlink(link)
        resolved = os.path.realpath(link)
        new = os.path.join(archive, "pi", os.path.relpath(resolved, real_pi))
        links.append([link, old, new])
    journal = {
        "run": run_dir,
        "corpus": None if corpus_dir is None else os.path.realpath(corpus_dir),
        "theta_0": theta0,
        "theta_0_file": os.path.realpath(theta0_file),
        "seed": seed,
        "search": search,
        "research": manifest.get("research"),
        "copies": copies,
        "moves": moves,
        "links": links,
        "update_dir": os.path.join(pi_dir, "iter1", "update1"),
        "done": [],
    }
    return journal, problems


def _corpus_problems(
    manifest: dict, theta0: str, theta0_file: str, seed: int, search: dict
) -> list[str]:
    """Why the corpus of ``manifest`` cannot be iteration 1's first update."""
    problems = []
    if manifest["ckpt_sha256_16"] != file_sha16(theta0_file):
        problems.append(f"the corpus's player is not theta_0 ({theta0})")
    if manifest["config"]["seed"] != seed:
        problems.append(f"the corpus's seed {manifest['config']['seed']} is not {seed}")
    update_games = PolicyIterationConfig().update_games
    if int(manifest["kept_games"]) != update_games:
        problems.append(
            f"the corpus has {manifest['kept_games']} games, not {update_games}"
        )
    for key, want in search.items():
        if manifest["config"].get(key) != want:
            problems.append(
                f"the corpus's {key} {manifest['config'].get(key)!r} is not {want!r}"
            )
    if not manifest.get("research", {}).get("complete"):
        problems.append("the corpus was not researched in full (run research first)")
    return problems


def _describe(journal: dict) -> list[str]:
    program = os.path.join(journal["run"], "program")
    archive_program = os.path.join(journal["run"], PI_ARCHIVE, "program")
    with open(os.path.join(program, "state.json")) as f:
        state = json.load(f)
    with open(os.path.join(program, "config.json")) as f:
        config = json.load(f)
    if os.path.exists(os.path.join(archive_program, "state.json")):
        with open(os.path.join(archive_program, "state.json")) as f:
            state = json.load(f)
        with open(os.path.join(archive_program, "config.json")) as f:
            config = json.load(f)
    lines = [f"theta_0: {journal['theta_0']} ({file_sha16(journal['theta_0_file'])})"]
    lines += [f"copy {src} -> {dst}" for src, dst in journal["copies"]]
    lines.append(f"repoint {len(journal['links'])} symlinks into pi/ to the archive:")
    lines += [f"  {link}: {old} -> {new}" for link, old, new in journal["links"]]
    lines += [f"move {src} -> {dst}" for src, dst in journal["moves"]]
    if journal["corpus"] is None:
        lines.append(
            "no corpus: the run searches iteration 1 update 1 itself "
            f"(seed {journal['seed']})"
        )
        lines.append(f"write {os.path.join(journal['update_dir'], 'ADOPTED.json')}")
    else:
        lines.append(
            f"copy {journal['corpus']} -> "
            f"{os.path.join(journal['update_dir'], 'corpus')}"
        )
        lines.append(
            f"write {os.path.join(journal['update_dir'], 'corpus.inputs.json')} "
            "and ADOPTED.json"
        )
    lines += state_changes(state, cleared_state(state))
    lines += _diff(config, new_config(config), "config.json")
    lines.append("rebuild program/panel_reads.csv from the panel files left")
    if journal["corpus"] is not None:
        research = journal.get("research") or {}
        lines.append(
            f"researched games: {len(research.get('researched', []))} "
            f"({len(research.get('sampled_from_call', []))} sampled from the call)"
        )
    return lines


def _run_step(step: str, journal: dict) -> None:
    """One adopt step, idempotent: run again after an interruption, it
    finishes what is left."""
    run = journal["run"]
    program = os.path.join(run, "program")
    archive_program = os.path.join(run, PI_ARCHIVE, "program")
    if step == "copies":
        for src, dst in journal["copies"]:
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst + ".tmp")
                os.replace(dst + ".tmp", dst)
    elif step == "links":
        for link, old, new in journal["links"]:
            if os.readlink(link) == old:
                tmp = link + ".adopt_tmp"
                if os.path.lexists(tmp):
                    os.remove(tmp)
                os.symlink(new, tmp)
                os.replace(tmp, link)
    elif step == "moves":
        for src, dst in journal["moves"]:
            if os.path.exists(dst):
                if os.path.exists(src):
                    raise SystemExit(f"both {src} and {dst} exist; resolve by hand")
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(src, dst)
    elif step == "corpus":
        dst = os.path.join(journal["update_dir"], "corpus")
        if journal["corpus"] is not None and not os.path.exists(dst):
            os.makedirs(journal["update_dir"], exist_ok=True)
            partial = dst + ".partial"
            if os.path.exists(partial):
                shutil.rmtree(partial)
            shutil.copytree(journal["corpus"], partial)
            os.replace(partial, dst)
    elif step == "records":
        theta0, theta0_file = journal["theta_0"], journal["theta_0_file"]
        if journal["corpus"] is not None:
            write_json_atomically(
                os.path.join(journal["update_dir"], "corpus.inputs.json"),
                {
                    "data": {
                        "policy": file_sha16(theta0_file),
                        "seed": journal["seed"],
                    },
                    "settings": journal["search"],
                },
            )
        os.makedirs(journal["update_dir"], exist_ok=True)
        write_json_atomically(
            os.path.join(journal["update_dir"], "ADOPTED.json"),
            {
                "corpus": journal["corpus"],
                "theta_0": theta0,
                "theta_0_sha16": file_sha16(theta0_file),
                "research": journal["research"],
                "recipes": {
                    "through_handoff": ARCHIVED_RECIPE,
                    "policy_iteration": RECIPE,
                },
                "recipes_note": f"bootstrap, oracle, league and theta_0 ran under "
                f"recipe {ARCHIVED_RECIPE} and are shared; the policy iteration "
                f"from this corpus runs under {RECIPE}. {ARCHIVED_RECIPE}'s own "
                f"policy iteration is in {PI_ARCHIVE}/",
                "archived_paths_note": f"files in {PI_ARCHIVE}/ that name "
                f"runs/{os.path.basename(journal['run'])}/pi/... mean "
                f"{PI_ARCHIVE}/pi/...: they were written before the move, and "
                f"pi/ now holds {RECIPE}'s networks (its theta_k are not "
                f"{ARCHIVED_RECIPE}'s)",
                "note": _ADOPTED_NOTE
                if journal["corpus"] is not None
                else "no corpus adopted: the run searches iteration 1 update 1 "
                f"itself, from theta_0 with seed {journal['seed']}",
            },
        )
    elif step in ("state", "config"):
        # From the archived originals, so a rerun never reads a half-done file.
        with open(os.path.join(archive_program, f"{step}.json")) as f:
            before = json.load(f)
        after = cleared_state(before) if step == "state" else new_config(before)
        write_json_atomically(os.path.join(program, f"{step}.json"), after)
    elif step == "panels":
        from sheepshead.eval.panel_reads import write_panel_reads

        write_panel_reads(Path(program))


def adopt(
    run_dir: str, corpus_dir: str | None, apply: bool, runs_root: str | None = None
) -> list[str]:
    """Plan or carry out the adoption (see the module docstring); with no
    ``corpus_dir``, the run searches iteration 1 itself. Its journal
    is written into the archive before anything moves, and --apply finishes
    an adoption an earlier --apply left part done. Every path it records
    or links to is under the run's real path, never through the worktree
    (or any other symlinked runs/) it is run from."""
    run_dir = os.path.realpath(run_dir)
    archive = os.path.join(run_dir, PI_ARCHIVE)
    journal_path = os.path.join(archive, "journal.json")
    runs_root = os.path.realpath(runs_root or os.path.dirname(run_dir))
    if os.path.exists(journal_path):
        with open(journal_path) as f:
            journal = json.load(f)
        if journal["done"] == list(STEPS):
            return [f"already adopted ({journal_path})"]
        left = [step for step in STEPS if step not in journal["done"]]
        if not apply:
            return [
                f"DRY RUN: an adoption is part done; --apply finishes {', '.join(left)}"
            ]
        # Something may have started on the run since the adoption stopped.
        readers = _readers(run_dir)
        if readers:
            raise SystemExit(
                "cannot finish the adoption: processes are using the run:\n"
                + "\n".join(readers)
            )
    elif os.path.exists(archive):
        raise SystemExit(f"{archive} exists without a journal: resolve by hand")
    else:
        journal, problems = _plan_adoption(run_dir, corpus_dir, runs_root)
        blockers = [f"BLOCKER: {problem}" for problem in problems]
        if not apply:
            return [
                "DRY RUN (nothing changed; --apply to adopt)",
                *blockers,
                *_describe(journal),
            ]
        if problems:
            raise SystemExit("cannot adopt:\n" + "\n".join(blockers))
        os.makedirs(archive)
        write_json_atomically(journal_path, journal)
    for step in STEPS:
        if step in journal["done"]:
            continue
        _run_step(step, journal)
        journal["done"].append(step)
        write_json_atomically(journal_path, journal)
        _after_step(step)
    return ["ADOPTED", *_describe(journal)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--corpus", required=True)
    s.add_argument("--out", default=None)
    r = sub.add_parser("research")
    r.add_argument("--corpus", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--only", default=None, help="research only these games (a check)")
    a = sub.add_parser("adopt")
    a.add_argument("--run", required=True)
    source = a.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus")
    source.add_argument(
        "--no-corpus",
        action="store_true",
        help="install no corpus: the run searches iteration 1 itself",
    )
    a.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "scan":
        found = scan(args.corpus)
        if args.out:
            write_json_atomically(args.out, found)
        print(
            json.dumps(
                {
                    k: (v if not isinstance(v, list) else len(v))
                    for k, v in found.items()
                },
                indent=1,
            )
        )
        print("held a ten:", found["held_a_ten"])
        print("three aces at the call:", found["three_aces_at_call"])
    elif args.cmd == "research":
        only = {int(g) for g in args.only.split(",")} if args.only else None
        record = research(args.corpus, args.out, args.workers, only)
        print(json.dumps({k: v for k, v in record.items() if k != "reasons"}, indent=1))
    else:
        print("\n".join(adopt(args.run, args.corpus, args.apply)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
