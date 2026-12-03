"""Playing a seeded deal with one agent in every seat, one decision at a
time, and running such deals across worker processes.

``walk`` is the only way the battery plays a game. The driver walks a deal
on its own argmax; a probe walks the same deal along the driver's recorded
actions and builds its own recurrent memory over them; a value read plays
a deal out from a recorded opening. All use the
``/analyze`` inference path, so a node's seed and step open the same
decision on the Analyze page (Deterministic on).
"""

from __future__ import annotations

import functools
import multiprocessing as mp
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TypeVar

import torch

from sheepshead.agent.observation import observe_trick_end
from sheepshead.agent.ppo import PPOAgent, load_agent
from sheepshead.agent.traced_game import StepInference, run_inference_step, set_seed
from sheepshead.game import Game, Player, turns

In = TypeVar("In")
Out = TypeVar("Out")


@dataclass(frozen=True)
class Step:
    """One decision, before the seat acts."""

    index: int
    game: Game
    actor: Player
    inference: StepInference

    @property
    def argmax(self) -> int:
        """The policy's most probable action (1-indexed)."""
        return int(torch.argmax(self.inference.action_probs, dim=1).item()) + 1


def walk(
    agent: PPOAgent,
    mode: int,
    seed: int,
    trace: Sequence[int] | None = None,
    *,
    play_on: bool = False,
) -> Iterator[Step]:
    """Yield each decision of the deal, then act: along ``trace`` (action
    ids) or, without one, on the agent's argmax. The walk ends where the
    trace ends, unless ``play_on`` carries it to the end of the deal on
    the agent's argmax."""
    set_seed(seed)
    agent.reset_recurrent_state()
    game = Game(partner_selection_mode=mode, seed=seed)
    device = torch.device("cpu")
    for index, (actor, valid) in enumerate(turns(game)):
        scripted = trace is not None and index < len(trace)
        if trace is not None and not scripted and not play_on:
            return
        step = Step(index, game, actor, run_inference_step(agent, actor, device))
        yield step
        action = trace[index] if trace is not None and scripted else step.argmax
        if action not in valid:
            raise RuntimeError(f"mode {mode} seed {seed} step {index}: illegal action")
        actor.act(action)
        observe_trick_end(game, agent)


def play_out(agent: PPOAgent, mode: int, seed: int, opening: Sequence[int]) -> Game:
    """The finished deal: ``opening`` played as given, the rest on the
    agent's argmax."""
    game = None
    for step in walk(agent, mode, seed, opening, play_on=True):
        game = step.game
    if game is None:
        raise ValueError("the opening is empty")
    return game


@functools.cache
def cached_agent(checkpoint: str) -> PPOAgent:
    """One agent per checkpoint per process (``walk`` resets its memory)."""
    torch.set_num_threads(1)
    return load_agent(checkpoint)


def map_chunks(
    work: Callable[[list[In]], list[Out]], items: Sequence[In], workers: int
) -> list[Out]:
    """``work`` over ``items`` in chunks across ``workers`` processes, the
    results in item order. ``work`` must be a module-level function."""
    size = max(1, min(200, len(items) // (workers * 4) or 1))
    chunks = [list(items[i : i + size]) for i in range(0, len(items), size)]
    if workers <= 1:
        return [out for chunk in chunks for out in work(chunk)]
    with mp.get_context("spawn").Pool(workers) as pool:
        return [out for outs in pool.imap(work, chunks) for out in outs]
