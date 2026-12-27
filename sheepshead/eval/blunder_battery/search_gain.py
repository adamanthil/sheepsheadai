"""What a network's own search would gain it at each bidding decision.

A search played with the network's policy and critic is a stronger player
than the network where its values can tell the options apart, and a worse
one where they cannot. This read says which, decision by decision: whether
policy iteration has anything to teach there.

Each decision is searched twice, independently. The best action of one
search is priced by the other against the network's own policy, and the two
ways round are averaged, so a search earns nothing by being lucky. A
positive gain is score left on the table; around zero there is nothing to
learn from search; a negative one means the search picks worse than the
network, and its labels would do harm.

The judge is the network's own search: read a gain as room for that network
to improve, not as a score to rank networks by. It misses whatever the
policy and its critic are both wrong about.
"""

from __future__ import annotations

import functools
import random
from dataclasses import dataclass

import numpy as np
import torch

from sheepshead.agent.observation import observation_for
from sheepshead.agent.ppo import PPOAgent
from sheepshead.agent.traced_game import set_seed
from sheepshead.eval.blunder_battery.game_walk import cached_agent, map_chunks
from sheepshead.game import PARTNER_BY_CALLED_ACE, PARTNER_BY_JD, Game, turns
from sheepshead.rewards import RETURN_SCALE
from sheepshead.search.decisions import infer_head, is_private_action
from sheepshead.search.ismcts import ISMCTSConfig, ISMCTSTeacher

FIRST_SEED = 50_000_000  # clear of the node sets' deals and the call hands
DECISIONS = (
    "pick or pass",
    "call or alone, called ace",
    "partner or alone, jack of diamonds",
    "first bury",
    "second bury",
)
# Bids come up nearly three times a deal, so only these deals search them.
PICK_EVERY = 3

# As the policy iteration corpus searches (Sheepshead_2.1_Plan_202612).
ITERS = 256
D_ROLLOUT = 1


@dataclass(frozen=True)
class Gain:
    """Score per decision from taking the search's choice."""

    decisions: int
    gain: float
    error: float


@functools.cache
def _searcher(checkpoint: str) -> tuple[PPOAgent, ISMCTSTeacher]:
    agent = cached_agent(checkpoint)
    if agent.oracle_critic is None:
        raise ValueError(f"{checkpoint} has no oracle critic to search with")
    agent.stash_action_probs = True
    config = ISMCTSConfig(
        iters=dict.fromkeys(("pick", "partner", "bury", "play"), ITERS),
        play_weight_exponent=0.25,
        pool_ess_fraction=0.25,
        policy_discards=True,
    )
    return agent, ISMCTSTeacher(agent, config)


def cross_priced_gain(policy: np.ndarray, first: np.ndarray, second: np.ndarray):
    """The gain of each search's best action over ``policy``, priced by the
    other search, averaged over the two ways round."""
    one = second[first.argmax()] - policy @ second
    other = first[second.argmax()] - policy @ first
    return float(one + other) / 2


def _deal_gains(checkpoint: str, deal: int) -> list[tuple[str, float]]:
    """(decision, gain) for the deal's searched decisions, played on by
    sampling the policy, as self-play does."""
    agent, teacher = _searcher(checkpoint)
    seed = FIRST_SEED + deal
    set_seed(seed)
    rng = random.Random(seed)
    mode = PARTNER_BY_CALLED_ACE if deal % 2 == 0 else PARTNER_BY_JD
    game = Game(partner_selection_mode=mode, seed=seed)
    agent.reset_recurrent_state()
    public: list[tuple[int, int]] = []
    buries = 0
    gains = []
    for player, valid in turns(game):
        head = infer_head(valid)
        if head == "play":
            break
        state = observation_for(player, agent)
        action, _, _ = agent.act(state, valid, player.position)
        name = None
        if head == "pick":
            name = DECISIONS[0] if deal // 2 % PICK_EVERY == 0 else None
        elif head == "partner":
            name = DECISIONS[1 if mode == PARTNER_BY_CALLED_ACE else 2]
        elif buries < 2:  # an under call's extra card is a rare third
            name = DECISIONS[3 + buries]
            buries += 1
        if name is not None and len(valid) > 1:
            legal = sorted(valid)
            stash = agent.last_action_probs
            assert stash is not None  # _searcher turns the stash on
            policy = np.array([float(stash[a - 1]) for a in legal])
            searches = teacher.search_committee(
                game,
                player.position,
                public,
                [random.Random(rng.getrandbits(64)) for _ in range(2)],
                d_rollout=D_ROLLOUT,
            )
            # A search that never tried an action cannot price it.
            if all(
                s["ok"] and all(s["root_n"].get(a) for a in legal) for s in searches
            ):
                values = [
                    RETURN_SCALE * np.array([s["root_q"][a] for a in legal])
                    for s in searches
                ]
                gains.append((name, cross_priced_gain(policy / policy.sum(), *values)))
        if not is_private_action(action):
            public.append((player.position, action))
        player.act(action)
    return gains


def _read_chunk(jobs: list[tuple[str, int]]) -> list[list[tuple[str, float]]]:
    with torch.no_grad():
        return [_deal_gains(checkpoint, deal) for checkpoint, deal in jobs]


def read_search_gain(checkpoint: str, deals: int, workers: int) -> dict[str, Gain]:
    """Each decision's gain over ``deals`` seeded deals, half in each
    partner mode."""
    rows = map_chunks(_read_chunk, [(checkpoint, d) for d in range(deals)], workers)
    by_decision: dict[str, list[float]] = {name: [] for name in DECISIONS}
    for row in rows:
        for name, gain in row:
            by_decision[name].append(gain)
    return {
        name: Gain(
            len(gains),
            float(np.mean(gains)),
            float(np.std(gains, ddof=1)) / len(gains) ** 0.5,
        )
        for name, gains in by_decision.items()
        if len(gains) > 1
    }
