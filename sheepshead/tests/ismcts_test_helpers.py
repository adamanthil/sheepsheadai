"""Shared fixtures for the ISMCTS suites: an unseeded default agent, a
seeded oracle-critic agent, a cheap search config, and deal drivers that
stop at the first play or the second-bury root."""

from typing import Any

import torch

from sheepshead.agent.observation import last_trick_observation_for, observation_for
from sheepshead.agent.ppo import PPOAgent
from sheepshead.game import ACTION_LOOKUP, ACTIONS, PARTNER_BY_CALLED_ACE, Game, turns
from sheepshead.search.decisions import is_private_action, is_private_decision
from sheepshead.search.ismcts import ISMCTSConfig
from sheepshead.tests.seeding import seed_all


def fresh_agent():
    return PPOAgent(len(ACTIONS))


def drive_to_second_bury(game):
    """Force a JD pick, partner choice, and one bury; return the second-bury root."""
    fp = []
    for player, valid in turns(game):
        names = [ACTIONS[a - 1] for a in valid]
        if is_private_decision(valid) and len(game.bury) == 1:
            return player.position, list(fp)
        if "PICK" in names:
            a = ACTIONS.index("PICK") + 1
        elif "JD PARTNER" in names:
            a = ACTIONS.index("JD PARTNER") + 1
        elif is_private_decision(valid):
            a = sorted(valid)[0]
        else:
            a = sorted(valid)[0]
        if not is_private_decision(valid):
            fp.append((player.position, a))
        player.act(a)
    return None


SEED = 20260810
ARCH = "perceiver-shared-v2"


def seeded_agent(critic_mode="oracle"):
    """A perceiver-shared-v2 agent with the given critic, the same weights
    on every call."""
    seed_all(SEED)
    return PPOAgent(len(ACTIONS), critic_mode=critic_mode, arch=ARCH)


def to_first_play_node(agent, game_seed=11):
    """Greedy-drive a game to the first PLAY decision, returning
    (game, observer, forced_public) positioned at that decision."""
    game = Game(partner_selection_mode=PARTNER_BY_CALLED_ACE, seed=game_seed)
    agent.reset_recurrent_state()
    forced_public = []
    for player, valid in turns(game):
        valid_sorted = sorted(valid)
        if ACTION_LOOKUP[valid_sorted[0]].startswith("PLAY "):
            return game, player.position, forced_public
        probs, _ = agent.get_action_probs_with_logits(
            observation_for(player, agent), valid, player_id=player.position
        )
        aid = int(torch.argmax(probs.squeeze(0)).item()) + 1
        if aid not in valid:
            aid = valid_sorted[0]
        if not is_private_action(aid):
            forced_public.append((player.position, aid))
        player.act(aid)
        if game.was_trick_just_completed and not game.is_done():
            for seat in game.players:
                agent.observe(
                    last_trick_observation_for(seat, agent),
                    player_id=seat.position,
                )
    raise AssertionError("no play node reached")


def small_config(**kw):
    """A cheap search: 16 iterations a decision, rollouts two deep."""
    base: dict[str, Any] = dict(
        iters={"pick": 16, "partner": 16, "bury": 16, "play": 16},
        batch_size=4,
        d_rollout=2,
    )
    base.update(kw)
    return ISMCTSConfig(**base)
