"""The speculative-schmear read of exported hands, on a small random network
(sheepshead/research/speculative_schmears.py)."""

import pytest
import torch

from sheepshead.agent.ppo import PPOAgent
from sheepshead.eval.blunder_battery.game_walk import walk
from sheepshead.game import ACTIONS, PARTNER_BY_CALLED_ACE
from sheepshead.research.speculative_schmears import find_decisions, read_hand

SEEDS = range(20)


@pytest.fixture(scope="module")
def agent() -> PPOAgent:
    torch.manual_seed(0)
    return PPOAgent(len(ACTIONS))


@pytest.fixture(scope="module")
def hands(agent) -> list[dict]:
    """Picked deals the agent played by argmax, in the exported form, with a
    person numbered in every seat."""
    out = []
    for seed in SEEDS:
        actions = []
        dealt = blind = game = None
        for step in walk(agent, PARTNER_BY_CALLED_ACE, seed):
            game = step.game
            if dealt is None:
                dealt = {str(p.position): list(p.initial_hand) for p in game.players}
                blind = list(game.blind)
            actions.append((step.actor.position, step.argmax))
        assert game is not None
        if game.is_leaster:
            continue
        out.append(
            {
                "game_id": str(seed),
                "closed": "2026-12-26T00:00:00+00:00",
                "cohort": "pair",
                "mode": PARTNER_BY_CALLED_ACE,
                "double_on_the_bump": game.is_double_on_the_bump,
                "hands": dealt,
                "blind": blind,
                "actions": actions,
                "by_ai": [],
                "offense": [
                    p.position for p in game.players if p.is_picker or p.is_partner
                ],
                "people": {str(p): p for p in range(1, 6)},
                "strength": {str(p): 0.0 for p in range(1, 6)},
                "ai_models": {str(p): None for p in range(1, 6)},
                "scores": {str(p.position): p.get_score() for p in game.players},
            }
        )
    return out


@pytest.mark.slow
def test_the_side_the_model_chose_plays_out_to_the_real_result(agent, hands):
    """The hands were played by argmax, so the seat's own choice followed by
    the model must land on the score the hand really had. That holds only if
    the replay, the memories and the branch all match the original."""
    decisions = 0
    with torch.no_grad():
        for hand in hands:
            for d in read_hand(agent, hand)["decisions"]:
                own = d["score_throw"] if d["threw"] else d["score_keep"]
                assert own == hand["scores"][str(d["seat"])]
                assert d["threw"] == d["model_first_choice"]
                assert 0.0 <= d["model_throws"] <= 1.0 + 1e-6
                decisions += 1
    assert decisions >= 3


def test_plays_the_ai_made_for_a_person_are_left_out(hands):
    hand = next(h for h in hands if find_decisions(h))
    skipped = min(find_decisions(hand))
    assert skipped not in find_decisions({**hand, "by_ai": [skipped]})
