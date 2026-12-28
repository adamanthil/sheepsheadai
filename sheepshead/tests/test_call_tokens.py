"""The call tokens of perceiver-recall-v3 (Sheepshead_3.0_Plan_202612
section 3): which cards sit in them and when, that a pointer over them is
what scores the calls, and that nothing else changed."""

import pytest
import torch

from sheepshead.agent.architectures.encoders import (
    CallTokenEncoder,
    callable_card_ids,
)
from sheepshead.agent.observation import observation_for
from sheepshead.agent.ppo import PPOAgent
from sheepshead.agent.token_layout import CALL_SLOT_SUITS, CALL_TOKENS
from sheepshead.game import (
    ACTION_IDS,
    ACTIONS,
    DECK_IDS,
    PARTNER_BY_CALLED_ACE,
    PARTNER_BY_JD,
    Game,
    turns,
)
from sheepshead.tests.ppo_test_helpers import seed_all

V3 = "perceiver-recall-v3"
TRUMP5 = ["QC", "QS", "JD", "9D", "8D"]


def _agent(arch=V3):
    seed_all(0)
    return PPOAgent(len(ACTIONS), arch=arch)


def _choosing(hand, mode=PARTNER_BY_CALLED_ACE):
    """Seat 1 at its partner decision, holding ``hand``."""
    game = Game(partner_selection_mode=mode, seed=5)
    picker = game.players[0]
    picker.act(ACTION_IDS["PICK"])
    picker.hand = list(hand)
    return game, picker


def _slots(*cards):
    ids = {card[-1]: DECK_IDS[card] for card in cards}
    return [ids.get(suit, 0) for suit in CALL_SLOT_SUITS]


@pytest.mark.parametrize(
    "fail,cards",
    [
        (["7C", "10S", "8H"], ["AC", "AS", "AH"]),
        (["AC", "7C", "10S"], ["AS"]),
        (["AC", "AS", "AH"], ["10C", "10S", "10H"]),
        (["AC", "10C", "7C"], ["AS", "AH"]),  # under calls: void in both
    ],
)
def test_the_slots_hold_the_cards_that_can_be_called(fail, cards):
    _, picker = _choosing(TRUMP5 + fail)
    assert callable_card_ids(picker.get_state_dict()) == _slots(*cards)


def test_kings_fill_the_slots_when_every_ace_and_ten_is_held():
    hand = ["AC", "AS", "AH", "10C", "10S", "10H", "QC", "KS"]
    _, picker = _choosing(hand)
    assert callable_card_ids(picker.get_state_dict()) == _slots("KC", "KH")


@pytest.mark.parametrize("mode", [PARTNER_BY_CALLED_ACE, PARTNER_BY_JD])
def test_the_slots_are_empty_except_at_the_choice(mode):
    """Over whole games: filled exactly when a call is a legal action, with
    exactly the cards those actions name."""
    for seed in range(40):
        game = Game(partner_selection_mode=mode, seed=seed)
        for player, valid in turns(game):
            legal = {ACTIONS[a - 1] for a in valid}
            calls = {a.split()[1] for a in legal if a.startswith("CALL ")}
            assert callable_card_ids(player.get_state_dict()) == _slots(*calls)
            player.act(min(valid) if seed % 2 else max(valid))


def test_the_called_card_stays_in_its_suits_slot_for_every_seat():
    game, picker = _choosing(TRUMP5 + ["7C", "10S", "8H"])
    encoder = _agent().encoder
    assert isinstance(encoder, CallTokenEncoder)

    def mask():
        return [
            encoder.encode_batch([p.get_state_dict()])["all_mask"][0, CALL_TOKENS]
            for p in game.players
        ]

    assert mask()[0].tolist() == [True] * 3
    assert not any(m.any() for m in mask()[1:])
    picker.act(ACTION_IDS["CALL AS"])
    assert [m.tolist() for m in mask()] == [[False, True, False]] * 5


def test_a_card_offered_and_the_same_card_called_are_different_tokens():
    _, picker = _choosing(TRUMP5 + ["AC", "AH", "7S"])
    encoder = _agent().encoder
    offered = encoder.marshal_batch([picker.get_state_dict()])
    picker.act(ACTION_IDS["CALL AS"])
    called = encoder.marshal_batch([picker.get_state_dict()])
    first, first_mask, _ = encoder._extra_tokens(offered)
    second, second_mask, _ = encoder._extra_tokens(called)
    assert torch.equal(first_mask, second_mask) and int(first_mask.sum()) == 1
    assert not torch.equal(first[first_mask], second[second_mask])


def _logits(agent, picker):
    agent.reset_recurrent_state()
    state = observation_for(picker, agent)
    everything = set(range(1, len(ACTIONS) + 1))
    _, logits = agent.get_action_probs_with_logits(state, everything, player_id=1)
    return dict(zip(ACTIONS, logits[0].detach().tolist()))


def test_the_call_pointer_scores_calls_and_only_calls():
    agent = _agent()
    assert not any("tw_" in name for name in agent.actor.state_dict())
    _, picker = _choosing(TRUMP5 + ["7C", "10S", "8H"])
    before = _logits(agent, picker)
    assert len({before[f"CALL A{s}"] for s in CALL_SLOT_SUITS}) == 3
    with torch.no_grad():
        agent.actor.call_pointer.v.weight.add_(0.5)
    after = _logits(agent, picker)
    moved = {action for action in ACTIONS if before[action] != after[action]}
    assert moved == {action for action in ACTIONS if action.startswith("CALL ")}


def test_a_calls_score_depends_on_the_cards_held_in_its_suit():
    """The two-tower scorer moves every call by one shared query; a token
    has met the hand, so swapping which suit holds the 10 is visible."""
    agent = _agent()
    _, one = _choosing(TRUMP5 + ["7C", "10S", "AH"])
    _, other = _choosing(TRUMP5 + ["10C", "7S", "AH"])
    a, b = _logits(agent, one), _logits(agent, other)
    assert a["CALL AC"] != b["CALL AC"] and a["CALL AS"] != b["CALL AS"]


def test_every_new_weight_trains_and_the_bidding_phase_freezes_the_pointer():
    """The call is a partner choice: search teaches it, so the bidding phase
    leaves its pointer alone, as it leaves ALONE and JD PARTNER."""
    agent = _agent()
    grouped = {id(p) for g in agent.encoder.param_groups(1e-4) for p in g["params"]}
    assert {id(p) for p in agent.encoder.parameters()} == grouped
    agent.set_trainable_heads("bidding")
    pointer = list(agent.actor.call_pointer.parameters())
    assert pointer and not any(p.requires_grad for p in pointer)
    assert not any(p.requires_grad for p in agent.actor.partner_basic_head.parameters())
    assert all(p.requires_grad for p in agent.actor.bury_pointer.parameters())


def test_hands_without_a_call_ignore_the_empty_slots():
    """A masked slot must not leak into any other token."""
    encoder = _agent().encoder
    game = Game(partner_selection_mode=PARTNER_BY_JD, seed=5)
    obs = encoder.marshal_batch([game.players[0].get_state_dict()])
    base = encoder.encode_tensors(obs)["features"]
    with torch.no_grad():
        encoder.token_mlp_call[0].bias.add_(1.0)
    assert torch.equal(base, encoder.encode_tensors(obs)["features"])
