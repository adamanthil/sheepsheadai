"""The separate bury head of perceiver-recall-v2 (Sheepshead_2.0_Plan_202611
section 3): BURY and UNDER are scored by a pointer that shares no parameter
with play's, trains in the bidding phase, and is left alone by the distill's
head epochs."""

import torch

from sheepshead.agent.observation import observation_for
from sheepshead.agent.ppo import PPOAgent
from sheepshead.game import (
    ACTIONS,
    BURY_ACTIONS,
    PARTNER_BY_CALLED_ACE,
    PLAY_ACTIONS,
    UNDER_ACTIONS,
    Game,
)
from sheepshead.tests.ppo_test_helpers import seed_all

V2 = "perceiver-recall-v2"
BURY_PREFIX = "bury_pointer."


def _agent(arch=V2):
    seed_all(0)
    return PPOAgent(len(ACTIONS), arch=arch)


def _picker_logits(agent):
    """Full unmasked-by-phase logits at a picker's bury decision: every
    card in the 8-card hand has a BURY, an UNDER and a PLAY column."""
    game = Game(partner_selection_mode=PARTNER_BY_CALLED_ACE, seed=5)
    picker = game.players[0]
    picker.act(ACTIONS.index("PICK") + 1)
    state = observation_for(picker, agent)
    agent.reset_recurrent_state()
    everything = set(range(1, len(ACTIONS) + 1))
    _, logits = agent.get_action_probs_with_logits(state, everything, player_id=1)
    hand = list(picker.hand)

    def columns(names):
        wanted = {f"{name.split()[0]} {card}" for name in names for card in hand}
        return [i for i, action in enumerate(ACTIONS) if action in wanted]

    return (
        logits[0, columns(BURY_ACTIONS)].detach().clone(),
        logits[0, columns(UNDER_ACTIONS)].detach().clone(),
        logits[
            0, [i for i, a in enumerate(ACTIONS) if a in PLAY_ACTIONS and a[5:] in hand]
        ]
        .detach()
        .clone(),
    )


def test_the_head_exists_only_on_the_v2_architectures():
    v2 = _agent()
    names = [n for n, _ in v2.actor.named_parameters() if n.startswith(BURY_PREFIX)]
    assert names == [
        "bury_pointer.Wg.weight",
        "bury_pointer.Wg.bias",
        "bury_pointer.Wt.weight",
        "bury_pointer.Wt.bias",
        "bury_pointer.v.weight",
        "bury_pointer.U.weight",
        "bury_pointer.V.weight",
    ]
    assert sum(p.numel() for p in v2.actor.bury_pointer.parameters()) == 41_152
    assert float(v2.actor.bury_pointer.U.weight.detach().abs().max()) == 0.0
    assert _agent("perceiver-recall-v2-gru-oracle").actor.bury_pointer is not None
    recall = _agent("perceiver-recall")
    assert recall.actor.bury_pointer is None
    extra = set(v2.actor.state_dict()) - set(recall.actor.state_dict())
    assert extra == set(names)


def test_bury_and_under_read_their_own_pointer_and_play_reads_plays():
    agent = _agent()
    bury, under, play = _picker_logits(agent)
    assert len(bury) == len(under) == len(play) == 8
    # One pointer scores both bury families.
    assert torch.equal(bury, under)

    with torch.no_grad():
        agent.actor.bury_pointer.v.weight.add_(0.5)
    bury2, under2, play2 = _picker_logits(agent)
    assert torch.equal(play, play2)
    assert not torch.equal(bury, bury2) and torch.equal(bury2, under2)

    with torch.no_grad():
        agent.actor.pointer_v.weight.add_(0.5)
    bury3, _, play3 = _picker_logits(agent)
    assert torch.equal(bury2, bury3)
    assert not torch.equal(play2, play3)


def test_without_the_head_the_play_pointer_scores_all_three():
    bury, under, play = _picker_logits(_agent("perceiver-recall"))
    assert torch.equal(bury, play) and torch.equal(under, play)


def test_the_bidding_phase_trains_the_bury_pointer_and_freezes_play():
    agent = _agent()
    agent.set_trainable_heads("bidding")
    for name, prm in agent.actor.named_parameters():
        is_play = name.startswith(agent.PLAY_HEAD_PREFIXES)
        assert prm.requires_grad == (not is_play), name
        if name.startswith(BURY_PREFIX):
            assert prm.requires_grad and not is_play
    agent.set_trainable_heads("all")
    assert all(p.requires_grad for p in agent.actor.parameters())


def test_the_distill_head_epochs_move_only_the_play_bilinear_term():
    """policy_iteration's head phase trains parameters whose names start
    with pointer_U / pointer_V; the bury pointer's U and V must not match."""
    agent = _agent()
    head_phase = [
        name
        for name, _ in agent.actor.named_parameters()
        if name.startswith(("pointer_U", "pointer_V"))
    ]
    assert head_phase == ["pointer_U.weight", "pointer_V.weight"]
