"""The suit-symmetric encoder of perceiver-recall-v3
(Sheepshead_3.0_Plan_202612 section 13): its tokens, their groups, the
per-suit memory, the oracle, and that no weight sees a suit's name. Whole
games under every renaming are test_suit_renaming_games.py."""

import torch

from sheepshead.agent.architectures.encoders import SuitSymmetricEncoder
from sheepshead.agent.encoder import FAIL_SUITS, FailRankEmbedding, fail_suit_of_card
from sheepshead.agent.oracle import (
    ORACLE_CONTEXT_SCALARS,
    SuitSymmetricOracleValueNetwork,
)
from sheepshead.agent.ppo import PPOAgent
from sheepshead.agent.token_layout import (
    CALL_TOKENS,
    HAND_TOKENS,
    SUIT_TOKENS,
    SYMMETRIC_TOKEN_COUNT,
    TRICK_TOKENS,
)
from sheepshead.game import (
    ACTION_IDS,
    ACTIONS,
    DECK,
    DECK_IDS,
    PARTNER_BY_CALLED_ACE,
    TRUMP_SET,
    UNDER_CARD_ID,
    Game,
)
from sheepshead.tests.ppo_test_helpers import seed_all

V3 = "perceiver-recall-v3"
TRUMP5 = ["QC", "QS", "JD", "9D", "8D"]


def _encoder() -> SuitSymmetricEncoder:
    seed_all(0)
    encoder = PPOAgent(len(ACTIONS), arch=V3).encoder
    assert isinstance(encoder, SuitSymmetricEncoder)
    return encoder


def _picker_choosing(hand):
    game = Game(partner_selection_mode=PARTNER_BY_CALLED_ACE, seed=5)
    picker = game.players[0]
    picker.act(ACTION_IDS["PICK"])
    picker.hand = list(hand)
    return game, picker


def _suit(card):
    return FAIL_SUITS.index(card[-1])


def test_layout_and_state_width():
    encoder = _encoder()
    assert encoder.TOKEN_COUNT == SYMMETRIC_TOKEN_COUNT == 21
    assert encoder.state_size == 256 + 3 * 64
    assert PPOAgent(len(ACTIONS), arch=V3).state_size == encoder.state_size
    out = encoder.encode_batch([Game(seed=1).players[0].get_state_dict()])
    assert out["all_tokens"].shape[1] == 21
    assert out["memory_out"].shape == (1, 448)
    assert out["all_mask"][0, SUIT_TOKENS].all()


def test_groups_name_each_cards_fail_suit_and_nothing_else():
    hand = TRUMP5 + ["7C", "10S", "8H"]
    _, picker = _picker_choosing(hand)
    encoder = _encoder()
    obs = encoder.marshal_batch([picker.get_state_dict()])
    groups = encoder._token_groups(obs)[0].tolist()
    assert len(groups) == 21
    assert groups[:2] == [-1, -1]
    expected = [
        -1 if cid == 0 or DECK[cid - 1] in TRUMP_SET else _suit(DECK[cid - 1])
        for cid in obs["hand_ids"][0].tolist()
    ]
    assert groups[HAND_TOKENS] == expected
    assert sorted(g for g in expected if g >= 0) == [0, 1, 2]
    assert groups[CALL_TOKENS] == [0, 1, 2]  # AC, AS, AH are all callable
    assert groups[SUIT_TOKENS] == [0, 1, 2]


def test_the_under_in_a_trick_takes_the_called_suit():
    encoder = _encoder()
    _, picker = _picker_choosing(TRUMP5 + ["7C", "10S", "8H"])
    picker.act(ACTION_IDS["CALL AS"])
    obs = encoder.marshal_batch([picker.get_state_dict()])
    obs["trick_card_ids"][0, 2] = UNDER_CARD_ID
    obs["trick_card_ids"][0, 3] = DECK_IDS["KH"]
    obs["trick_card_ids"][0, 4] = DECK_IDS["QD"]
    trick = encoder._token_groups(obs)[0, TRICK_TOKENS].tolist()
    assert trick[2:] == [_suit("AS"), _suit("KH"), -1]


def test_each_suit_token_reads_and_writes_its_own_suits_row():
    """The suit rows of the state enter and leave through one shared
    projection and GRU: swapping two rows going in swaps them coming out,
    with nothing else to tell the suits apart (a deal with no fail card in
    either suit, no call)."""
    encoder = _encoder()
    game = Game(seed=11)
    obs = encoder.marshal_batch([game.players[2].get_state_dict()])
    obs["hand_ids"][0] = torch.tensor(
        [DECK_IDS[c] for c in ["QC", "QS", "QH", "JC", "AH", "10H"]] + [0, 0]
    )
    g = torch.Generator().manual_seed(0)
    memory = torch.randn(1, encoder.state_size, generator=g)
    swapped = memory.clone()
    rows = memory[:, 256:].view(1, 3, 64)
    swapped[:, 256:] = rows[:, [1, 0, 2]].reshape(1, -1)
    with torch.no_grad():
        a = encoder.encode_tensors(obs, memory_in=memory)
        b = encoder.encode_tensors(obs, memory_in=swapped)
    ma, mb = a["memory_out"][0], b["memory_out"][0]
    assert torch.allclose(a["features"], b["features"], atol=1e-6)
    assert torch.allclose(ma[:256], mb[:256], atol=1e-6)
    sa, sb = ma[256:].view(3, 64), mb[256:].view(3, 64)
    assert torch.allclose(sa[[1, 0, 2]], sb, atol=1e-6)
    assert not torch.allclose(sa[0], sa[1], atol=1e-3)


def test_suit_tokens_carry_memory_to_later_decisions():
    encoder = _encoder()
    obs = encoder.marshal_batch([Game(seed=2).players[0].get_state_dict()])
    zero = torch.zeros(1, encoder.state_size)
    poked = zero.clone()
    poked[0, 256:320] = 1.0  # clubs' row only
    with torch.no_grad():
        a = encoder.encode_tensors(obs, memory_in=zero)
        b = encoder.encode_tensors(obs, memory_in=poked)
    assert not torch.allclose(a["features"], b["features"])


def test_no_weight_is_indexed_by_a_suit():
    """Every learned tensor that touches a card is the shared-rank table;
    nothing in the encoder has a size of three (one row per suit)."""
    encoder = _encoder()
    for name, p in encoder.named_parameters():
        assert 3 not in p.shape, name
    assert isinstance(encoder.card, FailRankEmbedding)
    assert encoder.card.rows.weight.shape[0] == 22


def test_new_weights_are_trained():
    agent = PPOAgent(len(ACTIONS), arch=V3)
    grouped = {id(p) for g in agent.encoder.param_groups(1e-4) for p in g["params"]}
    assert {id(p) for p in agent.encoder.parameters()} == grouped
    assert {n for n, _ in agent.encoder.card.named_parameters()} == {"rows.weight"}


def _oracle() -> SuitSymmetricOracleValueNetwork:
    seed_all(0)
    oracle = PPOAgent(len(ACTIONS), arch=V3, critic_mode="oracle").oracle_critic
    assert isinstance(oracle, SuitSymmetricOracleValueNetwork)
    return oracle


def test_the_oracle_is_the_symmetric_history_layout():
    oracle = _oracle()
    assert not oracle.uses_event_frames
    encoder = oracle.encoder
    assert isinstance(encoder.card, FailRankEmbedding)
    assert encoder.card_reasoner.group_bias is not None
    # The context reads no card embedding: the header and the privileged
    # scalars only.
    assert encoder.context_mlp[0].in_features == ORACLE_CONTEXT_SCALARS
    assert encoder._token_groups.tolist() == [-1] + fail_suit_of_card()[1:33].tolist()


def test_the_oracle_marks_the_called_card_on_its_token():
    _, picker = _picker_choosing(TRUMP5 + ["7C", "10S", "8H"])
    oracle = _oracle()
    before = oracle.forward_sequences([[picker.get_oracle_state_dict()]])
    picker.act(ACTION_IDS["CALL AS"])
    row = picker.get_oracle_state_dict()
    called = oracle.forward_sequences([[row]])
    with torch.no_grad():
        oracle.encoder.called_emb.weight.add_(1.0)
    assert not torch.equal(called, oracle.forward_sequences([[row]]))
    assert not torch.equal(before, called)
