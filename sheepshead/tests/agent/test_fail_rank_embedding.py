"""FailRankEmbedding (Sheepshead_3.0_Plan_202612 section 13.2): 22 rows,
the fail suits share theirs, and ``weight`` reads by card id."""

import torch

from sheepshead.agent.encoder import (
    CARD_ID_COUNT,
    FAIL_SUITS,
    CardEmbeddingConfig,
    CardReasoningEncoder,
    FailRankEmbedding,
    fail_suit_of_card,
)
from sheepshead.game import DECK_IDS, TRUMP, TRUMP_SET, UNDER_CARD_ID


def _embedding(informed=True):
    torch.manual_seed(0)
    return FailRankEmbedding(16, CardEmbeddingConfig(use_informed_init=informed))


def test_22_rows_and_a_card_shares_its_row_only_with_its_rank():
    emb = _embedding()
    assert emb.rows.weight.shape == (22, 16)
    rows = emb.row_of_card.tolist()
    assert len(rows) == CARD_ID_COUNT and rows[0] == 0
    assert rows[UNDER_CARD_ID] == FailRankEmbedding.UNDER_ROW
    for card, cid in DECK_IDS.items():
        same = {c for c, k in DECK_IDS.items() if rows[k] == rows[cid]}
        if card in TRUMP_SET:
            assert same == {card}
        else:
            assert same == {card[:-1] + suit for suit in FAIL_SUITS}
    assert sorted(set(rows)) == list(range(22))


def test_lookup_and_weight_agree_by_card_id():
    emb = _embedding(informed=False)
    ids = torch.arange(CARD_ID_COUNT)
    assert emb.weight.shape == (CARD_ID_COUNT, 16)
    assert torch.equal(emb(ids), emb.weight)
    assert torch.equal(
        emb(torch.tensor([DECK_IDS["AC"]])), emb(torch.tensor([DECK_IDS["AH"]]))
    )
    assert float(emb(torch.tensor([0])).detach().abs().max()) == 0.0


def test_a_shared_row_learns_from_every_suit():
    emb = _embedding()
    emb(torch.tensor([DECK_IDS["10S"]])).sum().backward()
    grad = emb.rows.weight.grad
    assert grad is not None
    assert grad[emb.row_of_card[DECK_IDS["10H"]]].abs().sum() > 0


def test_the_informed_start_is_the_per_suit_one_with_suits_merged():
    """Channel for channel: trump flag, fail flag (any fail suit), trump
    rank, fail rank (any suit's), points, under flag."""
    old = CardReasoningEncoder._build_informed_card_init(16, 11.0)
    new = _embedding().weight.detach()
    assert torch.equal(new[:, 0], old[:, 0])
    assert torch.equal(new[:, 1], old[:, 1:4].sum(1))
    assert torch.equal(new[:, 2], old[:, 4])
    assert torch.equal(new[:, 3], old[:, 5:8].sum(1))
    assert torch.equal(new[:, 4], old[:, 8])
    assert torch.equal(new[:, 5], old[:, 9])
    assert float(new[:, 6:].abs().max()) == 0.0
    assert [float(new[DECK_IDS[c], 2]) for c in TRUMP] == sorted(
        (float(new[DECK_IDS[c], 2]) for c in TRUMP), reverse=True
    )


def test_the_suit_table():
    table = fail_suit_of_card().tolist()
    for card, cid in DECK_IDS.items():
        expected = -1 if card in TRUMP_SET else FAIL_SUITS.index(card[-1])
        assert table[cid] == expected
    assert table[0] == table[UNDER_CARD_ID] == -1
