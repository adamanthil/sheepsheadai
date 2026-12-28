"""The same/different-group attention bias of TransformerCardReasoning
(Sheepshead_3.0_Plan_202612 section 13.3): off by default and then exactly
the plain transformer; on, it sees only whether two tokens share a group."""

import pytest
import torch

from sheepshead.agent.encoder import TransformerCardReasoning


def _reasoner(group_bias, seed=0):
    torch.manual_seed(seed)
    return TransformerCardReasoning(
        d_token=16, n_heads=4, n_layers=3, group_bias=group_bias
    )


def _inputs(seed=1, B=6, N=9):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randn(B, N, 16, generator=g)
    mask = torch.rand(B, N, generator=g) > 0.25
    mask[:, 0] = True  # every row keeps a token, as the context token does
    groups = torch.randint(-1, 3, (B, N), generator=g)
    return tokens, mask, groups


def test_off_by_default_with_no_new_parameter():
    plain = TransformerCardReasoning(d_token=16, n_heads=4, n_layers=3)
    assert plain.group_bias is None
    assert not any("group_bias" in name for name in plain.state_dict())


def test_32_numbers_in_the_production_shape():
    reasoner = TransformerCardReasoning(
        d_token=64, n_heads=4, n_layers=4, group_bias=True
    )
    assert reasoner.group_bias is not None
    assert reasoner.group_bias.numel() == 32


def test_groups_are_required_exactly_when_the_bias_is_on():
    tokens, mask, groups = _inputs()
    with pytest.raises(ValueError):
        _reasoner(False)(tokens, mask, groups)
    with pytest.raises(ValueError):
        _reasoner(True)(tokens, mask)


def test_a_zero_bias_is_the_plain_transformer():
    tokens, mask, groups = _inputs()
    plain, biased = _reasoner(False), _reasoner(True)
    biased.load_state_dict(
        {**plain.state_dict(), "group_bias": torch.zeros(3, 4, 2)}, strict=True
    )
    out_plain = plain(tokens, mask)
    out_biased = biased(tokens, mask, groups)
    assert torch.allclose(out_plain[mask], out_biased[mask], atol=1e-6)


def test_renaming_the_groups_changes_nothing():
    tokens, mask, groups = _inputs()
    reasoner = _reasoner(True)
    base = reasoner(tokens, mask, groups)
    for perm in ([1, 2, 0], [2, 0, 1], [1, 0, 2]):
        table = torch.tensor(perm + [-1])  # index -1 reads the last entry
        renamed = torch.where(groups.ge(0), table[groups], groups)
        assert torch.allclose(base, reasoner(tokens, mask, renamed), atol=1e-6)


def test_the_bias_reads_who_shares_a_group():
    tokens, mask, groups = _inputs()
    reasoner = _reasoner(True)
    merged = torch.where(groups.ge(0), torch.zeros_like(groups), groups)
    assert not torch.allclose(
        reasoner(tokens, mask, groups)[mask], reasoner(tokens, mask, merged)[mask]
    )


def test_ungrouped_tokens_get_no_bias():
    tokens, mask, _ = _inputs()
    none = torch.full(mask.shape, -1, dtype=torch.long)
    reasoner = _reasoner(True)
    with torch.no_grad():
        before = reasoner(tokens, mask, none)
        assert reasoner.group_bias is not None
        reasoner.group_bias.add_(3.0)
        assert torch.equal(before, reasoner(tokens, mask, none))


def test_padded_tokens_are_not_attended_to():
    tokens, mask, groups = _inputs()
    reasoner = _reasoner(True)
    before = reasoner(tokens, mask, groups)
    poked = tokens.clone()
    poked[~mask] = 100.0
    after = reasoner(poked, mask, groups)
    assert torch.allclose(before[mask], after[mask], atol=1e-6)
