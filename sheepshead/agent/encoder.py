import itertools
import math
from dataclasses import dataclass
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from sheepshead.agent.token_layout import (
    BASE_TYPE_COUNT,
    BLIND_TOKENS,
    BLIND_TYPE_ID,
    BURY_TOKENS,
    BURY_TYPE_ID,
    CONTEXT_TOKEN,
    HAND_TOKENS,
    HAND_TYPE_ID,
    TRICK_TOKENS,
    TRICK_TYPE_ID,
)
from sheepshead.game import DECK_IDS, TRUMP, TRUMP_SET, UNDER_CARD_ID

PAD_CARD_ID = 0
CARD_ID_COUNT = 34  # 0 = none, 1..32 = DECK, 33 = the under
FAIL_SUITS = ("C", "S", "H")
FAIL_RANKS = ("A", "10", "K", "9", "8", "7")
# Entries the group bias adds to each query and key: one per fail suit and one
# always unused, because widths that are multiples of 4 run faster.
GROUP_SLOTS = 4


def fail_suit_of_card() -> torch.Tensor:
    """Card id -> its fail suit's index in ``FAIL_SUITS``, -1 for trump,
    none and the under: (CARD_ID_COUNT,) long."""
    table = [-1] * CARD_ID_COUNT
    for card, cid in DECK_IDS.items():
        if card not in TRUMP_SET:
            table[cid] = FAIL_SUITS.index(card[-1])
    return torch.tensor(table, dtype=torch.long)


@dataclass
class CardEmbeddingConfig:
    use_informed_init: bool = True
    d_card: int = 16  # requires >= 10 for informed initialization
    max_points: float = 11.0


class FailRankEmbedding(nn.Module):
    """A card embedding that cannot tell the fail suits apart
    (Sheepshead_3.0_Plan_202612 section 13.2): 22 rows, for none, the 14
    trump, the 6 fail ranks and the under, and a fixed table from the 34
    card ids to them. The ace of clubs, spades and hearts share one row.

    Called with card ids like ``nn.Embedding``. ``weight`` is the
    (34, d_card) table by card id, read off the rows, so a consumer that
    indexes the embedding's weight by card id (the critic's trump keys, the
    analysis page) reads the shared rows.
    """

    ROWS = 1 + len(TRUMP) + len(FAIL_RANKS) + 1
    UNDER_ROW = ROWS - 1
    row_of_card: torch.Tensor

    def __init__(self, d_card: int, card_config: "CardEmbeddingConfig | None"):
        super().__init__()
        self.rows = nn.Embedding(self.ROWS, d_card, padding_idx=PAD_CARD_ID)
        table = [PAD_CARD_ID] * CARD_ID_COUNT
        for card, cid in DECK_IDS.items():
            if card in TRUMP_SET:
                table[cid] = 1 + TRUMP.index(card)
            else:
                table[cid] = 1 + len(TRUMP) + FAIL_RANKS.index(card[:-1])
        table[UNDER_CARD_ID] = self.UNDER_ROW
        self.register_buffer(
            "row_of_card", torch.tensor(table, dtype=torch.long), persistent=False
        )
        if card_config is not None and card_config.use_informed_init:
            with torch.no_grad():
                self.rows.weight.copy_(
                    self._informed_init(d_card, card_config.max_points)
                )

    @staticmethod
    def _informed_init(d_card: int, max_points: float) -> torch.Tensor:
        """``CardReasoningEncoder._build_informed_card_init`` with one fail
        flag and one fail-rank channel in place of one per suit:
          [0] trump flag, [1] fail flag, [2] trump rank (0..1),
          [3] fail rank (0..1), [4] points (0..1), [5] under flag,
          [6..] zeros (learned offsets).
        """
        if d_card < 6:
            raise ValueError(f"d_card must be >= 6 for the informed init: {d_card}")
        init = torch.zeros((FailRankEmbedding.ROWS, d_card), dtype=torch.float32)
        points = {"Q": 3, "J": 2, "A": 11, "10": 10, "K": 4}
        for i, card in enumerate(TRUMP):
            row = init[1 + i]
            row[0] = 1.0
            row[2] = (len(TRUMP) - i) / len(TRUMP)
            row[4] = points.get(card[:-1], 0) / max_points
        last = len(FAIL_RANKS) - 1
        for i, rank in enumerate(FAIL_RANKS):
            row = init[1 + len(TRUMP) + i]
            row[1] = 1.0
            row[3] = (last - i) / last
            row[4] = points.get(rank, 0) / max_points
        init[FailRankEmbedding.UNDER_ROW, 5] = 1.0
        return init

    @property
    def weight(self) -> torch.Tensor:
        return self.rows.weight[self.row_of_card]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.rows(self.row_of_card[ids])


class TransformerCardReasoning(nn.Module):
    """Allows cards to reason about each other through self-attention before pooling.

    ``group_bias`` (off by default; Sheepshead_3.0_Plan_202612 section 13.3):
    each head of each layer adds one learned number to the attention score of
    every pair of tokens in the same group and another to every pair in
    different groups. A token's group is a fail suit (0, 1 or 2) or -1 for
    none, and pairs with a -1 get nothing. A token is in its own group. The
    group number itself never reaches a weight: only whether two tokens share
    one does, so renaming the groups changes nothing.
    """

    def __init__(
        self,
        d_token: int,
        n_heads: int = 4,
        n_layers: int = 2,
        group_bias: bool = False,
    ):
        super().__init__()
        self.d_token = d_token
        self.n_heads = int(n_heads)

        # Multi-head self-attention layers
        self.attn_layers = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    embed_dim=d_token, num_heads=n_heads, batch_first=True, dropout=0.0
                )
                for _ in range(n_layers)
            ]
        )

        # Feed-forward networks after each attention layer
        self.ffn_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_token, d_token * 2),
                    nn.SiLU(),
                    nn.Linear(d_token * 2, d_token),
                )
                for _ in range(n_layers)
            ]
        )

        # Layer norms
        self.ln_attn = nn.ModuleList([nn.LayerNorm(d_token) for _ in range(n_layers)])
        self.ln_ffn = nn.ModuleList([nn.LayerNorm(d_token) for _ in range(n_layers)])

        # (layer, head, [same group, different group]); standard normal, as in
        # the scratch test (Sheepshead_3.0_Plan_202612 section 12.2).
        self.group_bias = (
            nn.Parameter(torch.randn(n_layers, self.n_heads, 2)) if group_bias else None
        )

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        groups: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            tokens: (B, N, d_token) where N is total cards
            mask: (B, N) boolean, True = valid card
            groups: (B, N) long, each token's group (-1 for none); required
                exactly when the module was built with ``group_bias``

        Returns:
            tokens: (B, N, d_token) after cross-card reasoning
        """
        if (groups is None) != (self.group_bias is None):
            raise ValueError("groups are given exactly when group_bias is on")
        if groups is not None:
            return self._forward_grouped(tokens, mask, groups)

        # Convert mask to attention mask format (True = ignore)
        attn_mask = ~mask  # (B, N)

        for attn, ffn, ln1, ln2 in zip(
            self.attn_layers, self.ffn_layers, self.ln_attn, self.ln_ffn
        ):
            # Self-attention with residual
            attn_out, _ = attn(
                tokens, tokens, tokens, key_padding_mask=attn_mask, need_weights=False
            )
            tokens = ln1(tokens + attn_out)

            # FFN with residual
            ffn_out = ffn(tokens)
            tokens = ln2(tokens + ffn_out)

        return tokens

    def _forward_grouped(
        self, tokens: torch.Tensor, mask: torch.Tensor, groups: torch.Tensor
    ) -> torch.Tensor:
        """``forward`` with the group bias, through the attention layers' own
        weights.

        The bias travels in the queries and keys, not in an attention mask:
        PyTorch's fast CPU attention cannot pass a gradient to a mask, and
        training would fall back to a slower one. Each key gains a one-hot of
        its token's group, and each query the bias its token gives to a key
        of each group, so their dot product adds exactly that bias to the
        score. A token in no group gains zeros on both sides. The fast path
        also needs values as wide as the keys, so they gain zeros, dropped
        from the output.
        """
        assert self.group_bias is not None
        B, N = mask.shape
        d_head = self.d_token // self.n_heads
        group_ids = torch.arange(GROUP_SLOTS, device=groups.device)
        in_group = groups.unsqueeze(-1).eq(group_ids)  # (B, N, slots)
        grouped = groups.ge(0).unsqueeze(-1)
        same = in_group.to(tokens.dtype).unsqueeze(1)  # (B, 1, N, slots)
        diff = (grouped & ~in_group).to(tokens.dtype).unsqueeze(1)
        key_group = same.expand(-1, self.n_heads, -1, -1)
        # Attention divides every score by sqrt(d_head); the bias is added
        # after that, so its share of the dot product is scaled up first.
        bias = self.group_bias * math.sqrt(d_head)
        padded = torch.zeros((B, 1, 1, N), dtype=tokens.dtype, device=tokens.device)
        padded = padded.masked_fill(~mask.view(B, 1, 1, N), float("-inf"))
        for layer, (attn, ffn, ln1, ln2) in enumerate(
            zip(self.attn_layers, self.ffn_layers, self.ln_attn, self.ln_ffn)
        ):
            assert isinstance(attn, nn.MultiheadAttention)
            q, k, v = (
                F.linear(tokens, attn.in_proj_weight, attn.in_proj_bias)
                .view(B, N, 3, self.n_heads, d_head)
                .permute(2, 0, 3, 1, 4)
            )
            layer_bias = bias[layer].view(1, self.n_heads, 1, 2)
            query_group = same * layer_bias[..., :1] + diff * layer_bias[..., 1:]
            attn_out = F.scaled_dot_product_attention(
                torch.cat([q, query_group], dim=-1),
                torch.cat([k, key_group], dim=-1),
                F.pad(v, (0, GROUP_SLOTS)),
                attn_mask=padded,
                scale=1.0 / math.sqrt(d_head),
            )[..., :d_head]
            attn_out = attn.out_proj(attn_out.transpose(1, 2).reshape(B, N, -1))
            tokens = ln1(tokens + attn_out)
            tokens = ln2(tokens + ffn(tokens))
        return tokens


class AttentionPool(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        # Multi-query + multi-head attention pooling:
        #   - Learn M query tokens (glimpses)
        #   - Attend (with H heads) over the bag tokens
        #   - Flatten the M outputs and project to d_out
        #
        # Keep the same public API as the original AttentionPool.
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.n_queries = 4
        self.n_heads = 4
        if self.d_in % self.n_heads != 0:
            raise ValueError(
                f"AttentionPool: d_in={self.d_in} must be divisible by n_heads={self.n_heads}."
            )
        self.query = nn.Parameter(torch.randn(self.n_queries, self.d_in))  # (M, d_in)
        self.mha = nn.MultiheadAttention(self.d_in, self.n_heads, batch_first=True)
        self.proj = nn.Linear(self.n_queries * self.d_in, self.d_out)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # tokens: (B, N, d_in); mask: (B, N) True=keep
        if tokens.numel() == 0:
            return torch.zeros(
                (mask.size(0), self.d_out), device=mask.device, dtype=tokens.dtype
            )

        B = tokens.size(0)

        # nn.MultiheadAttention expects key_padding_mask True = ignore.
        # Guard against rows where all tokens are masked (can produce NaNs).
        no_valid = ~mask.any(dim=1)  # (B,)
        if no_valid.any():
            tokens = tokens.clone()
            mask = mask.clone()
            tokens[no_valid, 0, :] = 0.0
            mask[no_valid, 0] = True

        q = self.query.unsqueeze(0).expand(B, -1, -1)  # (B, M, d_in)
        attn_out, _ = self.mha(
            q,
            tokens,
            tokens,
            key_padding_mask=~mask,
            need_weights=False,
        )  # (B, M, d_in)
        pooled = self.proj(
            attn_out.reshape(B, self.n_queries * self.d_in)
        )  # (B, d_out)
        if no_valid.any():
            pooled = torch.where(
                no_valid.view(B, 1),
                torch.zeros_like(pooled),
                pooled,
            )
        return pooled


class CardReasoningEncoder(nn.Module):
    """Token-centric encoder with transformer reasoning and memory.

    Input: dict observation — ``Player.get_state_dict``, merged with
    ``Player.get_picker_memory()`` for legacy layouts by
    ``sheepshead.agent.observation.observation_for``
    Output: dict with:
      - 'features': (B, 256) fused feature vector (for heads)
      - 'hand_tokens': (B, 8, d_token) reasoning-enhanced (post-attention) hand tokens
      - 'context_token': (B, d_token) post-attention context
      - 'memory_out': (B, 256) updated memory state

    Observation dict fields expected per sample:
      - partner_mode, is_leaster, play_started, current_trick,
        alone_called, called_card_id, called_under,
        picker_rel, partner_rel, leader_rel, picker_position
      - hand_ids (8,), trick_card_ids (5,), trick_is_picker (5,),
        trick_is_partner_known (5,)
      - blind_ids (2,), bury_ids (2,) ONLY when ``observe_picker_memory``
        (the legacy picker-memory interface, ``Player.get_picker_memory``,
        merged in by ``observation.observation_for``; not part of
        ``get_state_dict``).

    ``observe_picker_memory=False`` builds the 15-token recall layout
    (token_layout.RECALL_TOKEN_COUNT): no simple-bag MLP, no blind/bury
    pools, and the two keys are never read. Everything else — embeddings,
    transformer, memory GRU — is layout-agnostic, so weights are shape-
    identical across the two layouts.
    """

    def __init__(
        self,
        d_card: int = 16,
        d_token: int = 64,
        card_config: CardEmbeddingConfig | None = None,
        n_reasoning_heads: int = 4,
        n_reasoning_layers: int = 4,
        d_model: int = 256,
        observe_picker_memory: bool = True,
        shared_fail_ranks: bool = False,
        attention_group_bias: bool = False,
    ):
        super().__init__()
        # Allow config to override d_card
        if card_config is not None:
            d_card = card_config.d_card

        self.observe_picker_memory = bool(observe_picker_memory)
        # Expose configured dimensions for downstream modules
        self.d_card_dim = int(d_card)
        self.d_token_dim = int(d_token)
        # Feature/memory width; pool widths scale with it (256 -> 64/64/32/32,
        # matching the historical constants exactly).
        self.d_model = int(d_model)
        # Width of the recurrent state carried between decisions: the
        # memory GRU's d_model unless a subclass carries more beside it.
        self.state_size = self.d_model
        pool_big = self.d_model // 4
        pool_small = self.d_model // 8

        # Embeddings. ``shared_fail_ranks``: one row per fail rank, shared by
        # the three suits (FailRankEmbedding, with its own informed start).
        self.card: nn.Embedding | FailRankEmbedding = (
            FailRankEmbedding(d_card, card_config)
            if shared_fail_ranks
            else nn.Embedding(CARD_ID_COUNT, d_card, padding_idx=PAD_CARD_ID)
        )
        self.seat = nn.Embedding(6, 4)  # 0=unknown, 1-5=relative positions
        self.role = nn.Embedding(4, 4)  # 0=none, 1=picker, 2=partner, 3=both
        self.card_type = nn.Embedding(
            BASE_TYPE_COUNT, d_token
        )  # 0=context, 1=memory, 2=hand, 3=trick, 4=blind, 5=bury

        # Optional informed initialization for card embeddings
        if (
            card_config
            and card_config.use_informed_init
            and isinstance(self.card, nn.Embedding)
        ):
            init_table = self._build_informed_card_init(
                d_card=d_card,
                max_points=card_config.max_points,
            )
            with torch.no_grad():
                self.card.weight.data.copy_(init_table)

        # Token projections
        self.context_mlp = nn.Sequential(
            nn.Linear(10 + d_card, d_token),  # header scalars + called_card_emb
            nn.SiLU(),
        )
        self.memory_in_proj = nn.Linear(self.d_model, d_token)
        self.token_mlp_hand = nn.Sequential(
            nn.Linear(d_card + 4, d_token),  # card + actor_role
            nn.SiLU(),
        )
        self.token_mlp_trick = nn.Sequential(
            nn.Linear(d_card + 4 + 4, d_token),  # card + seat + role
            nn.SiLU(),
        )
        if self.observe_picker_memory:
            self.token_mlp_simple = nn.Sequential(
                nn.Linear(d_card, d_token),  # blind/bury
                nn.SiLU(),
            )

        # Card reasoning via transformer
        self.card_reasoner = TransformerCardReasoning(
            d_token=d_token,
            n_heads=n_reasoning_heads,
            n_layers=n_reasoning_layers,
            group_bias=attention_group_bias,
        )

        # Pools per bag
        self.pool_hand = AttentionPool(d_token, pool_big)
        self.pool_trick = AttentionPool(d_token, pool_big)
        if self.observe_picker_memory:
            self.pool_blind = AttentionPool(d_token, pool_small)
            self.pool_bury = AttentionPool(d_token, pool_small)

        # Memory update (GRU cell)
        self.memory_gru = nn.GRUCell(d_token, self.d_model)

        # Fused feature projection
        fused_width = 2 * pool_big + d_token
        if self.observe_picker_memory:
            fused_width += 2 * pool_small
        self.feature_proj = nn.Sequential(
            nn.Linear(fused_width, self.d_model),
            nn.LayerNorm(self.d_model),
        )

    @staticmethod
    def _build_informed_card_init(d_card: int, max_points: float) -> torch.Tensor:
        """
        Build an informed (34, d_card) init matrix with layout (requires d_card >= 10):
          [0]  suit_trump (1.0 if trump),
          [1]  suit_clubs,
          [2]  suit_spades,
          [3]  suit_hearts,
          [4]  rank_trump (0..1),
          [5]  rank_clubs (0..1),
          [6]  rank_spades (0..1),
          [7]  rank_hearts (0..1),
          [8]  points_norm (0..1),
          [9]  under_flag (1.0 for UNDER, else 0.0),
          [10..] zeros (reserved for learning offsets)
        """
        if d_card < 10:
            raise ValueError(
                f"d_card must be >= 10 to encode initialization priors. Got {d_card}"
            )

        init = torch.zeros((34, d_card), dtype=torch.float32)

        # Suit channels
        SUIT_T, SUIT_C, SUIT_S, SUIT_H = 0, 1, 2, 3
        RANK_T, RANK_C, RANK_S, RANK_H = 4, 5, 6, 7
        DIM_POINTS = 8
        DIM_UNDER_FLAG = 9

        FAIL_ORDER = ["A", "10", "K", "9", "8", "7"]
        trump_strength = {
            card: (len(TRUMP) - i) / len(TRUMP) for i, card in enumerate(TRUMP)
        }
        points_map = {"Q": 3, "J": 2, "A": 11, "10": 10, "K": 4, "9": 0, "8": 0, "7": 0}

        # Real cards: 1..32
        for card, cid in DECK_IDS.items():
            row = torch.zeros(d_card, dtype=torch.float32)
            is_trump = card in TRUMP
            rank = card[:-1]
            suit = card[-1]

            # Suit one-hot (Trump isolated)
            if is_trump:
                row[SUIT_T] = 1.0
            else:
                if suit == "C":
                    row[SUIT_C] = 1.0
                elif suit == "S":
                    row[SUIT_S] = 1.0
                elif suit == "H":
                    row[SUIT_H] = 1.0

            # Rank strength (per-suit channel; trump rank separate from fail ranks)
            if is_trump:
                row[RANK_T] = float(trump_strength[card])
            else:
                pos = (
                    FAIL_ORDER.index(rank)
                    if rank in FAIL_ORDER
                    else len(FAIL_ORDER) - 1
                )
                norm = float((len(FAIL_ORDER) - 1 - pos) / (len(FAIL_ORDER) - 1))
                if suit == "C":
                    row[RANK_C] = norm
                elif suit == "S":
                    row[RANK_S] = norm
                elif suit == "H":
                    row[RANK_H] = norm

            # Points normalized
            row[DIM_POINTS] = float(points_map.get(rank, 0) / max_points)

            init[cid] = row

        # PAD remains zeros at index 0
        # UNDER (33): distinct via under_flag only
        under_row = torch.zeros(d_card, dtype=torch.float32)
        under_row[DIM_UNDER_FLAG] = 1.0
        init[UNDER_CARD_ID] = under_row

        return init

    def param_groups(self, base_lr: float, card_lr_scale: float = 0.1):
        """
        Return optimizer parameter groups for the encoder:
          - card embedding at scaled LR (e.g., 0.1x)
          - all other encoder params at base LR
        """
        other_params = itertools.chain(
            self.seat.parameters(),
            self.role.parameters(),
            self.card_type.parameters(),
            self.context_mlp.parameters(),
            self.memory_in_proj.parameters(),
            self.token_mlp_hand.parameters(),
            self.token_mlp_trick.parameters(),
            self._picker_memory_parameters(),
            self.card_reasoner.parameters(),
            self.pool_hand.parameters(),
            self.pool_trick.parameters(),
            self.memory_gru.parameters(),
            self.feature_proj.parameters(),
        )
        return [
            {"params": self.card.parameters(), "lr": base_lr * card_lr_scale},
            {"params": other_params, "lr": base_lr},
        ]

    def _picker_memory_parameters(self):
        """Parameters of the blind/bury modules (empty for the recall
        layout). Pools are included only where they exist; pool-free
        subclasses delete them and chain their own groups."""
        if not self.observe_picker_memory:
            return iter(())
        mods = [self.token_mlp_simple]
        for name in ("pool_blind", "pool_bury"):
            mod = getattr(self, name, None)
            if mod is not None:
                mods.append(mod)
        return itertools.chain.from_iterable(m.parameters() for m in mods)

    @staticmethod
    def _stack_uint8(batch: List[Any], key: str, length: int) -> torch.Tensor:
        try:
            arr = [torch.as_tensor(s[key], dtype=torch.long) for s in batch]
        except KeyError as err:
            raise KeyError(
                f"observation dict lacks {key!r}: this encoder consumes the "
                "legacy picker-memory keys (Player.get_picker_memory); "
                "observe through sheepshead.agent.observation.observation_for"
            ) from err
        out = torch.stack(arr, dim=0)
        # Ensure shape
        if out.dim() == 1:
            out = out.view(-1, length)
        return out

    @staticmethod
    def _stack_scalar(batch: List[Any], key: str) -> torch.Tensor:
        vals = [int(batch[i][key]) for i in range(len(batch))]
        return torch.as_tensor(vals, dtype=torch.float32).view(-1, 1)

    def _embed_hand(
        self, ids: torch.Tensor, actor_role_id: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed hand cards with actor role conditioning.

        Args:
            ids: (B, 8) card IDs
            actor_role_id: (B,) role ID for the acting player (0=none, 1=picker, 2=partner, 3=both)

        Returns:
            tokens: (B, 8, d_token)
            mask: (B, 8) boolean
        """
        mask = ids.ne(PAD_CARD_ID)
        card_emb = self.card(ids)  # (B, 8, d_card)
        B, N = ids.size(0), ids.size(1)
        role_idx = actor_role_id.view(B, 1).expand(B, N)  # (B, 8)
        role_emb = self.role(role_idx)  # (B, 8, 4)
        token = torch.cat([card_emb, role_emb], dim=-1)
        token = self.token_mlp_hand(token)
        return token, mask

    def _embed_simple_bag(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed blind/bury cards (no role conditioning)."""
        mask = ids.ne(PAD_CARD_ID)
        tok = self.card(ids)
        tok = self.token_mlp_simple(tok)
        return tok, mask

    def _embed_trick(
        self,
        card_ids: torch.Tensor,
        picker_bits: torch.Tensor,
        partner_bits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed trick cards with seat and role information."""
        B = card_ids.size(0)
        seat_rel = (
            torch.arange(1, 6, device=card_ids.device, dtype=torch.long)
            .view(1, 5)
            .expand(B, 5)
        )
        role_ids = picker_bits.long() * 1 + partner_bits.long() * 2
        mask = card_ids.ne(PAD_CARD_ID)
        card_emb = self.card(card_ids)
        seat_emb = self.seat(seat_rel)
        role_emb = self.role(role_ids)
        token = torch.cat([card_emb, seat_emb, role_emb], dim=-1)
        token = self.token_mlp_trick(token)
        return token, mask

    def encode_batch(
        self,
        batch: List[Dict[str, Any]],
        memory_in: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode a batch of observations with memory.

        Args:
            batch: List of observation dicts (``observation_for(player, agent)``:
                get_state_dict plus the picker memory for legacy layouts)
            memory_in: (B, state_size) previous memory state, or None to use zeros
            device: Target device

        Returns:
            dict with:
                'features': (B, 256) fused feature vector
                'hand_tokens': (B, 8, d_token) reasoning-enhanced hand tokens
                'context_token': (B, d_token) post-attention context
                'memory_out': (B, 256) updated memory state
        """

        return self.encode_tensors(
            self.marshal_batch(batch, device), memory_in=memory_in, device=device
        )

    #: Observation fields marshalled out of the state dicts, in wire order.
    HEADER_FIELDS = (
        "partner_mode",
        "is_leaster",
        "play_started",
        "current_trick",
        "alone_called",
        "called_under",
        "picker_rel",
        "partner_rel",
        "leader_rel",
        "picker_position",
    )
    SCALAR_FIELDS = ("called_card_id", "picker_rel", "partner_rel")
    #: Card-id fields every layout reads.
    ID_FIELDS = (
        ("hand_ids", 8),
        ("trick_card_ids", 5),
        ("trick_is_picker", 5),
        ("trick_is_partner_known", 5),
    )
    #: The legacy picker-memory injection, read only when observe_picker_memory.
    PICKER_MEMORY_FIELDS = (("blind_ids", 2), ("bury_ids", 2))

    def id_fields(self) -> tuple:
        fields = self.ID_FIELDS
        if self.observe_picker_memory:
            fields = fields + self.PICKER_MEMORY_FIELDS
        return fields

    def observation_keys(self) -> tuple[str, ...]:
        """Every observation-dict key this encoder reads, sorted — the
        runtime statement of the observation contract (agent/observation.py):
        the recall layout's set is exactly ``observation.RECALL_KEYS``."""
        keys = set(self.HEADER_FIELDS) | set(self.SCALAR_FIELDS)
        keys |= {name for name, _ in self.id_fields()}
        return tuple(sorted(keys))

    def marshal_batch(
        self, batch: List[Dict[str, Any]], device: "torch.device | None" = None
    ) -> Dict[str, torch.Tensor]:
        """Host half of ``encode_batch``: observation dicts -> stacked tensors.

        Split out from ``encode_tensors`` because the two halves have very
        different cost profiles. This is pure Python — roughly nineteen
        operations per observation, six of them constructing a tensor — so it
        costs a fixed amount per state and never amortizes with batch size
        (~10 us/state on an M1 Max, ~40 on a 2015 Skylake), and it is invisible
        to an accelerator and to ``torch.compile`` alike. ``encode_tensors`` is
        the half that benefits from either, which is why
        ``agent.compiled_encoder`` compiles that one and leaves this eager.

        Reads only ``observation_keys()``: a recall encoder never touches
        the picker-memory keys even when the dict carries them.
        """

        def to_device(x: torch.Tensor) -> torch.Tensor:
            return x.to(device) if device is not None else x

        marshalled = {
            "header_scalar": to_device(
                torch.cat([self._stack_scalar(batch, k) for k in self.HEADER_FIELDS], 1)
            )
        }
        for field in self.SCALAR_FIELDS:
            marshalled[field] = to_device(
                torch.as_tensor([int(s[field]) for s in batch], dtype=torch.long)
            )
        for field, width in self.id_fields():
            marshalled[field] = to_device(self._stack_uint8(batch, field, width))
        return marshalled

    def encode_tensors(
        self,
        obs: Dict[str, torch.Tensor],
        memory_in: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Device half of ``encode_batch``: marshalled tensors -> encoder output.

        ``obs`` is the output of ``marshal_batch``. Everything here is tensor
        work; nothing touches the observation dicts.
        """
        B = obs["hand_ids"].size(0)

        # Initialize memory if not provided
        if memory_in is None:
            memory_in = torch.zeros(
                (B, self.state_size), dtype=torch.float32, device=device
            )
        elif device is not None:
            memory_in = memory_in.to(device)

        # 1. Normalize header scalars, embed the called card → context_token
        header_scalar = obs["header_scalar"]
        norm = torch.tensor(
            [1.0, 1.0, 1.0, 6.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0],
            dtype=header_scalar.dtype,
            device=header_scalar.device,
        )
        header_scalar = header_scalar / norm

        called_emb = self.card(obs["called_card_id"])  # (B, d_card)

        # Build context token from header + called card
        context_tok = self._context_token(header_scalar, called_emb)  # (B, d_token)

        # 2. Project memory_in → memory_token
        memory_tok = self._memory_token(memory_in)  # (B, d_token)

        # 3. Derive actor role from picker_rel and partner_rel
        actor_role_id = (
            obs["picker_rel"].eq(1).long() * 1 + obs["partner_rel"].eq(1).long() * 2
        )  # 0=none, 1=picker, 2=partner, 3=both

        # 4. Build card tokens
        hand_ids = obs["hand_ids"]
        trick_card_ids = obs["trick_card_ids"]
        trick_is_picker = obs["trick_is_picker"].bool()
        trick_is_partner_known = obs["trick_is_partner_known"].bool()

        hand_tok, hand_mask = self._embed_hand(hand_ids, actor_role_id)
        trick_tok, trick_mask = self._embed_trick(
            trick_card_ids, trick_is_picker, trick_is_partner_known
        )

        # 5. Concatenate: [context, memory, hand×8, trick×5] (15 tokens), plus
        # [blind×2, bury×2] (19) under the legacy picker-memory layout.
        device_actual = hand_tok.device
        ones = torch.ones((B, 1), dtype=torch.bool, device=device_actual)
        token_parts = [
            context_tok.unsqueeze(1),  # (B, 1, d_token)
            memory_tok.unsqueeze(1),  # (B, 1, d_token)
            hand_tok,  # (B, 8, d_token)
            trick_tok,  # (B, 5, d_token)
        ]
        mask_parts = [ones, ones, hand_mask, trick_mask]  # context/memory always valid
        type_parts = [
            torch.zeros((B, 1), dtype=torch.long, device=device_actual),  # context
            torch.ones((B, 1), dtype=torch.long, device=device_actual),  # memory
            torch.full((B, 8), HAND_TYPE_ID, dtype=torch.long, device=device_actual),
            torch.full((B, 5), TRICK_TYPE_ID, dtype=torch.long, device=device_actual),
        ]
        if self.observe_picker_memory:
            blind_tok, blind_mask = self._embed_simple_bag(obs["blind_ids"])
            bury_tok, bury_mask = self._embed_simple_bag(obs["bury_ids"])
            token_parts += [blind_tok, bury_tok]  # (B, 2, d_token) each
            mask_parts += [blind_mask, bury_mask]
            type_parts += [
                torch.full(
                    (B, 2), BLIND_TYPE_ID, dtype=torch.long, device=device_actual
                ),
                torch.full(
                    (B, 2), BURY_TYPE_ID, dtype=torch.long, device=device_actual
                ),
            ]
        extra = self._extra_tokens(obs, memory_in)
        if extra is not None:
            extra_tok, extra_mask, extra_type = extra
            token_parts.append(extra_tok)
            mask_parts.append(extra_mask)
            type_parts.append(extra_type)
        all_tokens = torch.cat(token_parts, dim=1)  # (B, N, d_token)
        all_mask = torch.cat(mask_parts, dim=1)  # (B, N)

        # 6. Add card_type embeddings
        all_tokens = all_tokens + self.card_type(torch.cat(type_parts, dim=1))

        # 7. Run transformer
        groups = self._token_groups(obs)
        all_tokens = (
            self.card_reasoner(all_tokens, all_mask)
            if groups is None
            else self.card_reasoner(all_tokens, all_mask, groups)
        )

        # 8. Extract post-attention tokens
        context_out = all_tokens[:, CONTEXT_TOKEN, :]  # (B, d_token)
        hand_tok_out = all_tokens[:, HAND_TOKENS, :]  # (B, 8, d_token)
        trick_tok_out = all_tokens[:, TRICK_TOKENS, :]
        if self.observe_picker_memory:
            blind_tok_out = all_tokens[:, BLIND_TOKENS, :]
            bury_tok_out = all_tokens[:, BURY_TOKENS, :]
        else:
            # Zero-width bags: the seam signature is layout-agnostic and
            # pool-free subclasses ignore these entirely.
            blind_tok_out = bury_tok_out = all_tokens[:, :0, :]
            blind_mask = bury_mask = all_mask[:, :0]

        # 9-11. Pool bags, update memory, fuse features. Overridable seam:
        # pool-free variants (PerceiverEncoder in architectures.encoders) replace
        # this whole tail; the base implementation is byte-identical to the
        # historical inline code.
        return self._pool_fuse_update(
            context_out,
            hand_tok_out,
            hand_mask,
            trick_tok_out,
            trick_mask,
            blind_tok_out,
            blind_mask,
            bury_tok_out,
            bury_mask,
            memory_in,
            all_tokens,
            all_mask,
        )

    def _context_token(
        self, header_scalar: torch.Tensor, called_emb: torch.Tensor
    ) -> torch.Tensor:
        """Overridable seam: the (B, d_token) context token from the
        normalized header and the called card's embedding."""
        return self.context_mlp(torch.cat([header_scalar, called_emb], dim=1))

    def _memory_token(self, memory_in: torch.Tensor) -> torch.Tensor:
        """Overridable seam: the (B, d_token) memory token from the
        (B, state_size) state carried in."""
        return self.memory_in_proj(memory_in)

    def _extra_tokens(
        self, obs: Dict[str, torch.Tensor], memory_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Overridable seam: (tokens (B, N, d_token), mask (B, N), token
        type ids (B, N)) appended after the shared layout, or None."""
        return None

    def _token_groups(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor | None:
        """Overridable seam: each token's group for the attention bias,
        (B, N) long over the whole sequence, or None for an encoder built
        without ``attention_group_bias``."""
        return None

    def _pool_fuse_update(
        self,
        context_out: torch.Tensor,
        hand_tok_out: torch.Tensor,
        hand_mask: torch.Tensor,
        trick_tok_out: torch.Tensor,
        trick_mask: torch.Tensor,
        blind_tok_out: torch.Tensor,
        blind_mask: torch.Tensor,
        bury_tok_out: torch.Tensor,
        bury_mask: torch.Tensor,
        memory_in: torch.Tensor,
        all_tokens: torch.Tensor,
        all_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Overridable seam: post-reasoning tokens -> encoder output dict.

        Called once per encode step with the post-reasoning per-bag tokens
        (+ masks), the previous memory state, and the full 19-token set.
        The base implementation pools each bag and delegates to
        _fuse_and_update_memory; pool-free architectures (PerceiverEncoder,
        SharedReadoutEncoder in architectures.encoders)
        override THIS seam to skip the bag pools entirely.

        Contract for overrides: return the encoder output dict
        ('features'/'memory_out' (B, d_model) at minimum), consume no RNG,
        and construct no modules. The base implementation is byte-identical
        to the historical inline code.
        """
        # 9. Pool bags
        hand_vec = self.pool_hand(hand_tok_out, hand_mask)
        trick_vec = self.pool_trick(trick_tok_out, trick_mask)
        if self.observe_picker_memory:
            blind_vec = self.pool_blind(blind_tok_out, blind_mask)
            bury_vec = self.pool_bury(bury_tok_out, bury_mask)
        else:
            blind_vec = bury_vec = hand_vec[:, :0]  # zero-width, dropped in fusion

        # 10-11. Update memory + fuse features (the narrower seam below).
        return self._fuse_and_update_memory(
            context_out,
            hand_tok_out,
            hand_vec,
            trick_vec,
            blind_vec,
            bury_vec,
            memory_in,
            all_tokens=all_tokens,
            all_mask=all_mask,
        )

    def _fuse_and_update_memory(
        self,
        context_out: torch.Tensor,
        hand_tok_out: torch.Tensor,
        hand_vec: torch.Tensor,
        trick_vec: torch.Tensor,
        blind_vec: torch.Tensor,
        bury_vec: torch.Tensor,
        memory_in: torch.Tensor,
        all_tokens: torch.Tensor | None = None,
        all_mask: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Overridable seam: pooled bag vectors -> fused features + memory.

        The narrower seam inside _pool_fuse_update, for variants that keep
        the bag pools but change what the memory GRU consumes or what the
        output dict exposes (e.g. emitting 'all_tokens'/'all_mask'). Same override contract as
        _pool_fuse_update: return the encoder output dict, no RNG,
        no module construction; the base implementation is byte-identical
        to the historical inline code.
        """
        # Update memory: memory_out = GRU(context_token_out, memory_in)
        memory_out = self.memory_gru(context_out, memory_in)  # (B, 256)

        # Fuse features (the picker-memory bags are zero-width under the
        # recall layout, so the same cat serves both).
        features = self.feature_proj(
            torch.cat([hand_vec, trick_vec, blind_vec, bury_vec, context_out], dim=1)
        )

        return {
            "features": features,
            "hand_tokens": hand_tok_out,
            "context_token": context_out,
            "memory_out": memory_out,
        }

    def encode_sequences(
        self,
        sequences: List[List[Dict[str, Any]]],
        memory_in: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode sequences of observations with recurrent memory.

        Args:
            sequences: List of B sequences, each a list of observation dicts
            memory_in: (B, state_size) initial memory state, or None for zeros
            device: Target device

        Returns:
            dict with:
                'features': (B, T, 256)
                'hand_tokens': (B, T, 8, d_token)
                'memory_out': (B, 256) final memory state after processing all timesteps
        """
        B = len(sequences)
        T = max((len(seq) for seq in sequences), default=1)

        # Initialize outputs
        features_out = torch.zeros(
            (B, T, self.d_model), dtype=torch.float32, device=device
        )
        hand_tokens_out = torch.zeros(
            (B, T, 8, self.d_token_dim), dtype=torch.float32, device=device
        )
        # Allocated lazily on the first timestep if the encoder variant emits
        # the full token set (a perceiver-family encoder); stays None for the base class.
        all_tokens_out = None
        all_mask_out = None
        # Likewise for PickSeatRecallEncoder's per-row pick context.
        pick_context_out = None

        # Initialize memory
        if memory_in is None:
            memory_state = torch.zeros(
                (B, self.state_size), dtype=torch.float32, device=device
            )
        else:
            memory_state = memory_in.to(device) if device is not None else memory_in

        # Process each timestep sequentially (memory updates across time)
        for t in range(T):
            # Gather batch for this timestep
            batch_t = []
            for b in range(B):
                if t < len(sequences[b]):
                    batch_t.append(sequences[b][t])
                else:
                    # Pad with empty observation (will be masked out)
                    batch_t.append(sequences[b][-1] if sequences[b] else {})

            if not batch_t:
                continue

            # Encode this timestep
            encoder_out = self.encode_batch(
                batch_t, memory_in=memory_state, device=device
            )

            # Store outputs
            features_out[:, t, :] = encoder_out["features"]
            hand_tokens_out[:, t, :, :] = encoder_out["hand_tokens"]
            step_all_tokens = encoder_out.get("all_tokens")
            if step_all_tokens is not None:
                # The pair is allocated together; check both so each stays
                # narrowed for the writes below.
                if all_tokens_out is None or all_mask_out is None:
                    n_all = step_all_tokens.size(1)
                    all_tokens_out = torch.zeros(
                        (B, T, n_all, self.d_token_dim),
                        dtype=torch.float32,
                        device=device,
                    )
                    all_mask_out = torch.zeros(
                        (B, T, n_all), dtype=torch.bool, device=device
                    )
                all_tokens_out[:, t, :, :] = step_all_tokens
                all_mask_out[:, t, :] = encoder_out["all_mask"]
            step_pick_context = encoder_out.get("pick_context")
            if step_pick_context is not None:
                if pick_context_out is None:
                    pick_context_out = torch.zeros(
                        (B, T), dtype=torch.long, device=device
                    )
                pick_context_out[:, t] = step_pick_context

            # Update memory for next timestep
            memory_state = encoder_out["memory_out"]

        out = {
            "features": features_out,
            "hand_tokens": hand_tokens_out,
            "memory_out": memory_state,
        }
        if all_tokens_out is not None and all_mask_out is not None:
            out["all_tokens"] = all_tokens_out
            out["all_mask"] = all_mask_out
        if pick_context_out is not None:
            out["pick_context"] = pick_context_out
        return out
