"""Encoder variants for the architecture registry.

Subclasses of encoder.CardReasoningEncoder that override its two
documented seams (_pool_fuse_update / _fuse_and_update_memory) to
produce the perceiver family (PerceiverEncoder -> SharedReadoutEncoder ->
RecallEncoder -> PickSeatRecallEncoder and
CallTokenEncoder). State_dicts and RNG behavior
are unchanged (checkpoints store no class paths)."""

import torch
import torch.nn as nn

from sheepshead.agent.encoder import (
    PAD_CARD_ID,
    CardEmbeddingConfig,
    CardReasoningEncoder,
)
from sheepshead.agent.token_layout import (
    CALL_LAYOUT_TYPE_COUNT,
    CALL_SLOT_SUITS,
    CALL_TOKEN_COUNT,
    CALL_TYPE_ID,
    CONTEXT_TOKEN,
    MEMORY_TOKEN,
    RECALL_TOKEN_COUNT,
)
from sheepshead.game import (
    DECK,
    DECK_IDS,
    PARTNER_BY_CALLED_ACE,
    get_callable_cards,
    get_card_suit,
)

# ---------------------------------------------------------------------------
# Perceiver-IO encoder (token-centric base of the shared-readout family)
# ---------------------------------------------------------------------------


class PerceiverEncoder(CardReasoningEncoder):
    """Token-centric encoder: embeddings + transformer + recurrence, nothing
    else. The per-bag attention pools and the fused feature trunk are GONE —
    every consumer (the actor and critic of the architectures built on it) reads
    the post-reasoning token set through its own attention readout.

    Memory (operator's design, 2026-07-06): the GRU input is the
    post-reasoning MEMORY token — the transformer's own "what to remember"
    slot, which attends over everything during reasoning and which the base
    architecture computes and discards (its GRU reads the *context* token
    instead). Same GRUCell(d_token, d_model) shape, zero parameter change;
    the recurrent state re-enters next step via memory_in_proj as today.

    The 'features' output is set to the recurrent state purely so generic
    plumbing that expects a (B, d_model) tensor keeps working; the perceiver
    actor and critic both ignore it. Removes the pools + feature_proj
    (~178k params) relative to the base encoder.
    """

    def __init__(
        self, card_config: "CardEmbeddingConfig | None" = None, **encoder_kwargs
    ):
        # encoder_kwargs (d_token / d_model / n_reasoning_layers / ...) pass
        # through to CardReasoningEncoder so perceiver size variants exist
        # (the capacity-sweep knobs must be probeable on THIS base too —
        # sweeping only `full` confounds every knob with the pool squeeze).
        super().__init__(
            card_config=card_config or CardEmbeddingConfig(), **encoder_kwargs
        )
        # The recall layout (observe_picker_memory=False) never built the
        # blind/bury pools, so delete whichever pools exist.
        for name in ("pool_hand", "pool_trick", "pool_blind", "pool_bury"):
            if hasattr(self, name):
                delattr(self, name)
        del self.feature_proj

    def param_groups(self, base_lr: float, card_lr_scale: float = 0.1):
        import itertools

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
            self.memory_gru.parameters(),
        )
        return [
            {"params": self.card.parameters(), "lr": base_lr * card_lr_scale},
            {"params": other_params, "lr": base_lr},
        ]

    def _pool_fuse_update(
        self,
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
    ):
        # Memory write: the post-reasoning MEMORY token (index 1).
        memory_out = self.memory_gru(all_tokens[:, MEMORY_TOKEN, :], memory_in)
        return {
            "features": memory_out,  # vestigial (see class docstring)
            "hand_tokens": hand_tok_out,
            "context_token": context_out,
            "memory_out": memory_out,
            "all_tokens": all_tokens,
            "all_mask": all_mask,
        }


class SharedReadoutEncoder(PerceiverEncoder):
    """Pool-free encoder with ONE shared token readout producing `features`.

    `full` with the four bag-scoped pools + fusion MLP replaced by a single
    4-query x 4-head readout over all 19 post-reasoning tokens (the same
    module design as AttentionPool, un-scoped). Everything downstream is
    standard: the pointer actor and the aux critic both consume the shared
    256-d `features`, so aux gradients shape the very vector the policy
    reads (full's forcing mechanism, which per-network perceiver readouts
    reduce to indirect token shaping), and decision-time attention runs
    ONCE in the encoder instead of per network. Memory driver is the
    context token, as in `full`. vs full this isolates bag SCOPING itself,
    holding sharing/aux/memory fixed.
    """

    def __init__(
        self,
        card_config: "CardEmbeddingConfig | None" = None,
        n_readout_queries: int = 4,
        n_readout_heads: int = 4,
        normed_readout: bool = False,
        **encoder_kwargs,
    ):
        super().__init__(card_config=card_config, **encoder_kwargs)
        d_token = self.d_token_dim
        d_model = self.d_model
        self.readout_n_queries = int(n_readout_queries)
        # Torch-default MHA init + randn queries: the AttentionPool
        # convention (matches the modules this readout replaces).
        self.readout_query = nn.Parameter(torch.randn(self.readout_n_queries, d_token))
        self.readout_mha = nn.MultiheadAttention(
            d_token, int(n_readout_heads), batch_first=True
        )
        # normed_readout matches full's feature_proj convention
        # (Linear + LayerNorm); the default bare Linear preserves
        # state-dict compatibility with pre-v2 perceiver-shared runs.
        if normed_readout:
            self.readout_proj = nn.Sequential(
                nn.Linear(self.readout_n_queries * d_token, d_model),
                nn.LayerNorm(d_model),
            )
        else:
            self.readout_proj = nn.Linear(self.readout_n_queries * d_token, d_model)

    def param_groups(self, base_lr: float, card_lr_scale: float = 0.1):
        groups = super().param_groups(base_lr, card_lr_scale)
        groups.append(
            {
                "params": [
                    self.readout_query,
                    *self.readout_mha.parameters(),
                    *self.readout_proj.parameters(),
                ],
                "lr": base_lr,
            }
        )
        return groups

    def _pool_fuse_update(
        self,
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
    ):
        # Memory write: context token, as in the base architecture.
        driver = all_tokens[:, CONTEXT_TOKEN, :]
        memory_out = self.memory_gru(driver, memory_in)
        B = all_tokens.size(0)
        q = self.readout_query.unsqueeze(0).expand(B, -1, -1)
        attn_out, _ = self.readout_mha(
            q,
            all_tokens,
            all_tokens,
            key_padding_mask=~all_mask,
            need_weights=False,
        )
        features = self.readout_proj(
            attn_out.reshape(B, self.readout_n_queries * self.d_token_dim)
        )
        return {
            "features": features,
            "hand_tokens": hand_tok_out,
            "context_token": context_out,
            "memory_out": memory_out,
            "all_tokens": all_tokens,
            "all_mask": all_mask,
        }


class RecallEncoder(SharedReadoutEncoder):
    """The ``perceiver-recall`` encoder (Training_Program_Redesign §3.1).

    perceiver-shared-v2's shared-readout encoder (16-query/4-head
    LayerNorm'd readout) with two changes:

    1. **Recall layout.** Built with ``observe_picker_memory=False``: the
       picker's blind and bury are never read from the observation and the
       token sequence is the 15-token ``[context, memory, hand x8, trick x5]``
       (token_layout.RECALL_TOKEN_COUNT). The picker sees the blind once —
       it passes through ``hand_ids`` during the bury phase — and the bury
       is the picker's own action, so both must be carried by the memory
       from then on, as a human carries them (agent/observation.py).
    2. **Memory driver = post-reasoning MEMORY token.** The GRU consumes the
       transformer's own "what to remember" slot (PerceiverEncoder's
       design) instead of the context token: under the recall constraint
       the memory token is the only path by which the blind and bury reach
       later decisions, so the architecture should make the network learn
       to write what it must recall and leave the context token as the
       current-situation summary. Same GRUCell shape, zero parameter change
       relative to the context driver.

    Transformer, readout and GRU weights are token-count-agnostic, so the
    module is shape-identical to a perceiver-shared-v2 encoder minus the
    ~1k-parameter simple-bag MLP.
    """

    TOKEN_COUNT = RECALL_TOKEN_COUNT

    def __init__(self, card_config: "CardEmbeddingConfig | None" = None, **kw):
        kw.setdefault("n_readout_queries", 16)
        kw.setdefault("n_readout_heads", 4)
        kw.setdefault("normed_readout", True)
        super().__init__(card_config=card_config, observe_picker_memory=False, **kw)

    def _pool_fuse_update(
        self,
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
    ):
        # Memory write: the post-reasoning MEMORY token (index 1).
        memory_out = self.memory_gru(all_tokens[:, MEMORY_TOKEN, :], memory_in)
        B = all_tokens.size(0)
        q = self.readout_query.unsqueeze(0).expand(B, -1, -1)
        attn_out, _ = self.readout_mha(
            q,
            all_tokens,
            all_tokens,
            key_padding_mask=~all_mask,
            need_weights=False,
        )
        features = self.readout_proj(
            attn_out.reshape(B, self.readout_n_queries * self.d_token_dim)
        )
        return {
            "features": features,
            "hand_tokens": hand_tok_out,
            "context_token": context_out,
            "memory_out": memory_out,
            "all_tokens": all_tokens,
            "all_mask": all_mask,
        }


def callable_card_ids(state: dict) -> list[int]:
    """The cards the acting seat can call right now, by call slot (0 for
    none): zeros unless it is the picker of a called-card hand who has not
    chosen yet. Everything is read off the seat's own observation."""
    slots = [PAD_CARD_ID] * len(CALL_SLOT_SUITS)
    choosing = (
        int(state["partner_mode"]) == PARTNER_BY_CALLED_ACE
        and int(state["picker_rel"]) == 1
        and not int(state["play_started"])
        and not int(state["alone_called"])
        and not int(state["called_card_id"])
    )
    if choosing:
        hand = [DECK[int(i) - 1] for i in state["hand_ids"] if int(i)]
        for call in get_callable_cards(hand):
            card = call.split()[0]
            slots[CALL_SLOT_SUITS.index(get_card_suit(card))] = DECK_IDS[card]
    return slots


def _slot_of_card() -> torch.Tensor:
    """Card id (PAD and UNDER included) -> call slot, -1 for none."""
    table = [-1] * (len(DECK) + 2)
    for card, cid in DECK_IDS.items():
        suit = get_card_suit(card)
        if suit in CALL_SLOT_SUITS:
            table[cid] = CALL_SLOT_SUITS.index(suit)
    return torch.tensor(table, dtype=torch.long)


class CallTokenEncoder(RecallEncoder):
    """The ``perceiver-recall-v3`` encoder: a ``RecallEncoder`` in which the
    cards of a partner call are tokens (Sheepshead_3.0_Plan_202612 section 3).

    Three slots follow the recall layout, one per fail suit. While the
    picker is choosing they hold the cards it can call; afterwards the
    called card sits in its suit's slot for every seat, and the rest are
    masked. A role embedding tells the two apart. Post-reasoning, the slots
    are what the call pointer scores, as hand tokens are for bury and play.

    The called card's embedding no longer enters the context token.
    """

    TOKEN_COUNT = CALL_TOKEN_COUNT
    _slot_of_card: torch.Tensor

    def __init__(self, card_config: "CardEmbeddingConfig | None" = None, **kw):
        super().__init__(card_config=card_config, **kw)
        d_token = self.d_token_dim
        self.card_type = nn.Embedding(CALL_LAYOUT_TYPE_COUNT, d_token)
        self.context_mlp = nn.Sequential(
            nn.Linear(len(self.HEADER_FIELDS), d_token), nn.SiLU()
        )
        self.call_role = nn.Embedding(2, 4)  # 0 = can be called, 1 = was called
        self.token_mlp_call = nn.Sequential(
            nn.Linear(self.d_card_dim + 4, d_token), nn.SiLU()
        )
        self.register_buffer("_slot_of_card", _slot_of_card(), persistent=False)

    def param_groups(self, base_lr: float, card_lr_scale: float = 0.1):
        groups = super().param_groups(base_lr, card_lr_scale)
        groups.append(
            {
                "params": [
                    *self.call_role.parameters(),
                    *self.token_mlp_call.parameters(),
                ],
                "lr": base_lr,
            }
        )
        return groups

    def marshal_batch(self, batch, device=None):
        marshalled = super().marshal_batch(batch, device)
        slots = torch.tensor([callable_card_ids(s) for s in batch], dtype=torch.long)
        marshalled["callable_ids"] = slots if device is None else slots.to(device)
        return marshalled

    def _context_token(self, header_scalar, called_emb):
        return self.context_mlp(header_scalar)

    def _extra_tokens(self, obs):
        callable_ids = obs["callable_ids"]
        called = obs["called_card_id"].unsqueeze(1)
        slot_of = self._slot_of_card[called]  # (B, 1), -1 for none
        slots = torch.arange(len(CALL_SLOT_SUITS), device=called.device)
        was_called = slot_of.eq(slots)  # (B, 3)
        ids = torch.where(was_called, called, callable_ids)
        token = torch.cat([self.card(ids), self.call_role(was_called.long())], dim=-1)
        return self.token_mlp_call(token), ids.ne(PAD_CARD_ID), CALL_TYPE_ID


class PickSeatRecallEncoder(RecallEncoder):
    """The ``perceiver-recall-pickseat`` encoder: a ``RecallEncoder`` whose
    trunk keeps seeing ``leader_rel = 0`` before play, exactly as it was
    trained, and which instead reports each row's pick context for the
    seat residuals on the pick head and limited critic
    (architectures/pick_seat.py)."""

    def marshal_batch(self, batch, device=None):
        marshalled = super().marshal_batch(batch, device)
        fields = self.HEADER_FIELDS
        header = marshalled["header_scalar"]
        leader = header[:, fields.index("leader_rel")]
        started = header[:, fields.index("play_started")]
        picking = (
            started.eq(0)
            & header[:, fields.index("is_leaster")].eq(0)
            & header[:, fields.index("picker_rel")].eq(0)
            & leader.gt(0)
        )
        partner_mode = header[:, fields.index("partner_mode")]
        marshalled["pick_context"] = (
            (leader - 1) * 2 + partner_mode + 1
        ).long() * picking
        trunk_header = header.clone()
        trunk_header[:, fields.index("leader_rel")] = leader * started
        marshalled["header_scalar"] = trunk_header
        return marshalled

    def encode_tensors(self, obs, memory_in=None, device=None):
        out = super().encode_tensors(obs, memory_in=memory_in, device=device)
        out["pick_context"] = obs["pick_context"]
        return out
