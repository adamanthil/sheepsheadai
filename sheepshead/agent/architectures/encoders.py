"""Encoder variants for the architecture registry.

Subclasses of encoder.CardReasoningEncoder that override its two
documented seams (_pool_fuse_update / _fuse_and_update_memory) to
produce the perceiver family (PerceiverEncoder -> SharedReadoutEncoder ->
RecallEncoder -> PickSeatRecallEncoder and
SuitSymmetricEncoder). State_dicts and RNG behavior
are unchanged (checkpoints store no class paths)."""

import torch
import torch.nn as nn

from sheepshead.agent.encoder import (
    FAIL_SUITS,
    PAD_CARD_ID,
    CardEmbeddingConfig,
    CardReasoningEncoder,
    fail_suit_of_card,
)
from sheepshead.agent.token_layout import (
    CALL_TYPE_ID,
    CONTEXT_TOKEN,
    MEMORY_TOKEN,
    RECALL_TOKEN_COUNT,
    SUIT_TOKENS,
    SUIT_TYPE_ID,
    SYMMETRIC_TOKEN_COUNT,
    SYMMETRIC_TYPE_COUNT,
)
from sheepshead.game import (
    DECK,
    DECK_IDS,
    PARTNER_BY_CALLED_ACE,
    UNDER_CARD_ID,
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
    """The cards the acting seat can call right now, one slot per fail suit
    in ``FAIL_SUITS`` order (0 for none): zeros unless it is the picker of a
    called-card hand who has not chosen yet. Everything is read off the
    seat's own observation."""
    slots = [PAD_CARD_ID] * len(FAIL_SUITS)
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
            slots[FAIL_SUITS.index(get_card_suit(card))] = DECK_IDS[card]
    return slots


class SuitSymmetricEncoder(RecallEncoder):
    """The ``perceiver-recall-v3`` encoder: a ``RecallEncoder`` that cannot
    tell the fail suits apart by name, only which cards share a suit
    (Sheepshead_3.0_Plan_202612 sections 12 and 13). Rename the fail suits
    throughout a game and it does the same thing under the new names.

    - **Cards.** The fail suits share their rank's embedding row
      (``FailRankEmbedding``). Each token has a group: its card's fail
      suit, or none for trump, empty slots, the context and the memory.
      The under in a trick takes the called card's suit, public and the
      suit it plays as. Groups reach only the attention bias
      (``TransformerCardReasoning``'s ``group_bias``): they are never
      embedded or used as an index into a weight.
    - **Calls** are tokens (section 3.1). Three slots, one per fail suit,
      hold the cards the picker can call while it chooses and the called
      card afterwards, for every seat, with a role saying which. The
      called card's embedding no longer enters the context token (3.2).
      The actor scores calls with a pointer over these slots.
    - **Memory.** Beside the general state (``d_model``, the memory token
      and ``memory_gru`` as before), each fail suit carries a state of its
      own (``suit_state_size``). Each enters attention as a suit token, the
      one shared projection of its state plus the one learned vector of
      its token type, in that suit's group; afterwards each suit token
      drives the one shared ``suit_gru`` for its own state. One general
      state alone would have to give some of its numbers to a suit
      ("seat 3 is out of clubs"), which names the suits again. The state
      carried between decisions is one row, ``[general, C, S, H]``
      (``state_size``).

    The shared readout covers all 21 tokens and is blind to their order,
    so the summary the heads read cannot name a suit either.
    """

    TOKEN_COUNT = SYMMETRIC_TOKEN_COUNT
    _suit_of_card: torch.Tensor

    def __init__(
        self,
        card_config: "CardEmbeddingConfig | None" = None,
        suit_state_size: int = 64,
        **kw,
    ):
        super().__init__(
            card_config=card_config,
            shared_fail_ranks=True,
            attention_group_bias=True,
            **kw,
        )
        d_token = self.d_token_dim
        self.card_type = nn.Embedding(SYMMETRIC_TYPE_COUNT, d_token)
        self.context_mlp = nn.Sequential(
            nn.Linear(len(self.HEADER_FIELDS), d_token), nn.SiLU()
        )
        self.call_role = nn.Embedding(2, 4)  # 0 = can be called, 1 = was called
        self.token_mlp_call = nn.Sequential(
            nn.Linear(self.d_card_dim + 4, d_token), nn.SiLU()
        )
        self.suit_state_size = int(suit_state_size)
        self.suit_in_proj = nn.Linear(self.suit_state_size, d_token)
        self.suit_gru = nn.GRUCell(d_token, self.suit_state_size)
        self.state_size = self.d_model + len(FAIL_SUITS) * self.suit_state_size
        self.register_buffer("_suit_of_card", fail_suit_of_card(), persistent=False)

    def param_groups(self, base_lr: float, card_lr_scale: float = 0.1):
        groups = super().param_groups(base_lr, card_lr_scale)
        groups.append(
            {
                "params": [
                    *self.call_role.parameters(),
                    *self.token_mlp_call.parameters(),
                    *self.suit_in_proj.parameters(),
                    *self.suit_gru.parameters(),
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

    def _memory_token(self, memory_in):
        return self.memory_in_proj(memory_in[:, : self.d_model])

    def _suit_states(self, memory_in: torch.Tensor) -> torch.Tensor:
        """(B, 3, suit_state_size): each fail suit's row of the state."""
        B = memory_in.size(0)
        return memory_in[:, self.d_model :].reshape(B, len(FAIL_SUITS), -1)

    def _call_ids(self, obs) -> torch.Tensor:
        """(B, 3) the card in each call slot: the callable cards while the
        picker chooses, then the called card in its suit's slot."""
        called = obs["called_card_id"].unsqueeze(1)
        slots = torch.arange(len(FAIL_SUITS), device=called.device)
        return torch.where(
            self._suit_of_card[called].eq(slots), called, obs["callable_ids"]
        )

    def _extra_tokens(self, obs, memory_in):
        call_ids = self._call_ids(obs)
        was_called = call_ids.eq(obs["called_card_id"].unsqueeze(1)) & call_ids.ne(
            PAD_CARD_ID
        )
        call_tok = self.token_mlp_call(
            torch.cat([self.card(call_ids), self.call_role(was_called.long())], dim=-1)
        )
        suit_tok = self.suit_in_proj(self._suit_states(memory_in))
        B, n = call_ids.shape
        types = torch.tensor(
            [CALL_TYPE_ID] * n + [SUIT_TYPE_ID] * len(FAIL_SUITS),
            device=call_ids.device,
        ).expand(B, -1)
        mask = torch.cat([call_ids.ne(PAD_CARD_ID), torch.ones_like(was_called)], dim=1)
        return torch.cat([call_tok, suit_tok], dim=1), mask, types

    def _token_groups(self, obs):
        suit = self._suit_of_card
        trick_ids = obs["trick_card_ids"]
        B = trick_ids.size(0)
        called_suit = suit[obs["called_card_id"]].unsqueeze(1)
        trick = torch.where(trick_ids.eq(UNDER_CARD_ID), called_suit, suit[trick_ids])
        none = torch.full((B, 2), -1, dtype=torch.long, device=trick_ids.device)
        suits = torch.arange(len(FAIL_SUITS), device=trick_ids.device).expand(B, -1)
        return torch.cat(
            [none, suit[obs["hand_ids"]], trick, suit[self._call_ids(obs)], suits],
            dim=1,
        )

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
        out = super()._pool_fuse_update(
            context_out,
            hand_tok_out,
            hand_mask,
            trick_tok_out,
            trick_mask,
            blind_tok_out,
            blind_mask,
            bury_tok_out,
            bury_mask,
            memory_in[:, : self.d_model],
            all_tokens,
            all_mask,
        )
        B = all_tokens.size(0)
        n = len(FAIL_SUITS)
        suit_out = self.suit_gru(
            all_tokens[:, SUIT_TOKENS].reshape(B * n, -1),
            self._suit_states(memory_in).reshape(B * n, -1),
        )
        out["memory_out"] = torch.cat([out["memory_out"], suit_out.view(B, -1)], 1)
        return out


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
