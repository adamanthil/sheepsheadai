"""Actor network classes shared by the architecture registry's factories."""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from sheepshead.agent.architectures.pick_seat import PickSeatResidual
from sheepshead.game import ACTION_IDS


def pointer_scores(
    feat: torch.Tensor,
    tokens: torch.Tensor,
    w_g: nn.Linear,
    w_t: nn.Linear,
    v: nn.Linear,
    bilinear: tuple[nn.Linear, nn.Linear] | None = None,
) -> torch.Tensor:
    """Score each hand slot against the situation: the additive (Bahdanau)
    pointer ``v . tanh(W_g feat + W_t token)``, plus the bilinear state x
    card term ``(U feat) . (V token) / sqrt(hidden)`` when ``bilinear`` =
    (U, V) is given.

    feat: (B, d_model); tokens: (B, N, d_token). Returns (B, N)."""
    B, N = tokens.size(0), tokens.size(1)
    g = w_g(feat).unsqueeze(1).expand(B, N, -1)  # (B, N, h)
    t = w_t(tokens)  # (B, N, h)
    e = torch.tanh(g + t)  # (B, N, h)
    s = v(e).squeeze(-1)  # (B, N)
    if bilinear is not None:
        u_layer, v_layer = bilinear
        u = u_layer(feat).unsqueeze(1)  # (B, 1, h)
        vt = v_layer(tokens)  # (B, N, h)
        s = s + (u * vt).sum(-1) / (u_layer.out_features**0.5)
    return s


class HandPointer(nn.Module):
    """A pointer over the hand tokens with its bilinear term: the scorer
    the play decision uses (``pointer_scores``), as a module of its own so
    another decision family can have one that shares no parameter with
    play's. U starts at zero like the play pointer's, so the head begins
    as the plain additive pointer; the additive layers keep torch's
    default init, as the play pointer's do."""

    def __init__(self, d_model: int, d_token: int, hidden: int = 64):
        super().__init__()
        self.Wg = nn.Linear(d_model, hidden)
        self.Wt = nn.Linear(d_token, hidden)
        self.v = nn.Linear(hidden, 1, bias=False)
        self.U = nn.Linear(d_model, hidden, bias=False)
        self.V = nn.Linear(d_token, hidden, bias=False)
        nn.init.zeros_(self.U.weight)
        nn.init.orthogonal_(self.V.weight, gain=1.0)

    def forward(self, feat: torch.Tensor, hand_tokens: torch.Tensor) -> torch.Tensor:
        return pointer_scores(
            feat, hand_tokens, self.Wg, self.Wt, self.v, (self.U, self.V)
        )


class MultiHeadRecurrentActorNetwork(nn.Module):
    """Actor network consuming encoder features, with separate heads for
    pick / partner-selection / bury / play phases. The four heads' logits are
    concatenated back into the full action space order so existing masking
    logic continues to work unchanged.
    """

    # register_buffer() assigns through nn.Module.__setattr__, so the buffers
    # below are only reachable via __getattr__, whose declared return type is
    # `Tensor | Module`. Declaring them states what they actually are.
    _map_cid_to_play_action_index: torch.Tensor
    _map_cid_to_bury_action_index: torch.Tensor
    _map_cid_to_under_action_index: torch.Tensor
    _call_action_global_indices: torch.Tensor
    _call_card_ids: torch.Tensor

    def __init__(
        self,
        action_size,
        action_groups,
        *,
        d_card: int,
        d_token: int,
        d_model: int = 256,
        map_cid_to_play_action_index: torch.Tensor,
        map_cid_to_bury_action_index: torch.Tensor,
        map_cid_to_under_action_index: torch.Tensor,
        call_action_global_indices: torch.Tensor,
        call_card_ids: torch.Tensor,
        play_under_action_index: int,
        bilinear_pointer: bool = False,
        pick_seat_residual: bool = False,
        bury_pointer: bool = False,
    ):
        super(MultiHeadRecurrentActorNetwork, self).__init__()
        self.action_size = action_size
        self.action_groups = (
            action_groups  # dict with keys 'pick', 'partner', 'bury', 'play'
        )
        d_model = int(d_model)
        self._d_model = d_model

        # Shared actor adapter to add nonlinearity and specialization before heads
        self.actor_adapter = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )

        # === Heads ===
        self.pick_head = nn.Linear(d_model, len(action_groups["pick"]))

        # Partner head is split: basic (ALONE, JD PARTNER) + CALL actions via two-tower
        self.partner_basic_head = nn.Linear(d_model, 2)

        # Bury and Play are produced via pointer over hand tokens; keep a dedicated
        # scalar for PLAY UNDER which is not a hand-slot action
        self.play_under_head = nn.Linear(d_model, 1)

        # Init (generic weights)
        self.apply(self._init_weights)

        # ---- Card-conditioned configuration (dims + mappings) ----
        self._d_card = int(d_card)
        self._d_token = int(d_token)
        # Pointer scorer (Bahdanau style)
        self.pointer_hidden = 64
        self.pointer_Wg = nn.Linear(d_model, self.pointer_hidden)
        self.pointer_Wt = nn.Linear(self._d_token, self.pointer_hidden)
        self.pointer_v = nn.Linear(self.pointer_hidden, 1, bias=False)
        # Bilinear state x card term (CE_Teacher_Design §20.9): the additive
        # tanh(W_g h + W_t t) lets the state shift every card's score
        # together but expresses "this card attribute matters differently
        # in this state" only through tanh saturation. (U h) . (V t) is the
        # product the call scorer already uses. U starts at ZERO so a
        # checkpoint migrated onto this option plays bit-identically until
        # training moves it; V gets the pointer's ordinary orthogonal init.
        self.bilinear_pointer = bool(bilinear_pointer)
        if self.bilinear_pointer:
            self.pointer_U = nn.Linear(d_model, self.pointer_hidden, bias=False)
            self.pointer_V = nn.Linear(self._d_token, self.pointer_hidden, bias=False)
            nn.init.zeros_(self.pointer_U.weight)
            nn.init.orthogonal_(self.pointer_V.weight, gain=1.0)
        self.pick_seat_residual = (
            PickSeatResidual(d_model) if pick_seat_residual else None
        )
        # A pointer of its own for BURY and UNDER (Sheepshead_2.0_Plan_202611
        # section 3). Without it the play pointer scores all three families,
        # and the bidding-only phase, which freezes the play pointer to stay
        # disjoint from what search installs, cannot improve the bury. With
        # it the two improvement operators still touch disjoint parameters
        # and the bury trains with pick and partner. Same inputs as play:
        # the adapted features and the post-reasoning hand tokens.
        self.bury_pointer = (
            HandPointer(d_model, self._d_token, self.pointer_hidden)
            if bury_pointer
            else None
        )
        self._pick_slot = action_groups["pick"].index(ACTION_IDS["PICK"] - 1)
        # Two-tower (card CALL scoring)
        self.tw_latent = 64
        self.tw_Wg = nn.Linear(d_model, self.tw_latent)
        self.tw_We = nn.Linear(self._d_card, self.tw_latent)

        # Action index mappings, registered as buffers so that .to(device) moves
        # them with the module. As plain attributes they stayed on the host for
        # the module's lifetime and every forward pass re-copied all five.
        #
        # persistent=False keeps them out of state_dict(): they are derived
        # deterministically from the action table by
        # PPOAgent._build_action_index_mappings rather than learned, and the
        # actor is loaded with strict=True, so persisting them would add keys
        # that no existing checkpoint carries.
        self.register_buffer(
            "_map_cid_to_play_action_index",
            map_cid_to_play_action_index.clone().long(),
            persistent=False,
        )
        self.register_buffer(
            "_map_cid_to_bury_action_index",
            map_cid_to_bury_action_index.clone().long(),
            persistent=False,
        )
        self.register_buffer(
            "_map_cid_to_under_action_index",
            map_cid_to_under_action_index.clone().long(),
            persistent=False,
        )
        self.register_buffer(
            "_call_action_global_indices",
            call_action_global_indices.clone().long(),
            persistent=False,
        )
        self.register_buffer(
            "_call_card_ids", call_card_ids.clone().long(), persistent=False
        )
        self._play_under_action_index = int(play_under_action_index)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=1.0)
            nn.init.constant_(m.bias, 0.0)

    # ------------------------ internal helpers ------------------------
    def _score_cards_two_tower(
        self, feat: torch.Tensor, card_embedding: nn.Embedding
    ) -> torch.Tensor:
        """Return per-card scores S for all 34 card ids using two-tower scorer.
        feat: (B, 256)
        Returns: (B, 34)
        """
        q = self.tw_Wg(feat)  # (B, k)        <- tower 1 (actor features)
        table = card_embedding.weight  # (34, d_card)
        K = self.tw_We(table)  # (34, k)       <- tower 2 (card embeddings)
        S = torch.matmul(q, K.t())  # (B, 34)       <- similarity scores
        return S

    def _score_hand_pointer(
        self,
        feat: torch.Tensor,
        hand_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Score each hand slot using pointer scorer.
        feat: (B, 256); hand_tokens: (B, N, d_token)
        Returns: s_slots (B, N)
        """
        return pointer_scores(
            feat,
            hand_tokens,
            self.pointer_Wg,
            self.pointer_Wt,
            self.pointer_v,
            (self.pointer_U, self.pointer_V) if self.bilinear_pointer else None,
        )

    def _adapt_features(
        self,
        actor_features: torch.Tensor,
        all_tokens: torch.Tensor | None = None,
        all_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Turn encoder features into the head input. Overridable seam:
        readout variants (see TokenReadActorNetwork) additionally attend over
        the full post-reasoning token set; the base actor ignores it."""
        return self.actor_adapter(actor_features)

    def _build_logits_from_features(
        self,
        actor_features: torch.Tensor,
        hand_ids: torch.Tensor,
        card_embedding: nn.Embedding,
        hand_tokens: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        all_tokens: torch.Tensor | None = None,
        all_mask: torch.Tensor | None = None,
        pick_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assemble full action logits from actor features and hand ids.

        Parameters
        ----------
        actor_features : Tensor (K, 256)
        hand_ids : LongTensor (K, N)
        card_embedding : nn.Embedding
        hand_tokens : Tensor (K, N, d_token)
        action_mask : BoolTensor (K, A) | None
        all_tokens : Tensor (K, N_all, d_token) | None
            Full post-reasoning token set (only emitted by tokenread encoder
            variants; consumed by TokenReadActorNetwork, ignored here).
        all_mask : BoolTensor (K, N_all) | None

        Returns
        -------
        logits : Tensor (K, A)
        """
        device = actor_features.device
        K = actor_features.size(0)
        logits = torch.full((K, self.action_size), -1e8, device=device)

        # Adapt features
        feat = self._adapt_features(actor_features, all_tokens, all_mask)

        # PICK / PASS
        pick_logits = self.pick_head(feat)
        if self.pick_seat_residual is not None:
            if pick_context is None:
                raise ValueError("pick_seat_residual needs the encoder's pick_context")
            pick_delta = torch.zeros_like(pick_logits)
            pick_delta[:, self._pick_slot] = self.pick_seat_residual(feat, pick_context)
            pick_logits = pick_logits + pick_delta
        logits[:, self.action_groups["pick"]] = pick_logits

        # PARTNER: basic (ALONE, JD PARTNER)
        partner_basic = self.partner_basic_head(feat)
        idx_alone = ACTION_IDS["ALONE"] - 1
        idx_jd = ACTION_IDS["JD PARTNER"] - 1
        logits[:, idx_alone] = partner_basic[:, 0]
        logits[:, idx_jd] = partner_basic[:, 1]

        # PARTNER: CALL actions via two-tower card scoring
        card_scores = self._score_cards_two_tower(feat, card_embedding)  # (K, 34)
        call_scores = card_scores[:, self._call_card_ids]
        logits[:, self._call_action_global_indices] = call_scores

        # Pointer scores over hand tokens: play's, reused for bury/under
        # unless the architecture gives those their own pointer.
        slot_scores = self._score_hand_pointer(
            feat,
            hand_tokens,
        )  # (K, N)
        bury_scores = (
            slot_scores
            if self.bury_pointer is None
            else self.bury_pointer(feat, hand_tokens)
        )
        cids = hand_ids.long()

        # PLAY UNDER scalar. Written before the card scatters below rather than
        # after: it is a card-independent action, and _build_action_index_mappings
        # skips it when filling map_cid_to_play_action_index, so no card can
        # scatter into this column and the relative order is immaterial.
        if self._play_under_action_index is not None:
            play_under_logit = self.play_under_head(feat).squeeze(-1)
            logits[:, self._play_under_action_index] = play_under_logit

        # BURY / UNDER / PLAY: route each hand slot's pointer score to the global
        # action column of the card sitting in that slot. Each family's lookup
        # table holds -1 where a card id has no action of that kind, which in
        # practice means only PAD_CARD_ID -- every one of the 32 real cards has a
        # bury, an under and a play action -- so the -1 entries are exactly the
        # padded slots of a short hand.
        #
        # One scatter per family into a sink column, rather than a loop over the N
        # slots masking rows. The loop form needed an `if valid.any()` guard per
        # slot, and reading that 0-d tensor into a Python `if` forces a
        # device-to-host round trip: 3*N stalls per forward pass, independent of
        # batch size, to skip a kernel that is empty only when EVERY row in the
        # batch is padded at that slot. Padded slots are instead aimed at an extra
        # sink column that is dropped afterwards, so there is no mask, no guard
        # and no host traffic. Destinations are unique within a row (a hand cannot
        # hold the same card twice), so scatter's undefined duplicate-index
        # behaviour is unreachable for the columns we keep; the sink column does
        # take duplicate writes from padded slots, but it is discarded and its
        # gradient is zero.
        sink = torch.full((K, 1), -1e8, device=device)
        wide = torch.cat([logits, sink], dim=1)  # (K, action_size + 1)
        for cid_to_action, scores in (
            (self._map_cid_to_bury_action_index, bury_scores),
            (self._map_cid_to_under_action_index, bury_scores),
            (self._map_cid_to_play_action_index, slot_scores),
        ):
            dest = cid_to_action[cids]  # (K, N), -1 on padded slots
            dest = torch.where(
                dest.ge(0), dest, torch.full_like(dest, self.action_size)
            )
            wide = wide.scatter(1, dest, scores)
        logits = wide[:, : self.action_size]

        # Apply action mask if provided
        if action_mask is not None:
            if action_mask.dim() == 1:
                action_mask = action_mask.unsqueeze(0)
            logits = logits.masked_fill(~action_mask, -1e8)

        return logits

    # ------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------
    def forward(
        self,
        encoder_out: Dict[str, torch.Tensor],
        action_mask: torch.Tensor,
        hand_ids: torch.Tensor,
        card_embedding: nn.Embedding,
    ):
        """Forward pass using encoder output.

        Parameters
        ----------
        encoder_out : dict
            Output from CardReasoningEncoder with 'features' and 'hand_tokens'
        action_mask : Bool Tensor (batch, action_size)
        hand_ids : Tensor (batch, 8)
        card_embedding : nn.Embedding

        Returns
        -------
        probs : Tensor (batch, action_size)
        """
        logits = self._build_logits_from_features(
            actor_features=encoder_out["features"],
            hand_ids=hand_ids,
            card_embedding=card_embedding,
            hand_tokens=encoder_out["hand_tokens"],
            action_mask=action_mask,
            all_tokens=encoder_out.get("all_tokens"),
            all_mask=encoder_out.get("all_mask"),
            pick_context=encoder_out.get("pick_context"),
        )
        probs = F.softmax(logits, dim=-1)
        return probs

    def forward_with_logits(
        self,
        encoder_out: Dict[str, torch.Tensor],
        action_mask: torch.Tensor,
        hand_ids: torch.Tensor,
        card_embedding: nn.Embedding,
    ):
        """Forward pass that also returns pre-softmax logits.

        Returns
        -------
        probs : Tensor
        logits : Tensor
        """
        logits = self._build_logits_from_features(
            actor_features=encoder_out["features"],
            hand_ids=hand_ids,
            card_embedding=card_embedding,
            hand_tokens=encoder_out["hand_tokens"],
            action_mask=action_mask,
            all_tokens=encoder_out.get("all_tokens"),
            all_mask=encoder_out.get("all_mask"),
            pick_context=encoder_out.get("pick_context"),
        )
        probs = F.softmax(logits, dim=-1)
        return probs, logits


class TokenReadActorNetwork(MultiHeadRecurrentActorNetwork):
    """Pointer actor plus a cross-attention readout over ALL post-reasoning
    tokens (the `full-tokenread` architecture rung).

    Hypothesis under test: the per-bag attention pools between the token
    stack and the 256-d trunk (hand→64, trick→64, blind→32, bury→32 dims)
    throw away card-level information before the policy heads see it. Here
    the heads' input is `fuse(actor_adapter(features) ⊕ readout)`, where the
    readout is M learned queries attending over the full 19-token
    post-reasoning set — an unmediated read path from tokens to every head
    (including the pointer's situation-conditioning and the two-tower CALL
    scorer). The encoder — including the memory recurrence (context token →
    GRUCell → 256-d state) — is byte-identical to `full`; only the actor
    grows. Requires an encoder that emits 'all_tokens'/'all_mask'
    (TokenReadEncoder in architectures.encoders).
    """

    def __init__(
        self,
        *args,
        n_readout_queries: int = 4,
        n_readout_heads: int = 4,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        d_model = self._d_model
        # Same construction style as encoder.AttentionPool; created after
        # super().__init__ so, like the pointer/two-tower layers, they keep
        # default (non-orthogonal) init.
        self.readout_n_queries = int(n_readout_queries)
        self.readout_query = nn.Parameter(
            torch.randn(self.readout_n_queries, self._d_token)
        )
        self.readout_mha = nn.MultiheadAttention(
            self._d_token, int(n_readout_heads), batch_first=True
        )
        self.readout_proj = nn.Linear(self.readout_n_queries * self._d_token, d_model)
        self.readout_fuse = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.SiLU(),
        )

    def _adapt_features(
        self,
        actor_features: torch.Tensor,
        all_tokens: torch.Tensor | None = None,
        all_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if all_tokens is None or all_mask is None:
            raise RuntimeError(
                "TokenReadActorNetwork requires encoder outputs 'all_tokens'/"
                "'all_mask' (use a tokenread encoder variant)."
            )
        feat = self.actor_adapter(actor_features)
        B = all_tokens.size(0)
        q = self.readout_query.unsqueeze(0).expand(B, -1, -1)  # (B, M, d_token)
        # Context + memory tokens are always valid, so no all-masked-row guard
        # is needed (cf. encoder.AttentionPool).
        attn_out, _ = self.readout_mha(
            q,
            all_tokens,
            all_tokens,
            key_padding_mask=~all_mask,
            need_weights=False,
        )  # (B, M, d_token)
        readout = self.readout_proj(
            attn_out.reshape(B, self.readout_n_queries * self._d_token)
        )  # (B, d_model)
        return self.readout_fuse(torch.cat([feat, readout], dim=1))


class PerceiverActorNetwork(MultiHeadRecurrentActorNetwork):
    """Actor whose ONLY input is a cross-attention readout over the full
    post-reasoning token set (the `perceiver` architecture rung).

    Unlike TokenReadActorNetwork (additive probe: readout fused WITH the
    pooled trunk features), this actor ignores `actor_features` entirely:
    M learned queries attend over the 19 tokens, the flattened result is
    projected to d_model and passed through the standard actor_adapter
    before the heads. Requires an encoder emitting 'all_tokens'/'all_mask'
    (PerceiverEncoder in architectures.encoders).
    """

    def __init__(
        self,
        *args,
        n_readout_queries: int = 4,
        n_readout_heads: int = 4,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        d_model = self._d_model
        self.readout_n_queries = int(n_readout_queries)
        self.readout_query = nn.Parameter(
            torch.randn(self.readout_n_queries, self._d_token)
        )
        self.readout_mha = nn.MultiheadAttention(
            self._d_token, int(n_readout_heads), batch_first=True
        )
        self.readout_proj = nn.Linear(self.readout_n_queries * self._d_token, d_model)

    def _adapt_features(
        self,
        actor_features: torch.Tensor,
        all_tokens: torch.Tensor | None = None,
        all_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if all_tokens is None or all_mask is None:
            raise RuntimeError(
                "PerceiverActorNetwork requires encoder outputs 'all_tokens'/"
                "'all_mask' (use the perceiver encoder variant)."
            )
        del actor_features  # perceiver heads read tokens only
        B = all_tokens.size(0)
        q = self.readout_query.unsqueeze(0).expand(B, -1, -1)
        attn_out, _ = self.readout_mha(
            q,
            all_tokens,
            all_tokens,
            key_padding_mask=~all_mask,
            need_weights=False,
        )
        readout = self.readout_proj(
            attn_out.reshape(B, self.readout_n_queries * self._d_token)
        )
        return self.actor_adapter(readout)
