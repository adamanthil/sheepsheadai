"""Privileged (oracle) critic: centralized value estimation for PPO training.

Centralized-training / decentralized-execution (CTDE): during training, a
critic that sees ALL hidden information (every hand, the true blind/bury,
the under card, the secret partner's seat) estimates V for the GAE baseline,
removing the hidden-card component of advantage variance. Actors — and the
deployed agent — never see any of this; the oracle exists only inside
`PPOAgent.update()`.

Literature this design follows:
  * Asymmetric actor-critic: train the critic on privileged state while the
    actor acts on observations (Pinto et al. 2017, arXiv:1710.06542).
  * Centralized value functions in multi-agent PPO: MAPPO (Yu et al. 2021,
    arXiv:2103.01955), COMA (Foerster et al. 2018, arXiv:1705.08926); at
    scale, OpenAI Five's value function saw hidden state (Berner et al.
    2019, arXiv:1912.06680) and AlphaStar's saw both players' observations
    (Vinyals et al. 2019, Nature 575). In hidden-information card games
    specifically, Suphx used perfect-information "oracle guiding" for
    Mahjong (Li et al. 2020, arXiv:2003.13590).
  * Conditioning: a critic conditioned on the hidden STATE ALONE is biased
    under partial observability; the sound target is the history-state
    value U(h, s) (Baisero & Amato 2022, arXiv:2105.11674; see also Lyu et
    al. 2023, JAIR 76, on centralized-critic bias/variance trade-offs).
    Hence the oracle input is a strict superset of the actor's observation
    (`Player.get_oracle_state_dict`) and carries the history h — it
    estimates U(h, s), not V(s). Two layouts do that:
    `OracleValueNetwork` is RECURRENT over the same event stream the actor
    sees and has to learn to recall who played what;
    `HistoryOracleValueNetwork` is feed-forward over one token per card
    with its location, which states the history outright
    (Oracle_History_Probe_202610, Sheepshead_2.0_Plan_202611 section 2).
    An architecture names its layout through `ArchitectureSpec.build_oracle`.
  * The baseline itself: GAE (Schulman et al. 2016, arXiv:1506.02438) with
    the oracle's values in place of the limited critic's.

Isolation guarantee: the oracle owns its encoder — zero parameters are
shared with the policy encoder/actor/limited critic — so privileged
gradients cannot shape the actor, and the limited critic + auxiliary heads
train exactly as they do without the oracle (bit-comparable baseline arm).
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List

import numpy as np
import torch
import torch.nn as nn

from sheepshead.agent.encoder import (
    PAD_CARD_ID,
    CardEmbeddingConfig,
    CardReasoningEncoder,
    FailRankEmbedding,
    TransformerCardReasoning,
    fail_suit_of_card,
)
from sheepshead.agent.token_layout import (
    BLIND_TYPE_ID,
    BURY_TYPE_ID,
    CONTEXT_TOKEN,
    HAND_TOKENS,
    HAND_TYPE_ID,
    MEMORY_TOKEN,
    OPPONENT_TYPE_ID,
    ORACLE_TYPE_COUNT,
    TRICK_TYPE_ID,
)
from sheepshead.game import CARD_LOCATION_COUNT, CARD_POINTS, DECK_IDS, LOC_NONE

ORACLE_HEADER_FIELDS = (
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
_ORACLE_HEADER_NORM = (1.0, 1.0, 1.0, 6.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0)
# Card embedding width + the privileged scalars: 5 points_taken_rel (/120)
# and secret_partner_rel (/5), next to the called and under card embeddings.
ORACLE_CONTEXT_SCALARS = len(ORACLE_HEADER_FIELDS) + 5 + 1


def oracle_context_inputs(
    batch: List[Dict[str, Any]],
    card: nn.Module | None,
    device: torch.device | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The oracle context token's MLP input, (B, ORACLE_CONTEXT_SCALARS +
    2 * d_card), and the secret partner's relative seat, (B,) long: the
    header scalars, points taken per relative seat, the secret partner's
    seat, and the called and under card embeddings. Both oracle layouts
    read the same context. With no ``card`` the two embeddings are left
    out, (B, ORACLE_CONTEXT_SCALARS): the suit-symmetric layout marks those
    cards on their own tokens instead."""

    def to_device(x: torch.Tensor) -> torch.Tensor:
        return x.to(device) if device is not None else x

    B = len(batch)
    header_cols = [
        CardReasoningEncoder._stack_scalar(batch, k) for k in ORACLE_HEADER_FIELDS
    ]
    header_scalar = to_device(torch.cat(header_cols, dim=1))
    norm = torch.tensor(
        _ORACLE_HEADER_NORM, dtype=header_scalar.dtype, device=header_scalar.device
    )
    header_scalar = header_scalar / norm

    points_rel = to_device(
        CardReasoningEncoder._stack_uint8(batch, "points_taken_rel", 5).float() / 120.0
    )
    secret_rel_raw = to_device(
        torch.as_tensor([int(s["secret_partner_rel"]) for s in batch], dtype=torch.long)
    )
    secret_scalar = secret_rel_raw.float().view(B, 1) / 5.0
    if card is None:
        return torch.cat([header_scalar, points_rel, secret_scalar], dim=1), (
            secret_rel_raw
        )

    called_ids = to_device(
        torch.as_tensor([int(s["called_card_id"]) for s in batch], dtype=torch.long)
    )
    under_ids = to_device(
        torch.as_tensor([int(s["under_card_id"]) for s in batch], dtype=torch.long)
    )
    context_in = torch.cat(
        [header_scalar, points_rel, secret_scalar, card(called_ids), card(under_ids)],
        dim=1,
    )
    return context_in, secret_rel_raw


class OracleCriticEncoder(CardReasoningEncoder):
    """Token-centric encoder over the full-information observation.

    Reuses the policy encoder's machinery (card embeddings with informed
    init, seat/role embeddings, transformer reasoning, GRU memory,
    `encode_sequences`) and extends the token set with the hidden state.
    Token layout (51 tokens vs the base encoder's 19):

        [context, memory, hand x8, trick x5, blind x2, bury x2, opp x32]

    where the blind/bury slots carry the TRUE cards for every seat and the
    32 opponent-hand tokens carry seat + picker/secret-partner role info.
    The context token additionally sees points_taken, the secret partner's
    relative seat, and the under card. `encode_batch` is an adapted copy of
    the base implementation rather than a hook-based refactor so the policy
    encoder's forward path stays byte-identical.

    Perceiver-style readout (operator decision, 2026-07-06): the base
    encoder's per-bag attention pools and fused feature trunk are DELETED —
    the value network reads the post-reasoning token set through its own
    cross-attention readout, so no information is squeezed through pooled
    bags on its way to the value estimate. Memory follows the `perceiver`
    rung's design: the GRU input is the post-reasoning MEMORY token (the
    transformer's own "what to remember" slot) rather than the context
    token. The 'features' output is set to the recurrent state purely so
    the inherited `encode_sequences` plumbing keeps working; the value
    network ignores it. NOTE: the inherited CardReasoningEncoder
    `param_groups` would reference the deleted pools — never call it here;
    OracleValueNetwork.param_groups is name-filtered and is the only
    grouping used.
    """

    # card_type ids: 0=context, 1=memory, 2=hand, 3=trick, 4=blind, 5=bury
    OPP_TYPE_ID = OPPONENT_TYPE_ID

    def __init__(
        self,
        d_card: int = 16,
        d_token: int = 64,
        d_model: int = 256,
        card_config: CardEmbeddingConfig | None = None,
        n_reasoning_heads: int = 4,
        n_reasoning_layers: int = 4,
    ):
        super().__init__(
            d_card=d_card,
            d_token=d_token,
            d_model=d_model,
            card_config=card_config,
            n_reasoning_heads=n_reasoning_heads,
            n_reasoning_layers=n_reasoning_layers,
        )
        d_card = self.d_card_dim
        d_token = self.d_token_dim

        # Context gains: 5 points_taken_rel (/120), secret_partner_rel (/5),
        # and the under-card embedding alongside the called-card embedding.
        self.context_mlp = nn.Sequential(
            nn.Linear(ORACLE_CONTEXT_SCALARS + 2 * d_card, d_token),
            nn.SiLU(),
        )
        # +1 token type for opponent-hand cards.
        self.card_type = nn.Embedding(ORACLE_TYPE_COUNT, d_token)
        # Opponent-hand tokens: card + seat + role (same shape as trick MLP).
        self.token_mlp_opp = nn.Sequential(
            nn.Linear(d_card + 4 + 4, d_token),
            nn.SiLU(),
        )
        # Perceiver-style: value information reaches the trunk through the
        # OracleValueNetwork readout, not pooled bags — drop the base
        # encoder's pools + fusion (and never build an opponent pool).
        del self.pool_hand
        del self.pool_trick
        del self.pool_blind
        del self.pool_bury
        del self.feature_proj

    def _embed_opp_hands(
        self,
        opp_ids: torch.Tensor,
        picker_rel: torch.Tensor,
        secret_partner_rel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed the 4x8 opponent-hand cards with seat/role conditioning.

        Args:
            opp_ids: (B, 32) card ids, seats rel 2..5 in blocks of 8
            picker_rel / secret_partner_rel: (B,) relative seats (0 = none)
        """
        B = opp_ids.size(0)
        seat_rel = (
            torch.arange(2, 6, device=opp_ids.device, dtype=torch.long)
            .repeat_interleave(8)
            .view(1, 32)
            .expand(B, 32)
        )
        role_ids = (
            seat_rel.eq(picker_rel.view(B, 1)).long() * 1
            + seat_rel.eq(secret_partner_rel.view(B, 1)).long() * 2
        )
        mask = opp_ids.ne(PAD_CARD_ID)
        tok = torch.cat(
            [self.card(opp_ids), self.seat(seat_rel), self.role(role_ids)], dim=-1
        )
        return self.token_mlp_opp(tok), mask

    def encode_batch(
        self,
        batch: List[Dict[str, Any]],
        memory_in: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Adapted copy of CardReasoningEncoder.encode_batch over the
        51-token full-information layout. Returns the same keys."""

        def to_device(x: torch.Tensor) -> torch.Tensor:
            return x.to(device) if device is not None else x

        B = len(batch)
        if memory_in is None:
            memory_in = torch.zeros(
                (B, self.d_model), dtype=torch.float32, device=device
            )
        else:
            memory_in = to_device(memory_in)

        # 1. Context token: base header + privileged scalars + card embs.
        context_in, secret_rel_raw = oracle_context_inputs(batch, self.card, device)
        context_tok = self.context_mlp(context_in)

        # 2. Memory token.
        memory_tok = self.memory_in_proj(memory_in)

        # 3. Actor role (as in the base encoder).
        picker_rel_raw = to_device(
            torch.as_tensor([int(s["picker_rel"]) for s in batch], dtype=torch.long)
        )
        partner_rel_raw = to_device(
            torch.as_tensor([int(s["partner_rel"]) for s in batch], dtype=torch.long)
        )
        actor_role_id = (
            picker_rel_raw.eq(1).long() * 1 + partner_rel_raw.eq(1).long() * 2
        )

        # 4. Card tokens.
        hand_ids = to_device(self._stack_uint8(batch, "hand_ids", 8))
        # blind/bury here come from Player.get_oracle_state_dict (the
        # privileged full-information view: true cards for every seat), not
        # from the legacy picker-memory interface.
        blind_ids = to_device(self._stack_uint8(batch, "blind_ids", 2))
        bury_ids = to_device(self._stack_uint8(batch, "bury_ids", 2))
        trick_card_ids = to_device(self._stack_uint8(batch, "trick_card_ids", 5))
        trick_is_picker = to_device(
            self._stack_uint8(batch, "trick_is_picker", 5)
        ).bool()
        trick_is_partner_known = to_device(
            self._stack_uint8(batch, "trick_is_partner_known", 5)
        ).bool()
        opp_ids = to_device(self._stack_uint8(batch, "opp_hand_ids", 32)).reshape(B, 32)

        hand_tok, hand_mask = self._embed_hand(hand_ids, actor_role_id)
        blind_tok, blind_mask = self._embed_simple_bag(blind_ids)
        bury_tok, bury_mask = self._embed_simple_bag(bury_ids)
        trick_tok, trick_mask = self._embed_trick(
            trick_card_ids, trick_is_picker, trick_is_partner_known
        )
        opp_tok, opp_mask = self._embed_opp_hands(
            opp_ids, picker_rel_raw, secret_rel_raw
        )

        # 5. Concatenate 51 tokens + masks + type embeddings.
        dev = hand_tok.device
        all_tokens = torch.cat(
            [
                context_tok.unsqueeze(1),
                memory_tok.unsqueeze(1),
                hand_tok,
                trick_tok,
                blind_tok,
                bury_tok,
                opp_tok,
            ],
            dim=1,
        )
        ones = torch.ones((B, 1), dtype=torch.bool, device=dev)
        all_mask = torch.cat(
            [ones, ones, hand_mask, trick_mask, blind_mask, bury_mask, opp_mask],
            dim=1,
        )
        type_ids = torch.cat(
            [
                torch.zeros((B, 1), dtype=torch.long, device=dev),
                torch.ones((B, 1), dtype=torch.long, device=dev),
                torch.full((B, 8), HAND_TYPE_ID, dtype=torch.long, device=dev),
                torch.full((B, 5), TRICK_TYPE_ID, dtype=torch.long, device=dev),
                torch.full((B, 2), BLIND_TYPE_ID, dtype=torch.long, device=dev),
                torch.full((B, 2), BURY_TYPE_ID, dtype=torch.long, device=dev),
                torch.full((B, 32), self.OPP_TYPE_ID, dtype=torch.long, device=dev),
            ],
            dim=1,
        )
        all_tokens = all_tokens + self.card_type(type_ids)

        # 6. Reason, update memory from the post-reasoning MEMORY token,
        # and hand the full token set to the value network's readout.
        all_tokens = self.card_reasoner(all_tokens, all_mask)
        memory_out = self.memory_gru(all_tokens[:, MEMORY_TOKEN, :], memory_in)
        return {
            "features": memory_out,
            "hand_tokens": all_tokens[:, HAND_TOKENS, :],
            "context_token": all_tokens[:, CONTEXT_TOKEN, :],
            "memory_out": memory_out,
            "all_tokens": all_tokens,
            "all_mask": all_mask,
        }


class HistoryOracleEncoder(nn.Module):
    """Feed-forward full-information encoder: the context token plus one
    token per deck card, 33 in all (Sheepshead_2.0_Plan_202611 section 2).

    Each card token is ``MLP(card, location, seat, role, trick, order,
    under)`` read off ``card_locations`` (``Player.get_card_locations``):
    where the card is, who holds or played it, that seat's picker and
    secret-partner bits, and for a played card its trick and its position
    from the leader. Every card appears exactly once, so the hidden state
    and the whole public history are in the tokens and nothing has to be
    recalled: there is no memory token and no recurrence. The context token
    is the recurrent oracle's (``oracle_context_inputs``), and so is the
    transformer.

    ``suit_symmetric`` (Sheepshead_3.0_Plan_202612 section 13.5): the
    oracle supplies PPO's baseline and scores search's positions, so a suit
    preference here would be taught back to a symmetric policy. The fail
    suits share their ranks' embedding rows (``FailRankEmbedding``), each
    card token's group for the attention bias is its own fail suit (the
    under's real card included), and the called card is marked by a flag
    on its own token instead of by its embedding in the context, which
    would have lost its suit; the under has its flag already.
    """

    N_CARDS = len(DECK_IDS)
    TOKEN_COUNT = 1 + N_CARDS
    # Built only with suit_symmetric.
    called_emb: nn.Embedding
    _token_groups: torch.Tensor

    def __init__(
        self,
        d_card: int = 16,
        d_token: int = 64,
        card_config: CardEmbeddingConfig | None = None,
        n_reasoning_heads: int = 4,
        n_reasoning_layers: int = 4,
        suit_symmetric: bool = False,
    ):
        super().__init__()
        if card_config is not None:
            d_card = card_config.d_card
        self.d_card_dim = int(d_card)
        self.d_token_dim = int(d_token)
        self.suit_symmetric = bool(suit_symmetric)

        self.card: nn.Embedding | FailRankEmbedding
        if self.suit_symmetric:
            self.card = FailRankEmbedding(d_card, card_config)
        else:
            self.card = nn.Embedding(34, d_card, padding_idx=PAD_CARD_ID)
        if card_config and card_config.use_informed_init and not self.suit_symmetric:
            with torch.no_grad():
                self.card.weight.data.copy_(
                    CardReasoningEncoder._build_informed_card_init(
                        d_card=d_card, max_points=card_config.max_points
                    )
                )
        self.seat = nn.Embedding(6, 4)  # 0 = no seat (blind), 1-5 relative
        self.role = nn.Embedding(4, 4)  # 0=none, 1=picker, 2=partner, 3=both
        self.loc_emb = nn.Embedding(CARD_LOCATION_COUNT, 8)
        self.trick_emb = nn.Embedding(7, 4)  # 0 = not played, 1-6 = trick
        self.order_emb = nn.Embedding(6, 4)  # 0 = not played, 1-5 = led..last
        self.under_emb = nn.Embedding(2, 4)
        context_cards = 0 if self.suit_symmetric else 2 * d_card
        self.context_mlp = nn.Sequential(
            nn.Linear(ORACLE_CONTEXT_SCALARS + context_cards, d_token),
            nn.SiLU(),
        )
        called_width = 4 if self.suit_symmetric else 0
        self.token_mlp_card = nn.Sequential(
            nn.Linear(d_card + 8 + 4 + 4 + 4 + 4 + 4 + called_width, d_token),
            nn.SiLU(),
        )
        self.card_reasoner = TransformerCardReasoning(
            d_token=d_token,
            n_heads=n_reasoning_heads,
            n_layers=n_reasoning_layers,
            group_bias=self.suit_symmetric,
        )
        if self.suit_symmetric:
            self.called_emb = nn.Embedding(2, 4)
            # The context token, then the cards by id.
            groups = torch.cat([torch.tensor([-1]), fail_suit_of_card()[1:33]])
            self.register_buffer("_token_groups", groups, persistent=False)

    def encode_rows(
        self, rows: List[Dict[str, Any]], device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(tokens (R, 33, d_token), mask (R, 33)) after reasoning, one row
        per oracle observation."""
        table = torch.as_tensor(
            np.stack([row["card_locations"] for row in rows]), dtype=torch.long
        )
        if device is not None:
            table = table.to(device)
        dev = table.device
        R = table.size(0)
        loc, seat, trick, order, under = table.unbind(-1)

        context_in, secret_rel = oracle_context_inputs(
            rows, None if self.suit_symmetric else self.card, device
        )
        picker_rel = torch.as_tensor(
            [int(row["picker_rel"]) for row in rows], dtype=torch.long, device=dev
        )
        seated = seat.ne(0)
        role = (seated & seat.eq(picker_rel.view(R, 1))).long() + (
            seated & seat.eq(secret_rel.view(R, 1))
        ).long() * 2
        card_ids = (
            torch.arange(1, self.N_CARDS + 1, device=dev)
            .view(1, self.N_CARDS)
            .expand(R, -1)
        )
        parts = [
            self.card(card_ids),
            self.loc_emb(loc),
            self.seat(seat),
            self.role(role),
            self.trick_emb(trick),
            self.order_emb(order),
            self.under_emb(under),
        ]
        if self.suit_symmetric:
            called = torch.as_tensor(
                [int(row["called_card_id"]) for row in rows], device=dev
            )
            parts.append(self.called_emb(card_ids.eq(called.view(R, 1)).long()))
        card_tok = self.token_mlp_card(torch.cat(parts, dim=-1))
        tokens = torch.cat([self.context_mlp(context_in).unsqueeze(1), card_tok], dim=1)
        mask = torch.cat(
            [torch.ones((R, 1), dtype=torch.bool, device=dev), loc.ne(LOC_NONE)],
            dim=1,
        )
        if not self.suit_symmetric:
            return self.card_reasoner(tokens, mask), mask
        groups = self._token_groups.view(1, -1).expand(R, -1)
        return self.card_reasoner(tokens, mask, groups), mask


# Card id -> point value (id 0 = pad -> 0), for bury points in aux labels.
_ID_POINTS = np.zeros(max(DECK_IDS.values()) + 1)
for _card, _cid in DECK_IDS.items():
    _ID_POINTS[_cid] = CARD_POINTS.get(_card, 0)


def team_aux_labels(
    sequences: OracleSequences,
    B: int,
    T: int,
    device: torch.device,
) -> tuple:
    """Exact deterministic aux targets from full-info oracle observations.

    Returns (member (B,T,5), team (B,T,2), team_mask (B,T)): per-relative-
    seat picker-team membership (multi-label; alone / JD-self-partner /
    pre-call collapse to picker-only) and picker/defender team
    points-so-far in /120 units, the picker team including the bury as it
    stands at the timestamp. team_mask is False on leaster and pre-pick
    rows, where no team partition exists (leaster "teams" are singletons
    whose points equal the explicit points_taken_rel input), and on empty
    (``None``) rows.
    """
    member = torch.zeros((B, T, 5), device=device)
    team = torch.zeros((B, T, 2), device=device)
    team_mask = torch.zeros((B, T), dtype=torch.bool, device=device)
    for b, seq in enumerate(sequences):
        for t, ob in enumerate(seq):
            if ob is None:  # an observation event of a frameless oracle
                continue
            sp = int(ob["secret_partner_rel"])
            pk = int(ob["picker_rel"])
            if pk > 0 and not bool(ob["is_leaster"]):
                member[b, t, pk - 1] = 1.0
                if sp > 0:
                    member[b, t, sp - 1] = 1.0
                pts = np.asarray(ob["points_taken_rel"], dtype=np.float64)
                tp_tricks = float(pts[pk - 1])
                if sp > 0 and sp != pk:
                    tp_tricks += float(pts[sp - 1])
                bury_pts = float(_ID_POINTS[np.asarray(ob["bury_ids"]).ravel()].sum())
                team[b, t, 0] = (tp_tricks + bury_pts) / 120.0
                team[b, t, 1] = (float(pts.sum()) - tp_tricks) / 120.0
                team_mask[b, t] = True
    return member, team, team_mask


AUX_HEAD_PREFIXES = ("team_membership.", "team_points.")
# B event streams of oracle observations; an entry is an observation dict,
# or None where a frameless layout was given nothing to read.
OracleSequences = List[List[Any]]


def load_oracle_state(network: nn.Module, state_dict: Dict[str, Any]) -> tuple:
    """Load an oracle ``state_dict`` into ``network``; returns (missing,
    unexpected) key lists, both confined to the aux heads.

    A headed network may warm-start from a headless checkpoint (its heads
    stay at their fresh init) and a headless one may read a headed
    checkpoint (the heads are dropped). Any other difference means the
    checkpoint holds another layout — a recurrent oracle's weights for a
    history network, say — and a non-strict load would leave most of the
    network at random init without a word, so it raises before anything is
    copied."""
    own = set(network.state_dict())
    given = set(state_dict)
    missing = sorted(own - given)
    unexpected = sorted(given - own)
    bad_missing = [k for k in missing if not k.startswith(AUX_HEAD_PREFIXES)]
    bad_unexpected = [k for k in unexpected if not k.startswith(AUX_HEAD_PREFIXES)]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"oracle checkpoint does not fit {type(network).__name__}: "
            f"missing={bad_missing[:8]} unexpected={bad_unexpected[:8]} "
            f"({len(bad_missing)} missing, {len(bad_unexpected)} unexpected "
            "outside the aux heads)"
        )
    network.load_state_dict(state_dict, strict=False)
    return missing, unexpected


class OracleValueBase(nn.Module):
    """The value network over an oracle encoder's post-reasoning tokens:
    cross-attention readout (M learned queries over every token, mirroring
    the perceiver-family critic readouts), value trunk, value head and
    the two optional deterministic aux heads. Own encoder, own trunk, no parameter sharing
    with the policy stack. Trained only at update time on lambda-returns;
    used only to supply the GAE baseline (see module docstring).

    Subclasses supply the encoder and ``forward_sequences_full``.
    ``uses_event_frames`` says whether the network reads the post-trick
    observation frames between a seat's decisions (the recurrent layout
    advances its memory on them) or only the decision rows; collection
    stores ``None`` for frames nothing reads.
    """

    uses_event_frames: ClassVar[bool]
    # Each layout's encoder has its own surface; subclasses narrow this.
    encoder: Any

    def __init__(
        self,
        encoder: nn.Module,
        d_token: int,
        d_model: int = 256,
        n_readout_queries: int = 4,
        n_readout_heads: int = 4,
        use_aux_heads: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self._d_token = d_token
        self._d_model = int(d_model)
        self.readout_n_queries = int(n_readout_queries)
        self.readout_query = nn.Parameter(torch.randn(self.readout_n_queries, d_token))
        self.readout_mha = nn.MultiheadAttention(
            d_token, int(n_readout_heads), batch_first=True
        )
        self.readout_proj = nn.Linear(self.readout_n_queries * d_token, d_model)
        act = nn.SiLU
        # Same shape as RecurrentCriticNetwork.value_trunk.
        self.value_trunk = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            act(),
            nn.Linear(d_model, d_model),
            act(),
        )
        self.value_head = nn.Linear(d_model, 1)
        # Deterministic auxiliary heads at the trunk output (operator
        # decision 2026-07-24 after the offline shared_aux study): per-seat
        # picker-team membership (5, multi-label) and picker/defender team
        # points-so-far (/120, bury included for the picker team). Optional
        # so historical no-head checkpoints stay loadable; heads shape the
        # oracle's own representation only — the isolation guarantee above
        # is untouched.
        self.has_aux_heads = bool(use_aux_heads)
        if self.has_aux_heads:
            self.team_membership = nn.Linear(d_model, 5)
            self.team_points = nn.Linear(d_model, 2)
        # Orthogonal init for the dense stack (critic convention); the MHA
        # keeps torch defaults (encoder AttentionPool convention).
        for mod in (self.readout_proj, self.value_trunk, self.value_head):
            mod.apply(self._init_weights)
        if self.has_aux_heads:
            self.team_membership.apply(self._init_weights)
            self.team_points.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=1.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def _readout(self, all_tokens: torch.Tensor, all_mask: torch.Tensor):
        B = all_tokens.size(0)
        q = self.readout_query.unsqueeze(0).expand(B, -1, -1)
        attn_out, _ = self.readout_mha(
            q,
            all_tokens,
            all_tokens,
            key_padding_mask=~all_mask,
            need_weights=False,
        )
        return self.readout_proj(
            attn_out.reshape(B, self.readout_n_queries * self._d_token)
        )

    def forward_sequences(
        self,
        sequences: OracleSequences,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Values of shape (B, T) for B sequences of oracle observations,
        each one seat's event stream of one deal."""
        return self.forward_sequences_full(sequences, device=device)[0]

    def forward_sequences_full(
        self,
        sequences: OracleSequences,
        device: torch.device | None = None,
    ) -> tuple:
        """forward_sequences plus the trunk-output features (B, T, d_model)
        the auxiliary heads read."""
        raise NotImplementedError

    def aux_losses(
        self,
        trunk_bt: torch.Tensor,
        sequences: OracleSequences,
        row_mask_bt: torch.Tensor,
    ) -> tuple:
        """(membership BCE, team-points smooth-L1) on ``row_mask_bt`` rows
        further restricted to rows where a team partition exists (leaster
        and pre-pick masked). Zero-tensors when nothing qualifies."""
        member, team, team_mask = team_aux_labels(
            sequences, trunk_bt.size(0), trunk_bt.size(1), trunk_bt.device
        )
        tm = row_mask_bt & team_mask
        zero = trunk_bt.new_zeros(())
        if not bool(tm.any()):
            return zero, zero
        membership_loss = nn.functional.binary_cross_entropy_with_logits(
            self.team_membership(trunk_bt)[tm], member[tm]
        )
        points_loss = nn.functional.smooth_l1_loss(
            self.team_points(trunk_bt)[tm], team[tm]
        )
        return membership_loss, points_loss

    def param_groups(self, base_lr: float, card_lr_scale: float = 0.2):
        """Card embeddings at scaled LR, everything else at base LR.

        Name-filtered (unlike CardReasoningEncoder.param_groups, which
        enumerates submodules and would silently drop the oracle's extra
        modules)."""
        card_params = list(self.encoder.card.parameters())
        card_ids = {id(p) for p in card_params}
        rest = [p for p in self.parameters() if id(p) not in card_ids]
        return [
            {"params": card_params, "lr": base_lr * card_lr_scale},
            {"params": rest, "lr": base_lr},
        ]


class OracleValueNetwork(OracleValueBase):
    """Recurrent U(h, s): the 51-token ``OracleCriticEncoder`` over each
    seat's event stream, fresh zero memory per sequence (the same protocol
    as the limited critic's training forward). The 32 opponent-hand tokens
    reach the value trunk unsqueezed through the readout."""

    uses_event_frames = True
    encoder: OracleCriticEncoder

    def __init__(
        self,
        d_model: int = 256,
        n_readout_queries: int = 4,
        n_readout_heads: int = 4,
        use_aux_heads: bool = False,
    ):
        encoder = OracleCriticEncoder(
            card_config=CardEmbeddingConfig(), d_model=d_model
        )
        super().__init__(
            encoder,
            encoder.d_token_dim,
            d_model=d_model,
            n_readout_queries=n_readout_queries,
            n_readout_heads=n_readout_heads,
            use_aux_heads=use_aux_heads,
        )

    def forward_sequences_full(
        self,
        sequences: OracleSequences,
        device: torch.device | None = None,
    ) -> tuple:
        out = self.encoder.encode_sequences(sequences, memory_in=None, device=device)
        at = out["all_tokens"]  # (B, T, 51, d_token)
        am = out["all_mask"]  # (B, T, 51)
        B, T, N, d = at.shape
        r = self._readout(at.reshape(B * T, N, d), am.reshape(B * T, N))
        trunk = self.value_trunk(r)
        return self.value_head(trunk).view(B, T), trunk.view(B, T, -1)


class HistoryOracleValueNetwork(OracleValueBase):
    """Feed-forward U(h, s): ``HistoryOracleEncoder`` on each decision row
    alone. The card-location tokens carry the public history, so the value
    of a row does not depend on the rows before it and the post-trick
    frames are not read (``None`` entries are skipped; their outputs are
    zero)."""

    uses_event_frames = False
    encoder: HistoryOracleEncoder
    SUIT_SYMMETRIC: ClassVar[bool] = False

    def __init__(
        self,
        d_model: int = 256,
        n_readout_queries: int = 4,
        n_readout_heads: int = 4,
        use_aux_heads: bool = False,
    ):
        encoder = HistoryOracleEncoder(
            card_config=CardEmbeddingConfig(), suit_symmetric=self.SUIT_SYMMETRIC
        )
        super().__init__(
            encoder,
            encoder.d_token_dim,
            d_model=d_model,
            n_readout_queries=n_readout_queries,
            n_readout_heads=n_readout_heads,
            use_aux_heads=use_aux_heads,
        )

    def forward_sequences_full(
        self,
        sequences: OracleSequences,
        device: torch.device | None = None,
    ) -> tuple:
        rows, seq_idx, step_idx = [], [], []
        for b, seq in enumerate(sequences):
            for t, ob in enumerate(seq):
                if ob is not None:
                    rows.append(ob)
                    seq_idx.append(b)
                    step_idx.append(t)
        B = len(sequences)
        T = max((len(seq) for seq in sequences), default=0)
        param = self.value_head.weight
        values = param.new_zeros((B, T))
        trunk = param.new_zeros((B, T, self._d_model))
        if not rows:
            return values, trunk
        tokens, mask = self.encoder.encode_rows(rows, device=device)
        row_trunk = self.value_trunk(self._readout(tokens, mask))
        where = (
            torch.as_tensor(seq_idx, device=row_trunk.device),
            torch.as_tensor(step_idx, device=row_trunk.device),
        )
        values = values.to(row_trunk.device).index_put(
            where, self.value_head(row_trunk).view(-1)
        )
        trunk = trunk.to(row_trunk.device).index_put(where, row_trunk)
        return values, trunk


class SuitSymmetricOracleValueNetwork(HistoryOracleValueNetwork):
    """The history oracle that cannot tell the fail suits apart by name
    (``HistoryOracleEncoder``'s ``suit_symmetric``), for perceiver-recall-v3.
    It needs no suit tokens: it has no memory, and every card is a token."""

    SUIT_SYMMETRIC = True


# What ``ArchitectureSpec.build_oracle`` holds: an oracle network class,
# called with ``use_aux_heads`` and read for ``uses_event_frames`` without
# building it.
OracleClass = type[OracleValueNetwork] | type[HistoryOracleValueNetwork]
