"""Critic network classes shared by the architecture registry's factories."""

from typing import Dict

import torch
import torch.nn as nn

from sheepshead.agent.architectures.pick_seat import PickSeatResidual
from sheepshead.game import DECK_IDS, TRUMP


class RecurrentCriticNetwork(nn.Module):
    """Critic head using encoder features directly."""

    # Reached only through nn.Module.__getattr__, which declares Tensor | Module.
    trump_card_ids: torch.Tensor

    def __init__(
        self,
        d_card: int | None = None,
        use_aux_heads: bool = True,
        d_model: int = 256,
        pick_seat_residual: bool = False,
    ):
        super().__init__()
        self.has_aux_heads = bool(use_aux_heads)
        if d_card is None and self.has_aux_heads:
            raise ValueError(
                "RecurrentCriticNetwork requires card embedding dimension (d_card)."
            )
        # Past the guard the width is known wherever it is used: only the aux
        # heads read it, and they are exactly the case that cannot be None.
        d_card = 0 if d_card is None else int(d_card)
        d_model = int(d_model)

        act = nn.SiLU
        if self.has_aux_heads:
            # Adapter feeding the auxiliary heads (win/return/points/trump). Kept
            # shallow and shared so the aux tasks continue to shape the encoder.
            self.critic_adapter = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                act(),
            )
        # Dedicated, deep value trunk. Decoupled from the aux adapter so the
        # value head has capacity to fit the spread of returns instead of
        # regressing to the mean (addresses measured under-dispersion).
        self.value_trunk = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            act(),
            nn.Linear(d_model, d_model),
            act(),
        )
        self.value_head = nn.Linear(d_model, 1)
        if self.has_aux_heads:
            # Auxiliary heads
            self.win_head = nn.Linear(d_model, 1)
            self.return_head = nn.Linear(d_model, 1)
            self.secret_partner_head = nn.Linear(d_model, 1)
            # Per-player point prediction head (relative seating order, length-5 vector)
            self.points_head = nn.Linear(d_model, 5)

            # Trump-tracking auxiliaries:
            #  - seen_trump_mask: multi-label (len(TRUMP)) logits, 1 = seen/known
            #  - unseen_trump_higher_than_hand: binary logit, 1 = exists unseen trump higher than best trump in hand
            self.trump_aux = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 128),
                nn.SiLU(),
            )
            # Seen-mask head uses the shared card embedding table:
            #   q = Wq(trump_aux(feat))  (B, d_key)
            #   k_i = Wk(card_embedding[trump_i])  (14, d_key)
            #   logit_i = q · k_i
            self.seen_trump_key_dim = 64
            self.seen_trump_query = nn.Linear(128, self.seen_trump_key_dim)
            self.seen_trump_key = nn.Linear(d_card, self.seen_trump_key_dim, bias=False)
            # Per-trump key offsets for better separation of trump cards with very similar embeddings.
            self.seen_trump_key_delta = nn.Parameter(
                torch.zeros(len(TRUMP), self.seen_trump_key_dim)
            )
            self.register_buffer(
                "trump_card_ids",
                torch.tensor([DECK_IDS[c] for c in TRUMP], dtype=torch.long),
                persistent=False,
            )
            self.unseen_trump_higher_than_hand_head = nn.Linear(128, 1)

        self.apply(self._init_weights)
        self.pick_seat_residual = (
            PickSeatResidual(d_model) if pick_seat_residual else None
        )
        self.pick_seat_win_residual = (
            PickSeatResidual(d_model) if pick_seat_residual else None
        )
        self.pick_seat_return_residual = (
            PickSeatResidual(d_model) if pick_seat_residual else None
        )

    def _require_aux(self, what: str):
        if not self.has_aux_heads:
            raise RuntimeError(
                f"{what} requires auxiliary heads, but this critic was built "
                "without them (use_aux_heads=False)."
            )

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=1.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def forward(self, encoder_out: Dict[str, torch.Tensor]):
        """Forward pass using encoder output.

        Parameters
        ----------
        encoder_out : dict
            Output from CardReasoningEncoder with 'features'

        Returns
        -------
        value : Tensor (batch, 1)
        """
        feat = self.value_trunk(encoder_out["features"])
        value = self.value_head(feat)
        if self.pick_seat_residual is not None:
            value = value + self.pick_seat_residual(
                feat, encoder_out["pick_context"]
            ).unsqueeze(-1)
        return value

    def sequence_values(self, encoder_out_seq: Dict[str, torch.Tensor]):
        """Values over an encoded sequence batch, (B, T). Overridable seam."""
        value_feat_bt = self.value_trunk(encoder_out_seq["features"])
        values_bt = self.value_head(value_feat_bt).squeeze(-1)
        if self.pick_seat_residual is not None:
            values_bt = values_bt + self.pick_seat_residual(
                value_feat_bt, encoder_out_seq["pick_context"]
            )
        return values_bt

    def aux_sequence_features(self, encoder_out_seq: Dict[str, torch.Tensor]):
        """Adapter features for the aux heads over a sequence batch,
        (B, T, d_model). Overridable seam."""
        return self.critic_adapter(encoder_out_seq["features"])

    def _aux_features_single(self, encoder_out: Dict[str, torch.Tensor]):
        """Single-step adapter features for aux_predictions. Same seam as
        aux_sequence_features, batch-of-one shape."""
        return self.critic_adapter(encoder_out["features"])

    def win_logits(
        self, aux_feat: torch.Tensor, encoder_out: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Win logits, shape ``aux_feat.shape[:-1]``, with the seat residual
        at pick decisions on architectures that have one."""
        logits = self.win_head(aux_feat).squeeze(-1)
        if self.pick_seat_win_residual is None:
            return logits
        return logits + self.pick_seat_win_residual(
            aux_feat, encoder_out["pick_context"]
        )

    def expected_returns(
        self, aux_feat: torch.Tensor, encoder_out: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Expected final returns, shape ``aux_feat.shape[:-1]``, with the
        seat residual at pick decisions on architectures that have one."""
        returns = self.return_head(aux_feat).squeeze(-1)
        if self.pick_seat_return_residual is None:
            return returns
        return returns + self.pick_seat_return_residual(
            aux_feat, encoder_out["pick_context"]
        )

    def aux_predictions(self, encoder_out: Dict[str, torch.Tensor]):
        """Return auxiliary predictions as scalars and per-seat point estimates.

        Parameters
        ----------
        encoder_out : dict
            Output from CardReasoningEncoder with 'features'

        Returns
        -------
        win_prob : float
            Sigmoid of win logits
        expected_final_return : float
            Linear head output for expected final return
        secret_partner_prob : float
            Sigmoid of secret partner logits
        points_vector : list[float] | None
            Per-seat point predictions (0–120) in relative seat order.
        """
        self._require_aux("aux_predictions")
        with torch.no_grad():
            aux_feat = self._aux_features_single(encoder_out)
            win_logit = self.win_logits(aux_feat, encoder_out)
            expected_return = self.expected_returns(aux_feat, encoder_out)
            secret_logit = self.secret_partner_head(aux_feat).squeeze(-1)
            points_pred = torch.clamp(self.points_head(aux_feat), min=0.0, max=120)
        win_prob_t = torch.sigmoid(win_logit)
        win_prob = float(win_prob_t.item())
        expected_final = float(expected_return.item())
        secret_prob = float(torch.sigmoid(secret_logit).item())
        points_vector = [float(v) for v in points_pred[0].tolist()]
        return win_prob, expected_final, secret_prob, points_vector

    def seen_trump_mask_logits(
        self, feat: torch.Tensor, card_embedding: nn.Embedding
    ) -> torch.Tensor:
        """Return logits for a length-len(TRUMP) seen/known mask using card embeddings."""
        self._require_aux("seen_trump_mask_logits")
        h = self.trump_aux(feat)
        q = self.seen_trump_query(h)  # (..., d_key)
        flat_q = q.reshape(-1, q.size(-1))
        trump_ids = self.trump_card_ids.to(card_embedding.weight.device)
        table = card_embedding.weight.index_select(0, trump_ids)  # (14, d_card)
        k = self.seen_trump_key(table)  # (14, d_key)
        k = k + self.seen_trump_key_delta
        logits = torch.matmul(flat_q, k.t())  # (N, 14)
        return logits.view(*q.shape[:-1], len(TRUMP))

    def aux_probe(
        self, encoder_out: Dict[str, torch.Tensor], card_embedding: nn.Embedding
    ) -> Dict[str, torch.Tensor]:
        """Single-step reads of the four DETERMINISTIC aux heads from a
        batch-of-one encoder output — the same adapter-feature seam and heads
        the training loss uses (PPOAgent.forward_sequences) — for the greedy
        probe's memory columns: ``seen_trump`` (len(TRUMP),) seen/known
        probabilities, ``unseen_higher`` () the probability that an unseen
        trump beats the hand's best, ``secret`` () the probability of being
        the secret partner, ``points`` (5,) known points per relative seat.
        Win and return are outcome predictions and are not read here."""
        self._require_aux("aux_probe")
        with torch.no_grad():
            feat = self._aux_features_single(encoder_out)
            seen = torch.sigmoid(self.seen_trump_mask_logits(feat, card_embedding))
            unseen = torch.sigmoid(self.unseen_trump_higher_than_hand_logits(feat))
            secret = torch.sigmoid(self.secret_partner_head(feat))
            points = self.points_head(feat)
        return {
            "seen_trump": seen.reshape(-1),
            "unseen_higher": unseen.reshape(-1)[0],
            "secret": secret.reshape(-1)[0],
            "points": points.reshape(-1),
        }

    def unseen_trump_higher_than_hand_logits(self, feat: torch.Tensor) -> torch.Tensor:
        """Return logits for 'exists unseen trump higher than best trump in hand'."""
        self._require_aux("unseen_trump_higher_than_hand_logits")
        h = self.trump_aux(feat)
        return self.unseen_trump_higher_than_hand_head(h).squeeze(-1)
