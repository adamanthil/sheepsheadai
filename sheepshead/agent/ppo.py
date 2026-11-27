import time
from typing import Any, List, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from sheepshead.agent.architectures.registry import get_spec
from sheepshead.agent.observation import LegacyObservation
from sheepshead.agent.oracle import load_oracle_state
from sheepshead.game import (
    ACTION_IDS,
    BURY_ACTIONS,
    CALL_ACTIONS,
    DECK_IDS,
    PLAY_ACTIONS,
    TRUMP,
    UNDER_ACTIONS,
    UNDER_TOKEN,
)
from sheepshead.rewards import RETURN_SCALE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Manual scaling constants for critic heads
POINTS_SCALE = 10.0  # Bring 0–120 point regression into ~0–12 range


class MinibatchTensors(NamedTuple):
    """Return type of PPOAgent._build_minibatch_tensors: per-segment,
    batch-time-major (B, T, ...) tensors for one minibatch."""

    states_seqs: List[list]
    masks_bt: torch.Tensor
    is_action_bt: torch.Tensor
    actions_bt: torch.Tensor
    old_log_probs_bt: torch.Tensor
    old_value_bt: torch.Tensor
    returns_bt: torch.Tensor
    advantages_bt: torch.Tensor
    win_bt: torch.Tensor
    final_returns_bt: torch.Tensor
    secret_bt: torch.Tensor
    points_bt: torch.Tensor
    seen_trump_mask_bt: torch.Tensor
    unseen_trump_higher_than_hand_bt: torch.Tensor
    has_search_bt: torch.Tensor
    search_target_bt: torch.Tensor


class ForwardOutputs(NamedTuple):
    """Return type of PPOAgent._forward_vectorized: per-segment (B, T, ...)
    actor/critic/aux-head outputs for one minibatch."""

    logits_bt: torch.Tensor
    values_bt: torch.Tensor
    win_logits_bt: torch.Tensor
    returns_pred_bt: torch.Tensor
    secret_logits_bt: torch.Tensor
    points_pred_bt: torch.Tensor
    seen_trump_mask_logits_bt: torch.Tensor
    unseen_trump_higher_than_hand_logits_bt: torch.Tensor


class FlattenedActionSteps(NamedTuple):
    """Return type of PPOAgent._flatten_action_steps: the (B, T, ...)
    minibatch/forward-pass tensors flattened down to just the action rows."""

    logits_flat: torch.Tensor
    values_flat: torch.Tensor
    actions_flat: torch.Tensor
    old_log_probs_flat: torch.Tensor
    old_value_flat: torch.Tensor
    returns_flat: torch.Tensor
    advantages_flat: torch.Tensor
    win_logits_flat: torch.Tensor
    returns_pred_flat: torch.Tensor
    win_labels_flat: torch.Tensor
    final_returns_labels_flat: torch.Tensor
    secret_logits_flat: torch.Tensor
    secret_labels_flat: torch.Tensor
    seen_trump_mask_logits_flat: torch.Tensor
    seen_trump_mask_labels_flat: torch.Tensor
    unseen_trump_higher_than_hand_logits_flat: torch.Tensor
    unseen_trump_higher_than_hand_labels_flat: torch.Tensor
    has_search_flat: torch.Tensor
    search_target_flat: torch.Tensor


class UpdateTargets(NamedTuple):
    """Return type of PPOAgent._compute_update_targets: the pre-loop
    diagnostics needed by the epoch loop and the final stats dict.
    Advantages/returns themselves are written back into self.events."""

    oracle_active: bool
    oracle_stats: dict | None
    advantage_stats: dict
    value_target_stats: dict


# Soft-band threshold for the normalized-entropy telemetry: a node with
# H/ln(n_legal) above this is counted as genuinely mixed. The per-head
# soft-band FRACTION tracks whether the decision-boundary band is alive —
# per-head mean H_norm hides it in a tail (backfill 2026-07-28: pick median
# ~0.0001, mean ~0.05, all mass in the softest decile). Shared by the live
# update telemetry and research/entropy_probe.py.
SOFTBAND_HNORM = 0.3

# Original loss coefficients of the four DETERMINISTIC aux heads, the
# reference that DETERMINISTIC_AUX_SCALE multiplies (PPOAgent.__init__).
DETERMINISTIC_AUX_BASE_COEFFS = {
    "secret_loss_coeff": 0.1,
    "points_loss_coeff": 0.2,
    "seen_trump_mask_loss_coeff": 0.2,
    "unseen_trump_higher_than_hand_loss_coeff": 0.1,
}
DETERMINISTIC_AUX_SCALE = 2.5


class _UpdateEpochAccumulator:
    """Mutable scalar accumulator for PPOAgent._run_update_epochs /
    _update_minibatch: gathered across the epoch/minibatch loop and
    consumed by PPOAgent._collect_update_stats."""

    def __init__(self):
        self.forward_time = 0.0
        self.backward_time = 0.0
        self.step_time = 0.0
        self.optimizer_steps = 0
        self.early_stop_triggered = False
        self.last_approx_kl = 0.0
        self.build_s = 0.0

        # Instrumentation accumulators
        self.ent_pick_sum = 0.0
        self.ent_partner_sum = 0.0
        self.ent_bury_sum = 0.0
        self.ent_play_sum = 0.0
        self.ent_batches = 0
        # Normalized-entropy telemetry (theta_old): per-node H/ln(n_legal)
        # summed per head, over first-epoch rows with >=2 legal actions.
        self.ent_norm_sums = {"pick": 0.0, "partner": 0.0, "bury": 0.0, "play": 0.0}
        self.ent_norm_rows = {"pick": 0, "partner": 0, "bury": 0, "play": 0}
        # ...and the soft-band row counts (H_norm > SOFTBAND_HNORM): the mean
        # hides boundary structure in a tail (pick median ~0.0001 vs mean
        # ~0.05), so the fraction of genuinely-mixed nodes is the collapse
        # canary for the decision-boundary band.
        self.ent_soft_rows = {"pick": 0, "partner": 0, "bury": 0, "play": 0}
        self.value_loss_sum = 0.0
        self.value_loss_count = 0
        self.oracle_loss_sum = 0.0
        self.oracle_loss_count = 0
        self.pick_adv_sum = 0.0
        self.pick_adv_count = 0
        self.pass_adv_sum = 0.0
        self.pass_adv_count = 0
        self.win_loss_sum = 0.0
        self.win_loss_count = 0
        self.return_loss_sum = 0.0
        self.return_loss_count = 0
        self.seen_trump_mask_loss_sum = 0.0
        self.seen_trump_mask_loss_count = 0
        self.unseen_trump_higher_than_hand_loss_sum = 0.0
        self.unseen_trump_higher_than_hand_loss_count = 0
        self.points_loss_sum = 0.0
        self.points_loss_count = 0
        self.secret_loss_sum = 0.0
        self.secret_loss_count = 0


class PrivilegedCritic(NamedTuple):
    """One privileged critic as the update sees it: its network and
    optimizer, and the event keys its values and lambda-returns live under.
    The oracle is one; a shadow critic, when attached, is another, and the
    update treats them alike apart from whose values feed the advantages."""

    network: Any
    optimizer: Any
    value_key: str
    return_key: str


class PPOAgent:
    # The architecture registry is duck-typed by design (see
    # architectures/registry.py): every spec builds a different concrete
    # encoder/actor/critic, and callers -- this class, the analysis probes and
    # the tests -- reach arch-specific attributes on them. Declaring these as
    # nn.Module would route each such access through nn.Module.__getattr__,
    # whose declared return type is `Tensor | Module`, so a type checker
    # rejects calls and subscripts it cannot see. `Any` is the honest
    # annotation for that boundary; the runtime contract is the spec's.
    encoder: Any
    actor: Any
    critic: Any

    def __init__(
        self,
        action_size,
        lr_actor=3e-4,
        lr_critic=3e-4,
        critic_mode="limited",
        arch="full",
        oracle_aux_heads=False,
    ):
        # Networks are built from a named ArchitectureSpec (architectures.registry).
        # The default "full" spec constructs exactly the pre-registry
        # networks, in the same order, so seeded runs are bit-identical.
        spec = get_spec(arch)
        self.arch_name = spec.name
        self.arch_spec = spec

        # Feature/memory width comes from the encoder (set after construction)
        self.action_size = action_size

        # --------------------------------------------------
        # Action groups for multi–head policy
        # --------------------------------------------------
        pick_indices = [ACTION_IDS["PICK"] - 1, ACTION_IDS["PASS"] - 1]

        # Partner-selection head: ALONE, JD PARTNER, all partner CALL actions
        partner_selection_actions = ["ALONE", "JD PARTNER"] + CALL_ACTIONS
        partner_indices = sorted({ACTION_IDS[a] - 1 for a in partner_selection_actions})

        # Bury head: explicit bury actions and UNDER actions
        bury_indices = sorted(
            {ACTION_IDS[a] - 1 for a in (BURY_ACTIONS + UNDER_ACTIONS)}
        )

        play_indices = sorted({ACTION_IDS[a] - 1 for a in PLAY_ACTIONS})

        self.action_groups = {
            "pick": sorted(pick_indices),
            "partner": sorted(partner_indices),
            "bury": sorted(bury_indices),
            "play": sorted(play_indices),
        }

        # Explicit indices for PICK and PASS actions (0-indexed)
        self.pick_action_index = ACTION_IDS["PICK"] - 1
        self.pass_action_index = ACTION_IDS["PASS"] - 1

        # Encoder with memory
        self.encoder = spec.build_encoder().to(device)
        # Dict-based encoder → fixed d_model-wide features/memory (256 default)
        self.state_size = int(self.encoder.d_model)

        # Per-player memory tracking
        self._player_memories = {}

        # Build mappings before constructing actor
        (
            map_cid_to_play_action_index,
            map_cid_to_bury_action_index,
            map_cid_to_under_action_index,
            call_action_global_indices,
            call_card_ids,
            play_under_action_index,
        ) = self._build_action_index_mappings()

        actor_mappings = {
            "map_cid_to_play_action_index": map_cid_to_play_action_index,
            "map_cid_to_bury_action_index": map_cid_to_bury_action_index,
            "map_cid_to_under_action_index": map_cid_to_under_action_index,
            "call_action_global_indices": call_action_global_indices,
            "call_card_ids": call_card_ids,
            "play_under_action_index": play_under_action_index,
        }
        self.actor = spec.build_actor(
            action_size, self.action_groups, self.encoder, actor_mappings
        ).to(device)

        self.critic = spec.build_critic(self.encoder).to(device)

        # Optimizers (include encoder params with scaled LR for card embeddings)
        encoder_groups = self.encoder.param_groups(base_lr=lr_actor, card_lr_scale=0.2)
        actor_groups = [
            {"params": self.actor.parameters(), "lr": lr_actor},
            *encoder_groups,
        ]
        self.actor_optimizer = optim.Adam(actor_groups)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        # Privileged (oracle) critic: a fully separate value network over
        # full-information observations, used only as the GAE baseline during
        # update() (asymmetric actor-critic / CTDE; see oracle.py for the
        # literature). The limited critic above keeps training unchanged —
        # its aux heads shape the shared trunk and its value head stays the
        # deployable, observation-only estimator. A third optimizer keeps
        # existing checkpoints' critic_optimizer state loadable.
        self.critic_mode = critic_mode
        self.oracle_critic = None
        self.oracle_optimizer = None
        # True once load() restores oracle weights from a checkpoint; lets
        # launch code warn before --oracle-init overwrites a trained oracle.
        self.oracle_loaded_from_checkpoint = False
        self.oracle_value_loss_coeff = 1.0
        # Oracle aux-head loss coefficients (the limited critic's original
        # secret/points coefficients; inert without oracle aux heads).
        self.oracle_membership_coeff = 0.1
        self.oracle_points_coeff = 0.2
        self._oracle_lr_ratios = [0.2, 1.0]  # card embeddings, rest
        if critic_mode == "oracle":
            self.oracle_critic = spec.build_oracle(use_aux_heads=oracle_aux_heads).to(
                device
            )
            self.oracle_optimizer = optim.Adam(
                self.oracle_critic.param_groups(
                    base_lr=lr_critic, card_lr_scale=self._oracle_lr_ratios[0]
                )
            )
        elif critic_mode != "limited":
            raise ValueError(
                f"critic_mode must be 'limited' or 'oracle': {critic_mode}"
            )
        # Shadow critic (attach_shadow_critic): a second privileged network
        # trained beside the oracle for a paired comparison. Its values
        # never reach the advantages.
        self.shadow_critic = None
        self.shadow_optimizer = None

        # Track LR ratios for actor optimizer param groups (relative to group 0)
        # Used to maintain correct relative scaling when updating learning rates
        self._actor_lr_ratios = self._capture_actor_lr_ratios(base_lr=float(lr_actor))

        # Label-time distribution stash: when enabled, act() keeps the last
        # action distribution so the corpus generator (distill_corpus.py) can
        # record theta_k's act-time policy without a second forward pass
        # (which would advance the recurrent memory again).
        self.stash_action_probs = False
        self.last_action_probs = None
        # Deployment-time sampler (agent/sampling.DeploySampling). When set,
        # act(deterministic=True) draws from the tempered/banded policy
        # instead of the argmax, so evaluation harnesses and the app play
        # the deployed policy through one path. None = argmax (default).
        self.deploy_sampling = None

        # Hyperparameters
        self.gamma = 0.99
        self.gae_lambda = 0.95
        # Separate entropy coefficients per head
        self.entropy_coeff_pick = 0.02
        self.entropy_coeff_partner = 0.02
        self.entropy_coeff_bury = 0.02
        self.entropy_coeff_play = 0.01
        self.value_loss_coeff = 1.0
        self.max_grad_norm = 0.3
        self.clip_epsilon_pick = 0.20
        self.clip_epsilon_partner = 0.25
        self.clip_epsilon_bury = 0.15
        self.clip_epsilon_play = 0.20
        self.value_clip_epsilon = 0.20

        # Lifetime optimizer-step count (actor/critic steps; persisted in
        # checkpoints so step-matched comparisons survive crash-resume).
        self.optimizer_steps_total = 0
        # PPO early stopping target for approximate KL (per update)
        self.target_kl = None
        # KL regularization coefficient (added to actor loss)
        self.kl_coef = 0.0

        # Auxiliary loss coefficients
        self.win_loss_coeff = 0.05
        self.return_loss_coeff = 0.1
        # The four DETERMINISTIC heads (secret partner, known points,
        # seen-trump mask, unseen-trump-higher) are exact functions of what
        # the seat has observed, so once learned they contribute no loss; a
        # larger coefficient only shortens the transient in which the trunk
        # is pushed to carry the memory they read. They run at 2.5x their
        # original values (DETERMINISTIC_AUX_BASE_COEFFS;
        # Training_Program_Redesign §4.3, 09-18). Win and return predict
        # outcomes with irreducible uncertainty and keep theirs.
        self.set_deterministic_aux_scale(DETERMINISTIC_AUX_SCALE)

        # Which actor/encoder parameters the optimizer may move; see
        # set_trainable_heads (the bidding-only phase freezes the play path).
        self.trainable_heads = "all"

        # Storage for trajectory data
        self.reset_storage()

    @property
    def legacy_observation(self) -> LegacyObservation | None:
        """How this agent's observation differs from the current one;
        ``ArchitectureSpec.legacy_observation`` is the truth."""
        return get_spec(self.arch_name).legacy_observation

    @property
    def observation_keys(self) -> tuple[str, ...]:
        """Observation-dict keys this agent's encoder reads (sorted): the
        runtime form of the observation contract in agent/observation.py.
        Recall architectures return exactly ``observation.RECALL_KEYS``;
        legacy ones add the picker-memory keys."""
        return tuple(self.encoder.observation_keys())

    def get_recurrent_memory(
        self, player_id: int | None, device: torch.device | None = None
    ) -> torch.Tensor:
        """Return the recurrent memory vector for a player, or a zero vector if unset.

        The returned tensor is (256,) on the requested device.
        """
        target_device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        mem = self._player_memories.get(player_id) if player_id is not None else None
        if mem is None:
            return torch.zeros(self.state_size, device=target_device)
        return mem.to(target_device) if mem.device != target_device else mem

    def set_recurrent_memory(
        self, player_id: int | None, memory_vector: torch.Tensor
    ) -> None:
        """Set the recurrent memory vector for a player."""
        self._player_memories[player_id] = memory_vector

    def snapshot_player_memories(self) -> dict:
        """Return a detached, cloned copy of all per-player memory tensors."""
        return {pid: t.detach().clone() for pid, t in self._player_memories.items()}

    def restore_player_memories(self, snapshot: dict) -> None:
        """Replace per-player memories with detached clones from a snapshot."""
        self._player_memories = {pid: t.detach().clone() for pid, t in snapshot.items()}

    def clear_player_memories(self) -> None:
        """Reset all per-player memories to empty."""
        self._player_memories = {}

    def _build_action_index_mappings(self):
        """Precompute global action index mappings for card-specific actions."""
        map_cid_to_play_action_index = torch.full((34,), -1, dtype=torch.long)
        map_cid_to_bury_action_index = torch.full((34,), -1, dtype=torch.long)
        map_cid_to_under_action_index = torch.full((34,), -1, dtype=torch.long)

        # PLAY actions
        play_under_index = None
        for a in PLAY_ACTIONS:
            a_idx = ACTION_IDS[a] - 1
            if a == f"PLAY {UNDER_TOKEN}":
                play_under_index = a_idx
                continue
            card = a.split()[1]
            cid = DECK_IDS[card]
            map_cid_to_play_action_index[cid] = a_idx

        # BURY actions
        for a in BURY_ACTIONS:
            a_idx = ACTION_IDS[a] - 1
            card = a.split()[1]
            cid = DECK_IDS[card]
            map_cid_to_bury_action_index[cid] = a_idx

        # UNDER actions (choose card from hand to set as under)
        for a in UNDER_ACTIONS:
            a_idx = ACTION_IDS[a] - 1
            card = a.split()[1]
            cid = DECK_IDS[card]
            map_cid_to_under_action_index[cid] = a_idx

        # CALL actions
        idx_call_global_list = []
        call_card_ids_list = []
        for a in CALL_ACTIONS:
            a_idx = ACTION_IDS[a] - 1
            parts = a.split()
            # a is either "CALL X" or "CALL X UNDER"
            card = parts[1]
            cid = DECK_IDS[card]
            idx_call_global_list.append(a_idx)
            call_card_ids_list.append(cid)

        idx_call_global = torch.tensor(sorted(idx_call_global_list), dtype=torch.long)
        # Align cid list to the sorted order of indices
        # Build mapping from index to cid then reorder
        idx_to_cid = {
            idx: cid for idx, cid in zip(idx_call_global_list, call_card_ids_list)
        }
        call_card_ids = torch.tensor(
            [idx_to_cid[int(x)] for x in idx_call_global.tolist()], dtype=torch.long
        )

        if play_under_index is None:
            raise RuntimeError(f"PLAY {UNDER_TOKEN} missing from PLAY_ACTIONS")
        return (
            map_cid_to_play_action_index,
            map_cid_to_bury_action_index,
            map_cid_to_under_action_index,
            idx_call_global,
            call_card_ids,
            play_under_index,
        )

    def _capture_actor_lr_ratios(self, base_lr: float | None = None) -> list[float]:
        """Return per-param-group LR ratios for the actor optimizer.

        Ratios are defined relative to the base LR (actor optimizer group 0).
        This preserves the intended scaling between the actor params and encoder
        param groups (e.g., card embeddings at a smaller LR).
        """
        if base_lr is None:
            base_lr = float(self.actor_optimizer.param_groups[0]["lr"])
        if base_lr <= 0.0:
            existing = getattr(self, "_actor_lr_ratios", None)
            if existing is not None:
                return existing
            return [1.0 for _ in self.actor_optimizer.param_groups]
        return [
            float(group["lr"]) / base_lr for group in self.actor_optimizer.param_groups
        ]

    def set_learning_rates(
        self, actor_lr: float | None = None, critic_lr: float | None = None
    ):
        """Set learning rates for actor and/or critic optimizers.

        For the actor optimizer, maintains correct relative scaling across param groups:
        - Group 0: actor parameters at actor_lr
        - Group 1: card embeddings at actor_lr * ratio[1] (typically 0.2)
        - Group 2: other encoder params at actor_lr * ratio[2] (typically 1.0)

        Parameters
        ----------
        actor_lr : float | None
            Base learning rate for actor optimizer (applied to group 0).
            If None, actor LR is not changed.
        critic_lr : float | None
            Learning rate for critic optimizer.
            If None, critic LR is not changed.
        """
        if actor_lr is not None:
            actor_lr = float(actor_lr)
            # Refresh ratios in case optimizer state was loaded
            self._actor_lr_ratios = self._capture_actor_lr_ratios()
            # Apply actor LR to all param groups maintaining relative ratios
            for i, group in enumerate(self.actor_optimizer.param_groups):
                group["lr"] = actor_lr * self._actor_lr_ratios[i]

        if critic_lr is not None:
            critic_lr = float(critic_lr)
            self.critic_optimizer.param_groups[0]["lr"] = critic_lr
            # The oracle critic rides the same LR schedule as the limited
            # one, and the shadow critic rides the oracle's.
            for optimizer in (self.oracle_optimizer, self.shadow_optimizer):
                if optimizer is not None:
                    for group, ratio in zip(
                        optimizer.param_groups, self._oracle_lr_ratios
                    ):
                        group["lr"] = critic_lr * ratio

    # Actor parameters that belong to the PLAY decision: the shared adapter
    # every head reads, the hand-slot pointer (additive + bilinear) and the
    # play-under scalar. Everything else in the actor is a bidding head:
    # pick, partner basic, two-tower call, and the bury pointer
    # (``bury_pointer.*``) on architectures that have one. Without one the
    # play pointer scores BURY and UNDER too, and they are frozen with it.
    PLAY_HEAD_PREFIXES = ("actor_adapter", "pointer_", "play_under_head")

    def set_trainable_heads(self, mode: str) -> None:
        """Choose which parameters the actor optimizer may move.

        ``"all"``   every encoder and actor parameter (the default).
        ``"bidding"`` the bidding-only PG phase of Training_Program_Redesign
                    §4.4: encoder, actor adapter and play head FROZEN; the
                    pick / partner / call heads, and the bury pointer where
                    the architecture has one, train on terminal reward
                    while the critics keep training. The frozen play head
                    is what makes the phase composable with search-driven
                    policy iteration — the two improvement operators never
                    touch the same parameters.
        ``"pick_seat"`` only the actor's pick seat residual trains; every
                    other actor and encoder parameter is frozen while the
                    critics keep training, so a gain is attributable to
                    the seat input.
        Frozen parameters keep ``requires_grad=False``; Adam skips them.
        """
        if mode not in ("all", "bidding", "pick_seat"):
            raise ValueError(f"unknown trainable-heads mode: {mode!r}")
        train_all = mode == "all"
        for prm in self.encoder.parameters():
            prm.requires_grad_(train_all)
        for name, prm in self.actor.named_parameters():
            if mode == "pick_seat":
                prm.requires_grad_(name.startswith("pick_seat_residual"))
                continue
            is_play = name.startswith(self.PLAY_HEAD_PREFIXES)
            prm.requires_grad_(train_all or not is_play)
        self.trainable_heads = mode

    @property
    def oracle_uses_event_frames(self) -> bool:
        """Whether this architecture's oracle reads the post-trick
        observation frames (``OracleValueBase.uses_event_frames``). Read off
        the spec, so it answers for an agent that built no oracle too."""
        return self.arch_spec.build_oracle.uses_event_frames

    def strip_oracle(self):
        """Drop the oracle critic and its optimizer (reverting to limited
        mode). Population snapshots call this so league members don't carry
        (or persist) the privileged network, which is a training-time-only
        construct — inference never uses it."""
        self.oracle_critic = None
        self.oracle_optimizer = None
        self.shadow_critic = None
        self.shadow_optimizer = None
        self.critic_mode = "limited"

    def attach_shadow_critic(self, network) -> None:
        """Train ``network`` (an ``OracleValueBase`` of another layout)
        beside the oracle critic: the same minibatches, loss, epochs and
        learning-rate schedule, its own optimizer, regressing to its own
        lambda-returns. The policy's advantages keep coming from the oracle
        alone, so the shadow changes nothing the agent learns; each update
        reports both critics' squared error against the realized return
        and the advantages each would have produced, on the same rows
        (``stats["oracle"]["shadow"]``). The paired comparison behind the
        online oracle gate (Sheepshead_2.0_Plan_202611 section 5).

        Collection must store whatever ``network`` reads: a shadow that
        reads the post-trick frames needs ``oracle_event_frames=True``."""
        if self.oracle_critic is None:
            raise ValueError("a shadow critic needs an oracle critic to shadow")
        self.shadow_critic = network.to(device)
        self.shadow_optimizer = optim.Adam(
            self.shadow_critic.param_groups(
                base_lr=self.oracle_optimizer.param_groups[1]["lr"],
                card_lr_scale=self._oracle_lr_ratios[0],
            )
        )

    def drop_shadow_critic(self) -> None:
        """Remove the shadow critic and its optimizer; later updates run
        exactly as if none had been attached."""
        self.shadow_critic = None
        self.shadow_optimizer = None

    def restore_shadow_critic(self, checkpoint) -> bool:
        """Load the attached shadow critic and its optimizer from a
        checkpoint ``save`` wrote while a shadow was attached. Returns False
        (and leaves the shadow as it is) when the checkpoint holds none."""
        if self.shadow_critic is None or "shadow_state_dict" not in checkpoint:
            return False
        load_oracle_state(self.shadow_critic, checkpoint["shadow_state_dict"])
        self.shadow_optimizer.load_state_dict(checkpoint["shadow_optimizer"])
        return True

    def reset_storage(self):
        # Ordered list of events: each is a dict with keys:
        # kind: 'action' | 'obs'
        # state: np.array state vector
        # mask: torch.bool mask or convertible
        # If kind == 'action': action (0-indexed), reward, value, log_prob, done
        # GAE writes back: 'advantage' and 'return'
        self.events = []

    def get_action_mask(self, valid_actions, action_size):
        """Convert valid actions set to boolean mask"""
        mask = torch.zeros(action_size, dtype=torch.bool)
        for action in valid_actions:
            mask[action - 1] = True  # Convert from 1-indexed to 0-indexed
        return mask

    def reset_recurrent_state(self):
        """Clear memory states (call at the start of every new game)."""
        self._player_memories = {}

    def get_action_probs_with_logits(self, state, valid_actions, player_id=None):
        """Return post-mixture action probabilities and pre-mix logits for a single dict state.

        Applies partner CALL-uniform mixture if enabled. Keeps PPO on-policy by
        exposing the same transformed distribution that sampling uses.
        """
        probs, logits, _ = self.get_action_probs_logits_and_encoder_out(
            state, valid_actions, player_id
        )
        return probs, logits

    def get_action_probs_logits_and_encoder_out(
        self, state, valid_actions, player_id=None
    ):
        """``get_action_probs_with_logits`` plus the encoder output of the same
        forward pass, so a probe can read the aux heads without a second pass
        (which would advance the recurrent memory).
        """
        # Get or init memory for this player
        memory_in = self.get_recurrent_memory(player_id, device=device)

        # Encode dict state with memory
        encoder_out = self.encoder.encode_batch(
            [state], memory_in=memory_in.unsqueeze(0), device=device
        )

        # Store updated memory
        if player_id is not None:
            self.set_recurrent_memory(player_id, encoder_out["memory_out"][0])

        action_mask_t = (
            self.get_action_mask(valid_actions, self.action_size)
            .unsqueeze(0)
            .to(device)
        )
        hand_ids_t = torch.as_tensor(
            state["hand_ids"], dtype=torch.long, device=device
        ).view(1, -1)

        with torch.no_grad():
            probs, logits = self.actor.forward_with_logits(
                encoder_out,
                action_mask_t,
                hand_ids_t,
                self.encoder.card,
            )

        return probs, logits, encoder_out

    def set_deterministic_aux_scale(self, scale: float) -> None:
        """Set the four DETERMINISTIC aux-head loss coefficients to ``scale``
        times their original values (DETERMINISTIC_AUX_BASE_COEFFS). Not
        saved in checkpoints: a trainer applies it at start
        (``train_ppo --aux-det-scale``). The 1.0x setting reproduces the
        coefficients the 202609_recall_rc bootstrap trained with
        (Architecture_Ablation_202610)."""
        for name, base in DETERMINISTIC_AUX_BASE_COEFFS.items():
            setattr(self, name, base * float(scale))

    def aux_probe(self, encoder_out):
        """The deterministic aux heads' reads (critics.aux_probe) from an
        encoder output of this agent, or None when its critic carries no aux
        heads."""
        critic = self.critic
        if not getattr(critic, "has_aux_heads", False):
            return None
        return critic.aux_probe(encoder_out, self.encoder.card)

    def act(self, state, valid_actions, player_id=None, deterministic=False):
        """Select action given state and valid actions"""
        with torch.no_grad():
            # Get or init memory for this player
            memory_in = self.get_recurrent_memory(player_id, device=device)

            # Encode with memory
            encoder_out = self.encoder.encode_batch(
                [state], memory_in=memory_in.unsqueeze(0), device=device
            )

            # Store updated memory
            if player_id is not None:
                self.set_recurrent_memory(player_id, encoder_out["memory_out"][0])

            # Get action probabilities
            action_mask_t = (
                self.get_action_mask(valid_actions, self.action_size)
                .unsqueeze(0)
                .to(device)
            )
            hand_ids_t = torch.as_tensor(
                state["hand_ids"], dtype=torch.long, device=device
            ).view(1, -1)

            action_probs = self.actor(
                encoder_out,
                action_mask_t,
                hand_ids_t,
                self.encoder.card,
            )

            # Get value
            value = self.critic(encoder_out)

        if self.stash_action_probs:
            self.last_action_probs = action_probs[0].detach().cpu().numpy()

        # Create distribution for consistent log probability calculation.
        #
        # validate_args=False: both of the checks it disables read a device
        # tensor back to the host, and neither can fail on its own terms here.
        # The constructor checks that action_probs lies on the simplex, but it
        # is a softmax and is on the simplex by construction; log_prob checks
        # that the action indexes the distribution, but the action was drawn
        # from that very tensor. What the simplex check did catch incidentally
        # is a diverged network emitting non-finite logits, so that detection is
        # kept explicitly below rather than dropped.
        dist = torch.distributions.Categorical(action_probs, validate_args=False)

        if deterministic and self.deploy_sampling is not None:
            idx = self.deploy_sampling.sample(
                torch.log(action_probs[0].detach().cpu().clamp(min=1e-30)).numpy(),
                valid_actions,
            )
            action = torch.tensor([idx], device=action_probs.device)
        elif deterministic:
            action = torch.argmax(action_probs, dim=1)
        else:
            action = dist.sample()

        # Get log probability from the distribution for consistency
        log_prob = dist.log_prob(action)

        # One device-to-host transfer for all three return values plus a
        # finiteness sentinel, rather than five separate stalls (two from the
        # validation above, three from .item()). The sentinel is not redundant:
        # torch.multinomial rejects a non-finite probability tensor by itself,
        # but the deterministic branch never calls it, and argmax over NaN
        # returns index 0 with a NaN log_prob and no error -- which the
        # deterministic evaluation harnesses, which discard log_prob, would read
        # as a real policy.
        probs_finite = torch.isfinite(action_probs).all().reshape(1).float()
        action_f, log_prob_f, value_f, finite_f = torch.cat(
            [action.float(), log_prob, value.reshape(1), probs_finite]
        ).tolist()
        if finite_f != 1.0:
            raise ValueError(
                "non-finite action probabilities from the actor (policy divergence)"
            )

        return (
            int(action_f) + 1,
            log_prob_f,
            value_f,
        )  # Convert back to 1-indexed

    # ------------------------------------------------------------------
    # Observation-only step (no action sampled / no transition stored)
    # ------------------------------------------------------------------
    def observe(self, state, player_id=None):
        """Propagate an observation through the encoder to update memory
        *without* sampling an action or storing any transition.  Useful for
        non-decision environment ticks such as the end of a trick.

        Parameters
        ----------
        state : dict
            Structured observation for the player.
        player_id : int | None
            Identifier to associate a persistent memory state (1-5 in game).
        """
        # Get or init memory for this player
        memory_in = self.get_recurrent_memory(player_id, device=device)

        with torch.no_grad():
            # Encode with memory to update memory state
            encoder_out = self.encoder.encode_batch(
                [state], memory_in=memory_in.unsqueeze(0), device=device
            )

            # Store updated memory
            if player_id is not None:
                self.set_recurrent_memory(player_id, encoder_out["memory_out"][0])

    # ------------------------------------------------------------------
    # Episode-level ingestion API
    # ------------------------------------------------------------------
    def store_episode_events(self, events: list) -> None:
        """Store a single episode as a chronological list of events.

        Each event must be one of:
          - Observation:
              {
                'kind': 'observation',
                'state': dict,
              }
          - Action:
              {
                'kind': 'action',
                'state': dict,
                'action': int (1-indexed),
                'log_prob': float,
                'value': float,
                'valid_actions': set[int],
                'reward': float,
                'win_label': float (optional),
                'final_return_label': float (optional),
                'seen_trump_mask_label': list[int] (optional; length len(TRUMP)),
                'unseen_trump_higher_than_hand_label': float (optional; 0/1),
              }

        """
        # Identify last action index to set done flag
        last_action_idx = -1
        for idx, ev in enumerate(events):
            if ev.get("kind") == "action":
                last_action_idx = idx

        for idx, ev in enumerate(events):
            if ev.get("kind") == "action":
                seen_mask = ev.get("seen_trump_mask_label") or [0] * len(TRUMP)
                unseen_higher = float(
                    ev.get("unseen_trump_higher_than_hand_label", 0.0) or 0.0
                )
                mask = self.get_action_mask(ev["valid_actions"], self.action_size)
                # CE teacher target (CE_Teacher_Design §2): the emission
                # ships a distribution over sorted(valid_actions); densify
                # to action_size here (zeros off the legal set) so the
                # update path consumes one fixed-width tensor. A missing or
                # length-mismatched target hardens the row to unlabeled —
                # an all-zero target would otherwise contribute a silent
                # zero CE loss while still counting as labeled (the
                # attempt-5a disarm mode, Search_Teacher_Design §10.3).
                raw_target = ev.get("search_target")
                sorted_valid = sorted(ev["valid_actions"])
                has_search_target = (
                    bool(ev.get("has_search_target", False))
                    and raw_target is not None
                    and len(raw_target) == len(sorted_valid)
                )
                search_target = [0.0] * self.action_size
                if has_search_target and raw_target is not None:
                    for action_id, prob in zip(sorted_valid, raw_target):
                        search_target[action_id - 1] = float(prob)
                record = {
                    "kind": "action",
                    "state": ev["state"],
                    "mask": mask,
                    "action": int(ev["action"]) - 1,
                    "reward": float(ev["reward"]),
                    "value": float(ev["value"]),
                    "log_prob": float(ev["log_prob"]),
                    "player_id": ev.get("player_id"),
                    "done": (idx == last_action_idx),
                    "win": float(ev.get("win_label", 0.0) or 0.0),
                    "final_return": float(ev.get("final_return_label", 0.0) or 0.0),
                    "secret_partner": float(ev.get("secret_partner_label", 0.0) or 0.0),
                    "points_rel": [
                        float(x) for x in (ev.get("points_label") or [0.0] * 5)
                    ],
                    "seen_trump_mask": [float(x) for x in seen_mask],
                    "unseen_trump_higher_than_hand": float(unseen_higher),
                    "has_search_target": has_search_target,
                    "search_target": search_target,
                }
                # Oracle mode: full-information observation captured at
                # decision time, consumed by _fill_oracle_values(). Only added
                # when collected so limited-mode events stay byte-identical.
                if "oracle_state" in ev:
                    record["oracle_state"] = ev["oracle_state"]
                self.events.append(record)
            else:
                # Observation: mask = all ones by default
                mask = torch.ones(self.action_size, dtype=torch.bool)
                record = {
                    "kind": "observation",
                    "state": ev["state"],
                    "mask": mask,
                    "player_id": ev.get("player_id"),
                }
                # Kept whenever collection provided it, None included: an
                # oracle that reads no post-trick frames stores None here,
                # and dropping the key would make the event look uncollected.
                if "oracle_state" in ev:
                    record["oracle_state"] = ev["oracle_state"]
                self.events.append(record)

    @staticmethod
    def _gae_1d(rewards, values, dones, gamma, gae_lambda):
        """Plain GAE (Schulman et al. 2016) over aligned 1-D arrays.

        ``values``/``dones`` carry one trailing bootstrap element beyond
        ``rewards``. Returns (advantages, lambda-returns)."""
        advantages = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + gamma * gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
        returns = advantages + values[:-1]
        return advantages, returns

    def compute_gae(self):
        """Compute GAE over action events; write results back into events."""
        action_idxs = [i for i, e in enumerate(self.events) if e["kind"] == "action"]
        if not action_idxs:
            return np.array([]), np.array([])

        rewards = np.array([self.events[i]["reward"] for i in action_idxs])
        values = np.array([self.events[i]["value"] for i in action_idxs] + [0.0])
        dones = np.array([self.events[i]["done"] for i in action_idxs] + [False])

        advantages, returns = self._gae_1d(
            rewards, values, dones, self.gamma, self.gae_lambda
        )

        for i, adv, ret in zip(action_idxs, advantages, returns):
            self.events[i]["advantage"] = float(adv)
            self.events[i]["return"] = float(ret)

        return advantages, returns

    def privileged_critics(self) -> list[PrivilegedCritic]:
        """The oracle critic first, then the shadow critic if one is
        attached; empty for an agent without an oracle."""
        if self.oracle_critic is None:
            return []
        critics = [
            PrivilegedCritic(
                self.oracle_critic,
                self.oracle_optimizer,
                "value_oracle",
                "return_oracle",
            )
        ]
        if self.shadow_critic is not None:
            critics.append(
                PrivilegedCritic(
                    self.shadow_critic,
                    self.shadow_optimizer,
                    "value_shadow",
                    "return_shadow",
                )
            )
        return critics

    def _oracle_sequence(self, network, start: int, end: int, kinds) -> list:
        """Events ``start..end``'s oracle observations as ``network`` reads
        them: every event's for a network that advances on the post-trick
        frames, the decisions' alone (``None`` elsewhere) for one that does
        not."""
        frames = network.uses_event_frames
        return [
            self.events[i]["oracle_state"] if frames or kinds[i] == "action" else None
            for i in range(start, end + 1)
        ]

    def _fill_oracle_values(
        self, chunk_size: int = 64, network=None, value_key: str = "value_oracle"
    ):
        """Batch-compute oracle values for every stored action event
        (``network`` / ``value_key`` point the same pass at the shadow
        critic).

        Runs the oracle critic (no grad) over each episode's full event
        stream and writes ``value_oracle`` into action events. For the
        recurrent layout the observation events advance the memory exactly
        as they do for the limited critic's training forward; the history
        layout reads the decision rows alone. Called once at the top of
        update(); rollout/workers never touch the oracle."""
        kinds = [e["kind"] for e in self.events]
        segments = self._segments_from_events(kinds)
        if not segments:
            return
        network = network if network is not None else self.oracle_critic
        frames = network.uses_event_frames
        for i, e in enumerate(self.events):
            if (frames or kinds[i] == "action") and e.get("oracle_state") is None:
                raise ValueError(
                    "critic_mode='oracle' requires an oracle_state on every "
                    + ("event" if frames else "action event")
                    + f" (missing at event {i}); collect episodes with "
                    "collect_oracle=True"
                )
        with torch.no_grad():
            for c in range(0, len(segments), chunk_size):
                chunk = segments[c : c + chunk_size]
                seqs = [self._oracle_sequence(network, s, e, kinds) for (s, e) in chunk]
                vals = network.forward_sequences(seqs, device=device)
                for b, (s, e) in enumerate(chunk):
                    for t, i in enumerate(range(s, e + 1)):
                        if kinds[i] == "action":
                            self.events[i][value_key] = float(vals[b, t].item())

    def compute_gae_dual(self):
        """Dual GAE for oracle mode.

        Pass 1 (privileged baseline): advantages for the POLICY come from the
        oracle critic's values — the asymmetric-actor-critic payoff — and the
        oracle regresses to its own lambda-returns (``return_oracle``).
        Pass 2: the LIMITED critic's target ``return`` is computed from its
        own rollout values, exactly as compute_gae() does, so the deployable
        value head (and everything downstream of it) trains identically to a
        limited-mode run. Returns (advantages, oracle returns)."""
        action_idxs = [i for i, e in enumerate(self.events) if e["kind"] == "action"]
        if not action_idxs:
            return np.array([]), np.array([])

        rewards = np.array([self.events[i]["reward"] for i in action_idxs])
        dones = np.array([self.events[i]["done"] for i in action_idxs] + [False])
        values_oracle = np.array(
            [self.events[i]["value_oracle"] for i in action_idxs] + [0.0]
        )
        values_limited = np.array(
            [self.events[i]["value"] for i in action_idxs] + [0.0]
        )

        adv_oracle, ret_oracle = self._gae_1d(
            rewards, values_oracle, dones, self.gamma, self.gae_lambda
        )
        _, ret_limited = self._gae_1d(
            rewards, values_limited, dones, self.gamma, self.gae_lambda
        )

        for i, adv, ret_o, ret_l in zip(
            action_idxs, adv_oracle, ret_oracle, ret_limited
        ):
            self.events[i]["advantage"] = float(adv)
            self.events[i]["return_oracle"] = float(ret_o)
            self.events[i]["return"] = float(ret_l)

        return adv_oracle, ret_oracle

    # ------------------------------------------------------------------
    # Internal helpers for PPO update
    # ------------------------------------------------------------------
    def _prepare_training_views(self):
        # Keep raw states (dicts) to encode inside the update for gradient flow
        states = [e["state"] for e in self.events]
        masks_t = [
            (
                e["mask"].to(device)
                if isinstance(e["mask"], torch.Tensor)
                else torch.as_tensor(e["mask"], dtype=torch.bool, device=device)
            )
            for e in self.events
        ]
        kinds = [e["kind"] for e in self.events]
        return states, masks_t, kinds

    def _segments_from_events(self, kinds: list[str]):
        segments: list[tuple[int, int]] = []
        ev_idxs = list(range(len(self.events)))
        if not ev_idxs:
            return segments

        action_ev_idxs = [i for i in ev_idxs if kinds[i] == "action"]
        if not action_ev_idxs:
            return segments

        dones = [self.events[i]["done"] for i in action_ev_idxs]
        start = ev_idxs[0]
        a_ptr = 0
        for i in ev_idxs:
            if kinds[i] == "action":
                if dones[a_ptr]:
                    segments.append((start, i))
                    start = i + 1
                a_ptr += 1
        if start <= ev_idxs[-1]:
            segments.append((start, ev_idxs[-1]))
        return segments

    @staticmethod
    def _pad_to_bt(lst, lengths, fill):
        T = max(lengths)
        out = []
        for i, tlen in enumerate(lengths):
            pad = T - tlen
            if pad > 0:
                pad_shape = list(lst[i].shape)
                pad_shape[0] = pad
                pad_tensor = torch.full(
                    pad_shape,
                    fill,
                    device=lst[i].device,
                    dtype=lst[i].dtype,
                )
                out.append(torch.cat([lst[i], pad_tensor], dim=0))
            else:
                out.append(lst[i])
        return torch.stack(out, dim=0)

    def _build_minibatch_tensors(self, batch, states, masks_t, kinds):
        lengths = []
        states_seqs = []
        masks_list = []
        is_action_list = []
        actions_list = []
        old_lp_list = []
        old_value_list = []
        returns_list = []
        adv_list = []
        win_list_all = []
        final_ret_list_all = []
        secret_list_all = []
        points_list_all = []
        seen_trump_mask_list_all = []
        unseen_trump_higher_than_hand_list_all = []
        has_search_list_all = []
        search_target_list_all = []

        for seg_start, seg_end in batch:
            ev_range = [i for i in range(seg_start, seg_end + 1)]
            lengths.append(len(ev_range))
            states_seqs.append([states[i] for i in ev_range])
            masks_list.append(torch.stack([masks_t[i] for i in ev_range], dim=0))
            is_act = torch.tensor(
                [1 if kinds[i] == "action" else 0 for i in ev_range],
                dtype=torch.bool,
                device=device,
            )
            is_action_list.append(is_act)

            act_bt, olp_bt, old_value_bt, ret_bt, adv_bt = [], [], [], [], []
            win_bt, final_ret_bt, secret_bt = [], [], []
            points_bt = []
            seen_trump_mask_bt = []
            unseen_trump_higher_than_hand_bt = []
            has_search_bt = []
            search_target_bt = []
            for i in ev_range:
                is_act = kinds[i] == "action"
                ev = self.events[i]
                action_lbl = ev["action"] if is_act else -1
                act_bt.append(torch.tensor(action_lbl, dtype=torch.long, device=device))
                log_prob_lbl = ev["log_prob"] if is_act else 0.0
                olp_bt.append(
                    torch.tensor(log_prob_lbl, dtype=torch.float32, device=device)
                )
                value_lbl = ev["value"] if is_act else 0.0
                old_value_bt.append(
                    torch.tensor(value_lbl, dtype=torch.float32, device=device)
                )
                return_lbl = ev["return"] if is_act else 0.0
                ret_bt.append(
                    torch.tensor(return_lbl, dtype=torch.float32, device=device)
                )
                advantage_lbl = ev["advantage"] if is_act else 0.0
                adv_bt.append(
                    torch.tensor(advantage_lbl, dtype=torch.float32, device=device)
                )
                win_lbl = (ev.get("win", 0.0) or 0.0) if is_act else 0.0
                final_return_lbl = (
                    (ev.get("final_return", 0.0) or 0.0) if is_act else 0.0
                )
                secret_lbl = (ev.get("secret_partner", 0.0) or 0.0) if is_act else 0.0
                win_bt.append(
                    torch.tensor(float(win_lbl), dtype=torch.float32, device=device)
                )
                final_ret_bt.append(
                    torch.tensor(
                        float(final_return_lbl), dtype=torch.float32, device=device
                    )
                )
                secret_bt.append(
                    torch.tensor(float(secret_lbl), dtype=torch.float32, device=device)
                )
                pts_lbl = ev.get("points_rel", [0.0] * 5) if is_act else [0.0] * 5
                points_bt.append(
                    torch.tensor(pts_lbl, dtype=torch.float32, device=device)
                )
                seen_mask_lbl = (
                    (ev.get("seen_trump_mask") or [0.0] * len(TRUMP))
                    if is_act
                    else [0.0] * len(TRUMP)
                )
                seen_trump_mask_bt.append(
                    torch.tensor(seen_mask_lbl, dtype=torch.float32, device=device)
                )
                unseen_higher_lbl = (
                    float(ev.get("unseen_trump_higher_than_hand", 0.0) or 0.0)
                    if is_act
                    else 0.0
                )
                unseen_trump_higher_than_hand_bt.append(
                    torch.tensor(unseen_higher_lbl, dtype=torch.float32, device=device)
                )
                has_search_lbl = (
                    (1.0 if ev.get("has_search_target") else 0.0) if is_act else 0.0
                )
                has_search_bt.append(
                    torch.tensor(has_search_lbl, dtype=torch.float32, device=device)
                )
                target_lbl = (ev.get("search_target") if is_act else None) or [
                    0.0
                ] * self.action_size
                search_target_bt.append(
                    torch.tensor(target_lbl, dtype=torch.float32, device=device)
                )
            actions_list.append(torch.stack(act_bt, dim=0))
            old_lp_list.append(torch.stack(olp_bt, dim=0))
            old_value_list.append(torch.stack(old_value_bt, dim=0))
            returns_list.append(torch.stack(ret_bt, dim=0))
            adv_list.append(torch.stack(adv_bt, dim=0))
            win_list_all.append(torch.stack(win_bt, dim=0))
            final_ret_list_all.append(torch.stack(final_ret_bt, dim=0))
            secret_list_all.append(torch.stack(secret_bt, dim=0))
            points_list_all.append(torch.stack(points_bt, dim=0))
            seen_trump_mask_list_all.append(torch.stack(seen_trump_mask_bt, dim=0))
            unseen_trump_higher_than_hand_list_all.append(
                torch.stack(unseen_trump_higher_than_hand_bt, dim=0)
            )
            has_search_list_all.append(torch.stack(has_search_bt, dim=0))
            search_target_list_all.append(torch.stack(search_target_bt, dim=0))

        masks_bt = self._pad_to_bt(masks_list, lengths, True)
        is_action_bt = self._pad_to_bt(is_action_list, lengths, False)
        actions_bt = self._pad_to_bt(actions_list, lengths, -1)
        old_lp_bt = self._pad_to_bt(old_lp_list, lengths, 0.0)
        old_value_bt = self._pad_to_bt(old_value_list, lengths, 0.0)
        returns_bt = self._pad_to_bt(returns_list, lengths, 0.0)
        adv_bt = self._pad_to_bt(adv_list, lengths, 0.0)
        win_bt = self._pad_to_bt(win_list_all, lengths, 0.0)
        final_ret_bt = self._pad_to_bt(final_ret_list_all, lengths, 0.0)
        secret_bt = self._pad_to_bt(secret_list_all, lengths, 0.0)
        points_bt = self._pad_to_bt(points_list_all, lengths, 0.0)
        seen_trump_mask_bt = self._pad_to_bt(seen_trump_mask_list_all, lengths, 0.0)
        unseen_trump_higher_than_hand_bt = self._pad_to_bt(
            unseen_trump_higher_than_hand_list_all, lengths, 0.0
        )
        has_search_bt = self._pad_to_bt(has_search_list_all, lengths, 0.0)
        # Padded rows carry an all-zero target and has_search 0.0: the CE
        # loss selects rows by has_search, so padding contributes nothing.
        search_target_bt = self._pad_to_bt(search_target_list_all, lengths, 0.0)

        return MinibatchTensors(
            states_seqs,
            masks_bt,
            is_action_bt,
            actions_bt,
            old_lp_bt,
            old_value_bt,
            returns_bt,
            adv_bt,
            win_bt,
            final_ret_bt,
            secret_bt,
            points_bt,
            seen_trump_mask_bt,
            unseen_trump_higher_than_hand_bt,
            has_search_bt,
            search_target_bt,
        )

    def _build_oracle_minibatch(
        self,
        batch,
        kinds,
        network=None,
        return_key: str = "return_oracle",
        value_key: str = "value_oracle",
    ):
        """Oracle-mode companion to _build_minibatch_tensors: per-segment
        oracle observation sequences plus (B, T) targets. Kept separate so
        the limited-mode tensor path stays byte-identical. ``network`` and
        the two keys select the shadow critic's sequences and targets."""
        network = network if network is not None else self.oracle_critic
        oracle_seqs = []
        ret_list = []
        old_v_list = []
        lengths = []
        for seg_start, seg_end in batch:
            ev_range = range(seg_start, seg_end + 1)
            lengths.append(seg_end - seg_start + 1)
            oracle_seqs.append(
                self._oracle_sequence(network, seg_start, seg_end, kinds)
            )
            ret_list.append(
                torch.tensor(
                    [
                        self.events[i].get(return_key, 0.0)
                        if kinds[i] == "action"
                        else 0.0
                        for i in ev_range
                    ],
                    dtype=torch.float32,
                    device=device,
                )
            )
            old_v_list.append(
                torch.tensor(
                    [
                        self.events[i].get(value_key, 0.0)
                        if kinds[i] == "action"
                        else 0.0
                        for i in ev_range
                    ],
                    dtype=torch.float32,
                    device=device,
                )
            )
        returns_oracle_bt = self._pad_to_bt(ret_list, lengths, 0.0)
        old_value_oracle_bt = self._pad_to_bt(old_v_list, lengths, 0.0)
        return oracle_seqs, returns_oracle_bt, old_value_oracle_bt

    def _privileged_value_loss(
        self, critic: PrivilegedCritic, batch, kinds, is_action_bt
    ):
        """A privileged critic's loss on one minibatch of segments: a
        with-grad forward, clipped MSE against its own lambda-returns (the
        limited critic's loss form), plus its aux-head losses."""
        network = critic.network
        seqs, returns_bt, old_value_bt = self._build_oracle_minibatch(
            batch, kinds, network, critic.return_key, critic.value_key
        )
        values_bt, trunk_bt = network.forward_sequences_full(seqs, device=device)
        flat_idx = is_action_bt.view(-1)
        value = values_bt.reshape(-1)[flat_idx]
        target = returns_bt.reshape(-1)[flat_idx]
        old_value = old_value_bt.reshape(-1)[flat_idx]
        value_clipped = old_value + torch.clamp(
            value - old_value, -self.value_clip_epsilon, self.value_clip_epsilon
        )
        loss = torch.max(
            F.mse_loss(value, target, reduction="none"),
            F.mse_loss(value_clipped, target, reduction="none"),
        ).mean()
        if network.has_aux_heads:
            membership_loss, team_points_loss = network.aux_losses(
                trunk_bt, seqs, is_action_bt
            )
            loss = loss + (
                self.oracle_membership_coeff * membership_loss
                + self.oracle_points_coeff * team_points_loss
            )
        return loss

    def _shadow_stats(self, g_emp, v_oracle, raw_advantages) -> dict:
        """Fill the shadow critic's values and lambda-returns, and return
        the update's paired sums against the oracle on the same action rows:
        squared error of each against the realized return, the per-row
        difference of the two (and its square, for a standard error), and
        the advantages each baseline gives the pick and play heads."""
        self._fill_oracle_values(network=self.shadow_critic, value_key="value_shadow")
        acts = [e for e in self.events if e["kind"] == "action"]
        rewards = np.array([e["reward"] for e in acts])
        dones = np.array([e["done"] for e in acts] + [False])
        v_shadow = np.array([e["value_shadow"] for e in acts])
        adv_shadow, ret_shadow = self._gae_1d(
            rewards, np.append(v_shadow, 0.0), dones, self.gamma, self.gae_lambda
        )
        for e, ret in zip(acts, ret_shadow):
            e["return_shadow"] = float(ret)
        se_oracle = (g_emp - v_oracle) ** 2
        se_shadow = (g_emp - v_shadow) ** 2
        diff = se_oracle - se_shadow
        out: dict[str, Any] = {
            "rows": int(len(acts)),
            "g_sum": float(g_emp.sum()),
            "g_sumsq": float((g_emp**2).sum()),
            "se_oracle": float(se_oracle.sum()),
            "se_shadow": float(se_shadow.sum()),
            "diff_sum": float(diff.sum()),
            "diff_sumsq": float((diff**2).sum()),
        }
        actions = np.array([e["action"] for e in acts])
        for head in ("pick", "play"):
            rows = np.isin(actions, self.action_groups[head])
            out[f"{head}_rows"] = int(rows.sum())
            for name, adv in (("oracle", raw_advantages), ("shadow", adv_shadow)):
                out[f"{head}_adv_sum_{name}"] = float(adv[rows].sum())
                out[f"{head}_adv_sumsq_{name}"] = float((adv[rows] ** 2).sum())
        return out

    def _forward_vectorized(self, states_input, masks_bt):
        """Vectorized forward pass for training with recurrent memory.

        Ragged segment lengths are handled by encode_sequences (it reads each
        sequence's true length); outputs at padded (b, t) positions are
        meaningless and every consumer must select rows via is_action_bt.

        Args:
            states_input: List of B sequences, each a list of observation dicts
            masks_bt: (B, T, action_size) action masks

        Returns:
            ForwardOutputs of (B, T, ...) actor/critic/aux-head tensors
        """
        B = len(states_input)
        T = masks_bt.size(1)

        # Initialize memory to zeros for each segment
        memory_init = torch.zeros((B, self.state_size), device=device)

        # Encode sequences with memory
        encoder_out_seq = self.encoder.encode_sequences(
            states_input, memory_in=memory_init, device=device
        )

        # Extract features (B, T, 256)
        features_bt = encoder_out_seq["features"]

        # Build hand_ids_bt (B, T, N) from dict states
        N = 8  # Maximum hand size
        hand_ids_bt = torch.zeros((B, T, N), dtype=torch.long, device=device)
        for b, seq in enumerate(states_input):
            for t, s in enumerate(seq):
                if t >= T:
                    break
                arr = torch.as_tensor(s["hand_ids"], dtype=torch.long, device=device)
                if arr.dim() == 1:
                    arr = arr.view(-1)
                hand_ids_bt[b, t, : min(N, arr.numel())] = arr[:N]

        # Flatten time dimension to reuse single helper, then reshape back
        flat_feat = features_bt.reshape(B * T, -1)
        flat_hand = hand_ids_bt.reshape(B * T, N)
        flat_mask = masks_bt.view(B * T, -1)
        # Token-less encoders emit no hand_tokens; their actors
        # ignore the argument.
        hand_tokens_bt = encoder_out_seq.get("hand_tokens")  # (B, T, N, d_token)
        flat_tokens = (
            hand_tokens_bt.reshape(B * T, N, -1) if hand_tokens_bt is not None else None
        )
        # Tokenread encoders additionally emit the full post-reasoning token
        # set for the actor's readout; other actors ignore the arguments.
        all_tokens_bt = encoder_out_seq.get("all_tokens")  # (B, T, N_all, d_token)
        all_mask_bt = encoder_out_seq.get("all_mask")  # (B, T, N_all)
        flat_all_tokens = (
            all_tokens_bt.reshape(B * T, all_tokens_bt.size(2), -1)
            if all_tokens_bt is not None
            else None
        )
        flat_all_mask = (
            all_mask_bt.reshape(B * T, -1) if all_mask_bt is not None else None
        )

        pick_context_bt = encoder_out_seq.get("pick_context")  # (B, T)
        flat_pick_context = (
            pick_context_bt.reshape(B * T) if pick_context_bt is not None else None
        )

        logits_flat = self.actor._build_logits_from_features(
            actor_features=flat_feat,
            hand_ids=flat_hand,
            card_embedding=self.encoder.card,
            hand_tokens=flat_tokens,
            action_mask=flat_mask,
            all_tokens=flat_all_tokens,
            all_mask=flat_all_mask,
            pick_context=flat_pick_context,
        )
        logits_bt = logits_flat.view(B, T, -1)

        # Critic values (dedicated deep trunk, decoupled from aux adapter;
        # token-readout critics override sequence_values to read all_tokens)
        values_bt = self.critic.sequence_values(encoder_out_seq)

        if self.critic.has_aux_heads:
            # Auxiliary preds share the shallow critic_adapter (gradients flow
            # to encoder); token-readout critics override the seam to feed the
            # adapter from their own attention readout.
            aux_feat_bt = self.critic.aux_sequence_features(encoder_out_seq)
            win_logits_bt = self.critic.win_logits(aux_feat_bt, encoder_out_seq)
            ret_pred_bt = self.critic.expected_returns(aux_feat_bt, encoder_out_seq)
            secret_logits_bt = self.critic.secret_partner_head(aux_feat_bt).squeeze(-1)
            points_pred_bt = self.critic.points_head(aux_feat_bt)
            seen_trump_mask_logits_bt = self.critic.seen_trump_mask_logits(
                aux_feat_bt, self.encoder.card
            )
            unseen_trump_higher_than_hand_logits_bt = (
                self.critic.unseen_trump_higher_than_hand_logits(aux_feat_bt)
            )
        else:
            # No-aux variants: shape-correct zero placeholders keep the
            # downstream flatten/stats plumbing unchanged; update() skips the
            # aux losses entirely, so these never contribute gradients.
            zeros_bt = values_bt.detach() * 0.0
            win_logits_bt = zeros_bt
            ret_pred_bt = zeros_bt
            secret_logits_bt = zeros_bt
            points_pred_bt = zeros_bt.unsqueeze(-1).expand(B, T, 5)
            seen_trump_mask_logits_bt = zeros_bt.unsqueeze(-1).expand(B, T, len(TRUMP))
            unseen_trump_higher_than_hand_logits_bt = zeros_bt

        return ForwardOutputs(
            logits_bt,
            values_bt,
            win_logits_bt,
            ret_pred_bt,
            secret_logits_bt,
            points_pred_bt,
            seen_trump_mask_logits_bt,
            unseen_trump_higher_than_hand_logits_bt,
        )

    @staticmethod
    def _flatten_action_steps(minibatch: MinibatchTensors, forward: ForwardOutputs):
        flat_mask = minibatch.is_action_bt.view(-1)
        if flat_mask.sum() == 0:
            return None

        def action_rows(tensor_bt):
            if tensor_bt.dim() == 4:
                return tensor_bt.view(-1, tensor_bt.size(-2), tensor_bt.size(-1))[
                    flat_mask
                ]
            if tensor_bt.dim() == 3:
                return tensor_bt.view(-1, tensor_bt.size(-1))[flat_mask]
            return tensor_bt.view(-1)[flat_mask]

        return FlattenedActionSteps(
            logits_flat=action_rows(forward.logits_bt),
            values_flat=action_rows(forward.values_bt),
            actions_flat=action_rows(minibatch.actions_bt),
            old_log_probs_flat=action_rows(minibatch.old_log_probs_bt),
            old_value_flat=action_rows(minibatch.old_value_bt),
            returns_flat=action_rows(minibatch.returns_bt),
            advantages_flat=action_rows(minibatch.advantages_bt),
            win_logits_flat=action_rows(forward.win_logits_bt),
            returns_pred_flat=action_rows(forward.returns_pred_bt),
            win_labels_flat=action_rows(minibatch.win_bt),
            final_returns_labels_flat=action_rows(minibatch.final_returns_bt),
            secret_logits_flat=action_rows(forward.secret_logits_bt),
            secret_labels_flat=action_rows(minibatch.secret_bt),
            seen_trump_mask_logits_flat=action_rows(forward.seen_trump_mask_logits_bt),
            seen_trump_mask_labels_flat=action_rows(minibatch.seen_trump_mask_bt),
            unseen_trump_higher_than_hand_logits_flat=action_rows(
                forward.unseen_trump_higher_than_hand_logits_bt
            ),
            unseen_trump_higher_than_hand_labels_flat=action_rows(
                minibatch.unseen_trump_higher_than_hand_bt
            ),
            has_search_flat=action_rows(minibatch.has_search_bt),
            search_target_flat=action_rows(minibatch.search_target_bt),
        )

    @staticmethod
    def _entropy_from_probs(sub):
        sub_norm = sub / (sub.sum(dim=1, keepdim=True) + 1e-8)
        return -(sub_norm * torch.log(sub_norm + 1e-8)).sum(dim=1).mean()

    def _head_entropies(
        self, probs_flat, pick_idx_t, partner_idx_t, bury_idx_t, play_idx_t
    ):
        probs_pick = probs_flat[:, pick_idx_t]
        probs_partner = probs_flat[:, partner_idx_t]
        probs_bury = probs_flat[:, bury_idx_t]
        probs_play = probs_flat[:, play_idx_t]
        return (
            self._entropy_from_probs(probs_pick),
            self._entropy_from_probs(probs_partner),
            self._entropy_from_probs(probs_bury),
            self._entropy_from_probs(probs_play),
        )

    def _per_head_weights(
        self,
        actions_flat,
        pick_idx_t,
        partner_idx_t,
        bury_idx_t,
        template,
    ):
        is_pick = torch.isin(actions_flat, pick_idx_t)
        is_partner = torch.isin(actions_flat, partner_idx_t)
        is_bury = torch.isin(actions_flat, bury_idx_t)
        is_play = ~(is_pick | is_partner | is_bury)

        count_pick = int(is_pick.sum().item())
        count_partner = int(is_partner.sum().item())
        count_bury = int(is_bury.sum().item())
        count_play = int(is_play.sum().item())
        total_count = float(count_pick + count_partner + count_bury + count_play)
        heads_present = int(
            (count_pick > 0) + (count_partner > 0) + (count_bury > 0) + (count_play > 0)
        )

        def per_head_weight(count: int) -> float:
            if heads_present == 0 or count == 0:
                return 0.0
            return total_count / (heads_present * float(count))

        w_pick = per_head_weight(count_pick)
        w_partner = per_head_weight(count_partner)
        w_bury = per_head_weight(count_bury)
        w_play = per_head_weight(count_play)

        head_weight = torch.ones_like(template)
        if w_pick > 0.0:
            head_weight[is_pick] = head_weight[is_pick] * w_pick
        else:
            head_weight[is_pick] = 0.0
        if w_partner > 0.0:
            head_weight[is_partner] = head_weight[is_partner] * w_partner
        else:
            head_weight[is_partner] = 0.0
        if w_bury > 0.0:
            head_weight[is_bury] = head_weight[is_bury] * w_bury
        else:
            head_weight[is_bury] = 0.0
        if w_play > 0.0:
            head_weight[is_play] = head_weight[is_play] * w_play
        else:
            head_weight[is_play] = 0.0

        return head_weight, is_pick, is_partner, is_bury

    def _actor_critic_losses(
        self,
        logits_flat,
        actions_flat,
        old_lp_flat,
        old_value_flat,
        values_flat,
        returns_flat,
        adv_flat,
        pick_idx_t,
        partner_idx_t,
        bury_idx_t,
        play_idx_t,
    ):
        # Build probabilities fresh from logits to avoid in-place softmax conflicts
        probs_all = F.softmax(logits_flat, dim=-1)

        dist = torch.distributions.Categorical(probs_all.clamp(min=1e-12))
        new_lp_flat = dist.log_prob(actions_flat)
        log_ratio = new_lp_flat - old_lp_flat
        kl_elements = torch.exp(log_ratio) - 1 - log_ratio
        approx_kl_t = kl_elements.mean()

        pick_entropy, partner_entropy, bury_entropy, play_entropy = (
            self._head_entropies(
                probs_all, pick_idx_t, partner_idx_t, bury_idx_t, play_idx_t
            )
        )
        entropy_term = (
            self.entropy_coeff_pick * pick_entropy
            + self.entropy_coeff_partner * partner_entropy
            + self.entropy_coeff_bury * bury_entropy
            + self.entropy_coeff_play * play_entropy
        )

        ratios = torch.exp(new_lp_flat - old_lp_flat)
        head_weight, is_pick, is_partner, is_bury = self._per_head_weights(
            actions_flat, pick_idx_t, partner_idx_t, bury_idx_t, ratios
        )

        eps_flat = torch.full_like(ratios, self.clip_epsilon_play)
        eps_flat[is_pick] = self.clip_epsilon_pick
        eps_flat[is_partner] = self.clip_epsilon_partner
        eps_flat[is_bury] = self.clip_epsilon_bury

        surr1 = ratios * adv_flat
        clipped = torch.clamp(ratios, 1 - eps_flat, 1 + eps_flat) * adv_flat
        pg_loss_elements = -torch.min(surr1, clipped)
        policy_loss = (pg_loss_elements * head_weight).mean()

        returns_target = returns_flat.view(-1)
        values_old = old_value_flat.view(-1)
        v_clipped = values_old + torch.clamp(
            values_flat - values_old, -self.value_clip_epsilon, self.value_clip_epsilon
        )
        critic_loss_unclipped = F.mse_loss(
            values_flat, returns_target, reduction="none"
        )
        critic_loss_clipped = F.mse_loss(v_clipped, returns_target, reduction="none")
        critic_elements = torch.max(critic_loss_unclipped, critic_loss_clipped)
        critic_loss = critic_elements.mean()

        actor_loss = policy_loss - entropy_term + self.kl_coef * approx_kl_t
        return (
            actor_loss,
            critic_loss,
            approx_kl_t,
            (pick_entropy, partner_entropy, bury_entropy, play_entropy),
        )

    def _compute_update_targets(self) -> UpdateTargets:
        """Stage (a) of update(): compute advantages/returns (GAE, or dual
        GAE when the oracle critic is active), write normalized advantages
        back into self.events, and gather the pre-loop diagnostics needed
        by the epoch loop and the final stats dict."""
        # Compute advantages and returns. In oracle mode the policy's
        # advantages come from the privileged critic (asymmetric
        # actor-critic); the limited critic's targets are computed from its
        # own rollout values either way (see compute_gae_dual).
        oracle_active = self.critic_mode == "oracle" and self.oracle_critic is not None
        oracle_stats = None
        if oracle_active:
            self._fill_oracle_values()
            advantages, returns = self.compute_gae_dual()
            if advantages.size:
                # Explained variance of each critic against the SAME target —
                # the empirical discounted return G (lambda=1 with zero
                # values) — the headline variance-reduction diagnostic.
                acts = [e for e in self.events if e["kind"] == "action"]
                rew = np.array([e["reward"] for e in acts])
                dns = np.array([e["done"] for e in acts] + [False])
                zeros = np.zeros(len(acts) + 1)
                _, g_emp = self._gae_1d(rew, zeros, dns, self.gamma, 1.0)
                v_ora = np.array([e["value_oracle"] for e in acts])
                v_lim = np.array([e["value"] for e in acts])
                var_g = float(np.var(g_emp)) + 1e-8
                oracle_stats: dict[str, Any] | None = {
                    "ev_oracle": float(1.0 - np.var(g_emp - v_ora) / var_g),
                    "ev_limited": float(1.0 - np.var(g_emp - v_lim) / var_g),
                }
                if self.shadow_critic is not None:
                    oracle_stats["shadow"] = self._shadow_stats(
                        g_emp, v_ora, advantages
                    )
        else:
            advantages, returns = self.compute_gae()

        # Store statistics before normalization
        raw_advantages = advantages.copy() if advantages.size else np.array([0.0])
        advantage_stats: dict[str, Any] = {
            "mean": float(np.mean(raw_advantages)),
            "std": float(np.std(raw_advantages)),
            "min": float(np.min(raw_advantages)),
            "max": float(np.max(raw_advantages)),
        }
        # Per-head RAW advantage std (diagnostic only; not used for
        # normalization). Advantages are normalized globally, so a head whose
        # raw std is small relative to the global std contributes a
        # correspondingly small policy-gradient after normalization -- the play
        # head's std vs pick's tells how far below the play-PG scale the play
        # entropy coefficient must sit to avoid an entropy-driven collapse to
        # uniform. ``advantages`` aligns 1:1 with the in-order action events.
        if advantages.size:
            groups = {k: set(v) for k, v in self.action_groups.items()}
            head_advs: dict[str, list] = {k: [] for k in groups}
            action_events = (e for e in self.events if e.get("kind") == "action")
            for e, adv in zip(action_events, raw_advantages):
                for k, s in groups.items():
                    if e["action"] in s:
                        head_advs[k].append(adv)
                        break
            advantage_stats["head_std"] = {
                k: (float(np.std(v)) if v else 0.0) for k, v in head_advs.items()
            }
            advantage_stats["head_n"] = {k: len(v) for k, v in head_advs.items()}

        value_target_stats = {
            "mean": float(np.mean(returns)) if advantages.size else 0.0,
            "std": float(np.std(returns)) if advantages.size else 0.0,
            "min": float(np.min(returns)) if advantages.size else 0.0,
            "max": float(np.max(returns)) if advantages.size else 0.0,
        }

        # Normalize advantages and write back into events so the loss uses normalized values
        if advantages.size:
            adv_mean = advantages.mean()
            adv_std = advantages.std() + 1e-8
            for e in self.events:
                if e.get("kind") == "action":
                    e["advantage"] = float((e["advantage"] - adv_mean) / adv_std)

        return UpdateTargets(
            oracle_active=oracle_active,
            oracle_stats=oracle_stats,
            advantage_stats=advantage_stats,
            value_target_stats=value_target_stats,
        )

    def _update_minibatch(
        self,
        batch,
        kinds,
        minibatch,
        flat,
        points_pred_bt,
        oracle_active,
        pick_idx_tensor_static,
        partner_idx_tensor_static,
        bury_idx_tensor_static,
        play_idx_tensor_static,
        acc,
        defer_step=False,
        loss_scale=1.0,
        measure_norm_entropy=False,
    ):
        """Per-minibatch body of the stage-(b) epoch loop in
        _run_update_epochs: losses, then backward + grad clip + optimizer
        step for up to three optimizers. Mutates ``acc`` in place; the
        caller owns the early-stop check.

        ``defer_step`` (gradient accumulation): backward WITHOUT zeroing
        or stepping — the caller zeroes once per epoch and steps once
        after the minibatch loop, so the applied step is the full-buffer
        gradient while per-forward activation memory stays bounded by
        ``batch_size``. ``loss_scale`` (rows in this minibatch / rows in
        the buffer) converts the sum of per-minibatch mean losses into
        the full-buffer mean."""
        # Record PICK/PASS advantages across minibatches
        with torch.no_grad():
            pick_mask_specific = flat.actions_flat == self.pick_action_index
            if pick_mask_specific.any():
                acc.pick_adv_sum += (
                    flat.advantages_flat[pick_mask_specific].sum().item()
                )
                acc.pick_adv_count += int(pick_mask_specific.sum().item())
            pass_mask_specific = flat.actions_flat == self.pass_action_index
            if pass_mask_specific.any():
                acc.pass_adv_sum += (
                    flat.advantages_flat[pass_mask_specific].sum().item()
                )
                acc.pass_adv_count += int(pass_mask_specific.sum().item())

        # Losses and metrics
        (
            actor_loss,
            critic_loss,
            approx_kl_t,
            (pick_entropy, partner_entropy, bury_entropy, play_entropy),
        ) = self._actor_critic_losses(
            flat.logits_flat,
            flat.actions_flat,
            flat.old_log_probs_flat,
            flat.old_value_flat,
            flat.values_flat,
            flat.returns_flat,
            flat.advantages_flat,
            pick_idx_tensor_static,
            partner_idx_tensor_static,
            bury_idx_tensor_static,
            play_idx_tensor_static,
        )
        acc.last_approx_kl = float(approx_kl_t.item())

        acc.value_loss_sum += critic_loss.detach().item()
        acc.value_loss_count += 1

        # Entropy accumulation
        acc.ent_pick_sum += pick_entropy.detach().item()
        acc.ent_partner_sum += partner_entropy.detach().item()
        acc.ent_bury_sum += bury_entropy.detach().item()
        acc.ent_play_sum += play_entropy.detach().item()
        acc.ent_batches += 1

        # Normalized-entropy telemetry (adaptive-entropy Phase 1): per-node
        # policy entropy over the LEGAL action set, normalized by its maximum
        # ln(n_legal), grouped by the acting head. Measured only on the FIRST
        # epoch (theta_old — the behavior policy), so the reading matches what
        # an offline probe of the last checkpoint measures and can seed a
        # target-entropy controller "bumplessly" (initialize the setpoint at
        # the measured operating point; Astrom & Wittenmark, Adaptive Control,
        # 2nd ed. 1995). Controlling measured entropy against a target rather
        # than hand-scheduling the coefficient follows SAC's automatic
        # temperature adjustment (Haarnoja et al., arXiv:1812.05905; discrete
        # form Christodoulou, arXiv:1910.07207, where targets are naturally
        # expressed as a fraction of max entropy). Forced moves
        # (n_legal == 1) are excluded: their H/H_max is 0/0.
        if measure_norm_entropy:
            with torch.no_grad():
                masks_flat = minibatch.masks_bt.view(-1, minibatch.masks_bt.size(-1))[
                    minibatch.is_action_bt.view(-1)
                ]
                n_legal = masks_flat.sum(dim=1).float()
                p = F.softmax(flat.logits_flat, dim=-1) * masks_flat.float()
                h = -(p * torch.log(p.clamp(min=1e-12))).sum(dim=1)
                eligible = n_legal >= 2
                h_norm = torch.zeros_like(h)
                h_norm[eligible] = h[eligible] / torch.log(n_legal[eligible])
                is_pick_row = torch.isin(flat.actions_flat, pick_idx_tensor_static)
                is_partner_row = torch.isin(
                    flat.actions_flat, partner_idx_tensor_static
                )
                is_bury_row = torch.isin(flat.actions_flat, bury_idx_tensor_static)
                head_rows = {
                    "pick": is_pick_row,
                    "partner": is_partner_row,
                    "bury": is_bury_row,
                    "play": ~(is_pick_row | is_partner_row | is_bury_row),
                }
                for head, rows in head_rows.items():
                    sel = rows & eligible
                    n = int(sel.sum().item())
                    if n:
                        acc.ent_norm_sums[head] += float(h_norm[sel].sum().item())
                        acc.ent_norm_rows[head] += n
                        acc.ent_soft_rows[head] += int(
                            (h_norm[sel] > SOFTBAND_HNORM).sum().item()
                        )

        # Auxiliary losses (skipped entirely for critics built without
        # aux heads: the placeholder logits carry no gradients, so the
        # losses would be meaningless constants anyway).
        if self.critic.has_aux_heads:
            win_loss = F.binary_cross_entropy_with_logits(
                flat.win_logits_flat, flat.win_labels_flat
            )
            return_loss = F.smooth_l1_loss(
                flat.returns_pred_flat / RETURN_SCALE,
                flat.final_returns_labels_flat / RETURN_SCALE,
            )
            secret_loss = F.binary_cross_entropy_with_logits(
                flat.secret_logits_flat, flat.secret_labels_flat
            )
            # Per-player points auxiliary loss (regression on per-seat totals, 0–120)
            # points_pred_flat and labels are (N, 5); smooth L1 stabilizes training.
            points_pred_flat = points_pred_bt.view(-1, points_pred_bt.size(-1))[
                minibatch.is_action_bt.view(-1)
            ]
            points_labels_flat = minibatch.points_bt.view(
                -1, minibatch.points_bt.size(-1)
            )[minibatch.is_action_bt.view(-1)]
            points_loss = F.smooth_l1_loss(
                points_pred_flat / POINTS_SCALE,
                points_labels_flat / POINTS_SCALE,
            )

            seen_trump_mask_loss = F.binary_cross_entropy_with_logits(
                flat.seen_trump_mask_logits_flat,
                flat.seen_trump_mask_labels_flat,
            )
            unseen_trump_higher_than_hand_loss = F.binary_cross_entropy_with_logits(
                flat.unseen_trump_higher_than_hand_logits_flat,
                flat.unseen_trump_higher_than_hand_labels_flat,
            )
        else:
            aux_zero = torch.zeros((), device=device)
            win_loss = aux_zero
            return_loss = aux_zero
            secret_loss = aux_zero
            points_loss = aux_zero
            seen_trump_mask_loss = aux_zero
            unseen_trump_higher_than_hand_loss = aux_zero
        acc.win_loss_sum += win_loss.detach().item()
        acc.win_loss_count += 1
        acc.return_loss_sum += return_loss.detach().item()
        acc.return_loss_count += 1
        acc.secret_loss_sum += secret_loss.detach().item()
        acc.secret_loss_count += 1
        acc.points_loss_sum += points_loss.detach().item()
        acc.points_loss_count += 1
        acc.seen_trump_mask_loss_sum += seen_trump_mask_loss.detach().item()
        acc.seen_trump_mask_loss_count += 1
        acc.unseen_trump_higher_than_hand_loss_sum += (
            unseen_trump_higher_than_hand_loss.detach().item()
        )
        acc.unseen_trump_higher_than_hand_loss_count += 1

        # Oracle value loss: with-grad forward of the privileged
        # critic on the same minibatch, clipped-MSE against its own
        # lambda-returns (same form as the limited critic's loss).
        # Its graph is disjoint from encoder/actor/critic, so sharing
        # total_loss.backward() cannot leak privileged gradients into
        # the policy trunk.
        # Privileged critics: each one's graph is disjoint from the policy
        # stack and from the other's, and each takes its own backward, so
        # privileged gradients cannot reach the policy trunk and a shadow
        # critic cannot reach anything.
        privileged_losses = []
        if oracle_active:
            t_fwd = time.time()
            for critic in self.privileged_critics():
                privileged_losses.append(
                    (
                        critic,
                        self._privileged_value_loss(
                            critic, batch, kinds, minibatch.is_action_bt
                        ),
                    )
                )
            acc.forward_time += time.time() - t_fwd
            acc.oracle_loss_sum += privileged_losses[0][1].detach().item()
            acc.oracle_loss_count += 1

        # Backward + step per minibatch
        t_bwd = time.time()
        total_loss = (
            actor_loss
            + self.value_loss_coeff * critic_loss
            + self.win_loss_coeff * win_loss
            + self.return_loss_coeff * return_loss
            + self.secret_loss_coeff * secret_loss
            + self.points_loss_coeff * points_loss
            + self.seen_trump_mask_loss_coeff * seen_trump_mask_loss
            + self.unseen_trump_higher_than_hand_loss_coeff
            * unseen_trump_higher_than_hand_loss
        )
        if defer_step:
            (total_loss * loss_scale).backward()
            for _, loss in privileged_losses:
                (self.oracle_value_loss_coeff * loss * loss_scale).backward()
            acc.backward_time += time.time() - t_bwd
            return
        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()
        total_loss.backward()
        for critic, loss in privileged_losses:
            critic.optimizer.zero_grad()
            (self.oracle_value_loss_coeff * loss).backward()
        acc.backward_time += time.time() - t_bwd

        t_step = time.time()
        self._clip_and_step(oracle_active)
        acc.step_time += time.time() - t_step
        acc.optimizer_steps += 1

    def _clip_and_step(self, oracle_active):
        self.optimizer_steps_total += 1
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), self.max_grad_norm)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()
        self.critic_optimizer.step()
        if oracle_active:
            for critic in self.privileged_critics():
                torch.nn.utils.clip_grad_norm_(
                    critic.network.parameters(), self.max_grad_norm
                )
                critic.optimizer.step()

    def _run_update_epochs(
        self, epochs, batch_size, oracle_active, grad_accum=False
    ) -> "_UpdateEpochAccumulator":
        """Stage (b) of update(): static index tensors + segment prep, then
        the epoch/minibatch loop (forward, per-minibatch losses/backward/
        step via _update_minibatch). Returns the accumulated scalars.

        ``grad_accum``: accumulate minibatch gradients (row-fraction
        scaled) across the epoch and apply ONE optimizer step per epoch —
        the full-buffer step of the batch-SNR design with activation
        memory bounded by ``batch_size``. The KL early-stop is then
        evaluated between epochs (a mid-epoch break would abandon
        accumulated gradients)."""
        # Build static views and segments
        t_build_start = time.time()
        states, masks_t, kinds = self._prepare_training_views()
        segments = self._segments_from_events(kinds)

        # Precompute static index tensors once
        pick_idx_tensor_static = torch.tensor(self.action_groups["pick"], device=device)
        partner_idx_tensor_static = torch.tensor(
            self.action_groups["partner"], device=device
        )
        bury_idx_tensor_static = torch.tensor(self.action_groups["bury"], device=device)
        play_idx_tensor_static = torch.tensor(self.action_groups["play"], device=device)

        t_build_end = time.time()

        # Training epochs – vectorized by batching segments
        acc = _UpdateEpochAccumulator()
        acc.build_s = t_build_end - t_build_start

        total_rows = sum(1 for k in kinds if k == "action")

        for epoch_idx in range(epochs):
            if not segments:
                break
            perm = torch.randperm(len(segments))
            if grad_accum:
                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                if oracle_active:
                    for critic in self.privileged_critics():
                        critic.optimizer.zero_grad()
            stepped_any = False
            for mb_start in range(0, len(segments), batch_size):
                batch_idxs = perm[mb_start : mb_start + batch_size].tolist()
                batch = [segments[i] for i in batch_idxs]
                if len(batch) == 0:
                    continue

                minibatch = self._build_minibatch_tensors(batch, states, masks_t, kinds)

                # Vectorized forward
                t_fwd = time.time()
                forward = self._forward_vectorized(
                    minibatch.states_seqs, minibatch.masks_bt
                )
                acc.forward_time += time.time() - t_fwd

                flat = self._flatten_action_steps(minibatch, forward)
                if flat is None:
                    continue

                mb_rows = int(minibatch.is_action_bt.sum().item())
                self._update_minibatch(
                    batch,
                    kinds,
                    minibatch,
                    flat,
                    forward.points_pred_bt,
                    oracle_active,
                    pick_idx_tensor_static,
                    partner_idx_tensor_static,
                    bury_idx_tensor_static,
                    play_idx_tensor_static,
                    acc,
                    defer_step=grad_accum,
                    loss_scale=(mb_rows / max(total_rows, 1)) if grad_accum else 1.0,
                    measure_norm_entropy=(epoch_idx == 0),
                )
                stepped_any = True

                # Early stop further updates in this epoch if KL exceeds
                # threshold (per-step mode only; in grad-accum mode a
                # mid-epoch break would abandon accumulated gradients).
                if (
                    not grad_accum
                    and self.target_kl is not None
                    and acc.last_approx_kl > self.target_kl
                ):
                    acc.early_stop_triggered = True
                    break

            if grad_accum and stepped_any:
                t_step = time.time()
                self._clip_and_step(oracle_active)
                acc.step_time += time.time() - t_step
                acc.optimizer_steps += 1
                if self.target_kl is not None and acc.last_approx_kl > self.target_kl:
                    acc.early_stop_triggered = True

            if acc.early_stop_triggered:
                break

        return acc

    def _oracle_extra_epochs(self, extra_epochs, batch_size):
        """Oracle-regression-only passes after the main update epochs.

        The oracle critic has its own encoder, so these steps touch no
        policy or limited-critic parameter — a pure step-count lever for
        the fresh-oracle transient at large update intervals, free of PPO
        staleness concerns (supervised regression on this buffer's
        lambda-return targets). Per-minibatch oracle optimizer steps;
        deliberately NOT counted in ``optimizer_steps_total``, which
        tracks policy-path steps for step-matched comparisons."""
        _, _, kinds = self._prepare_training_views()
        segments = self._segments_from_events(kinds)
        if not segments:
            return
        for _ in range(extra_epochs):
            perm = torch.randperm(len(segments))
            for mb_start in range(0, len(segments), batch_size):
                batch_idxs = perm[mb_start : mb_start + batch_size].tolist()
                batch = [segments[i] for i in batch_idxs]
                if not batch:
                    continue
                lengths = [t_end - s + 1 for (s, t_end) in batch]
                is_action_bt = torch.zeros(
                    (len(batch), max(lengths)), dtype=torch.bool, device=device
                )
                for b, (s, t_end) in enumerate(batch):
                    for t in range(lengths[b]):
                        if kinds[s + t] == "action":
                            is_action_bt[b, t] = True
                for critic in self.privileged_critics():
                    loss = self._privileged_value_loss(
                        critic, batch, kinds, is_action_bt
                    )
                    critic.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        critic.network.parameters(), self.max_grad_norm
                    )
                    critic.optimizer.step()

    def _collect_update_stats(self, t_update_start, targets, acc) -> dict:
        """Stage (c) of update(): assemble the returned stats dict from the
        stage-(a) diagnostics (``targets``) and the stage-(b) accumulated
        scalars (``acc``)."""
        transitions = sum(1 for e in self.events if e["kind"] == "action")

        oracle_stats = targets.oracle_stats
        if oracle_stats is not None:
            oracle_stats["value_loss"] = self.oracle_value_loss_coeff * (
                acc.oracle_loss_sum / max(acc.oracle_loss_count, 1)
            )

        # Clear storage
        self.reset_storage()

        # Return training statistics
        t_end = time.time()
        timing = {
            "build_s": acc.build_s,
            "forward_s": acc.forward_time,
            "backward_s": acc.backward_time,
            "step_s": acc.step_time,
            "total_update_s": t_end - t_update_start,
            "optimizer_steps": acc.optimizer_steps,
        }
        return {
            "advantage_stats": targets.advantage_stats,
            "value_target_stats": targets.value_target_stats,
            "oracle": oracle_stats,
            "num_transitions": transitions,
            "optimizer_steps_total": self.optimizer_steps_total,
            "approx_kl": acc.last_approx_kl,
            "early_stop": acc.early_stop_triggered,
            "timing": timing,
            "head_entropy": {
                "pick": (acc.ent_pick_sum / acc.ent_batches)
                if acc.ent_batches > 0
                else 0.0,
                "partner": (acc.ent_partner_sum / acc.ent_batches)
                if acc.ent_batches > 0
                else 0.0,
                "bury": (acc.ent_bury_sum / acc.ent_batches)
                if acc.ent_batches > 0
                else 0.0,
                "play": (acc.ent_play_sum / acc.ent_batches)
                if acc.ent_batches > 0
                else 0.0,
            },
            # theta_old per-node H/ln(n_legal) means (None when a head had no
            # multi-legal rows this buffer); row-weighted, first epoch only —
            # see the measurement block in _update_minibatch.
            "head_entropy_norm": {
                head: (
                    (acc.ent_norm_sums[head] / acc.ent_norm_rows[head])
                    if acc.ent_norm_rows[head] > 0
                    else None
                )
                for head in ("pick", "partner", "bury", "play")
            },
            "head_entropy_norm_rows": dict(acc.ent_norm_rows),
            # Fraction of eligible nodes with H_norm > SOFTBAND_HNORM: the
            # decision-boundary-band health gauge (see constant docstring).
            "head_softband": {
                head: (
                    (acc.ent_soft_rows[head] / acc.ent_norm_rows[head])
                    if acc.ent_norm_rows[head] > 0
                    else None
                )
                for head in ("pick", "partner", "bury", "play")
            },
            "pick_pass_adv": {
                "pick_mean": (acc.pick_adv_sum / acc.pick_adv_count)
                if acc.pick_adv_count > 0
                else 0.0,
                "pick_count": acc.pick_adv_count,
                "pass_mean": (acc.pass_adv_sum / acc.pass_adv_count)
                if acc.pass_adv_count > 0
                else 0.0,
                "pass_count": acc.pass_adv_count,
            },
            # Unweighted per-minibatch means of the aux losses: comparable
            # across coefficient settings (the trainer logs these).
            "aux_losses_raw": {
                "win": acc.win_loss_sum / max(acc.win_loss_count, 1),
                "return": acc.return_loss_sum / max(acc.return_loss_count, 1),
                "points": acc.points_loss_sum / max(acc.points_loss_count, 1),
                "secret_partner": acc.secret_loss_sum / max(acc.secret_loss_count, 1),
                "seen_trump_mask": (
                    acc.seen_trump_mask_loss_sum
                    / max(acc.seen_trump_mask_loss_count, 1)
                ),
                "unseen_trump_higher_than_hand": (
                    acc.unseen_trump_higher_than_hand_loss_sum
                    / max(acc.unseen_trump_higher_than_hand_loss_count, 1)
                ),
            },
            "critic_losses": {
                "value": self.value_loss_coeff
                * (acc.value_loss_sum / max(acc.value_loss_count, 1)),
                "win": self.win_loss_coeff
                * (acc.win_loss_sum / max(acc.win_loss_count, 1)),
                "return": self.return_loss_coeff
                * (acc.return_loss_sum / max(acc.return_loss_count, 1)),
                "points": self.points_loss_coeff
                * (acc.points_loss_sum / max(acc.points_loss_count, 1)),
                "secret_partner": self.secret_loss_coeff
                * (acc.secret_loss_sum / max(acc.secret_loss_count, 1)),
                "seen_trump_mask": self.seen_trump_mask_loss_coeff
                * (
                    acc.seen_trump_mask_loss_sum
                    / max(acc.seen_trump_mask_loss_count, 1)
                ),
                "unseen_trump_higher_than_hand": self.unseen_trump_higher_than_hand_loss_coeff
                * (
                    acc.unseen_trump_higher_than_hand_loss_sum
                    / max(acc.unseen_trump_higher_than_hand_loss_count, 1)
                ),
            },
        }

    def update(
        self,
        epochs=6,
        batch_size=256,
        grad_accum=False,
        oracle_extra_epochs=0,
    ):
        """Update actor and critic networks using PPO with recurrent unrolling.
        Includes performance optimisations and per-update timing logs.

        ``grad_accum``: accumulate gradients across the epoch's minibatches
        and step once per epoch (full-buffer step, bounded memory). Default
        False preserves the historical per-minibatch stepping exactly.
        ``oracle_extra_epochs``: additional oracle-regression-only passes
        after the main epochs (see _oracle_extra_epochs). Default 0.
        """
        t_update_start = time.time()
        if len(self.events) == 0:
            return {}

        targets = self._compute_update_targets()
        acc = self._run_update_epochs(
            epochs, batch_size, targets.oracle_active, grad_accum=grad_accum
        )
        if oracle_extra_epochs > 0 and targets.oracle_active:
            self._oracle_extra_epochs(oracle_extra_epochs, batch_size)
        return self._collect_update_stats(t_update_start, targets, acc)

    def save(self, filepath):
        """Save model parameters.

        Oracle-mode agents additionally persist the privileged critic under
        OPTIONAL keys; every existing checkpoint consumer ignores them.
        ``optimizer_steps_total`` is likewise optional (0 when absent), so
        limited-mode saves stay load-compatible with every historical
        consumer."""
        critic_state = self.critic.state_dict()
        if self.critic.value_trunk is getattr(self.critic, "critic_adapter", None):
            # Shim-aliased agent (see _apply_legacy_value_trunk_shim): the
            # aliased module serializes under BOTH prefixes, and the shallow
            # value_trunk.* copies would half-load into a fresh deep trunk on
            # reload. Strip them so the re-save is canonical legacy format,
            # which the shim recognizes.
            critic_state = {
                k: v for k, v in critic_state.items() if not k.startswith("value_trunk")
            }
        payload = {
            "arch": self.arch_name,
            "gamma": self.gamma,
            "encoder_state_dict": self.encoder.state_dict(),
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": critic_state,
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "optimizer_steps_total": self.optimizer_steps_total,
        }
        if self.oracle_critic is not None:
            payload["critic_mode"] = self.critic_mode
            payload["oracle_state_dict"] = self.oracle_critic.state_dict()
            payload["oracle_optimizer"] = self.oracle_optimizer.state_dict()
            payload["oracle_aux_heads"] = self.oracle_critic.has_aux_heads
        if self.shadow_critic is not None:
            payload["shadow_state_dict"] = self.shadow_critic.state_dict()
            payload["shadow_optimizer"] = self.shadow_optimizer.state_dict()
        torch.save(payload, filepath)

    def _apply_legacy_value_trunk_shim(self, critic_state_dict, missing) -> bool:
        """Inference-compatibility shim for pre-value_trunk checkpoints.

        Older checkpoints (e.g. the pfsp-ppo-30M-baseline tag,
        models/pfsp-swish-30m.pt) predate the dedicated deep ``value_trunk``
        and trained the value head off ``critic_adapter`` directly. A naive
        strict=False load leaves the new ``value_trunk.*`` at random init, so
        ``forward`` bootstraps the value off noise (~uncorrelated with the
        trained value fn) -- silently corrupting any ISMCTS critic bootstrap.
        Detect that case and re-point the value path at the trained
        ``critic_adapter`` so legacy checkpoints evaluate exactly as they
        were trained. Returns True when the shim fired.

        Two checkpoint signatures qualify:
        * the original legacy format: no ``value_trunk.*`` keys at all;
        * an aliased re-save: a shimmed agent saved again by a save() that
          predates the value_trunk strip (e.g. the league seeding path
          re-persisting loaded members), so the aliased module serialized
          under both prefixes -- ``value_trunk.*`` exists but is a shallow
          copy of ``critic_adapter.*`` (no deep ``value_trunk.3``).
        One rule covers both: every ``value_trunk.*`` key the checkpoint
        does have must be tensor-equal to its ``critic_adapter.*``
        counterpart (vacuously true for the original format). A genuinely
        truncated deep-trunk checkpoint fails the equality and still warns."""
        if not any(k.startswith("value_trunk") for k in missing):
            return False
        adapter = getattr(self.critic, "critic_adapter", None)
        if adapter is None or not any(
            k.startswith("critic_adapter.") for k in critic_state_dict
        ):
            return False
        prefix = "value_trunk."
        for k, v in critic_state_dict.items():
            if not k.startswith(prefix):
                continue
            twin = critic_state_dict.get("critic_adapter." + k[len(prefix) :])
            if twin is None or not torch.equal(v, twin):
                return False
        self.critic.value_trunk = adapter
        return True

    def load_network_states(self, checkpoint, source: str = "<checkpoint>"):
        """Copy encoder/actor/critic tensors from a checkpoint payload and
        reset per-player memories.

        The single network-load path: both full checkpoint loads
        (``PPOAgent.load``) and the league workers' weight refreshes
        (league_worker.league_worker_play) go through here, so the non-strict
        critic handling and the legacy value_trunk shim cannot drift apart.
        ``source`` only labels the printed diagnostics."""
        self.encoder.load_state_dict(checkpoint["encoder_state_dict"])
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        missing, unexpected = self.critic.load_state_dict(
            checkpoint["critic_state_dict"], strict=False
        )
        if self._apply_legacy_value_trunk_shim(
            checkpoint["critic_state_dict"], missing
        ):
            print(
                f"Note: {source} carries no trained value_trunk; routing the value "
                f"head through the trained critic_adapter (legacy critic compatibility)."
            )
        elif missing or unexpected:
            print(
                f"Warning: critic load mismatch for {source}: "
                f"missing={list(missing)} unexpected={list(unexpected)}"
            )
        # Optional payload extras (league worker weight refreshes carry them
        # when the main agent trains with an oracle critic / non-default
        # gamma, so worker-side ISMCTS teachers stay calibrated — oracle
        # leaves and search discounting match the main process).
        if self.oracle_critic is not None and "oracle_state_dict" in checkpoint:
            # Aux heads may be present on one side only; any other mismatch
            # raises (load_oracle_state).
            load_oracle_state(self.oracle_critic, checkpoint["oracle_state_dict"])
        if "gamma" in checkpoint:
            self.gamma = float(checkpoint["gamma"])
        self._player_memories = {}

    def load(self, filepath, load_optimizers: bool = True, checkpoint=None):
        """Load model parameters.

        Parameters
        ----------
        filepath : str
            Path to checkpoint file
        load_optimizers : bool
            If True, also loads optimizer states. For population/inference agents,
            pass False to skip optimizer loading entirely.
        checkpoint : dict, optional
            A checkpoint already read via ``torch.load``. Lets callers that
            build many agents from one file (e.g. the game server) skip the
            per-agent disk read; ``load_state_dict`` copies tensors, so agents
            never alias the shared checkpoint.
        """
        if checkpoint is None:
            checkpoint = torch.load(filepath, map_location=device)

        # Architecture guard: refuse to copy tensors across architecture
        # variants. Checkpoints predating the registry carry no "arch" key
        # and are, by construction, the full architecture.
        # Restore the training-time discount when the checkpoint recorded it.
        # Checkpoints predating gamma persistence (2026-08) keep the
        # constructor default; trainers that override gamma via CLI do so
        # AFTER load, so their override still wins. Search-time consumers
        # (ISMCTS leaf/terminal discounting) read agent.gamma, so a loaded
        # agent must carry the gamma its critic was trained against.
        if "gamma" in checkpoint:
            self.gamma = float(checkpoint["gamma"])

        ckpt_arch = checkpoint.get("arch", "full")
        if ckpt_arch != self.arch_name:
            raise ValueError(
                f"Checkpoint arch '{ckpt_arch}' does not match agent arch "
                f"'{self.arch_name}' ({filepath}). Construct the agent with "
                f"arch='{ckpt_arch}' or use ppo.load_agent()."
            )

        self.load_network_states(checkpoint, source=str(filepath))
        self.optimizer_steps_total = int(checkpoint.get("optimizer_steps_total", 0))

        # Oracle critic: optional checkpoint keys. An oracle-mode agent
        # resuming a limited checkpoint keeps its fresh-init oracle — the
        # expected baseline→oracle warm start. Limited agents ignore the keys.
        if self.oracle_critic is not None:
            if "oracle_state_dict" in checkpoint:
                self.oracle_loaded_from_checkpoint = True
                # A headed oracle may warm-start from a pre-head checkpoint
                # (fresh-init heads) and a headless one may consume a headed
                # checkpoint (heads dropped); anything else raises.
                missing, unexpected = load_oracle_state(
                    self.oracle_critic, checkpoint["oracle_state_dict"]
                )
                if missing:
                    print(
                        "Note: oracle checkpoint has no aux heads; heads start fresh."
                    )
                if unexpected:
                    print(
                        "Note: dropping oracle aux-head weights (agent "
                        "built without heads)."
                    )
            else:
                print(
                    f"Note: {filepath} has no oracle critic; warm-starting the "
                    "oracle value network from fresh init."
                )

        # Optimizers: best-effort restore; fall back to fresh states if shapes changed
        if load_optimizers:
            try:
                self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
                self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
                # Refresh LR ratios after loading optimizer state (ratios may have changed)
                self._actor_lr_ratios = self._capture_actor_lr_ratios()
            except ValueError as e:
                print(f"Warning: could not load optimizer state from {filepath}: {e}")
            if self.oracle_optimizer is not None and "oracle_optimizer" in checkpoint:
                try:
                    self.oracle_optimizer.load_state_dict(
                        checkpoint["oracle_optimizer"]
                    )
                except ValueError as e:
                    print(
                        f"Warning: could not load oracle optimizer state from "
                        f"{filepath}: {e}"
                    )


def load_agent(
    filepath,
    *,
    load_optimizers: bool = False,
    checkpoint=None,
) -> "PPOAgent":
    """Construct a PPOAgent matching a checkpoint's recorded metadata.

    Reads the checkpoint once, extracts the architecture name (``arch``,
    default "full" for pre-registry checkpoints) and ``critic_mode``
    (default "limited"), builds the matching agent, and loads the weights.
    This is the canonical loader for eval tooling, league members, and the
    game server — anywhere the caller does not already know the arch.
    """
    from sheepshead.game import ACTIONS

    if checkpoint is None:
        checkpoint = torch.load(filepath, map_location=device)
    arch = checkpoint.get("arch", "full")
    critic_mode = checkpoint.get("critic_mode", "limited")
    agent = PPOAgent(
        len(ACTIONS),
        critic_mode=critic_mode,
        arch=arch,
        oracle_aux_heads=bool(checkpoint.get("oracle_aux_heads", False)),
    )
    agent.load(filepath, load_optimizers=load_optimizers, checkpoint=checkpoint)
    return agent
