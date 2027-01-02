"""ArchitectureSpec, the factory helpers, and every registered entry.

See the package docstring (architectures/__init__.py) for the design
contract. Entries moved verbatim from the single-file architectures.py."""

from dataclasses import dataclass
from typing import Any, Callable, Dict

import torch.nn as nn

from sheepshead.agent.encoder import CardEmbeddingConfig, CardReasoningEncoder
from sheepshead.agent.observation import (
    LEGACY_PICK_SEAT_SURGERY,
    LEGACY_PICKER_MEMORY,
    LEGACY_SEATLESS_RECALL,
    LegacyObservation,
)
from sheepshead.agent.oracle import (
    HistoryOracleValueNetwork,
    OracleClass,
    OracleValueNetwork,
    SuitSymmetricOracleValueNetwork,
)

from .actors import MultiHeadRecurrentActorNetwork
from .critics import RecurrentCriticNetwork
from .encoders import (
    PickSeatRecallEncoder,
    RecallEncoder,
    SharedReadoutEncoder,
    SuitSymmetricEncoder,
)


@dataclass(frozen=True)
class ArchitectureSpec:
    """Named bundle of network factories consumed by PPOAgent.__init__.

    The actor/critic network classes live in .actors / .critics (imported
    at module top, no cycle with ppo.py — ppo.py imports the registry, the
    registry never imports ppo). Factories must not perform any
    RNG-consuming work beyond the network constructions themselves:
    PPOAgent relies on construction order (encoder -> actor -> critic) for
    seeded reproducibility.
    """

    name: str
    description: str
    build_encoder: Callable[[], nn.Module]
    build_actor: Callable[..., nn.Module]
    build_critic: Callable[[nn.Module], nn.Module]
    # Declarative metadata only; the runtime truth is the built critic's
    # has_aux_heads attribute. sheepshead/tests/agent/test_arch_golden.py welds
    # the two (and the aux modules' state_dict presence) together for every
    # entry.
    has_aux_heads: bool = True
    # Observation contract (agent/observation.py): how this architecture's
    # observation differs from the current one. None means it reads the
    # current observation; every entry trained on an older one pins its era
    # here. Declarative; the runtime truth for the keys is
    # encoder.observation_keys(), and the golden test welds the two.
    legacy_observation: LegacyObservation | None = None
    # The privileged (oracle) critic's layout, agent/oracle.py: the class,
    # called with ``use_aux_heads``. Built only by an agent in oracle critic
    # mode; collection reads its ``uses_event_frames`` whether or not an
    # oracle is built (league workers act in limited mode).
    build_oracle: OracleClass = OracleValueNetwork


# ---------------------------------------------------------------------------
# Shared factory helpers
# ---------------------------------------------------------------------------


def _pointer_actor(action_size, action_groups, encoder, mappings):
    return MultiHeadRecurrentActorNetwork(
        action_size,
        action_groups,
        d_card=encoder.d_card_dim,
        d_token=encoder.d_token_dim,
        d_model=encoder.d_model,
        **mappings,
    )


def _bilinear_pointer_actor(action_size, action_groups, encoder, mappings):
    """The pointer actor plus the zero-initialized bilinear state x card
    term (CE_Teacher_Design §20.9); loads a plain pointer-actor
    checkpoint bit-identically via research/migrate_arch_checkpoint.py."""
    return MultiHeadRecurrentActorNetwork(
        action_size,
        action_groups,
        d_card=encoder.d_card_dim,
        d_token=encoder.d_token_dim,
        d_model=encoder.d_model,
        bilinear_pointer=True,
        **mappings,
    )


def _bury_pointer_actor(action_size, action_groups, encoder, mappings):
    """The bilinear pointer actor with a second pointer for BURY and UNDER
    (Sheepshead_2.0_Plan_202611 section 3)."""
    return MultiHeadRecurrentActorNetwork(
        action_size,
        action_groups,
        d_card=encoder.d_card_dim,
        d_token=encoder.d_token_dim,
        d_model=encoder.d_model,
        bilinear_pointer=True,
        bury_pointer=True,
        **mappings,
    )


def _call_pointer_actor(action_size, action_groups, encoder, mappings):
    """The bury-pointer actor with a third pointer, over the call tokens, in
    place of the two-tower call scorer (Sheepshead_3.0_Plan_202612)."""
    return MultiHeadRecurrentActorNetwork(
        action_size,
        action_groups,
        d_card=encoder.d_card_dim,
        d_token=encoder.d_token_dim,
        d_model=encoder.d_model,
        bilinear_pointer=True,
        bury_pointer=True,
        call_pointer=True,
        **mappings,
    )


def _pick_seat_actor(action_size, action_groups, encoder, mappings):
    return MultiHeadRecurrentActorNetwork(
        action_size,
        action_groups,
        d_card=encoder.d_card_dim,
        d_token=encoder.d_token_dim,
        d_model=encoder.d_model,
        bilinear_pointer=True,
        pick_seat_residual=True,
        **mappings,
    )


def _aux_critic(encoder):
    return RecurrentCriticNetwork(d_card=encoder.d_card_dim, d_model=encoder.d_model)


def _pick_seat_critic(encoder):
    return RecurrentCriticNetwork(
        d_card=encoder.d_card_dim,
        d_model=encoder.d_model,
        pick_seat_residual=True,
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ARCHITECTURES: Dict[str, ArchitectureSpec] = {}


def register(spec: ArchitectureSpec) -> ArchitectureSpec:
    """Add a spec to the registry keyed by its own name (the single
    source of truth for architecture identity); duplicate names fail at
    import time. Registration constructs nothing and consumes no RNG."""
    if spec.name in ARCHITECTURES:
        raise ValueError(f"duplicate architecture name: {spec.name}")
    ARCHITECTURES[spec.name] = spec
    return spec


register(
    ArchitectureSpec(
        name="full",
        description=(
            "Current architecture: informed card embeddings + transformer "
            "card reasoning + GRU memory + pointer/two-tower actor + limited "
            "critic with auxiliary heads."
        ),
        build_encoder=lambda: CardReasoningEncoder(card_config=CardEmbeddingConfig()),
        build_actor=_pointer_actor,
        build_critic=_aux_critic,
        legacy_observation=LEGACY_PICKER_MEMORY,
        has_aux_heads=True,
    )
)

register(
    ArchitectureSpec(
        name="perceiver-shared-v2",
        description=(
            "perceiver-shared with the two 2026-07-09 corrections: "
            "16-query/4-head shared readout (64 attention distributions = "
            "channel parity with full's 4 pools x 4q x 4h; the 4q/4h v1 "
            "readout had 1/4 the channels, each softmaxing over all 19 "
            "competing tokens) and LayerNorm after the readout projection "
            "(full's feature_proj convention; v1's bare Linear left the "
            "trunk scale unpinned — consumers renormalize, but gradient "
            "geometry into the readout differs). Context-token memory "
            "driver, pointer actor, and aux critic unchanged (operator "
            "decision 2026-07-09: the context token is a strong prior at "
            "game start and worked in all past training — change fewer "
            "things). The family's best-effort adoption candidate; "
            "attribution of the two changes is registry-recoverable but "
            "secondary."
        ),
        build_encoder=lambda: SharedReadoutEncoder(
            card_config=CardEmbeddingConfig(),
            n_readout_queries=16,
            n_readout_heads=4,
            normed_readout=True,
        ),
        build_actor=_pointer_actor,
        build_critic=_aux_critic,
        legacy_observation=LEGACY_PICKER_MEMORY,
        has_aux_heads=True,
    )
)

register(
    ArchitectureSpec(
        name="perceiver-shared-v2-bp",
        description=(
            "perceiver-shared-v2 with a bilinear state x card term in the "
            "play pointer (CE_Teacher_Design §20.9): the additive pointer "
            "cannot express a state-conditional card preference — the form "
            "every lead convention takes — and the §20 policy-iteration "
            "projection realized only ~20% of its lead-row targets on v2 "
            "however it was scheduled, while the advantage head's twin "
            "pointer went from 13% to 55% capture with this term. Zero-"
            "initialized state side: a migrated v2 checkpoint plays bit-"
            "identically at load. Encoder, critic and every other head are "
            "v2's."
        ),
        build_encoder=lambda: SharedReadoutEncoder(
            card_config=CardEmbeddingConfig(),
            n_readout_queries=16,
            n_readout_heads=4,
            normed_readout=True,
        ),
        build_actor=_bilinear_pointer_actor,
        build_critic=_aux_critic,
        legacy_observation=LEGACY_PICKER_MEMORY,
        has_aux_heads=True,
    )
)


# --- Release-candidate architecture (Training_Program_Redesign §3) --------
register(
    ArchitectureSpec(
        name="perceiver-recall",
        description=(
            "perceiver-shared-v2-bp under the human-recall observation "
            "contract: 15 tokens (no blind/bury re-injection; the picker "
            "must carry them in memory), the memory GRU driven by the "
            "post-reasoning MEMORY token, bilinear play pointer, aux critic. "
            "The from-scratch release-candidate architecture "
            "(Training_Program_Redesign_202609 §3)."
        ),
        build_encoder=lambda: RecallEncoder(card_config=CardEmbeddingConfig()),
        build_actor=_bilinear_pointer_actor,
        build_critic=_aux_critic,
        legacy_observation=LEGACY_SEATLESS_RECALL,
        has_aux_heads=True,
    )
)


register(
    ArchitectureSpec(
        name="perceiver-recall-pickseat",
        description=(
            "perceiver-recall plus zero-initialized seat residuals on the "
            "pick head, limited critic, and win and return heads, for "
            "surgery onto a trained "
            "seat-blind checkpoint; loads one bit-identically via "
            "research/migrate_arch_checkpoint.py. The trunk still sees "
            "leader_rel = 0 before play."
        ),
        build_encoder=lambda: PickSeatRecallEncoder(card_config=CardEmbeddingConfig()),
        build_actor=_pick_seat_actor,
        build_critic=_pick_seat_critic,
        legacy_observation=LEGACY_PICK_SEAT_SURGERY,
        has_aux_heads=True,
    )
)


register(
    ArchitectureSpec(
        name="perceiver-recall-v2",
        description=(
            "perceiver-recall under the current observation: leader_rel "
            "carries the seat relative to the dealer from the deal on, to "
            "the trunk and the oracle alike. BURY and UNDER have a pointer of "
            "their own, which the bidding phase trains. The oracle is the "
            "feed-forward history layout. For training from scratch "
            "(Sheepshead_2.0_Plan_202611)."
        ),
        build_encoder=lambda: RecallEncoder(card_config=CardEmbeddingConfig()),
        build_actor=_bury_pointer_actor,
        build_critic=_aux_critic,
        has_aux_heads=True,
        build_oracle=HistoryOracleValueNetwork,
    )
)


register(
    ArchitectureSpec(
        name="perceiver-recall-v2-gru-oracle",
        description=(
            "perceiver-recall-v2 with the recurrent oracle: the control for "
            "the history-oracle gates, and the architecture a run continues "
            "on if a gate fails. Encoder, actor and limited critic are "
            "perceiver-recall-v2's, tensor for tensor."
        ),
        build_encoder=lambda: RecallEncoder(card_config=CardEmbeddingConfig()),
        build_actor=_bury_pointer_actor,
        build_critic=_aux_critic,
        has_aux_heads=True,
    )
)


register(
    ArchitectureSpec(
        name="perceiver-recall-v3",
        description=(
            "perceiver-recall-v2 made blind to the fail suits' names: the "
            "suits share their ranks' card embeddings, suit enters only as a "
            "learned attention bias for same- and different-suit pairs, and "
            "each fail suit carries its own memory through a suit token and "
            "one shared GRU. Partner calls are tokens, scored by a pointer as "
            "bury and play score the hand, and the called card leaves the "
            "context token. For training from scratch as 3.0 "
            "(Sheepshead_3.0_Plan_202612 section 13)."
        ),
        build_encoder=lambda: SuitSymmetricEncoder(card_config=CardEmbeddingConfig()),
        build_actor=_call_pointer_actor,
        build_critic=_aux_critic,
        has_aux_heads=True,
        build_oracle=SuitSymmetricOracleValueNetwork,
    )
)


def available_architectures() -> list:
    return sorted(ARCHITECTURES.keys())


def get_spec(arch: "str | ArchitectureSpec") -> ArchitectureSpec:
    if isinstance(arch, ArchitectureSpec):
        return arch
    try:
        return ARCHITECTURES[arch]
    except KeyError:
        raise KeyError(
            f"Unknown architecture '{arch}'. Available: {available_architectures()}"
        )


# Placeholder for typing convenience in callers that pass mappings around.
ActorMappings = Dict[str, Any]
