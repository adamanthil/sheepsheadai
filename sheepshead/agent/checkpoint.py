"""Reading and writing an agent's checkpoint: the payload ``PPOAgent.save``
writes, the tolerant critic load with its legacy value-trunk shim, the
guarded oracle load, and the best-effort optimizer restore.

The functions take the agent they act on; ``PPOAgent.save`` / ``load`` /
``load_network_states`` are their entry points, and ``ppo.load_agent``
builds the agent a checkpoint describes.
"""

import os

import torch

from sheepshead.agent.oracle import load_oracle_state


def save_atomically(obj, filepath) -> None:
    """``torch.save`` that leaves either the old file or the whole new one:
    a run decides what is finished by which files exist, so a write cut
    short (a kill, a full disk) must not leave a truncated file under the
    final name."""
    tmp = f"{filepath}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, filepath)


def write_checkpoint(agent, filepath):
    """Save model parameters.

    Oracle-mode agents additionally persist the privileged critic under
    OPTIONAL keys; every existing checkpoint consumer ignores them.
    ``optimizer_steps_total`` is likewise optional (0 when absent), so
    limited-mode saves stay load-compatible with every historical
    consumer."""
    critic_state = agent.critic.state_dict()
    if agent.critic.value_trunk is getattr(agent.critic, "critic_adapter", None):
        # Shim-aliased agent (see _apply_legacy_value_trunk_shim): the
        # aliased module serializes under BOTH prefixes, and the shallow
        # value_trunk.* copies would half-load into a fresh deep trunk on
        # reload. Strip them so the re-save is canonical legacy format,
        # which the shim recognizes.
        critic_state = {
            k: v for k, v in critic_state.items() if not k.startswith("value_trunk")
        }
    payload = {
        "arch": agent.arch_name,
        "gamma": agent.gamma,
        "encoder_state_dict": agent.encoder.state_dict(),
        "actor_state_dict": agent.actor.state_dict(),
        "critic_state_dict": critic_state,
        "actor_optimizer": agent.actor_optimizer.state_dict(),
        "critic_optimizer": agent.critic_optimizer.state_dict(),
        "optimizer_steps_total": agent.optimizer_steps_total,
    }
    if agent.oracle_critic is not None:
        payload["critic_mode"] = agent.critic_mode
        payload["oracle_state_dict"] = agent.oracle_critic.state_dict()
        payload["oracle_optimizer"] = agent.oracle_optimizer.state_dict()
        payload["oracle_aux_heads"] = agent.oracle_critic.has_aux_heads
    if agent.shadow_critic is not None:
        payload["shadow_state_dict"] = agent.shadow_critic.state_dict()
        payload["shadow_optimizer"] = agent.shadow_optimizer.state_dict()
    save_atomically(payload, filepath)


def apply_legacy_value_trunk_shim(agent, critic_state_dict, missing) -> bool:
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
    adapter = getattr(agent.critic, "critic_adapter", None)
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
    agent.critic.value_trunk = adapter
    return True


def load_network_states(agent, checkpoint, source: str = "<checkpoint>"):
    """Copy encoder/actor/critic tensors from a checkpoint payload and
    reset per-player memories.

    The single network-load path: both full checkpoint loads
    (``PPOAgent.load``) and the league workers' weight refreshes
    (league_worker.league_worker_play) go through here, so the non-strict
    critic handling and the legacy value_trunk shim cannot drift apart.
    ``source`` only labels the printed diagnostics."""
    agent.encoder.load_state_dict(checkpoint["encoder_state_dict"])
    agent.actor.load_state_dict(checkpoint["actor_state_dict"])
    missing, unexpected = agent.critic.load_state_dict(
        checkpoint["critic_state_dict"], strict=False
    )
    if apply_legacy_value_trunk_shim(agent, checkpoint["critic_state_dict"], missing):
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
    if agent.oracle_critic is not None and "oracle_state_dict" in checkpoint:
        # Aux heads may be present on one side only; any other mismatch
        # raises (load_oracle_state).
        load_oracle_state(agent.oracle_critic, checkpoint["oracle_state_dict"])
    if "gamma" in checkpoint:
        agent.gamma = float(checkpoint["gamma"])
    agent._player_memories = {}


def read_checkpoint(
    agent, filepath, load_optimizers: bool = True, checkpoint=None, map_location=None
):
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
        checkpoint = torch.load(filepath, map_location=map_location)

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
        agent.gamma = float(checkpoint["gamma"])

    ckpt_arch = checkpoint.get("arch", "full")
    if ckpt_arch != agent.arch_name:
        raise ValueError(
            f"Checkpoint arch '{ckpt_arch}' does not match agent arch "
            f"'{agent.arch_name}' ({filepath}). Construct the agent with "
            f"arch='{ckpt_arch}' or use ppo.load_agent()."
        )

    load_network_states(agent, checkpoint, source=str(filepath))
    agent.optimizer_steps_total = int(checkpoint.get("optimizer_steps_total", 0))

    # Oracle critic: optional checkpoint keys. An oracle-mode agent
    # resuming a limited checkpoint keeps its fresh-init oracle — the
    # expected baseline→oracle warm start. Limited agents ignore the keys.
    if agent.oracle_critic is not None:
        if "oracle_state_dict" in checkpoint:
            agent.oracle_loaded_from_checkpoint = True
            # A headed oracle may warm-start from a pre-head checkpoint
            # (fresh-init heads) and a headless one may consume a headed
            # checkpoint (heads dropped); anything else raises.
            missing, unexpected = load_oracle_state(
                agent.oracle_critic, checkpoint["oracle_state_dict"]
            )
            if missing:
                print("Note: oracle checkpoint has no aux heads; heads start fresh.")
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
            agent.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
            agent.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
            # Refresh LR ratios after loading optimizer state (ratios may have changed)
            agent._actor_lr_ratios = agent._capture_actor_lr_ratios()
        except ValueError as e:
            print(f"Warning: could not load optimizer state from {filepath}: {e}")
        if agent.oracle_optimizer is not None and "oracle_optimizer" in checkpoint:
            try:
                agent.oracle_optimizer.load_state_dict(checkpoint["oracle_optimizer"])
            except ValueError as e:
                print(
                    f"Warning: could not load oracle optimizer state from "
                    f"{filepath}: {e}"
                )
