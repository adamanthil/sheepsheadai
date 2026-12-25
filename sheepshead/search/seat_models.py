"""Who plays each seat inside a search, and how their policies are asked."""

from __future__ import annotations

import numpy as np
import torch

from sheepshead.agent.observation import last_trick_observation_for, observation_for


class SeatModels:
    """The agent modeling each seat: the searching agent itself, except where
    ``seat_policies`` names another for a seat that is not the observer's
    (population grounding). Every call takes the recurrent memory explicitly,
    so a search never touches the memory an agent is playing a live game with."""

    def __init__(self, agent, observer: int = 0, seat_policies: dict | None = None):
        self._agent = agent
        self._others = {
            seat: other
            for seat, other in (seat_policies or {}).items()
            if seat != observer and other is not None
        }
        # Where the networks actually live, not a process-wide default that a
        # worker may change after this module was imported.
        self.device = next(agent.encoder.parameters()).device

    def __getitem__(self, seat: int):
        return self._others.get(seat, self._agent)

    @property
    def one_agent(self) -> bool:
        """Whether the same agent plays every seat."""
        return not self._others

    def encode(self, seat: int, players, memory) -> tuple[list, dict]:
        """Encode ``seat``'s decision for each player, from ``memory`` (n rows).
        Returns the observations and the encoder's output."""
        model = self[seat]
        states = [observation_for(player, model) for player in players]
        return states, self.encode_rows(model, states, memory)

    def observe_trick(self, seat: int, players, memory) -> torch.Tensor:
        """``seat``'s memory after the trick that just ended."""
        model = self[seat]
        states = [last_trick_observation_for(player, model) for player in players]
        return self.encode_rows(model, states, memory)["memory_out"].detach()

    def encode_rows(self, model, states, memory) -> dict:
        """``model``'s encoder output for each of ``states``, from its row of
        ``memory``. Rows with the same observation and memory are encoded
        once and the output copied to each: worlds that deal a seat the same
        hand repeat its calls exactly, and the searching seat's own calls
        repeat in every world. Nothing is kept between calls."""
        rows = memory.detach().cpu().numpy() if memory is not None else None
        first: dict[tuple, int] = {}
        inverse = [
            first.setdefault(
                _row_key(state, None if rows is None else rows[i]), len(first)
            )
            for i, state in enumerate(states)
        ]
        if len(first) == len(states):
            return model.encoder.encode_batch(
                states, memory_in=memory, device=self.device
            )
        # Ids are handed out in order of first appearance.
        unique: list[int] = []
        for i, u in enumerate(inverse):
            if u == len(unique):
                unique.append(i)
        once = model.encoder.encode_batch(
            [states[i] for i in unique],
            memory_in=None if memory is None else memory[unique],
            device=self.device,
        )
        index = torch.as_tensor(inverse, device=self.device)
        return {
            key: value.index_select(0, index)
            if isinstance(value, torch.Tensor) and value.dim() > 0
            else value
            for key, value in once.items()
        }

    def probs(self, seat: int, encoded, states, valid_lists) -> torch.Tensor:
        """``masked_actor_probs`` under ``seat``'s model."""
        model = self[seat]
        return masked_actor_probs(
            model, encoded, states, valid_lists, model.action_size, self.device
        )


def masked_actor_probs(controller, encoded, states, valid_lists, action_size, device):
    """Post-mixture action probabilities (n, A) under ``controller`` for
    already-encoded states -- the shared mask/hand_ids/actor plumbing.

    ``encoded`` must come from ``controller``'s own encoder.
    """
    masks = torch.stack(
        [controller.get_action_mask(valid, action_size) for valid in valid_lists]
    ).to(device)
    hand_ids = torch.as_tensor(
        np.stack([state["hand_ids"] for state in states]),
        dtype=torch.long,
        device=device,
    )
    with torch.no_grad():
        probs, _ = controller.actor.forward_with_logits(
            encoded, masks, hand_ids, controller.encoder.card
        )
    return probs


def _row_key(state: dict, memory_row) -> tuple:
    """One encoder row's inputs, as bytes: the observation's arrays in order
    and the memory row."""
    parts = tuple(
        (key, value.tobytes() if hasattr(value, "tobytes") else repr(value))
        for key, value in state.items()
    )
    return parts if memory_row is None else (*parts, memory_row.tobytes())
