"""The observer's full-information event streams, for oracle leaf values."""

from __future__ import annotations

from sheepshead.agent.observation import oracle_observation_for


class OracleStreams:
    """Records what the oracle critic reads before a leaf, the way it was
    trained: the observer's states before each of its actions and a frame
    after each trick, in game order.

    ``enabled`` says leaves are valued by the oracle at all; ``records`` says
    the value depends on the stream before the leaf. That is true of the
    recurrent oracle and false of the history oracle, whose leaf state carries
    the history. An instance that does not record ignores every call, so call
    sites stay unconditional."""

    def __init__(self, enabled: bool, agent=None):
        self.enabled = enabled
        self.records = enabled and bool(
            getattr(agent, "oracle_uses_event_frames", True)
        )
        self._agent = agent

    def record_decision(self, stream: list, player) -> None:
        """Append the observer's state before it acts (its decisions only)."""
        if self.records:
            stream.append(oracle_observation_for(player, self._agent))

    def record_trick(self, stream: list, observer_player) -> None:
        """Append the observer's frame after a trick."""
        if self.records:
            stream.append(observer_player.get_last_trick_oracle_state_dict())
