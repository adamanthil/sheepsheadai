"""What kind of decision a set of legal actions, or one action, is."""

from __future__ import annotations

from sheepshead.game import ACTIONS


def is_play_action(action_id: int) -> bool:
    return ACTIONS[action_id - 1].startswith("PLAY ")


def is_play_decision(valid) -> bool:
    return any(is_play_action(action_id) for action_id in valid)


def is_private_action(action_id: int) -> bool:
    """Whether ``action_id`` is the picker's hidden bury or under, which the
    public record leaves out."""
    return ACTIONS[action_id - 1].startswith(("BURY ", "UNDER "))


def is_private_decision(valid) -> bool:
    """Whether these legal actions are the picker's hidden discards."""
    return any(is_private_action(action_id) for action_id in valid)


def infer_head(valid) -> str:
    """The search head of these legal actions: "pick", "partner", "bury" or
    "play"."""
    names = [ACTIONS[action_id - 1] for action_id in valid]
    if any(name in ("PICK", "PASS") for name in names):
        return "pick"
    if any(
        name in ("ALONE", "JD PARTNER") or name.startswith("CALL ") for name in names
    ):
        return "partner"
    if is_private_decision(valid):
        return "bury"
    return "play"
