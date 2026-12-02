"""Occupants: who plays a seat, and the AI name pool.

A leaf module (no server imports), so the data model can give every place
its AI when a table is built.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Optional

# Name pool for AI occupants: place-indexed for the AIs a table opens with,
# time-indexed for any made later.
AI_NAME_POOL = ("Dan", "Kyle", "John", "Trevor", "Tim", "Tom")


@dataclass
class Occupant:
    """Represents a player entity occupying a seat: human or AI.

    Humans use their client_id as occupant id; AIs are ephemeral UUIDs.
    """

    id: str
    display_name: str
    is_ai: bool = False


def new_ai_occupant(display_name: Optional[str] = None) -> Occupant:
    return Occupant(
        id=str(uuid.uuid4()),
        display_name=display_name or AI_NAME_POOL[int(time.time()) % len(AI_NAME_POOL)],
        is_ai=True,
    )


def opening_ai_occupant(index: int) -> Occupant:
    """The AI a table opens with at its ``index``-th place (0-based)."""
    return new_ai_occupant(AI_NAME_POOL[index % len(AI_NAME_POOL)])
