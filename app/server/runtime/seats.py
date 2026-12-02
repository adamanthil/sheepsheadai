"""The five game seats every hand is played at.

Seats are the engine's view of a hand: seat 1 bids and leads first, seat 5
deals. Who sits in them changes from deal to deal; the seat numbers don't.
A leaf module, so the runtime, the API and persistence can all use it.
"""

from __future__ import annotations

SEATS_PER_HAND = 5
GAME_SEATS: tuple[int, ...] = tuple(range(1, SEATS_PER_HAND + 1))
DEALER_SEAT = SEATS_PER_HAND


def seat_after(seat: int, steps: int = 1) -> int:
    """The seat ``steps`` places after ``seat`` in play order."""
    return (seat - 1 + steps) % SEATS_PER_HAND + 1
