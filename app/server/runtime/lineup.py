"""Who plays which seat each deal, from the ring of places at the table.

The places sit in a ring, in deal order: the deal passes to the left, to
the next place in the ring. Five of them are dealt in each hand:

* With five in play, the dealer plays seat 5 and the four to their left
  seats 1-4, as at any five-handed table.
* With six or more, the dealer sits out, and so do the next ones to the
  dealer's right, until five are left; those five, starting at the
  dealer's left, play seats 1-5.

Places dealt out by choice are not in play at all: the deal skips them.

Pure functions over ring positions, so the rules can be tested on their own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet

from server.runtime.seats import SEATS_PER_HAND


@dataclass(frozen=True)
class Lineup:
    """One deal's lineup, as positions in the ring."""

    dealer: int
    # The position playing each seat, seat 1 first.
    seats: tuple[int, ...]
    # The positions in play who sit this hand out: the dealer first, then
    # on round to the dealer's right.
    sitting_out: tuple[int, ...]


def in_play(ring_size: int, out: AbstractSet[int] = frozenset()) -> list[int]:
    """The ring positions in play this hand, in deal order."""
    return [i for i in range(ring_size) if i not in out]


def deal_lineup(
    ring_size: int, dealer: int, out: AbstractSet[int] = frozenset()
) -> Lineup:
    """The lineup when ``dealer`` deals, with ``out`` dealt out by choice.

    A dealer who is dealt out passes the deal on to the next place in play.
    """
    order = in_play(ring_size, out)
    if len(order) < SEATS_PER_HAND:
        raise ValueError(f"{len(order)} places in play; a hand needs five")
    if dealer not in order:
        dealer = next_dealer(ring_size, dealer, out)
    k = order.index(dealer)

    def at(steps: int) -> int:
        return order[(k + steps) % len(order)]

    extra = len(order) - SEATS_PER_HAND
    if extra == 0:
        seats = tuple(at(j) for j in range(1, SEATS_PER_HAND)) + (dealer,)
        return Lineup(dealer=dealer, seats=seats, sitting_out=())
    return Lineup(
        dealer=dealer,
        seats=tuple(at(j) for j in range(1, SEATS_PER_HAND + 1)),
        sitting_out=tuple(at(-j) for j in range(extra)),
    )


def next_dealer(
    ring_size: int, dealer: int, out: AbstractSet[int] = frozenset()
) -> int:
    """The place the deal passes to from ``dealer``: the next one to their
    left that is in play."""
    for step in range(1, ring_size + 1):
        candidate = (dealer + step) % ring_size
        if candidate not in out:
            return candidate
    raise ValueError("no place is in play")
