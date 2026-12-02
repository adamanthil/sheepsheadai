"""Who plays each place: taking one over, stepping away, coming back.

Every change to who holds a place goes through here, and the seats follow
from it (Table.seats, Table.seat_of). Pure state, a leaf over the data
model, so seating, departures, the turn timer and the API can all use it
without importing one another. Callers hold ``table.state_lock``.
"""

from __future__ import annotations

from typing import Optional

from server.runtime.models import ClientConn, OwnerState, Place, Table


def is_ai_occupant(table: Table, occ_id: Optional[str]) -> bool:
    return bool(occ_id) and occ_id in table.occupants


def take_over(table: Table, place: Place, client_id: str) -> None:
    """``client_id`` plays ``place`` from now on, and it is theirs.

    A place they held before goes back to its AI, as does any promise of
    one at the next deal; whoever ``place`` was held for loses it.
    """
    previous = table.place_of(client_id)
    if previous is not None and previous is not place:
        previous.owner = None
    place.owner = client_id
    place.owner_state = OwnerState.PLAYING
    _drop_promises(table, client_id)


def give_back(table: Table, client_id: str) -> Optional[int]:
    """Give ``client_id``'s place to its AI for good: nothing is held for
    them, so a reconnect doesn't quietly seat them again. Returns the seat
    they were playing, if any."""
    seat = table.seat_of(client_id)
    place = table.place_of(client_id)
    if place is not None:
        place.owner = None
    return seat


def forget(table: Table, client_id: str) -> Optional[int]:
    """``client_id`` is leaving the table: give their place back and drop
    any promise of one. Returns the seat they were playing, if any."""
    _drop_promises(table, client_id)
    return give_back(table, client_id)


def step_away(table: Table, client_id: str, state: OwnerState) -> Optional[int]:
    """The AI plays ``client_id``'s place while they are away (``state``
    says why), keeping it theirs. Returns the seat, or None if they
    weren't playing."""
    seat = table.seat_of(client_id)
    if seat is not None:
        table.lineup[seat].owner_state = state
    return seat


def come_back(table: Table, client_id: str) -> Optional[int]:
    """Seat ``client_id`` again in the place held for them while their
    connection was down. Returns the seat, or None if nothing was held."""
    place = table.place_of(client_id)
    if place is None or place.owner_state is not OwnerState.DROPPED:
        return None
    place.owner_state = OwnerState.PLAYING
    return table.seat_of_place(place)


def home_seat(table: Table, conn: ClientConn) -> Optional[int]:
    """The seat ``conn`` plays, or would take back if the AI holds it for
    them."""
    place = table.place_of(conn.client_id)
    return table.seat_of_place(place) if place is not None else None


def may_reclaim_seat(table: Table, conn: ClientConn, seat: int) -> bool:
    """Whether ``seat``'s place is ``conn``'s and the AI plays it for them:
    their connection dropped or the turn timer moved them out."""
    place = table.lineup.get(seat)
    return place is not None and place.owner == conn.client_id and place.ai_plays


def pick_join_seat(table: Table) -> Optional[int]:
    """Pick a seat for a newcomer: the first takeable AI seat not held for
    an away player or promised to a queued joiner, or None to join
    unseated."""
    for seat, place in table.lineup.items():
        if (
            place.ai_plays
            and not place.held_for_owner
            and place.incoming is None
            and table.seat_takeable(seat)
        ):
            return seat
    return None


def lowest_ai_seat(table: Table) -> Optional[int]:
    """Return the lowest seat an AI plays, or None if every seat is human."""
    return next((s for s, p in table.lineup.items() if p.ai_plays), None)


def _drop_promises(table: Table, client_id: str) -> None:
    for place in table.places:
        if place.incoming == client_id:
            place.incoming = None
