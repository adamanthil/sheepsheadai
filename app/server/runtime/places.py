"""Who plays each place: taking one over, stepping away, coming back.

Every change to who holds a place goes through here, and the seats follow
from it (Table.seats, Table.seat_of). Pure state, a leaf over the data
model, so seating, departures, the turn timer and the API can all use it
without importing one another. Callers hold ``table.state_lock``.
"""

from __future__ import annotations

from typing import Optional

from server.runtime.models import ClientConn, OwnerState, Place, SitOut, Table
from server.runtime.seats import GAME_SEATS


class PlaceRefused(Exception):
    """A change to who plays a place can't be made; ``reason`` is the
    client-facing code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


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
    place.sits_out = None
    _drop_promises(table, client_id)


def give_back(table: Table, client_id: str) -> Optional[int]:
    """Give ``client_id``'s place to its AI for good: nothing is held for
    them, so a reconnect doesn't quietly seat them again. Returns the seat
    they were playing, if any."""
    seat = table.seat_of(client_id)
    place = table.place_of(client_id)
    if place is not None:
        place.owner = None
        place.sits_out = None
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


def time_out(table: Table, client_id: str) -> Optional[int]:
    """The turn timer moves ``client_id`` out: the AI plays their hand,
    and they are dealt out from the next deal until they come back. Their
    place stays theirs. One who already chose to sit out stays out by
    choice. Returns the seat, or None if they weren't playing."""
    seat = step_away(table, client_id, OwnerState.SITTING_OUT)
    if seat is not None and table.lineup[seat].sits_out is None:
        table.lineup[seat].sits_out = SitOut.TIMED_OUT
    return seat


def deal_out(table: Table, client_id: str, out: bool) -> None:
    """Sit ``client_id`` out from the next deal on, or deal them back in.

    A player with a place keeps it either way. One without (a newcomer
    waiting for the next deal, or someone watching) gives up their wait
    for a seat, or asks for one. Refused when it would leave no player
    dealt in, or there is no seat to give.
    """
    place = table.place_of(client_id)
    if place is None:
        if out:
            _drop_promises(table, client_id)
            return
        if any(p.incoming == client_id for p in table.places):
            return
        seat = pick_join_seat(table)
        if seat is None:
            raise PlaceRefused("no_seat_free")
        table.lineup[seat].incoming = client_id
        return
    if out:
        others_in = any(
            p is not place and table.plays_next_deal(p) for p in table.places
        )
        if not others_in:
            raise PlaceRefused("last_player_in")
        place.sits_out = SitOut.CHOSEN
    else:
        place.sits_out = None


def seat_the_deal(table: Table, dealer: Place) -> None:
    """Seat the places for a deal by ``dealer`` (runtime.lineup): those
    dealt in play, the AI stands in for absent players where five are
    needed, and the rest sit the hand out."""
    stand_ins, out = table.deal_roles()
    ring = table.places
    lineup = table.lineup_for(dealer)
    table.dealer = ring[lineup.dealer]
    table.lineup = {seat: ring[i] for seat, i in zip(GAME_SEATS, lineup.seats)}
    for place in ring:
        if place.owner is None or place.owner_state is OwnerState.DROPPED:
            continue
        absent = place in stand_ins or place in out
        place.owner_state = OwnerState.SITTING_OUT if absent else OwnerState.PLAYING


def pass_the_deal(table: Table) -> None:
    """Pass the deal on to the next place in play and seat it."""
    seat_the_deal(table, table.upcoming_dealer())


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
    """Whether ``seat``'s place is ``conn``'s and the AI plays their hand
    for them: their connection dropped or the turn timer moved them out."""
    place = table.lineup.get(seat)
    return place is not None and place.owner == conn.client_id and place.reclaimable


def pick_join_seat(table: Table) -> Optional[int]:
    """Pick a seat for a newcomer: the first takeable AI place nobody owns
    or has been promised, or None to join unseated."""
    for seat, place in table.lineup.items():
        if place.owner is None and place.incoming is None and table.seat_takeable(seat):
            return seat
    return None


def lowest_ai_seat(table: Table) -> Optional[int]:
    """Return the lowest seat an AI plays, or None if every seat is human."""
    return next((s for s, p in table.lineup.items() if p.ai_plays), None)


def _drop_promises(table: Table, client_id: str) -> None:
    for place in table.places:
        if place.incoming == client_id:
            place.incoming = None
