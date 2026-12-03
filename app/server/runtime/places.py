"""Who plays each place: taking one over, stepping away, coming back.

Every change to who holds a place goes through here, and the seats follow
from it (Table.seats, Table.seat_of). Pure state, a leaf over the data
model, so seating, departures, the turn timer and the API can all use it
without importing one another. Callers hold ``table.state_lock``.
"""

from __future__ import annotations

from typing import Optional

from server.runtime.models import ClientConn, OwnerState, Place, SitOut, Table
from server.runtime.occupants import new_ai_occupant
from server.runtime.rules import MAX_TABLE_SIZE
from server.runtime.seats import GAME_SEATS, SEATS_PER_HAND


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
        previous.owner_state = OwnerState.PLAYING
        previous.sits_out = None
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
    """``client_id`` is leaving the table: drop any promise of a place, and
    give theirs back -- to its AI at a table of five, or off the table past
    five. Returns the seat they were playing, if any."""
    _drop_promises(table, client_id)
    place = table.place_of(client_id)
    seat = give_back(table, client_id)
    if place is not None and len(table.live_places) > SEATS_PER_HAND:
        _remove(table, place)
    return seat


def has_room(table: Table) -> bool:
    """Whether the table may take another place. A place on its way out
    keeps its number until the hand is over, so a table of eight with one
    leaving has no number to give until then."""
    return len(table.live_places) < table.size and len(table.places) < MAX_TABLE_SIZE


def open_ai_place(table: Table) -> Optional[Place]:
    """An AI place a newcomer may take over: nobody's, and promised to
    nobody. One whose seat they could take this minute comes first."""
    free = [
        (seat, p)
        for seat, p in table.lineup.items()
        if p.owner is None and p.incoming is None and not p.retired
    ]
    takeable = [p for seat, p in free if table.seat_takeable(seat)]
    return (takeable or [p for _, p in free] or [None])[0]


def add_place(table: Table, client_id: str) -> Place:
    """Give ``client_id`` a new place at the dealer's right, so they deal
    last in the round. Mid-game they are dealt in from the next deal;
    before the first, the places are seated again to include it."""
    # A place on its way out still shows this hand: its number isn't free.
    numbers = {p.number for p in table.places}
    place = Place(
        ai=new_ai_occupant(),
        number=next(n for n in range(1, MAX_TABLE_SIZE + 1) if n not in numbers),
        owner=client_id,
    )
    _drop_promises(table, client_id)
    dealer = table.dealer or table.places[-1]
    table.places.insert(table.places.index(dealer), place)
    if table.status == "open":
        seat_the_deal(table, dealer)
    return place


def _remove(table: Table, place: Place) -> None:
    """Take ``place`` off the table: at once if it plays no part in the
    hand on the table, else once that hand is over (pass_the_deal). Its
    score column stays in the scores, its total kept."""
    in_hand = place is table.dealer or table.seat_of_place(place) is not None
    if in_hand and table.status != "open":
        place.retired = True
        return
    table.places.remove(place)
    if table.status == "open":
        # Before the first deal: seat the places again without it.
        seat_the_deal(table, table.places[-1])


def step_away(table: Table, client_id: str, state: OwnerState) -> Optional[int]:
    """``client_id`` is away from their place (``state`` says why), which
    stays theirs: the AI plays it if it is in the hand, and a place sitting
    this hand out is marked all the same, so the next deal knows. Returns
    the seat they were playing, or None if they weren't playing one."""
    seat = table.seat_of(client_id)
    place = table.place_of(client_id)
    if place is not None:
        place.owner_state = state
    return seat


def time_out(table: Table, client_id: str) -> Optional[int]:
    """The turn timer moves ``client_id`` out: the AI plays their hand,
    and they are dealt out from the next deal until they come back. Their
    place stays theirs. One who already chose to sit out stays out by
    choice. Returns the seat, or None if they weren't playing."""
    if table.seat_of(client_id) is None:
        return None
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
        if not seat_newcomer(table, client_id, queue=True):
            raise PlaceRefused("table_full")
        return
    if out and place.column is None and table.seat_of_place(place) is None:
        # Joined mid-game and not yet dealt in: just watch, as before.
        # Their place goes with them, unless the hand needs it.
        forget(table, client_id)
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
    _release_unplayed(table, dealer)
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


def _release_unplayed(table: Table, dealer: Place) -> None:
    """A player who asked out of the deal and has never played their
    place doesn't keep it: it is a plain AI place again (or, past five, it
    goes), and coming back is taking a seat like any newcomer. One whose
    connection dropped keeps theirs, to find it again on reconnecting."""
    for place in table.live_places:
        owner = place.owner
        if (
            owner is None
            or place is dealer
            or table.plays_next_deal(place)
            or place.column == table.score_column_key(owner)
            or (place.owner_state is OwnerState.DROPPED and place.sits_out is None)
        ):
            continue
        place.owner = None
        place.sits_out = None
        if len(table.live_places) > SEATS_PER_HAND:
            table.places.remove(place)


def pass_the_deal(table: Table) -> None:
    """Pass the deal on to the next place in play and seat it, leaving
    behind any place whose player has left."""
    dealer = table.upcoming_dealer()
    table.places = table.live_places
    seat_the_deal(table, dealer)


def seat_newcomer(table: Table, client_id: str, queue: bool) -> bool:
    """Find ``client_id`` a place: take over an AI place (now, or at the
    next deal if ``queue``), or, with room, a new place of their own.
    Returns False if the table is full."""
    place = open_ai_place(table)
    if place is not None:
        if queue:
            place.incoming = client_id
        else:
            take_over(table, place, client_id)
        return True
    if has_room(table):
        add_place(table, client_id)
        return True
    return False


def come_back(table: Table, client_id: str) -> Optional[int]:
    """``client_id`` is back in the place held for them while their
    connection was down: playing it, unless they are dealt out of the
    hands to come. Returns the seat they take back, or None if they take
    none."""
    place = table.place_of(client_id)
    if place is None or place.owner_state is not OwnerState.DROPPED:
        return None
    place.owner_state = (
        OwnerState.PLAYING if place.sits_out is None else OwnerState.SITTING_OUT
    )
    return table.seat_of(client_id)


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
        if (
            place.owner is None
            and place.incoming is None
            and not place.retired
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
