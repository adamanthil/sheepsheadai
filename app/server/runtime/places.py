"""Who holds each place: getting one, stepping away, coming back, leaving.

Every change to who holds a place goes through here, and the seats follow
from it (Table.seats, Table.seat_of). Pure state, a leaf over the data
model, so the deal, departures, the turn timer and the API can all use it
without importing one another. Callers hold ``table.state_lock``.

Nobody is handed a place directly: someone who wants to play is marked as
waiting (ClientConn.waiting), and ``give_places`` seats those waiting, in
the order they joined -- at once in the waiting room, and from then on at
each deal (runtime.next_deal).
"""

from __future__ import annotations

from typing import Optional

from server.runtime.models import ClientConn, OwnerState, Place, SitOut, Table
from server.runtime.occupants import new_ai_occupant
from server.runtime.rules import MAX_TABLE_SIZE
from server.runtime.seats import DEALER_SEAT, SEATS_PER_HAND


class PlaceRefused(Exception):
    """A change to who plays a place can't be made; ``reason`` is the
    client-facing code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# --- Getting a place --------------------------------------------------------


def plays_next_deal(table: Table, place: Place) -> bool:
    """Whether ``place``'s player means to play from the next deal on: it is
    theirs, they haven't asked to sit out, and they aren't away."""
    return (
        place.owner in table.clients
        and place.sits_out is None
        and place.owner_state is not OwnerState.DROPPED
    )


def _openings(table: Table) -> list[Optional[Place]]:
    """The places someone waiting may be given, best first; None is a new
    place, at a table with room.

    AI places nobody owns come first, then new places, and last the places
    of people who are away. In the waiting room those go as soon as they
    are needed, but never the host's: they may only be off sharing the
    link. Once play has started a place is held for its owner through one
    whole hand without them, unless nobody else is left to play.
    """
    live = table.live_places
    # One whose hand could be taken over this minute first: whoever is due
    # it may sit down early. Then in seat order.
    free = sorted(
        (p for p in live if p.owner is None),
        key=lambda p: (not _takeable(table, p), table.seat_of_place(p) or 0),
    )
    new: list[Optional[Place]] = [None] * max(0, table.size - len(live))
    away = [p for p in live if p.owner_away]
    if table.status == "open":
        away = [p for p in away if p.owner != table.host_client_id]
    elif any(plays_next_deal(table, p) for p in live):
        away = [p for p in away if p.deals_missed > 0]
    away.sort(key=lambda p: -p.deals_missed)
    return [*free, *new, *away]


def places_due(table: Table) -> dict[str, Optional[Place]]:
    """Who of those waiting gets a place, and which (None: a new one).
    Anyone waiting who isn't here has no place to come."""
    openings = _openings(table)
    due: dict[str, Optional[Place]] = {}
    for client_id, conn in table.clients.items():
        if not openings:
            break
        # The host deals, so they are there even if their connection isn't.
        here = conn.disconnected_at is None or client_id == table.host_client_id
        if not conn.waiting or not here:
            continue
        pick = openings[0]
        # The host deals the first hand.
        if table.status == "open" and client_id == table.host_client_id:
            pick = next((p for p in openings if p is table.lineup[DEALER_SEAT]), pick)
        openings.remove(pick)
        due[client_id] = pick
    return due


def give_places(table: Table) -> list[ClientConn]:
    """Give those waiting the places due to them. Returns who got one."""
    due = places_due(table)
    for client_id, place in due.items():
        if place is None:
            _add_place(table, client_id)
        else:
            take_over(table, place, client_id)
    return [table.clients[client_id] for client_id in due]


def take_over(table: Table, place: Place, client_id: str) -> None:
    """``client_id`` plays ``place`` from now on, and it is theirs. A place
    they held before goes back to its AI."""
    previous = table.place_of(client_id)
    if previous is not None and previous is not place:
        _release(previous)
    displaced = table.clients.get(place.owner or "")
    if displaced is not None and displaced.client_id != client_id:
        # Back from a dropped connection, they are in line for a place
        # again. One the turn timer moved out may not be there at all.
        displaced.waiting = place.sits_out is not SitOut.TIMED_OUT
    _release(place)
    place.owner = client_id
    conn = table.clients.get(client_id)
    if conn is not None:
        conn.waiting = False


def _release(place: Place) -> None:
    """Nobody's place now: its AI plays it."""
    place.owner = None
    place.owner_state = OwnerState.PLAYING
    place.sits_out = None
    place.deals_missed = 0


def _add_place(table: Table, client_id: str) -> Place:
    """Give ``client_id`` a new place at the dealer's right, so they deal
    last in the round."""
    # A place on its way out is gone once the deal has passed.
    numbers = {p.number for p in table.live_places}
    place = Place(
        ai=new_ai_occupant(),
        number=next(n for n in range(1, MAX_TABLE_SIZE + 1) if n not in numbers),
    )
    dealer = table.dealer or table.places[-1]
    table.places.insert(table.places.index(dealer), place)
    take_over(table, place, client_id)
    return place


# --- Sitting down early -----------------------------------------------------


def _takeable(table: Table, place: Place) -> bool:
    """Whether the hand ``place`` plays may be taken over from the AI now:
    it was dealt to the AI, and the place is nobody's. A hand dealt to a
    player stays with the AI until it ends, so nobody finishes (and is
    credited for) someone else's; only they may take it back.

    A hand whose deal was never persisted has no row owners recorded; its
    seats count as AI-dealt, since nothing about it reaches stats.
    """
    seat = table.seat_of_place(place)
    if seat is None or place.retired or place.owner is not None:
        return False
    return not table.hand_in_play or table.game_player_is_ai.get(seat, True)


def seats_open_to(table: Table, client_id: str) -> list[int]:
    """The seats ``client_id`` may sit down in now.

    Before the first deal, any the AI holds. During a hand, only someone
    not playing it: in their own seat, if the AI took it over from them;
    without a place, in a seat the AI was dealt -- the one they are due if
    they are waiting, else one no one is due. Between hands nobody sits
    down: the next deal seats them.
    """
    if table.status == "open":
        return [s for s, p in table.lineup.items() if _takeable(table, p)]
    if not table.hand_in_play or table.seat_of(client_id) is not None:
        return []
    own = table.place_of(client_id)
    if own is not None:
        seat = table.seat_of_place(own)
        return [seat] if seat is not None and own.reclaimable else []
    due = places_due(table)
    free = [s for s, p in table.lineup.items() if _takeable(table, p)]
    mine = due.get(client_id)
    if mine is not None and (seat := table.seat_of_place(mine)) in free:
        return [seat]
    spoken_for = {id(p) for p in due.values()}
    return [s for s in free if id(table.lineup[s]) not in spoken_for]


# --- Being away, and leaving ------------------------------------------------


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
    and they are dealt out from the next deal until they come back. One who
    already chose to sit out stays out by choice. Returns the seat, or None
    if they weren't playing."""
    if table.seat_of(client_id) is None:
        return None
    seat = step_away(table, client_id, OwnerState.TIMED_OUT)
    if seat is not None and table.lineup[seat].sits_out is None:
        table.lineup[seat].sits_out = SitOut.TIMED_OUT
    return seat


def come_back(table: Table, client_id: str) -> Optional[int]:
    """``client_id``'s connection is back: they play the place held for
    them again, unless they are dealt out of the hands to come. Returns the
    seat they take back, or None if they take none."""
    place = table.place_of(client_id)
    if place is None or place.owner_state is not OwnerState.DROPPED:
        return None
    place.owner_state = (
        OwnerState.PLAYING if place.sits_out is None else OwnerState.SITTING_OUT
    )
    place.deals_missed = 0
    return table.seat_of(client_id)


def deal_out(table: Table, client_id: str, out: bool) -> None:
    """Sit ``client_id`` out from the next deal on, or deal them back in.

    A player with a place keeps it either way. One without stops waiting
    for a place, or starts. Refused when it would leave nobody to deal to.
    """
    place = table.place_of(client_id)
    if place is None:
        table.clients[client_id].waiting = not out
    elif not out:
        place.sits_out = None
        place.deals_missed = 0
    elif others_play(table, place):
        place.sits_out = SitOut.CHOSEN
    else:
        raise PlaceRefused("last_player_in")


def others_play(table: Table, place: Optional[Place]) -> bool:
    """Whether anyone but ``place``'s player is in the next deal."""
    return bool(places_due(table)) or any(
        p is not place and plays_next_deal(table, p) for p in table.live_places
    )


def forget(table: Table, client_id: str) -> Optional[int]:
    """``client_id`` is leaving the table: give their place up, to its AI at
    a table of five, or off the table past five. Returns the seat they were
    playing, if any."""
    conn = table.clients.get(client_id)
    if conn is not None:
        conn.waiting = False
    seat = table.seat_of(client_id)
    place = table.place_of(client_id)
    if place is not None:
        _release(place)
        drop_spare_places(table)
    return seat


def drop_spare_places(table: Table) -> None:
    """Past five, a place with nobody in it goes, so no one sits out for an
    AI: at once if it plays no part in the hand on the table, else once that
    hand is over (runtime.next_deal). Its score column stays in the scores,
    its total kept."""
    for place in table.live_places:
        if len(table.live_places) <= SEATS_PER_HAND:
            return
        if place.owner is not None:
            continue
        in_hand = place is table.dealer or table.seat_of_place(place) is not None
        if in_hand and table.status != "open":
            place.retired = True
        else:
            table.places.remove(place)
            if place is table.dealer:
                table.dealer = table.places[-1]


def home_seat(table: Table, conn: ClientConn) -> Optional[int]:
    """The seat ``conn`` plays, or would take back if the AI holds it for
    them."""
    place = table.place_of(conn.client_id)
    return table.seat_of_place(place) if place is not None else None
