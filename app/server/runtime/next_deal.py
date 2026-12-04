"""Seating each deal: who deals, who plays which seat, who sits out.

Pure state over the places (runtime.places) and the rotation rules
(runtime.lineup). ``preview_next_deal`` runs the next deal on a copy of the
table, so what players are told about it is what will happen. Callers hold
``table.state_lock``.
"""

from __future__ import annotations

import copy
from dataclasses import replace

from server.runtime.lineup import Lineup, deal_lineup
from server.runtime.models import OwnerState, Place, SitOut, Table
from server.runtime.places import (
    drop_spare_places,
    forget,
    give_places,
    others_play,
    plays_next_deal,
)
from server.runtime.seats import GAME_SEATS, SEATS_PER_HAND


def arrange_waiting_room(table: Table) -> None:
    """Call after anyone comes, goes or is made room for. Before the first
    deal, give those waiting a place and seat the places for it; once play
    has started, a no-op: the next deal sees to it."""
    if table.status != "open":
        return
    give_places(table)
    drop_spare_places(table)
    ring = table.places
    dealer = table.dealer if table.dealer in ring else ring[-1]
    _seat(table, deal_lineup(len(ring), ring.index(dealer)))


def seat_first_deal(table: Table) -> None:
    """Seat the table's first hand."""
    _release_unplayed(table)
    arrange_waiting_room(table)
    _seat_the_deal(table, table.dealer or table.places[-1])


def pass_the_deal(table: Table) -> None:
    """Seat the next hand: those waiting get their places, the deal passes
    to the next place in play, and places whose player has left go."""
    _bring_the_host_back(table)
    _release_unplayed(table)
    give_places(table)
    drop_spare_places(table)
    dealer = _upcoming_dealer(table)
    table.places = table.live_places
    _seat_the_deal(table, dealer)


def preview_next_deal(table: Table) -> Table:
    """The table as the next deal would seat it, were it dealt now. A copy:
    nothing about ``table`` changes."""
    copies = {id(p): copy.copy(p) for p in (*table.places, *table.lineup.values())}
    preview = replace(
        table,
        places=[copies[id(p)] for p in table.places],
        lineup={seat: copies[id(p)] for seat, p in table.lineup.items()},
        dealer=copies[id(table.dealer)] if table.dealer else None,
        clients={cid: copy.copy(conn) for cid, conn in table.clients.items()},
    )
    pass_the_deal(preview)
    return preview


def _bring_the_host_back(table: Table) -> None:
    """Dealing on means the host is there: a host who was away plays again
    (their phone slept on the hand summary and this request beat their
    reconnect, or the turn clock moved them out). One who chose to sit out
    or watch stays out, unless the hand would have nobody in it."""
    host = table.clients.get(table.host_client_id or "")
    if host is None:
        return
    place = table.place_of(host.client_id)
    if place is None:
        host.waiting = host.waiting or not others_play(table, None)
    elif place.owner_away or (
        place.sits_out is SitOut.CHOSEN and not others_play(table, place)
    ):
        place.owner_state = OwnerState.PLAYING
        place.sits_out = None
        host.timeout_strikes = 0


def _upcoming_dealer(table: Table) -> Place:
    """The place the next deal passes to: the next one in play."""
    ring = table.places
    k = ring.index(table.dealer or ring[-1])
    candidate = next(p for p in (ring[k + 1 :] + ring[: k + 1]) if not p.retired)
    return table.live_places[_lineup_for(table, candidate).dealer]


def _deal_roles(table: Table) -> tuple[list[Place], list[Place]]:
    """The places the AI plays for an absent owner next deal (filling the
    hand up to five), and the places left out of it altogether.

    An AI place always plays. A player who is dealt out or away has the AI
    stand in for them only when fewer than five would play without it, the
    first such places in deal order.
    """
    live = table.live_places
    absent = [p for p in live if p.owner is not None and not plays_next_deal(table, p)]
    short = max(0, SEATS_PER_HAND - (len(live) - len(absent)))
    return absent[:short], absent[short:]


def _lineup_for(table: Table, dealer: Place) -> Lineup:
    """Who plays which seat when ``dealer`` (a place still at the table)
    deals."""
    ring = table.live_places
    _, out = _deal_roles(table)
    return deal_lineup(len(ring), ring.index(dealer), out={ring.index(p) for p in out})


def _seat(table: Table, lineup: Lineup) -> None:
    ring = table.live_places
    table.dealer = ring[lineup.dealer]
    table.lineup = {seat: ring[i] for seat, i in zip(GAME_SEATS, lineup.seats)}


def _seat_the_deal(table: Table, dealer: Place) -> None:
    """Seat the places for a deal by ``dealer``: those dealt in play, the AI
    stands in for absent players where five are needed, and the rest sit the
    hand out."""
    stand_ins, out = _deal_roles(table)
    _seat(table, _lineup_for(table, dealer))
    for place in table.places:
        place.deals_missed = place.deals_missed + 1 if place.owner_away else 0
        if place.owner is None or place.owner_state is OwnerState.DROPPED:
            continue
        absent = place in stand_ins or place in out
        place.owner_state = OwnerState.SITTING_OUT if absent else OwnerState.PLAYING


def _release_unplayed(table: Table) -> None:
    """A player who isn't in this deal and whose place has never been dealt
    in, one they got in the waiting room, doesn't keep it. Coming back is getting a place like any newcomer.

    At five, one whose connection dropped keeps theirs all the same, to find
    the hand waiting on reconnecting. Past five the hand does without them,
    and they are in line for a place when they are back."""
    for place in table.live_places:
        owner = table.clients.get(place.owner or "")
        if (
            owner is None
            or plays_next_deal(table, place)
            or place.column is not None  # dealt in before
        ):
            continue
        dropped = place.owner_state is OwnerState.DROPPED and place.sits_out is None
        if dropped and len(table.live_places) == SEATS_PER_HAND:
            continue
        forget(table, owner.client_id)
        owner.waiting = dropped
