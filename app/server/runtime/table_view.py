"""The table as its players see it: the public table, and each viewer's own
standing (TablePublic in api.schemas, ViewerStanding in the web app's types).

Everything the client is told it may do is decided here or in the rules
this calls, so the page never works it out for itself.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from server.runtime.models import ClientConn, OwnerState, Place, Table
from server.runtime.next_deal import preview_next_deal
from server.runtime.places import others_play, places_due, seats_open_to

# --- Why a place isn't playing ----------------------------------------------


def sit_out_reason(table: Table, place: Place) -> str:
    """Why ``place``'s player isn't playing this hand: the reasons of
    game_sit_out, in the database."""
    if place.owner_away:
        return "away"
    if place.owner_state is OwnerState.SITTING_OUT:
        return "dealt_out"
    return "dealing" if place is table.dealer else "rotation"


def sit_outs(table: Table) -> List[Tuple[str, Optional[int], str]]:
    """Everyone at the table not playing a seat this hand, as (client id,
    place number or None, reason)."""
    out: List[Tuple[str, Optional[int], str]] = []
    for place in table.live_places:
        owner = place.owner
        if owner in table.clients and table.seat_of(owner) is None:
            out.append((owner, place.number, sit_out_reason(table, place)))
    for client_id, conn in table.clients.items():
        if conn.connected and table.place_of(client_id) is None:
            out.append((client_id, None, "watching"))
    return out


def stands_in_for(table: Table, place: Place) -> Optional[ClientConn]:
    """The player whose place the AI plays this hand while they are dealt
    out or away, if they have played it before (the hand counts toward
    their running total)."""
    owner = table.clients.get(place.owner or "")
    if owner is None or not place.ai_plays:
        return None
    if place.column != table.score_column_key(owner.client_id):
        return None
    return owner


def shown_owner(table: Table, place: Place) -> Optional[ClientConn]:
    """The player ``place`` is shown as belonging to, or None for an AI's.

    Once play has started, a seat the AI plays for someone who is away looks
    like any other AI's: it is held for them, but nobody sees that. One who
    asked to be dealt out is still at the table, and keeps their name."""
    held_unseen = (
        place.owner_away
        and table.status != "open"
        and table.seat_of_place(place) is not None
    )
    return None if held_unseen else table.clients.get(place.owner or "")


def _watches(table: Table, conn: ClientConn) -> bool:
    """Whether ``conn`` is here only to watch: without a place and not
    waiting for one, or moved out of theirs by the turn timer."""
    if not conn.connected or conn.waiting:
        return False
    place = table.place_of(conn.client_id)
    return place is None or (place.owner_away and table.status != "open")


def spoken_name(table: Table, place: Place) -> str:
    """Who plays ``place``, in a sentence. An AI playing for someone dealt
    out is "Ann's AI": on the table it goes by Ann's name, under an AI badge."""
    owner = shown_owner(table, place)
    if owner is None:
        return place.ai.display_name
    return f"{owner.display_name}’s AI" if place.ai_plays else owner.display_name


# --- The public table -------------------------------------------------------


def place_state(table: Table, place: Place) -> str:
    """Where ``place`` stands this hand (PlacePublic.state)."""
    if place.retired:
        return "left"
    seated = table.seat_of_place(place) is not None
    if seated and place.ai_plays and shown_owner(table, place) is not None:
        return "away" if table.status == "open" else "ai_playing"
    if seated:
        return "dealing" if place is table.dealer else "dealt"
    reason = sit_out_reason(table, place)
    return "sitting_out" if reason == "rotation" else reason


def _public_place(table: Table, place: Place) -> Dict[str, Any]:
    owner = shown_owner(table, place)
    column = place.column
    # A newcomer who took a hand over from the AI starts at 0, not on the
    # total of the column they will leave behind at the next deal.
    if (
        owner is not None
        and not place.ai_plays
        and table.score_column_key(owner.client_id) != column
    ):
        column = None
    return {
        "place": place.number,
        "occupantId": place.occupant_id,
        "name": owner.display_name if owner else place.ai.display_name,
        "isAI": place.ai_plays,
        "ownerId": owner.client_id if owner else None,
        "state": place_state(table, place),
        "account": owner.account_username if owner else None,
        "seat": table.seat_of_place(place),
        "leavingAfterHand": bool(
            owner and owner.leave_after_hand and not place.ai_plays
        ),
        "total": int(table.running_scores.get(column or "", 0)),
    }


def public_table(table: Table) -> Dict[str, Any]:
    """The table as everyone at it (and the lobby) sees it."""
    host = table.clients.get(table.host_client_id or "")
    next_dealer = None
    if table.status != "open":
        preview = preview_next_deal(table)
        if preview.dealer is not None:
            owner = shown_owner(preview, preview.dealer)
            next_dealer = (owner or preview.dealer.ai).display_name
    due = places_due(table)
    return {
        "id": table.id,
        "name": table.name,
        "status": table.status,
        "rules": table.rules,
        "scoreMultiplier": table.score_multiplier,
        "passOutCount": table.pass_out_count,
        "places": [_public_place(table, place) for place in table.places],
        "waiting": [
            {
                "clientId": client_id,
                "name": conn.display_name,
                "account": conn.account_username,
                "placeDue": client_id in due,
            }
            for client_id, conn in table.clients.items()
            if conn.waiting and conn.disconnected_at is None
        ],
        "watching": [
            {"clientId": client_id, "name": conn.display_name}
            for client_id, conn in table.clients.items()
            if _watches(table, conn)
        ],
        "tableSize": table.size,
        "dealer": table.dealer.number if table.dealer else None,
        "nextDealer": next_dealer,
        "closingAfterHand": table.close_after_hand,
        "host": host.display_name if host else None,
        "hostAccount": host.account_username if host else None,
        "resultsHistory": table.results_history,
        "scoreSegments": table.score_segments,
    }


# --- One viewer's standing --------------------------------------------------


def viewer_standings(table: Table) -> Dict[str, Dict[str, Any]]:
    """Each client's own standing: where they are in this hand and the next,
    and what they may do about it."""
    preview = preview_next_deal(table) if table.status != "open" else None
    due = places_due(table)
    return {
        client_id: _standing(table, conn, preview, due)
        for client_id, conn in table.clients.items()
    }


def _standing(
    table: Table,
    conn: ClientConn,
    preview: Optional[Table],
    due: Dict[str, Optional[Place]],
) -> Dict[str, Any]:
    client_id = conn.client_id
    place = table.place_of(client_id)
    if table.seat_of(client_id) is not None:
        now = "playing"
    elif place is not None:
        reason = sit_out_reason(table, place)
        now = "sitting_out" if reason == "rotation" else reason
    else:
        now = "waiting" if conn.waiting else "watching"

    if place is None:
        sit_out = None
    elif others_play(table, place):
        sit_out = "allowed"
    else:
        others = any(p.owner for p in table.live_places if p is not place)
        sit_out = "last_in" if others else None

    held = due.get(client_id)
    held_for = table.clients.get(held.owner or "") if held is not None else None
    return {
        "now": now,
        "seat": table.seat_of_place(place) if place else None,
        "next": _next_hand(preview, client_id),
        "aiPlays": bool(
            place and place.ai_plays and table.seat_of_place(place) is not None
        ),
        "dealtOutNext": bool(place and place.sits_out is not None),
        "sitOut": sit_out,
        "placeHeldFor": held_for.display_name if held_for else None,
        "openSeats": seats_open_to(table, client_id),
    }


def _next_hand(preview: Optional[Table], client_id: str) -> Optional[str]:
    """Where the next deal puts ``client_id``; None if not in it."""
    place = preview.place_of(client_id) if preview else None
    if preview is None or place is None:
        return None
    if preview.seat_of(client_id) is not None:
        return "playing"
    reason = sit_out_reason(preview, place)
    if reason in ("away", "dealt_out"):
        return None
    return "dealing" if reason == "dealing" else "sitting_out"
