"""The table as its players see it (TablePublic in api.schemas), and who is
not playing a hand and why."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from server.runtime.models import ClientConn, OwnerState, Place, SitOut, Table


def _public_place(table: Table, place: Place) -> Dict[str, Any]:
    occ = place.occupant_id
    human = table.clients.get(occ)
    seat = table.seat_of_place(place)
    column = place.column
    # A newcomer seated between hands starts at 0, not on the total of
    # the column they will leave behind at the next deal.
    if human is not None and table.score_column_key(occ) != column:
        column = None
    owner = table.clients.get(place.owner or "")
    return {
        "place": place.number,
        "occupantId": occ,
        "name": table.occupant_name(occ) or f"Place {place.number}",
        "isAI": place.ai_plays,
        "ownerId": owner.client_id if owner else None,
        "ownerName": owner.display_name if owner else None,
        "state": place_state(table, place),
        "dealtOutNext": place.sits_out is not None,
        # Humans only: a place the AI took over shows no badge.
        "account": human.account_username if human else None,
        "seat": seat,
        "takeable": seat is not None and table.seat_takeable(seat),
        "leavingAfterHand": bool(human and human.leave_after_hand),
        "total": int(table.running_scores.get(column or "", 0)),
    }


def stands_in_for(table: Table, place: Place) -> Optional[ClientConn]:
    """The player whose place the AI plays this hand while they are
    dealt out or away, if they have played it before (the hand counts
    toward their running total)."""
    owner = table.clients.get(place.owner or "")
    if owner is None or not place.ai_plays:
        return None
    if place.column != table.score_column_key(owner.client_id):
        return None
    return owner


def sit_outs(table: Table) -> List[Tuple[str, Optional[int], str]]:
    """Everyone at the table not playing a seat this hand, as (client
    id, place number or None, reason) -- the reasons of game_sit_out."""
    out: List[Tuple[str, Optional[int], str]] = []
    for place in table.live_places:
        owner = place.owner
        if owner not in table.clients or table.seat_of(owner) is not None:
            continue
        if (
            place.owner_state is OwnerState.DROPPED
            or place.sits_out is SitOut.TIMED_OUT
        ):
            reason = "away"
        elif place.sits_out is SitOut.CHOSEN:
            reason = "dealt_out"
        elif place is table.dealer:
            reason = "dealing"
        else:
            reason = "rotation"
        out.append((owner, place.number, reason))
    for client_id, conn in table.clients.items():
        if conn.connected and table.place_of(client_id) is None:
            out.append((client_id, None, "watching"))
    return out


def place_state(table: Table, place: Place) -> str:
    """Where ``place`` stands this hand (PlacePublic.state)."""
    if place.retired:
        return "left"
    if table.seat_of_place(place) is not None:
        if place.owner is not None and place.ai_plays:
            return "ai_playing"
        return "dealing" if place is table.dealer else "dealt"
    if place is table.dealer:
        return "dealing"
    if place.owner is not None and place.owner_state is not OwnerState.PLAYING:
        return "watching"
    if place.owner is not None and place.column is None:
        return "joining"
    return "sitting_out"


def public_table(table: Table) -> Dict[str, Any]:
    host = table.clients.get(table.host_client_id or "")

    return {
        "id": table.id,
        "name": table.name,
        "status": table.status,
        "rules": table.rules,
        "scoreMultiplier": table.score_multiplier,
        "passOutCount": table.pass_out_count,
        "places": [_public_place(table, place) for place in table.places],
        "tableSize": table.size,
        "dealer": table.dealer.number if table.dealer else None,
        "nextDealer": table.upcoming_dealer().number,
        "closingAfterHand": table.close_after_hand,
        "host": host.display_name if host else None,
        "hostAccount": host.account_username if host else None,
        "resultsHistory": table.results_history,
        "scoreSegments": table.score_segments,
    }
