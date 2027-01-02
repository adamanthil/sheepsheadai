"""Building live tables for tests: AIs with readable ids, players sat down.

Tables are set up the way the server sets them up -- each seat's place
taken over through runtime.places -- so tests never write seats directly.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

from server.runtime.dealing import new_game_for_table
from server.runtime.manager import tables
from server.runtime.models import ClientConn, Place, Table
from server.runtime.next_deal import arrange_waiting_room
from server.runtime.occupants import Occupant
from server.runtime.places import take_over
from server.runtime.seats import GAME_SEATS


def by_seat(public: dict[str, Any], key: str) -> dict[int, Any]:
    """``key`` of each place in a public table, by the seat it plays."""
    return {p["seat"]: p[key] for p in public["places"] if p["seat"] is not None}


def ai_table(
    table_id: str = "t", name: str = "t", ai_name: str = "AI", **table_fields: Any
) -> Table:
    """A table with an AI in every seat, the one in seat N with id ``aiN``
    (and named ``ai_name``, formatted with ``seat``)."""
    places = [
        Place(
            ai=Occupant(
                id=f"ai{seat}", display_name=ai_name.format(seat=seat), is_ai=True
            )
        )
        for seat in GAME_SEATS
    ]
    return Table(id=table_id, name=name, places=places, **table_fields)


def join(table: Table, client_id: str, **conn_fields: Any) -> ClientConn:
    """Add a client to the table without seating them."""
    conn_fields.setdefault("display_name", client_id)
    conn_fields.setdefault("player_id", str(uuid.uuid4()))
    conn = ClientConn(client_id=client_id, **conn_fields)
    table.clients[client_id] = conn
    return conn


def sit(
    table: Table, seat: Optional[int], client_id: str, **conn_fields: Any
) -> ClientConn:
    """Add a client and seat them at ``seat`` (None: just watching)."""
    conn = table.clients.get(client_id) or join(table, client_id, **conn_fields)
    if seat is not None:
        take_over(table, table.lineup[seat], client_id)
    return conn


def wait_for_place(table: Table, client_id: str) -> ClientConn:
    """Add a client who wants to play, as joining does: they have a place
    from the next deal that has one."""
    conn = table.clients.get(client_id) or join(table, client_id)
    conn.waiting = True
    arrange_waiting_room(table)
    return conn


def hosted_table(name: str, guest: str = "guest", status: str = "playing") -> Table:
    """Table ``t``, registered with the manager: the host in seat 5,
    ``guest`` in seat 2 and the AI in the rest. Any status but ``open``
    has its first hand dealt."""
    table = ai_table("t", name)
    table.host_client_id = sit(table, 5, "host").client_id
    sit(table, 2, guest)
    if status != "open":
        table.game = new_game_for_table(table)
        table.ever_dealt = True
    table.status = status
    tables.tables[table.id] = table
    return table
