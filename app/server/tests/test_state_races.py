"""Seat-mutation atomicity and bookkeeping pruning."""

from __future__ import annotations

import asyncio
import time
import uuid

from server.runtime.manager import prune_table_state, tables
from server.runtime.models import ClientConn, OwnerState, Table
from server.runtime.places import step_away
from server.tests.clients import as_player
from server.tests.table_setup import ai_table, sit


async def test_concurrent_seat_grab_yields_one_winner(client):
    table = Table(id="t1", name="race")
    p1, p2 = uuid.uuid4(), uuid.uuid4()
    table.clients["c1"] = ClientConn(
        client_id="c1", display_name="a", player_id=str(p1)
    )
    table.clients["c2"] = ClientConn(
        client_id="c2", display_name="b", player_id=str(p2)
    )
    tables.tables["t1"] = table

    r1, r2 = await asyncio.gather(
        client.post(
            "/api/tables/t1/seat",
            json={"client_id": "c1", "seat": 3},
            headers=as_player(p1),
        ),
        client.post(
            "/api/tables/t1/seat",
            json={"client_id": "c2", "seat": 3},
            headers=as_player(p2),
        ),
    )

    assert sorted([r1.status_code, r2.status_code]) == [200, 409]
    # Exactly one of the two owns the seat.
    assert table.seats[3] in {"c1", "c2"}


def test_prune_table_state_sweeps_stale_bookkeeping():
    table = ai_table("t2", "prune")
    # A long-gone client whose seat the AI holds for them.
    stale = sit(table, 1, "gone")
    step_away(table, "gone", OwnerState.DROPPED)
    stale.disconnected_at = time.time() - 3600
    # A recently-disconnected client, their seat held the same way.
    recent = sit(table, 2, "recent")
    step_away(table, "recent", OwnerState.DROPPED)
    recent.disconnected_at = time.time() - 5

    prune_table_state(table)

    assert "gone" not in table.clients
    assert table.place_of("gone") is None and table.lineup[1].owner is None
    assert "recent" in table.clients
    assert table.place_of("recent") is table.lineup[2]
