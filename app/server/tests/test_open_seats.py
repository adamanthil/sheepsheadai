"""Before the deal: a table opens with an AI in every seat, and players
take seats over from them."""

from __future__ import annotations

import uuid

from server.runtime.manager import TableManager, tables
from server.runtime.seats import GAME_SEATS
from server.tests.clients import as_player
from server.tests.table_setup import sit


async def test_new_table_opens_with_an_ai_in_every_seat():
    table = await TableManager().create_table("full", {})

    occupants = [table.occupants[table.seats[i]] for i in GAME_SEATS]
    assert all(occ.is_ai for occ in occupants)
    assert [occ.display_name for occ in occupants] == [
        "Dan",
        "Kyle",
        "John",
        "Trevor",
        "Tim",
    ]


async def test_moving_seats_hands_the_old_seat_back_to_its_ai(client):
    table = await tables.create_table("move", {})
    player = uuid.uuid4()
    ai5 = table.seats[5]
    sit(table, 5, "p", display_name="P", player_id=str(player))

    r = await client.post(
        f"/api/tables/{table.id}/seat",
        json={"client_id": "p", "seat": 1},
        headers=as_player(player),
    )

    assert r.status_code == 200
    assert table.seats[1] == "p"
    assert table.seats[5] == ai5
    assert table.place_of("p") is table.lineup[1]
    tables.delete_table(table.id)
