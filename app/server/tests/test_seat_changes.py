"""Seat changes once a hand is dealt: AI takeover only, never a move."""

from __future__ import annotations

import time
import uuid

import httpx2
import pytest
from fastapi import Request

from server.api import auth
from server.api import tables as tables_api
from server.api.auth import PlayerIdentity, current_player
from server.runtime.dealing import new_game_for_table
from server.runtime.manager import tables
from server.runtime.models import OwnerState, Table
from server.runtime.places import (
    places_due,
    seats_open_to,
    step_away,
    take_over,
    time_out,
)
from server.runtime.seats import GAME_SEATS
from server.services.persistence.sessions import hash_token
from server.tests.table_setup import ai_table, sit


def _table_in_play() -> tuple[Table, uuid.UUID, uuid.UUID]:
    """A live hand: human "seated" at seat 2, AIs elsewhere, and an
    unseated "spectator" client at the table."""
    table = ai_table("t", "seats")
    seated, spectator = uuid.uuid4(), uuid.uuid4()
    sit(table, 2, "seated", display_name="s", player_id=str(seated))
    sit(table, None, "spectator", display_name="v", player_id=str(spectator))
    table.game = new_game_for_table(table)
    table.status = "playing"
    tables.tables["t"] = table
    return table, seated, spectator


@pytest.fixture
async def client(app):
    def fake_player(request: Request) -> PlayerIdentity:
        return PlayerIdentity(id=uuid.UUID(request.headers["x-test-player"]))

    app.dependency_overrides[current_player] = fake_player
    try:
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c
    finally:
        app.dependency_overrides.clear()
        for table in tables.tables.values():
            if table.ai_task:
                table.ai_task.cancel()


async def test_seated_player_cannot_hop_seats_mid_hand(client):
    table, seated, _ = _table_in_play()

    r = await client.post(
        "/api/tables/t/seat",
        json={"client_id": "seated", "seat": 4},
        headers={"x-test-player": str(seated)},
    )

    assert r.status_code == 409
    assert r.json()["detail"] == "seat_not_open"
    # Neither seat 4's hand exposed nor seat 2 stranded empty.
    assert table.seats[2] == "seated"
    assert table.seats[4] == "ai4"
    assert table.seat_of("seated") == 2


async def test_waiting_client_can_take_over_their_due_ai_seat_mid_hand(client):
    table, _, spectator = _table_in_play()
    table.clients["spectator"].waiting = True
    assert places_due(table)["spectator"] is table.lineup[1]

    r = await client.post(
        "/api/tables/t/seat",
        json={"client_id": "spectator", "seat": 1},
        headers={"x-test-player": str(spectator)},
    )

    assert r.status_code == 200
    assert table.seats[1] == "spectator"
    assert table.seat_of("spectator") == 1
    # The seat is theirs now, its AI there to stand in for them.
    assert table.place_of("spectator") is table.lineup[1]


async def test_a_watcher_asks_to_be_dealt_in_before_taking_a_seat(client):
    table, _, spectator = _table_in_play()

    r = await client.post(
        "/api/tables/t/seat",
        json={"client_id": "spectator", "seat": 4},
        headers={"x-test-player": str(spectator)},
    )

    assert (r.status_code, r.json()["detail"]) == (409, "seat_not_open")
    assert table.seats[4] == "ai4"
    assert table.seat_of("spectator") is None


async def test_a_waiting_client_takes_only_the_seat_they_are_due(client):
    table, _, spectator = _table_in_play()
    table.clients["spectator"].waiting = True

    r = await client.post(
        "/api/tables/t/seat",
        json={"client_id": "spectator", "seat": 4},
        headers={"x-test-player": str(spectator)},
    )

    assert (r.status_code, r.json()["detail"]) == (409, "seat_not_open")
    assert table.seat_of("spectator") is None


async def test_unseated_client_cannot_take_human_seat_mid_hand(client):
    table, _, spectator = _table_in_play()

    r = await client.post(
        "/api/tables/t/seat",
        json={"client_id": "spectator", "seat": 2},
        headers={"x-test-player": str(spectator)},
    )

    assert r.status_code == 409
    assert table.seats[2] == "seated"
    assert table.seat_of("spectator") is None


async def test_timed_out_player_may_only_take_back_their_own_seat(client):
    table, _, spectator = _table_in_play()
    # The turn timer moved them out of the seat ai4 now holds.
    take_over(table, table.lineup[4], "spectator")
    time_out(table, "spectator")
    headers = {"x-test-player": str(spectator)}

    elsewhere = await client.post(
        "/api/tables/t/seat",
        json={"client_id": "spectator", "seat": 1},
        headers=headers,
    )
    assert elsewhere.status_code == 409
    assert elsewhere.json()["detail"] == "seat_not_open"

    home = await client.post(
        "/api/tables/t/seat",
        json={"client_id": "spectator", "seat": 4},
        headers=headers,
    )
    assert home.status_code == 200
    assert table.seats[4] == "spectator"
    # Back for good: dealt in again from the next deal.
    assert table.lineup[4].owner_state is OwnerState.PLAYING
    assert table.lineup[4].sits_out is None


async def test_nobody_else_takes_a_timed_out_players_seat(client):
    table, _, spectator = _table_in_play()
    # The turn timer moved them out; the AI plays seat 4 for them.
    take_over(table, table.lineup[4], "spectator")
    time_out(table, "spectator")
    other = uuid.uuid4()
    sit(table, None, "other", player_id=str(other))

    r = await client.post(
        "/api/tables/t/seat",
        json={"client_id": "other", "seat": 4},
        headers={"x-test-player": str(other)},
    )

    assert (r.status_code, r.json()["detail"]) == (409, "seat_not_open")
    assert table.place_of("spectator") is table.lineup[4]


def _with_human_dealt_ai_seat(table: Table) -> None:
    """Seat 3 was dealt to "gone", who disconnected: its AI plays their
    row out and is held for their reclaim. Every other AI seat was dealt
    to the AI."""
    sit(table, 3, "gone", display_name="g")
    step_away(table, "gone", OwnerState.DROPPED)
    table.game_player_is_ai = {1: True, 2: False, 3: False, 4: True, 5: True}


async def _join_as_newcomer(client, monkeypatch) -> dict:
    async def no_db(*_args, **_kwargs):
        return None

    monkeypatch.setattr(tables_api.players_db, "ensure_player", no_db)
    monkeypatch.setattr(tables_api.accounts_db, "verified_username", no_db)
    monkeypatch.setattr(tables_api, "get_db_pool", lambda: object())
    auth._cache[hash_token("newcomer-token")] = (uuid.uuid4(), time.monotonic())
    r = await client.post(
        "/api/tables/t/join",
        json={"display_name": "late"},
        headers={"Authorization": "Bearer newcomer-token"},
    )
    assert r.status_code == 200
    return r.json()


async def test_no_seat_is_open_to_a_watcher_mid_hand():
    table, _, _ = _table_in_play()

    assert seats_open_to(table, "spectator") == []


async def test_only_seats_dealt_to_the_ai_are_due_to_someone_waiting():
    table, _, _ = _table_in_play()
    _with_human_dealt_ai_seat(table)
    table.game_player_is_ai[1] = False  # seat 1 is another absent human's
    table.clients["spectator"].waiting = True

    assert seats_open_to(table, "spectator") == [4]


async def test_mid_hand_joiner_watches_queued_for_an_ai_dealt_seat(client, monkeypatch):
    table, _, _ = _table_in_play()
    _with_human_dealt_ai_seat(table)
    table.game_player_is_ai[1] = False  # seat 1 is another absent human's

    joined = await _join_as_newcomer(client, monkeypatch)

    cid = joined["client_id"]
    assert table.seat_of(cid) is None and table.clients[cid].waiting
    # They may sit down early in the seat they are due.
    assert seats_open_to(table, cid) == [4]
    assert [table.seats[i] for i in (1, 3, 4, 5)] == ["ai1", "ai3", "ai4", "ai5"]


async def test_mid_hand_joiner_waits_for_the_deal_when_no_ai_seat_is_free_now(
    client, monkeypatch
):
    # Every AI seat's hand this deal was a human's, so none can be taken
    # over mid-hand; the newcomer still has the first AI place nobody holds
    # from the next deal.
    table, _, _ = _table_in_play()
    _with_human_dealt_ai_seat(table)
    table.game_player_is_ai = {i: False for i in GAME_SEATS}

    joined = await _join_as_newcomer(client, monkeypatch)

    cid = joined["client_id"]
    assert table.seat_of(cid) is None
    assert places_due(table)[cid] is table.lineup[1]
    assert seats_open_to(table, cid) == []
    assert [table.seats[i] for i in (1, 3, 4, 5)] == ["ai1", "ai3", "ai4", "ai5"]


async def test_unseated_client_cannot_take_another_humans_dealt_seat(client):
    table, _, spectator = _table_in_play()
    _with_human_dealt_ai_seat(table)

    r = await client.post(
        "/api/tables/t/seat",
        json={"client_id": "spectator", "seat": 3},
        headers={"x-test-player": str(spectator)},
    )

    assert (r.status_code, r.json()["detail"]) == (409, "seat_not_open")
    assert table.seats[3] == "ai3"


async def test_owner_may_take_back_their_human_dealt_seat(client):
    table, _, _ = _table_in_play()
    _with_human_dealt_ai_seat(table)
    owner = table.clients["gone"]

    r = await client.post(
        "/api/tables/t/seat",
        json={"client_id": "gone", "seat": 3},
        headers={"x-test-player": owner.player_id or ""},
    )

    assert r.status_code == 200
    assert table.seats[3] == "gone" and table.seat_of(owner.client_id) == 3


async def test_timed_out_owner_may_take_back_their_human_dealt_seat(client):
    table, seated, _ = _table_in_play()
    table.game_player_is_ai = {1: True, 2: False, 3: True, 4: True, 5: True}
    # The turn timer moved the seat-2 human out; ai2 now plays their row.
    time_out(table, "seated")

    r = await client.post(
        "/api/tables/t/seat",
        json={"client_id": "seated", "seat": 2},
        headers={"x-test-player": str(seated)},
    )

    assert r.status_code == 200
    assert table.seats[2] == "seated"


async def test_take_seat_now_ends_the_wait_for_the_next_deal(client):
    table, _, spectator = _table_in_play()
    table.clients["spectator"].waiting = True

    r = await client.post(
        "/api/tables/t/seat",
        json={"client_id": "spectator", "seat": 1},
        headers={"x-test-player": str(spectator)},
    )

    assert r.status_code == 200
    assert table.seat_of("spectator") == 1
    assert not table.clients["spectator"].waiting


async def test_asking_for_a_seat_as_the_hand_ends_means_the_next_one(client):
    table, _, spectator = _table_in_play()
    table.status = "finished"

    r = await client.post(
        "/api/tables/t/seat",
        json={"client_id": "spectator", "seat": 4},
        headers={"x-test-player": str(spectator)},
    )

    assert r.status_code == 200
    assert table.seat_of("spectator") is None
    assert table.clients["spectator"].waiting
