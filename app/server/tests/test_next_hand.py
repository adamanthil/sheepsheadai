"""Next hand: the host passes the deal on and deals, in one step."""

from __future__ import annotations

import uuid

import httpx2
import pytest
from fastapi import Request

import server.runtime.deal_flow as deal_flow
import server.runtime.dealing as dealing
from server.api.auth import PlayerIdentity, current_player
from server.runtime.manager import tables
from server.runtime.models import ClientConn, OwnerState, Table
from server.runtime.places import give_back, step_away
from server.runtime.seats import GAME_SEATS
from server.tests.table_setup import ai_table, sit


class _Socket:
    """A connected tab that accepts whatever the table broadcasts."""

    async def send_text(self, text: str) -> None:
        pass


def _join(table: Table, cid: str, seat: int) -> ClientConn:
    return sit(table, seat, cid)


def _table(status: str) -> Table:
    """Host in seat 5, a guest in seat 2, the AI in the rest."""
    table = ai_table("t", "next")
    table.host_client_id = _join(table, "host", seat=5).client_id
    _join(table, "guest", seat=2)
    if status != "open":
        table.game = dealing.new_game_for_table(table)
        table.ever_dealt = True
    table.status = status
    tables.tables[table.id] = table
    return table


@pytest.fixture
async def client(app, monkeypatch):
    """Requests as the host, with the DB and the AI turn loop stubbed out."""

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(deal_flow, "get_db_pool", lambda: object())
    monkeypatch.setattr(deal_flow, "ensure_game_table", noop)
    monkeypatch.setattr(deal_flow, "persist_started_game", noop)
    monkeypatch.setattr(deal_flow, "schedule_ai_turns", lambda *a, **k: None)
    monkeypatch.setattr(dealing, "build_table_agent", lambda s: object())

    def fake_player(request: Request) -> PlayerIdentity:
        return PlayerIdentity(id=uuid.UUID(request.headers["x-test-player"]))

    app.dependency_overrides[current_player] = fake_player
    try:
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c
    finally:
        app.dependency_overrides.clear()


async def _next_hand(client, table: Table) -> httpx2.Response:
    host = table.clients["host"]
    return await client.post(
        "/api/tables/t/next-hand",
        json={"client_id": host.client_id},
        headers={"x-test-player": host.player_id or ""},
    )


async def test_next_hand_passes_the_deal_and_deals(client):
    table = _table("finished")
    finished = table.game
    table.doublings = 2

    r = await _next_hand(client, table)

    assert r.status_code == 200, r.text
    assert r.json()["status"] == "playing"
    # Everyone moves down a seat, seat 1's into seat 5.
    assert [table.seats[i] for i in GAME_SEATS] == [
        "guest",
        "ai3",
        "ai4",
        "host",
        "ai1",
    ]
    assert table.seat_of("host") == 4
    assert table.seat_of("guest") == 1
    assert table.game is not None and table.game is not finished
    assert table.status == "playing"
    assert table.score_multiplier == 1


async def test_a_refused_next_hand_leaves_the_finished_hand_alone(client):
    table = _table("finished")
    finished = table.game
    seats = dict(table.seats)
    # The table is closing and its last hand is being settled.
    table.settling = True

    r = await _next_hand(client, table)

    assert (r.status_code, r.json()["detail"]) == (409, "table_closing")
    assert table.seats == seats
    assert table.game is finished and table.status == "finished"


async def test_host_cannot_deal_over_a_hand_in_play(client):
    # Mid-hand this would discard the deal unrecorded, erasing a hand the
    # host was losing. It is also what a double-submitted Next hand meets.
    table = _table("playing")
    game = table.game

    r = await _next_hand(client, table)

    assert (r.status_code, r.json()["detail"]) == (409, "hand_in_progress")
    assert table.game is game and table.status == "playing"
    assert table.seat_of("host") == 5


async def test_next_hand_needs_a_hand_to_follow(client):
    table = _table("open")

    r = await _next_hand(client, table)

    assert (r.status_code, r.json()["detail"]) == (400, "no_hand_finished")
    assert table.game is None and table.status == "open"


async def test_a_host_moved_out_by_the_turn_clock_is_sat_back_down(client):
    table = _table("finished")
    host = table.clients["host"]
    host.sockets.add(_Socket())  # type: ignore[arg-type]  # connected
    step_away(table, "host", OwnerState.TIMED_OUT)
    host.timeout_strikes = 3

    r = await _next_hand(client, table)

    assert r.status_code == 200, r.text
    # Back in seat 5, then down a seat with everyone else.
    assert table.seats[4] == "host"
    assert table.lineup[4].owner_state is OwnerState.PLAYING
    assert host.timeout_strikes == 0
    assert "host" not in table.disconnect_tasks


async def test_a_host_whose_phone_slept_is_sat_back_down(client):
    # Their socket dropped on the hand summary and the AI took the seat;
    # Next hand arrives before the reconnect that would reclaim it.
    table = _table("finished")
    step_away(table, "host", OwnerState.DROPPED)

    r = await _next_hand(client, table)

    assert r.status_code == 200, r.text
    assert table.seats[4] == "host"
    # Still away: the AI takes over again unless they reconnect in time.
    assert "host" in table.disconnect_tasks
    table.disconnect_tasks["host"].cancel()


async def test_a_host_without_a_free_seat_deals_and_watches(client):
    table = _table("finished")
    host = table.clients["host"]
    host.sockets.add(_Socket())  # type: ignore[arg-type]
    give_back(table, "host")
    # Other players have since taken every AI seat.
    for seat in (1, 3, 4, 5):
        _join(table, f"p{seat}", seat=seat)

    r = await _next_hand(client, table)

    assert r.status_code == 200, r.text
    assert table.seat_of("host") is None and "host" not in table.seats.values()


def _queue(table: Table, cid: str, seat: int) -> ClientConn:
    """A connected newcomer watching the hand, promised ``seat``'s AI."""
    conn = sit(table, None, cid)
    conn.sockets.add(_Socket())  # type: ignore[arg-type]
    table.lineup[seat].incoming = cid
    return conn


async def test_a_queued_newcomer_takes_their_ai_seat_at_the_deal(client):
    table = _table("finished")
    _queue(table, "late", 3)

    r = await _next_hand(client, table)

    assert r.status_code == 200, r.text
    # Seat 3, then down a seat with everyone else.
    assert table.seats[2] == "late"
    assert table.lineup[2].ai.id == "ai3" and table.lineup[2].incoming is None


async def test_a_queued_newcomer_whose_ai_is_gone_takes_another(client):
    table = _table("finished")
    _queue(table, "late", 3)
    _join(table, "quick", seat=3)  # took seat 3 over between hands

    r = await _next_hand(client, table)

    assert r.status_code == 200, r.text
    # Seat 1, the first AI seat left, then down into seat 5.
    assert table.seats[5] == "late"


async def test_an_offline_queued_newcomer_waits_for_a_later_deal(client):
    table = _table("finished")
    late = _queue(table, "late", 3)
    late.sockets.clear()

    r = await _next_hand(client, table)

    assert r.status_code == 200, r.text
    assert table.seat_of("late") is None
    assert next(p for p in table.places if p.incoming == "late").ai.id == "ai3"


async def test_the_host_and_a_queued_newcomer_get_different_seats(client):
    table = _table("finished")
    host = table.clients["host"]
    host.sockets.add(_Socket())  # type: ignore[arg-type]
    give_back(table, "host")  # seat 5 to its AI, nobody's to reclaim
    _queue(table, "late", 1)

    r = await _next_hand(client, table)

    assert r.status_code == 200, r.text
    # The host skips the AI promised to the newcomer.
    assert {table.seat_of("host"), table.seat_of("late")} == {5, 2}
