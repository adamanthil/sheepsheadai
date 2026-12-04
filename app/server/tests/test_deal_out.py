"""Deal me out: a player sits out from the next deal on and keeps their
place, the AI standing in only where five are needed."""

from __future__ import annotations

import uuid

import httpx2
import pytest
from fastapi import Request

import server.runtime.deal_flow as deal_flow
import server.runtime.dealing as dealing
from server.api.auth import PlayerIdentity, current_player
from server.runtime.manager import tables
from server.runtime.models import OwnerState, Place, SitOut, Table
from server.runtime.occupants import Occupant
from server.runtime.places import (
    PlaceRefused,
    come_back,
    deal_out,
    may_reclaim_seat,
    pass_the_deal,
    seat_the_deal,
    step_away,
    take_over,
    time_out,
)
from server.runtime.scores import assign_score_columns
from server.runtime.table_view import place_state, public_table
from server.runtime.views import record_hand_result
from server.tests.table_setup import ai_table, by_seat, sit
from sheepshead.game import turns


class _Socket:
    async def send_text(self, text: str) -> None:
        pass


def _finished_table(humans: int = 2) -> Table:
    """Host in seat 5, guests from seat 1 up, the AI in the rest; one hand
    played and recorded."""
    table = ai_table("t", "deal out")
    host = sit(table, 5, "host")
    host.sockets.add(_Socket())  # type: ignore[arg-type]
    table.host_client_id = "host"
    for seat in range(1, humans):
        sit(table, seat, f"g{seat}").sockets.add(_Socket())  # type: ignore[arg-type]
    _play_a_hand(table)
    tables.tables[table.id] = table
    return table


def _play_a_hand(table: Table) -> None:
    table.game = dealing.new_game_for_table(table)
    table.status = "playing"
    table.results_counted = False
    for player, valid in turns(table.game):
        assert player.act(min(valid))
    table.status = "finished"
    record_hand_result(table)


@pytest.fixture
async def client(app, monkeypatch):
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


async def _post(client, table: Table, cid: str, path: str, **body) -> httpx2.Response:
    conn = table.clients[cid]
    return await client.post(
        f"/api/tables/{table.id}/{path}",
        json={"client_id": cid, **body},
        headers={"x-test-player": conn.player_id or ""},
    )


def _state_of(table: Table, cid: str) -> str:
    place = table.place_of(cid)
    assert place is not None
    return place_state(table, place)


async def test_a_player_dealt_out_has_the_ai_stand_in_and_keeps_their_total(client):
    table = _finished_table()
    guest = table.place_of("g1")
    assert guest is not None
    total = table.running_scores[guest.column or ""]

    r = await _post(client, table, "g1", "deal_out", on=True)
    assert r.status_code == 200, r.text
    # Still in the hand being shown; out from the next one.
    assert public_table(table)["places"][0]["dealtOutNext"] is True
    r = await _post(client, table, "host", "next-hand")
    assert r.status_code == 200, r.text

    assert table.seat_of("g1") is None
    assert table.place_of("g1") is guest and guest.ai_plays
    assert _state_of(table, "g1") == "ai_playing"
    # The AI's hand adds to their total, in the same block.
    seat = table.seat_of_place(guest)
    assert seat is not None
    _play_a_hand(table)
    assert len(table.score_segments) == 1
    assert guest.column == table.score_column_key("g1")
    played = table.results_history[-1]["bySeat"][seat]
    assert played["column"] == guest.column
    assert table.running_scores[guest.column or ""] == total + played["score"]


async def test_a_player_dealt_back_in_plays_the_next_hand(client):
    table = _finished_table()
    deal_out(table, "g1", True)
    pass_the_deal(table)
    _play_a_hand(table)

    r = await _post(client, table, "g1", "deal_out", on=False)
    assert r.status_code == 200, r.text
    r = await _post(client, table, "host", "next-hand")
    assert r.status_code == 200, r.text

    assert table.seat_of("g1") is not None
    assert len(table.score_segments) == 1


async def test_the_last_player_in_may_not_deal_out(client):
    table = _finished_table(humans=2)
    deal_out(table, "g1", True)

    r = await _post(client, table, "host", "deal_out", on=True)

    assert (r.status_code, r.json()["detail"]) == (409, "last_player_in")
    assert table.place_of("host").sits_out is None  # type: ignore[union-attr]


async def test_a_host_who_chose_to_sit_out_is_not_sat_back_down(client):
    table = _finished_table()
    deal_out(table, "host", True)

    r = await _post(client, table, "host", "next-hand")

    assert r.status_code == 200, r.text
    assert table.seat_of("host") is None
    assert _state_of(table, "host") == "ai_playing"


def test_a_player_still_away_at_the_deal_is_dealt_out():
    table = _finished_table()
    step_away(table, "g1", OwnerState.DROPPED)

    pass_the_deal(table)

    place = table.place_of("g1")
    assert place is not None and place.ai_plays
    assert table.seat_of_place(place) is not None  # the AI stands in


def test_a_newcomer_cannot_take_a_dealt_out_players_place():
    table = _finished_table()
    deal_out(table, "g1", True)
    pass_the_deal(table)
    held = table.place_of("g1")

    sit(table, None, "late")
    deal_out(table, "late", False)

    promised = next(p for p in table.places if p.incoming == "late")
    assert promised is not held and promised.owner is None


def test_just_watch_gives_up_the_wait_for_a_seat():
    table = _finished_table()
    sit(table, None, "late")
    deal_out(table, "late", False)
    assert any(p.incoming == "late" for p in table.places)

    deal_out(table, "late", True)

    assert all(p.incoming is None for p in table.places)


def test_no_seat_to_ask_for_at_a_full_table():
    table = _finished_table(humans=5)
    sit(table, None, "late")

    with pytest.raises(PlaceRefused) as refused:
        deal_out(table, "late", False)

    assert refused.value.reason == "table_full"


def _ring_table(owners: list[str]) -> Table:
    """A table whose places, in deal order, belong to ``owners``."""
    places = [
        Place(ai=Occupant(id=f"ai{i}", display_name="AI", is_ai=True))
        for i in range(len(owners))
    ]
    table = Table(id="ring", name="ring", places=places)
    for place, owner in zip(places, owners):
        sit(table, None, owner)
        place.owner = owner
    pass_the_deal(table)
    assign_score_columns(table)  # everyone has been dealt in
    return table


def test_past_five_the_dealer_sits_out():
    table = _ring_table(["a", "b", "c", "d", "e", "f"])

    public = public_table(table)
    states = {p["ownerId"]: p["state"] for p in public["places"]}
    assert list(states.values()).count("dealing") == 1
    assert sum(1 for s in states.values() if s in ("dealt", "dealing")) == 6
    assert len(by_seat(public, "ownerId")) == 5
    dealer = table.dealer
    assert dealer is not None and table.seat_of_place(dealer) is None


def test_past_five_a_dealt_out_player_just_watches():
    table = _ring_table(["a", "b", "c", "d", "e", "f"])
    deal_out(table, "c", True)

    pass_the_deal(table)

    place = table.place_of("c")
    assert place is not None and table.seat_of_place(place) is None
    assert place_state(table, place) == "watching"
    # Five others play, so nobody sits out in turn.
    assert table.dealer is not None and table.seat_of_place(table.dealer) == 5


def test_the_turn_timer_deals_a_player_out():
    table = _finished_table()
    table.status = "playing"

    time_out(table, "g1")

    place = table.place_of("g1")
    assert place is not None and place.sits_out is SitOut.TIMED_OUT
    pass_the_deal(table)
    assert table.seat_of("g1") is None


def test_timing_out_after_choosing_to_sit_out_stays_a_choice():
    table = _finished_table()
    table.status = "playing"
    deal_out(table, "g1", True)

    time_out(table, "g1")

    place = table.place_of("g1")
    assert place is not None and place.sits_out is SitOut.CHOSEN


def test_a_player_whose_connection_dropped_before_the_first_deal_keeps_their_seat():
    table = ai_table("t", "first deal")
    sit(table, 5, "host").sockets.add(_Socket())  # type: ignore[arg-type]
    table.host_client_id = "host"
    sit(table, 2, "gone")
    step_away(table, "gone", OwnerState.DROPPED)

    seat_the_deal(table, table.dealer or table.places[-1])

    # The AI plays their hand until they are back, when it is theirs.
    assert table.lineup[2].owner == "gone" and table.lineup[2].ai_plays
    assert come_back(table, "gone") == 2
    assert table.seat_of("gone") == 2


def test_a_player_who_asked_out_before_ever_playing_leaves_a_plain_ai_seat():
    table = ai_table("t", "first deal")
    sit(table, 5, "host").sockets.add(_Socket())  # type: ignore[arg-type]
    table.host_client_id = "host"
    sit(table, 2, "out")
    deal_out(table, "out", True)

    seat_the_deal(table, table.dealer or table.places[-1])

    assert table.place_of("out") is None
    assert table.lineup[2].owner is None


async def test_the_first_hand_is_not_dealt_without_the_host(client):
    table = ai_table("t", "first deal")
    sit(table, 5, "host")
    table.host_client_id = "host"
    sit(table, 1, "g1").sockets.add(_Socket())  # type: ignore[arg-type]
    tables.tables[table.id] = table
    step_away(table, "host", OwnerState.DROPPED)

    r = await _post(client, table, "host", "start")

    assert r.status_code == 400 and r.json()["detail"] == "host_not_seated"
    assert table.status == "open" and table.place_of("host") is not None


async def test_the_first_hand_is_not_dealt_with_the_host_sitting_out(client):
    table = ai_table("t", "first deal")
    sit(table, 5, "host").sockets.add(_Socket())  # type: ignore[arg-type]
    table.host_client_id = "host"
    sit(table, 1, "g1").sockets.add(_Socket())  # type: ignore[arg-type]
    tables.tables[table.id] = table
    deal_out(table, "host", True)

    r = await _post(client, table, "host", "start")

    assert r.status_code == 400 and r.json()["detail"] == "host_not_seated"
    assert table.place_of("host") is not None


def test_a_timed_out_player_dealt_back_in_may_still_take_their_hand_back():
    table = _finished_table()
    table.status = "playing"
    time_out(table, "g1")

    deal_out(table, "g1", False)

    assert may_reclaim_seat(table, table.clients["g1"], 1)


async def test_a_player_who_sat_out_by_choice_waits_for_the_next_deal(client):
    table = _finished_table()
    deal_out(table, "g1", True)
    r = await _post(client, table, "host", "next-hand")
    assert r.status_code == 200, r.text
    assert _state_of(table, "g1") == "ai_playing"  # the AI stands in

    deal_out(table, "g1", False)

    # The stand-in's hand is not theirs to take over.
    assert not may_reclaim_seat(table, table.clients["g1"], 1)


def test_a_place_left_for_another_seat_is_a_plain_ai_place_again():
    table = ai_table("t", "first deal")
    sit(table, 5, "host")
    sit(table, 2, "mover")
    deal_out(table, "mover", True)
    left = table.lineup[2]

    take_over(table, table.lineup[3], "mover")

    assert left.owner is None and left.sits_out is None
    assert left.owner_state is OwnerState.PLAYING
    public = {p["place"]: p for p in public_table(table)["places"]}
    assert public[left.number]["dealtOutNext"] is False
