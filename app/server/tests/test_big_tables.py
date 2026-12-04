"""Tables of more than five: new places at the dealer's right, a rotation
that sits the dealer (and those to their right) out, and running scores
that carry on as people come and go."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import httpx2
import pytest
from fastapi import Request

import server.runtime.dealing as dealing
import server.runtime.seating as seating
from server.api.auth import PlayerIdentity, current_player
from server.runtime.manager import tables
from server.runtime.models import OwnerState, Table
from server.runtime.next_deal import pass_the_deal, seat_first_deal
from server.runtime.places import (
    come_back,
    deal_out,
    forget,
    plays_next_deal,
    seats_open_to,
    step_away,
)
from server.runtime.scores import assign_score_columns
from server.runtime.table_view import place_state, public_table
from server.runtime.views import record_hand_result
from server.tests.table_setup import ai_table, wait_for_place
from sheepshead.game import turns


def _table(size: int, humans: int) -> Table:
    """A table of ``size`` with ``humans`` players dealt in on the first
    hand: the first five over the AIs, the rest in new places."""
    table = ai_table("big", "big", rules={"tableSize": size})
    for i in range(humans):
        wait_for_place(table, f"p{i}")
    table.host_client_id = "p0"
    seat_first_deal(table)
    _deal(table)
    tables.tables[table.id] = table
    return table


def _deal(table: Table) -> None:
    table.game = dealing.new_game_for_table(table)
    table.status = "playing"
    table.results_counted = False
    assign_score_columns(table)


def _play(table: Table) -> None:
    game = table.game
    assert game is not None
    for player, valid in turns(game):
        assert player.act(min(valid))
    table.status = "finished"
    record_hand_result(table)


def _next(table: Table) -> None:
    pass_the_deal(table)
    _deal(table)


def _owners(table: Table) -> list[str | None]:
    return [p.owner for p in table.places]


def test_past_five_newcomers_get_places_of_their_own():
    table = _table(size=7, humans=7)

    assert len(table.places) == 7
    assert all(p.owner for p in table.places)
    assert sorted(p.number for p in table.places) == list(range(1, 8))


def test_each_hand_five_play_and_the_rest_sit_out():
    table = _table(size=7, humans=7)
    sat_out: dict[str, int] = {}
    for _ in range(7):
        _play(table)
        entry = table.results_history[-1]
        dealer = table.dealer
        assert dealer is not None and table.seat_of_place(dealer) is None
        # The dealer and the one to their right sit out, scoring nothing.
        assert len(entry["out"]) == 2 and entry["dealer"] in entry["out"]
        for column in entry["out"]:
            sat_out[column] = sat_out.get(column, 0) + 1
        _next(table)

    assert sorted(sat_out.values()) == [2] * 7
    assert len(table.score_segments) == 1


def test_a_late_joiner_sits_at_the_dealers_right_and_starts_from_zero():
    table = _table(size=7, humans=6)
    _play(table)
    totals = dict(table.running_scores)
    dealer = table.dealer
    assert dealer is not None

    wait_for_place(table, "late")
    _next(table)
    _play(table)

    late = table.place_of("late")
    assert late is not None
    # Just before the dealer in deal order: they deal last in the round.
    assert table.places.index(late) == table.places.index(dealer) - 1

    # Nobody's total restarted; the newcomer's column joined the block.
    assert len(table.score_segments) == 1
    columns = [c["id"] for c in table.score_segments[0]["columns"]]
    assert late.column == columns[-1]
    for column, total in totals.items():
        entry = table.results_history[-1]
        played = [s["score"] for s in entry["bySeat"].values() if s["column"] == column]
        assert table.running_scores[column] == total + sum(played)


def test_the_fifth_player_still_takes_over_an_ai_and_restarts_the_scores():
    table = _table(size=7, humans=4)
    _play(table)

    wait_for_place(table, "fifth")
    _next(table)

    assert len(table.places) == 5
    assert len(table.score_segments) == 2


def test_a_player_leaving_a_big_table_takes_their_place_with_them():
    table = _table(size=7, humans=6)
    _play(table)
    seated = next(p for p in table.lineup.values() if p.owner)
    owner = seated.owner
    assert owner is not None
    column = seated.column

    forget(table, owner)
    del table.clients[owner]

    # It stays for the hand on the table, then goes.
    assert seated in table.places and place_state(table, seated) == "left"
    _next(table)
    assert seated not in table.places and len(table.places) == 5
    # Their column stays in the scores, its total kept.
    assert column in [c["id"] for c in table.score_segments[-1]["columns"]]
    assert column in table.running_scores


def test_a_place_sitting_out_goes_at_once_when_its_player_leaves():
    table = _table(size=7, humans=7)
    out = next(p for p in table.live_places if p not in table.lineup.values())
    if out is table.dealer:
        out = next(
            p
            for p in table.live_places
            if p not in table.lineup.values() and p is not table.dealer
        )
    assert out.owner is not None

    forget(table, out.owner)

    assert out not in table.places


def test_at_five_a_leaver_hands_their_place_to_the_ai():
    table = _table(size=7, humans=5)

    forget(table, "p2")

    assert len(table.places) == 5
    assert all(p.owner != "p2" for p in table.places)


def test_a_new_place_before_the_first_deal_is_seated_at_once():
    table = ai_table("w", "w", rules={"tableSize": 6})
    for i in range(5):
        wait_for_place(table, f"p{i}")

    wait_for_place(table, "sixth")

    # The dealer sits out the first hand; the five to their left play.
    dealer = table.dealer
    assert dealer is not None and table.seat_of_place(dealer) is None
    assert len({p for p in table.lineup.values()}) == 5


def test_nobody_takes_the_seat_of_a_place_on_its_way_out():
    table = _table(size=6, humans=6)
    seat, leaving = next((s, p) for s, p in table.lineup.items())
    assert leaving.owner is not None
    forget(table, leaving.owner)
    _play(table)

    assert leaving.retired
    wait_for_place(table, "late")
    table.status = "playing"  # as if mid-hand
    assert seat not in seats_open_to(table, "late")


def test_a_newcomer_replaces_a_leaver_at_a_table_of_eight():
    table = _table(size=8, humans=8)
    leaving = next(p for p in table.lineup.values())
    assert leaving.owner is not None
    forget(table, leaving.owner)
    wait_for_place(table, "late")

    _play(table)
    _next(table)

    assert table.place_of("late") is not None
    assert sorted(p.number for p in table.places) == list(range(1, 9))


def test_leaving_the_waiting_room_frees_the_place():
    table = ai_table("w", "w", rules={"tableSize": 7})
    for i in range(7):
        wait_for_place(table, f"p{i}")

    forget(table, "p6")
    del table.clients["p6"]
    wait_for_place(table, "late")

    assert "late" in _owners(table) and len(table.places) == 7


def test_a_host_whose_phone_sleeps_in_the_waiting_room_keeps_their_place():
    table = ai_table("w", "w", rules={"tableSize": 5})
    table.host_client_id = "p0"
    for i in range(5):
        wait_for_place(table, f"p{i}")
    for away in ("p0", "p2"):
        step_away(table, away, OwnerState.DROPPED)

    wait_for_place(table, "late")

    # The table is full, so someone away makes way: anyone but the host.
    assert "p0" in _owners(table) and "late" in _owners(table)
    assert table.clients["p2"].waiting


def test_a_newcomer_gets_a_new_place_before_anyone_away_loses_theirs():
    table = ai_table("w", "w", rules={"tableSize": 7})
    for i in range(5):
        wait_for_place(table, f"p{i}")
    step_away(table, "p0", OwnerState.DROPPED)

    wait_for_place(table, "late")

    assert "p0" in _owners(table) and len(table.places) == 6


def test_a_player_who_drops_while_sitting_out_is_not_dealt_in():
    table = _table(size=6, humans=6)
    dealer = table.dealer
    assert dealer is not None and dealer.owner is not None
    away = dealer.owner
    assert table.seat_of(away) is None  # the dealer sits this hand out

    assert step_away(table, away, OwnerState.DROPPED) is None

    assert dealer.owner_state is OwnerState.DROPPED
    _play(table)
    _next(table)
    assert table.seat_of_place(dealer) is None and dealer.owner == away
    assert place_state(table, dealer) == "away"
    # Back before the next deal, they are dealt into it.
    assert come_back(table, away) is None
    _play(table)
    _next(table)
    assert table.seat_of(away) is not None


def test_coming_back_does_not_undo_a_choice_to_sit_out():
    table = _table(size=5, humans=5)
    deal_out(table, "p1", True)
    _play(table)
    _next(table)  # the AI stands in for p1
    step_away(table, "p1", OwnerState.DROPPED)

    assert come_back(table, "p1") is None

    place = table.place_of("p1")
    assert place is not None and place.ai_plays
    assert place.owner_state is OwnerState.SITTING_OUT


async def test_a_disconnect_while_sitting_out_marks_the_place_away(monkeypatch):
    table = _table(size=6, humans=6)
    dealer = table.dealer
    assert dealer is not None and dealer.owner is not None
    notices: list[str] = []

    async def notice(table, conn, text, **kwargs):
        notices.append(text)

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(seating, "post_presence_notice", notice)
    monkeypatch.setattr(seating, "broadcast_table_update", noop)
    monkeypatch.setattr(seating, "schedule_ai_turns", lambda *a, **k: None)
    monkeypatch.setattr(
        seating,
        "get_settings",
        lambda: SimpleNamespace(sheepshead_disconnect_grace_seconds=0),
    )

    seating.schedule_ai_replacement_for_disconnected_human(table, dealer.owner)
    await table.disconnect_tasks[dealer.owner]

    assert dealer.owner_state is OwnerState.DROPPED
    assert not plays_next_deal(table, dealer)
    assert notices == []  # no seat changed hands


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


async def _resize(client, table: Table, cid: str, size: int) -> httpx2.Response:
    return await client.post(
        f"/api/tables/{table.id}/size",
        json={"client_id": cid, "size": size},
        headers={"x-test-player": table.clients[cid].player_id or ""},
    )


async def test_the_host_raises_the_size_mid_game(client):
    table = _table(size=5, humans=5)

    r = await _resize(client, table, "p0", 8)

    assert r.status_code == 200, r.text
    assert table.size == 8
    assert public_table(table)["tableSize"] == 8


async def test_the_size_never_drops_below_the_places_taken(client):
    table = _table(size=7, humans=7)

    r = await _resize(client, table, "p0", 6)

    assert (r.status_code, r.json()["detail"]) == (409, "table_too_full")
    assert table.size == 7


async def test_only_the_host_changes_the_size(client):
    table = _table(size=5, humans=5)

    r = await _resize(client, table, "p1", 6)

    assert r.status_code == 403


@pytest.mark.parametrize("size", [5, 6, 7, 8])
@pytest.mark.parametrize("who", range(8))
def test_taking_over_a_held_place_restarts_the_scores(size, who):
    if who >= size:
        pytest.skip("no such player")
    table = _table(size=size, humans=size)
    table.host_client_id = "p1" if who == 0 else "p0"  # the host is here
    _play(table)
    wait_for_place(table, "late")
    step_away(table, f"p{who}", OwnerState.DROPPED)
    _next(table)  # held for them through this hand
    _play(table)
    assert len(table.score_segments) == 1

    _next(table)

    # At the deal they get the place, whether or not they sit it out.
    late = table.place_of("late")
    assert late is not None
    assert len(table.score_segments) == 2 and table.running_scores == {}
    columns = [c["name"] for c in table.score_segments[-1]["columns"]]
    assert "late" in columns and f"p{who}" not in columns
    assert late.column == table.score_column_key("late")
