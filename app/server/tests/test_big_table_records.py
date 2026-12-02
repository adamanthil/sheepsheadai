"""What a deal records about the table: its size, who dealt, each row's
place, whose place the AI played, and who sat the hand out.

Opt-in like test_api_flow: set TEST_DATABASE_URL to a migrated database.
"""

from __future__ import annotations

import os
import uuid
from uuid import UUID

import pytest

from server.runtime.dealing import new_game_for_table
from server.runtime.models import Table
from server.runtime.places import deal_out, pass_the_deal, seat_newcomer
from server.runtime.scores import assign_score_columns
from server.services.persistence.game_table import ensure_game_table
from server.services.persistence.hand_setup import persist_started_game
from server.services.persistence.players import ensure_player
from server.tests.table_setup import ai_table, sit

TEST_DB = os.environ.get("TEST_DATABASE_URL", "")

pytestmark = pytest.mark.skipif(
    not TEST_DB, reason="TEST_DATABASE_URL not set (needs a migrated Postgres)"
)


class _Socket:
    async def send_text(self, text: str) -> None:
        pass


async def _table(pool, size: int, humans: int) -> Table:
    table = ai_table(str(uuid.uuid4()), "records", rules={"tableSize": size})
    for i in range(humans):
        conn = sit(table, None, f"p{i}")
        conn.sockets.add(_Socket())  # type: ignore[arg-type]
        await ensure_player(pool, UUID(conn.player_id), None)
        seat_newcomer(table, f"p{i}", queue=False)
    await ensure_game_table(pool, table.id, table.name, False)
    return table


async def _deal(pool, table: Table) -> str:
    pass_the_deal(table)
    table.game = new_game_for_table(table)
    assign_score_columns(table)
    await persist_started_game(pool, table, table.game)
    assert table.current_game_id is not None
    return table.current_game_id


def _player(table: Table, cid: str) -> UUID:
    return UUID(table.clients[cid].player_id)


async def test_a_big_table_records_its_size_dealer_and_who_sat_out(db_app):
    _, pool = db_app
    table = await _table(pool, size=7, humans=7)
    await _deal(pool, table)  # everyone has a place of their own now
    deal_out(table, "p3", True)
    watcher = sit(table, None, "watcher")
    watcher.sockets.add(_Socket())  # type: ignore[arg-type]
    await ensure_player(pool, UUID(watcher.player_id), None)

    game_id = await _deal(pool, table)

    async with pool.acquire() as conn:
        game = await conn.fetchrow(
            "SELECT table_size, dealer_player_id FROM game WHERE game_id = $1",
            UUID(game_id),
        )
        places = await conn.fetch(
            "SELECT place FROM game_player WHERE game_id = $1", UUID(game_id)
        )
        sat_out = await conn.fetch(
            "SELECT player_id, place, reason FROM game_sit_out WHERE game_id = $1",
            UUID(game_id),
        )
    dealer = table.dealer
    assert dealer is not None and dealer.owner is not None
    assert game["table_size"] == 7
    assert game["dealer_player_id"] == _player(table, dealer.owner)
    assert {r["place"] for r in places} == {p.number for p in table.lineup.values()}
    # Six still in play: the dealer sits out in turn, p3 by choice, and the
    # watcher has no place.
    reasons = {r["player_id"]: (r["place"], r["reason"]) for r in sat_out}
    assert reasons == {
        _player(table, dealer.owner): (dealer.number, "dealing"),
        _player(table, "p3"): (table.place_of("p3").number, "dealt_out"),  # type: ignore[union-attr]
        _player(table, "watcher"): (None, "watching"),
    }


async def test_the_ai_standing_in_records_whose_place_it_played(db_app):
    _, pool = db_app
    table = await _table(pool, size=5, humans=3)
    await _deal(pool, table)  # p1 plays their place once
    deal_out(table, "p1", True)

    game_id = await _deal(pool, table)

    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT player_id, ai_player_id, stand_in_for_player_id, place
            FROM game_player WHERE game_id = $1 AND stand_in_for_player_id IS NOT NULL
            """,
            UUID(game_id),
        )
    place = table.place_of("p1")
    assert place is not None
    assert row is not None
    assert row["player_id"] is None and row["ai_player_id"] is not None
    assert row["stand_in_for_player_id"] == _player(table, "p1")
    assert row["place"] == place.number
