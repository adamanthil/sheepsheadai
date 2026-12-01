"""The game_table row records who opened the table.

Opt-in like test_api_flow: set TEST_DATABASE_URL to a migrated database.
"""

from __future__ import annotations

import os
import uuid

import pytest

from server.services.persistence.game_table import ensure_game_table
from server.services.persistence.players import ensure_player
from server.services.persistence.pool import open_pool

TEST_DB = os.environ.get("TEST_DATABASE_URL", "")

pytestmark = pytest.mark.skipif(
    not TEST_DB, reason="TEST_DATABASE_URL not set (needs a migrated Postgres)"
)


async def _creator(pool, table_id: uuid.UUID) -> uuid.UUID | None:
    return await pool.fetchval(
        "SELECT creator_player_id FROM game_table WHERE game_table_id = $1", table_id
    )


async def test_creator_is_recorded_once_known_and_kept():
    pool = await open_pool(TEST_DB)
    try:
        opener, other = uuid.uuid4(), uuid.uuid4()
        await ensure_player(pool, opener, None)
        await ensure_player(pool, other, None)
        table_id = uuid.uuid4()

        # Not known at the first deal: the row is still written.
        await ensure_game_table(pool, str(table_id), "t", False)
        assert await _creator(pool, table_id) is None
        # Known by a later deal: filled in.
        await ensure_game_table(pool, str(table_id), "t", False, str(opener))
        assert await _creator(pool, table_id) == opener
        # Never replaced once set.
        await ensure_game_table(pool, str(table_id), "t", False, str(other))
        assert await _creator(pool, table_id) == opener
    finally:
        await pool.close()


async def test_a_creator_not_in_the_database_is_left_null():
    pool = await open_pool(TEST_DB)
    try:
        table_id = uuid.uuid4()
        await ensure_game_table(pool, str(table_id), "t", True, str(uuid.uuid4()))
        row = await pool.fetchrow(
            "SELECT creator_player_id, is_doublers FROM game_table WHERE game_table_id = $1",
            table_id,
        )
        assert row is not None
        assert (row["creator_player_id"], row["is_doublers"]) == (None, True)
    finally:
        await pool.close()
