"""The admin dashboard's game statistics, over hands played through the
real hooks.

Opt-in like test_hand_history: set TEST_DATABASE_URL to a migrated database.
Other tests share it, so these compare before and after rather than
asserting totals.
"""

from __future__ import annotations

import os
import uuid

import pytest

from server.services.persistence.players import ensure_player
from server.services.persistence.sessions import create_session
from server.tests.test_hand_history import _play_hand
from server.tests.test_review_api import _client
from sheepshead.game import PARTNER_BY_CALLED_ACE, PARTNER_BY_JD

TEST_DB = os.environ.get("TEST_DATABASE_URL", "")

needs_db = pytest.mark.skipif(
    not TEST_DB, reason="TEST_DATABASE_URL not set (needs a migrated Postgres)"
)


async def _account(pool, player_id: uuid.UUID, admin: bool = False) -> dict:
    """Give ``player_id`` an account; returns its auth header."""
    await ensure_player(pool, player_id, None)
    tag = player_id.hex[:10]
    await pool.execute(
        "INSERT INTO account (player_id, username, email, password_hash, "
        "email_verified_at, time_created, last_updated, is_admin) "
        "VALUES ($1, $2, $3, 'x', now(), now(), now(), $4)",
        player_id,
        f"st_{tag}",
        f"{tag}@example.com",
        admin,
    )
    return {"Authorization": f"Bearer {await create_session(pool, player_id)}"}


async def _stats(client, auth) -> dict:
    r = await client.get("/api/admin/game-stats", headers=auth)
    assert r.status_code == 200, r.text
    return r.json()


# A window's fields that are counts, so zero rather than None when the
# window is empty.
_COUNTS = (
    "hands",
    "account_seats",
    "guest_seats",
    "players",
    "account_players",
    "called_ace_hands",
    "jd_hands",
    "doublers_hands",
    "leasters_hands",
    "sessions",
)


def _window(stats: dict, key: str) -> dict:
    return next(w for w in stats["windows"] if w["key"] == key)


@needs_db
async def test_game_stats_count_new_hands_in_every_window(db_app):
    app, pool = db_app
    # The admin's own account, made before the snapshot; it plays nothing.
    admin = await _account(pool, uuid.uuid4(), admin=True)

    async with _client(app) as client:
        before = await _stats(client, admin)
        # One person alone with the AI, called ace...
        await _play_hand(pool, 3, PARTNER_BY_CALLED_ACE, ai_seats=(2, 3, 4, 5))
        # ...and five people, one with an account, J♦.
        _, players = await _play_hand(pool, 4, PARTNER_BY_JD)
        await _account(pool, players[1])
        after = await _stats(client, admin)

    assert [w["key"] for w in after["windows"]] == ["24h", "7d", "30d"]
    assert len(after["days"]) == 30
    for key in ("24h", "7d", "30d"):
        b, a = _window(before, key), _window(after, key)
        delta = {k: a[k] - b[k] for k in _COUNTS}
        assert delta["hands"] == 2
        assert (delta["account_seats"], delta["guest_seats"]) == (1, 5)
        assert (delta["players"], delta["account_players"]) == (6, 1)
        assert (delta["called_ace_hands"], delta["jd_hands"]) == (1, 1)
        # Neither table plays doublers.
        assert (delta["leasters_hands"], delta["doublers_hands"]) == (2, 0)
        # The five-person hand has no AI seat, so it is in neither split.
        assert a["vs_ai"]["hands"] - b["vs_ai"]["hands"] == 1
        assert a["with_people"]["hands"] - b["with_people"]["hands"] == 0
        assert (
            a["with_people_alone_equivalent"]["hands"]
            - b["with_people_alone_equivalent"]["hands"]
            == 0
        )
        # One session per person per table.
        assert delta["sessions"] == 6
        # Five is the most a hand can seat, so the five-person hand sets
        # the maximum and adds one to the hands at it (none before, if no
        # earlier hand in the window seated five).
        assert a["max_people_per_hand"] == 5
        seated_five = b["max_people_hands"] if b["max_people_per_hand"] == 5 else 0
        assert a["max_people_hands"] == seated_five + 1
        assert 1 <= a["people_per_hand"] <= 5

    def seats(stats: dict, kind: str) -> int:
        return sum(d[kind] for d in stats["days"])

    # Summed over the chart, so a hand closed just past midnight still
    # lands inside it.
    assert seats(after, "account_seats") - seats(before, "account_seats") == 1
    assert seats(after, "guest_seats") - seats(before, "guest_seats") == 5


def _score_sum(split: dict) -> float:
    return (split["sph"] or 0.0) * split["hands"]


@needs_db
async def test_game_stats_with_people_counts_hands_with_the_ai(db_app):
    app, pool = db_app
    admin = await _account(pool, uuid.uuid4(), admin=True)

    async with _client(app) as client:
        before = await _stats(client, admin)
        # Two people and three AI seats: both people's seats count...
        _, pair = await _play_hand(pool, 5, PARTNER_BY_CALLED_ACE, ai_seats=(3, 4, 5))
        # ...and a hand of only people adds nothing.
        await _play_hand(pool, 6, PARTNER_BY_CALLED_ACE)
        after = await _stats(client, admin)

    scores = await pool.fetch(
        "SELECT score FROM game_player WHERE player_id = ANY($1::uuid[])",
        list(pair.values()),
    )
    pair_total = sum(r["score"] for r in scores)
    for key in ("24h", "7d", "30d"):
        b, a = _window(before, key), _window(after, key)
        assert a["vs_ai"]["hands"] == b["vs_ai"]["hands"]
        assert a["with_people"]["hands"] - b["with_people"]["hands"] == 2
        added = _score_sum(a["with_people"]) - _score_sum(b["with_people"])
        assert added == pytest.approx(pair_total)
        # One hand, scaled to one person against four AI seats: the pair's
        # total over the three AI seats they played, × 4.
        eq_a = a["with_people_alone_equivalent"]
        eq_b = b["with_people_alone_equivalent"]
        assert eq_a["hands"] - eq_b["hands"] == 1
        added_eq = _score_sum(eq_a) - _score_sum(eq_b)
        assert added_eq == pytest.approx(pair_total * 4 / 3)


@needs_db
async def test_game_stats_are_for_administrators_only(db_app):
    app, pool = db_app
    member = await _account(pool, uuid.uuid4())

    async with _client(app) as client:
        refused = await client.get("/api/admin/game-stats", headers=member)
        anonymous = await client.get("/api/admin/game-stats")

    assert refused.status_code == 404
    assert anonymous.status_code == 401
