"""Hand statistics and the leaderboard over seeded hand records.

Opt-in like test_api_flow: set TEST_DATABASE_URL to a migrated database.
The seeded rows are removed afterwards, so reruns against a long-lived
local database don't crowd the board.
"""

from __future__ import annotations

import os
import uuid

import httpx2
import pytest

from server.services.persistence.sessions import create_session
from server.services.persistence.stats import LEADERBOARD_TZ

TEST_DB = os.environ.get("TEST_DATABASE_URL", "")

pytestmark = pytest.mark.skipif(
    not TEST_DB, reason="TEST_DATABASE_URL not set (needs a migrated Postgres)"
)


class Seeder:
    def __init__(self, pool):
        self.pool = pool
        self.table_id = uuid.uuid4()
        self.players: list[uuid.UUID] = []
        self.cardsets: list[int] = []

    async def start(self):
        self.cardset = await self.pool.fetchval(
            "INSERT INTO cardset (cards_hash) VALUES ($1) RETURNING cardset_id",
            uuid.uuid4().hex,
        )
        await self.pool.execute(
            "INSERT INTO game_table (game_table_id, name, time_created) "
            "VALUES ($1, 'stats', now())",
            self.table_id,
        )

    async def player(
        self, *, username: str | None = None, verified: bool = True
    ) -> uuid.UUID:
        pid = uuid.uuid4()
        self.players.append(pid)
        await self.pool.execute(
            "INSERT INTO player (player_id, name, time_created, last_updated) "
            "VALUES ($1, 'Same Name', now(), now())",
            pid,
        )
        if username is not None:
            await self.pool.execute(
                "INSERT INTO account (player_id, username, email, password_hash, "
                "email_verified_at, time_created, last_updated) "
                "VALUES ($1, $2, $3, 'x', CASE WHEN $4 THEN now() END, now(), now())",
                pid,
                username,
                f"{username}@example.com",
                verified,
            )
        return pid

    async def hands(
        self,
        pid: uuid.UUID,
        scores: list[int | None],
        *,
        picker: list[bool] | None = None,
        partner: list[bool] | None = None,
        leaster: list[bool] | None = None,
        ai_actions: list[int] | None = None,
        excused: list[int] | None = None,
        substituted: list[bool] | None = None,
        dealt: list[list[str]] | None = None,
        other_humans: list[int] | None = None,
        ai_seat: list[str | None] | None = None,
        closed: bool = True,
        called: bool = True,
        months_back: int = 0,
        position: int = 1,
        other_picker: list[int | None] | None = None,
    ) -> None:
        n = len(scores)
        hand_ids = [self.cardset] * n
        if dealt is not None:
            hand_ids = [await self.hand(codes) for codes in dealt]
        games = [uuid.uuid4() for _ in range(n)]
        await self.pool.execute(
            """
            INSERT INTO game (game_id, game_table_id, is_double_on_the_bump,
                              is_called_partner, is_leaster, time_created,
                              time_closed, blind_id)
            SELECT g, $2, true, $6, l, now(), CASE WHEN $3 THEN
                       CASE WHEN $7 = 0 THEN now() ELSE
                           -- Mid-month, $7 Central-time months ago, stored
                           -- naive in the session zone as now() would be.
                           (date_trunc('month', now() AT TIME ZONE $8)
                               - make_interval(months => $7) + interval '14 days')
                               AT TIME ZONE $8 AT TIME ZONE current_setting('TimeZone')
                       END
                   END, $4
            FROM unnest($1::uuid[], $5::bool[]) AS t(g, l)
            """,
            games,
            self.table_id,
            closed,
            self.cardset,
            leaster or [False] * n,
            called,
            months_back,
            LEADERBOARD_TZ,
        )
        await self.pool.execute(
            """
            INSERT INTO game_player (game_id, player_id, name, position, place,
                                     starting_hand_id, is_picker, is_partner,
                                     score, ai_actions, ai_actions_excused,
                                     is_substituted_pick)
            SELECT g, $2, 'p', $10, $10, h, pk, pt, sc, ai, ex, sub
            FROM unnest($1::uuid[], $3::bigint[], $4::bool[], $9::bool[],
                        $5::smallint[], $6::smallint[], $7::smallint[],
                        $8::bool[])
                 AS t(g, h, pk, pt, sc, ai, ex, sub)
            """,
            games,
            pid,
            hand_ids,
            picker or [False] * n,
            scores,
            ai_actions or [0] * n,
            excused or [0] * n,
            substituted or [False] * n,
            partner or [False] * n,
            position,
        )
        # Another seat that picked: the AI, at the given position.
        for game, at in zip(games, other_picker or [None] * n):
            if at is not None:
                await self.pool.execute(
                    "INSERT INTO game_player (game_id, ai_player_id, name, "
                    "position, place, starting_hand_id, is_picker) VALUES ($1, "
                    "(SELECT min(ai_player_id) FROM ai_player), 'ai', $2, $2, $3, "
                    "true)",
                    game,
                    at,
                    self.cardset,
                )
        # Other people dealt into the hand; the remaining seats are left
        # empty, which the stats read the same as seats dealt to the AI.
        for game, count in zip(games, other_humans or [0] * n):
            for position in range(2, 2 + count):
                await self.pool.execute(
                    "INSERT INTO game_player (game_id, player_id, name, position, "
                    "place, starting_hand_id) VALUES ($1, $2, 'o', $3, $3, $4)",
                    game,
                    await self.player(),
                    position,
                    self.cardset,
                )

        # One AI-dealt seat per hand, left to the AI ("ai") or taken over
        # by a person who then bid ("human_bid") or played a card
        # ("human_play") in it.
        for game, kind in zip(games, ai_seat or [None] * n):
            if kind is not None:
                await self.ai_row(game, kind)

    async def ai_row(self, game: uuid.UUID, kind: str) -> None:
        gp_id = await self.pool.fetchval(
            "INSERT INTO game_player (game_id, ai_player_id, name, position, "
            "place, starting_hand_id, is_substituted_pick) "
            "VALUES ($1, (SELECT min(ai_player_id) FROM ai_player), 'ai', 5, "
            "5, $2, $3) RETURNING game_player_id",
            game,
            self.cardset,
            kind == "human_bid",
        )
        trick_id = await self.pool.fetchval(
            "INSERT INTO trick (game_id, index, lead_player_id, points) "
            "VALUES ($1, 0, $2, 0) RETURNING trick_id",
            game,
            gp_id,
        )
        await self.pool.execute(
            "INSERT INTO trick_card (trick_id, card_id, game_player_id, index, "
            "is_substituted) "
            "VALUES ($1, (SELECT card_id FROM card WHERE code = 'QC'), $2, 0, $3)",
            trick_id,
            gp_id,
            kind == "human_play",
        )

    async def hand(self, codes: list[str]) -> int:
        cardset = await self.pool.fetchval(
            "INSERT INTO cardset (cards_hash) VALUES ($1) RETURNING cardset_id",
            uuid.uuid4().hex,
        )
        self.cardsets.append(cardset)
        await self.pool.execute(
            "INSERT INTO cardset_card (cardset_id, card_id) "
            "SELECT $1, card_id FROM card WHERE code = ANY($2)",
            cardset,
            codes,
        )
        return cardset

    async def cleanup(self):
        games = "SELECT game_id FROM game WHERE game_table_id = $1"
        await self.pool.execute(
            "DELETE FROM trick_card WHERE trick_id IN "
            f"(SELECT trick_id FROM trick WHERE game_id IN ({games}))",
            self.table_id,
        )
        await self.pool.execute(
            f"DELETE FROM trick WHERE game_id IN ({games})", self.table_id
        )
        await self.pool.execute(
            f"DELETE FROM game_player WHERE game_id IN ({games})", self.table_id
        )
        await self.pool.execute(
            "DELETE FROM game WHERE game_table_id = $1", self.table_id
        )
        await self.pool.execute(
            "DELETE FROM game_table WHERE game_table_id = $1", self.table_id
        )
        await self.pool.execute(
            "DELETE FROM player WHERE player_id = ANY($1)", self.players
        )
        await self.pool.execute(
            "DELETE FROM cardset_card WHERE cardset_id = ANY($1)", self.cardsets
        )
        await self.pool.execute(
            "DELETE FROM cardset WHERE cardset_id = ANY($1)", self.cardsets
        )


@pytest.fixture
async def seeded(db_app):
    app, pool = db_app
    seeder = Seeder(pool)
    await seeder.start()
    transport = httpx2.ASGITransport(app=app)
    try:
        async with httpx2.AsyncClient(transport=transport, base_url="http://t") as c:
            yield seeder, c
    finally:
        await seeder.cleanup()


def _tag() -> str:
    return uuid.uuid4().hex[:8]


async def test_personal_stats_count_only_finished_scored_hands(seeded):
    seeder, client = seeded
    pid = await seeder.player(username=f"stat_{_tag()}")
    await seeder.hands(
        pid,
        [4, -2, 0, 2],
        picker=[True, True, False, False],
        leaster=[False, False, False, True],
    )
    await seeder.hands(pid, [None])  # passed-out doublers deal: closed, unscored
    await seeder.hands(pid, [6], closed=False)  # still being played
    token = await create_session(seeder.pool, pid)

    r = await client.get(
        "/api/account/stats", headers={"Authorization": f"Bearer {token}"}
    )

    assert r.status_code == 200, r.text
    s = r.json()
    assert (s["hands"], s["total"], s["leaster_hands"]) == (4, 4, 1)
    assert s["sph"] == pytest.approx(1.0)
    assert s["win_pct"] == pytest.approx(0.5)
    # The pass-out was a deal nobody picked: 2 picks in 5 deals.
    assert s["pick_pct"] == pytest.approx(0.4)
    assert (s["rank"], s["qualifies_in"], s["min_hands"]) == (None, 16, 20)
    assert (s["abandoned_hands"], s["ai_assisted_hands"]) == (0, 0)
    assert s["completion_rate"] == 1.0
    assert (s["picks"], s["trump_per_pick"], s["queens_per_pick"]) == (2, 0, 0)


async def test_account_rank_follows_the_score_per_hand_board(seeded):
    seeder, client = seeded
    tag = _tag()
    # sharp out-scores grinder per hand but trails on total, so the two
    # sorts disagree on their order.
    sharp = await seeder.player(username=f"rsharp_{tag}")
    await seeder.hands(sharp, [10] * 20)
    grinder = await seeder.player(username=f"rgrind_{tag}")
    await seeder.hands(grinder, [3] * 200)

    async def rank(pid, sort=None):
        auth = {"Authorization": f"Bearer {await create_session(seeder.pool, pid)}"}
        stats = (await client.get("/api/account/stats", headers=auth)).json()
        if sort is None:
            return stats["rank"]
        params = {"sort": sort}
        board = (
            await client.get("/api/leaderboard", params=params, headers=auth)
        ).json()
        mine = [row for row in board["rows"] if row["is_you"]] or [board["you"]]
        return mine[0]["rank"]

    assert await rank(sharp) == await rank(sharp, "sph")
    assert await rank(grinder) == await rank(grinder, "sph")
    assert await rank(sharp) < await rank(grinder)
    assert await rank(sharp, "total") > await rank(grinder, "total")


async def test_abandoned_hands_count_losses_but_not_wins(seeded):
    seeder, client = seeded
    pid = await seeder.player(username=f"quit_{_tag()}")
    # AI decisions (not excused) per hand: 2 is within the threshold, 3 is
    # over it; excused moves never count.
    await seeder.hands(
        pid,
        [4, 6, -4, 2, 3],
        ai_actions=[2, 3, 3, 5, 0],
        excused=[0, 0, 0, 4, 0],
    )
    token = await create_session(seeder.pool, pid)

    r = await client.get(
        "/api/account/stats", headers={"Authorization": f"Bearer {token}"}
    )

    s = r.json()
    # The +6 is zeroed; the abandoned -4 counts in full.
    assert (s["hands"], s["total"], s["forfeited_score"]) == (5, 5, 6)
    assert s["win_pct"] == pytest.approx(0.6)
    assert (s["abandoned_hands"], s["ai_assisted_hands"]) == (2, 4)
    assert s["completion_rate"] == pytest.approx(0.6)
    assert s["abandon_threshold"] == 2


async def test_splits_by_who_else_was_dealt_in(seeded):
    seeder, client = seeded
    pid = await seeder.player(username=f"split_{_tag()}")
    # Vs the AI: two hands alone with the AI, one of them an abandoned win
    # (counted as 0). With people: one or four other humans dealt in.
    await seeder.hands(
        pid,
        [4, 6, -2, 2, -6],
        ai_actions=[0, 3, 0, 0, 0],
        other_humans=[0, 0, 1, 4, 1],
    )
    token = await create_session(seeder.pool, pid)

    r = await client.get(
        "/api/account/stats", headers={"Authorization": f"Bearer {token}"}
    )

    s = r.json()
    assert s["vs_ai"] == {
        "hands": 2,
        "sph": pytest.approx(2.0),
        "sph_margin": None,  # too few hands for a margin
        "win_pct": pytest.approx(0.5),
    }
    assert s["with_people"]["hands"] == 3
    assert s["with_people"]["sph"] == pytest.approx(-2.0)
    assert s["with_people"]["win_pct"] == pytest.approx(1 / 3)
    # The splits add back up to the headline figures.
    assert s["vs_ai"]["hands"] + s["with_people"]["hands"] == s["hands"]


async def test_a_person_in_an_ai_seat_rules_out_vs_ai(seeded):
    seeder, client = seeded
    pid = await seeder.player(username=f"takeover_{_tag()}")
    # All three hands had an AI-dealt seat; in two a person took it over
    # mid-hand and bid or played in it, which makes them hands with people.
    await seeder.hands(pid, [2, 4, -6], ai_seat=["ai", "human_bid", "human_play"])
    token = await create_session(seeder.pool, pid)

    r = await client.get(
        "/api/account/stats", headers={"Authorization": f"Bearer {token}"}
    )

    s = r.json()
    assert (s["vs_ai"]["hands"], s["vs_ai"]["sph"]) == (1, pytest.approx(2.0))
    assert (s["with_people"]["hands"], s["with_people"]["sph"]) == (
        2,
        pytest.approx(-1.0),
    )


async def test_split_margin_is_a_95_percent_interval(seeded):
    seeder, client = seeded
    pid = await seeder.player(username=f"margin_{_tag()}")
    scores = [2, -2] * 10  # mean 0, sample sd sqrt(80/19)
    await seeder.hands(pid, scores)
    token = await create_session(seeder.pool, pid)

    r = await client.get(
        "/api/account/stats", headers={"Authorization": f"Bearer {token}"}
    )

    vs_ai = r.json()["vs_ai"]
    assert vs_ai["sph"] == pytest.approx(0.0)
    assert vs_ai["sph_margin"] == pytest.approx(1.96 * (80 / 19) ** 0.5 / 20**0.5)
    assert r.json()["with_people"] == {
        "hands": 0,
        "sph": None,
        "sph_margin": None,
        "win_pct": None,
    }


async def test_picking_counts_trump_and_queens_in_the_dealt_hand(seeded):
    seeder, client = seeded
    pid = await seeder.player(username=f"pick_{_tag()}")
    await seeder.hands(
        pid,
        [2, -4, 2, 1],
        picker=[True, True, True, False],
        substituted=[False, False, True, False],
        dealt=[
            # 5 trump (QC QS JD AD 7D), 2 queens.
            ["QC", "QS", "JD", "AD", "7D", "AC"],
            # 1 trump (JH), no queens.
            ["JH", "AC", "10S", "KH", "9C", "7S"],
            # The AI picked for them: left out.
            ["QC", "QS", "QH", "QD", "JC", "JS"],
            # Not a pick: left out.
            ["QC", "QS", "QH", "QD", "JC", "JS"],
        ],
    )
    token = await create_session(seeder.pool, pid)

    r = await client.get(
        "/api/account/stats", headers={"Authorization": f"Bearer {token}"}
    )

    s = r.json()
    assert s["picks"] == 2
    assert s["trump_per_pick"] == pytest.approx(3.0)
    assert s["queens_per_pick"] == pytest.approx(1.0)


async def test_stats_need_a_verified_account(seeded):
    seeder, client = seeded
    guest = await seeder.player()
    unverified = await seeder.player(username=f"unv_{_tag()}", verified=False)
    for pid, detail in ((guest, "account_required"), (unverified, "email_unverified")):
        token = await create_session(seeder.pool, pid)
        r = await client.get(
            "/api/account/stats", headers={"Authorization": f"Bearer {token}"}
        )
        assert (r.status_code, r.json()["detail"]) == (403, detail)


async def test_leaderboard_serves_only_the_top_of_eligible_accounts(seeded):
    seeder, client = seeded
    tag = _tag()
    # 22 eligible players of 50 hands each. Totals, and so score per hand,
    # rise with i, but win rate falls with it, so the default board and the
    # win-rate board run in opposite directions.
    eligible = []
    for i in range(22):
        pid = await seeder.player(username=f"lb{i:02d}_{tag}")
        # total = (i+1)(50-i) - i, increasing over 0..21; win rate (50-i)/50.
        await seeder.hands(pid, [i + 1] * (50 - i) + [-1] * i)
        eligible.append(pid)
    short = await seeder.player(username=f"short_{tag}")
    await seeder.hands(short, [100] * 19)
    hidden = await seeder.player(username=f"hidden_{tag}", verified=False)
    await seeder.hands(hidden, [100] * 60)
    guest = await seeder.player()
    await seeder.hands(guest, [100] * 60)

    r = await client.get("/api/leaderboard")
    board = r.json()
    ours = [row for row in board["rows"] if row["username"].endswith(tag)]
    assert board["sort"] == "sph" and board["min_hands"] == 20
    assert len(board["rows"]) == 20
    # Best score per hand first, and nobody under 20 hands or unverified.
    assert [row["username"] for row in ours][:3] == [
        f"lb21_{tag}",
        f"lb20_{tag}",
        f"lb19_{tag}",
    ]
    names = {row["username"] for row in board["rows"]}
    assert f"short_{tag}" not in names and f"hidden_{tag}" not in names
    assert "Same Name" not in names

    # lb00 scores least per hand: off the page, but shown to its owner.
    token = await create_session(seeder.pool, eligible[0])
    r = await client.get(
        "/api/leaderboard", headers={"Authorization": f"Bearer {token}"}
    )
    you = r.json()["you"]
    assert you["username"] == f"lb00_{tag}" and you["is_you"] is True
    assert you["rank"] > 20
    assert not any(row["is_you"] for row in r.json()["rows"])

    # Re-sorting by win rate puts lb00 first: best-first on every column.
    r = await client.get(
        "/api/leaderboard",
        params={"sort": "win_pct"},
        headers={"Authorization": f"Bearer {token}"},
    )
    top = r.json()["rows"][0]
    assert (top["username"], top["is_you"]) == (f"lb00_{tag}", True)
    assert r.json()["you"] is None

    # Unknown keys are rejected, and so are hands and pick rate: neither
    # is rankable.
    for key in ("worst", "hands", "pick_pct"):
        bad = await client.get("/api/leaderboard", params={"sort": key})
        assert bad.status_code == 422


async def test_leaderboard_ranks_by_counted_scores(seeded):
    seeder, client = seeded
    tag = _tag()
    quitter = await seeder.player(username=f"aquit_{tag}")
    await seeder.hands(quitter, [5] * 50, ai_actions=[3] * 50)
    steady = await seeder.player(username=f"asteady_{tag}")
    await seeder.hands(steady, [1] * 50)

    r = await client.get("/api/leaderboard")

    ours = [row for row in r.json()["rows"] if row["username"].endswith(tag)]
    assert [(row["username"], row["total"]) for row in ours] == [
        (f"asteady_{tag}", 50),
        (f"aquit_{tag}", 0),
    ]
    assert ours[1]["win_pct"] == 0


async def test_partner_mode_and_vs_ai_boards_count_only_their_hands(seeded):
    seeder, client = seeded
    tag = _tag()
    # Called-ace hands with people, and jack-of-diamonds hands vs the AI.
    ace = await seeder.player(username=f"ace_{tag}")
    await seeder.hands(ace, [3] * 25, other_humans=[1] * 25)
    jd = await seeder.player(username=f"jd_{tag}")
    await seeder.hands(jd, [1] * 45, called=False)
    # Enough hands overall, but not enough of either mode or vs the AI.
    mixed = await seeder.player(username=f"mixed_{tag}")
    await seeder.hands(mixed, [2] * 15, other_humans=[1] * 15)
    await seeder.hands(mixed, [2] * 15, called=False, other_humans=[1] * 15)
    # 39 called-ace hands vs the AI at a far better rate: one short of the
    # AI board.
    short = await seeder.player(username=f"aishort_{tag}")
    await seeder.hands(short, [9] * 39)

    async def ours(board: str, **params) -> tuple[dict, set[str]]:
        r = await client.get("/api/leaderboard", params={"board": board, **params})
        assert r.status_code == 200, r.text
        names = {row["username"] for row in r.json()["rows"]}
        return r.json(), {n for n in names if n.endswith(tag)}

    board, names = await ours("overall")
    assert (board["board"], board["min_hands"]) == ("overall", 20)
    assert names == {f"ace_{tag}", f"jd_{tag}", f"mixed_{tag}", f"aishort_{tag}"}

    board, names = await ours("called_ace")
    assert (board["min_hands"], names) == (20, {f"ace_{tag}", f"aishort_{tag}"})
    board, names = await ours("jd")
    assert (board["min_hands"], names) == (20, {f"jd_{tag}"})

    board, names = await ours("vs_ai", sort="sph")
    assert (board["min_hands"], names) == (40, {f"jd_{tag}"})
    row = next(r for r in board["rows"] if r["username"] == f"jd_{tag}")
    assert (row["hands"], row["total"]) == (45, 45)

    bad = await client.get("/api/leaderboard", params={"board": "worst"})
    assert bad.status_code == 422


async def test_monthly_boards_count_only_their_month(seeded):
    seeder, client = seeded
    tag = _tag()
    # Ten hands this month: half the lifetime count, enough for the month.
    fresh = await seeder.player(username=f"mnow_{tag}")
    await seeder.hands(fresh, [50] * 10)
    # Last month's runaway leader, with only three hands so far this month.
    champ = await seeder.player(username=f"mold_{tag}")
    await seeder.hands(champ, [60] * 30, months_back=1)
    await seeder.hands(champ, [1] * 3)
    # Two months back counts toward neither month.
    early = await seeder.player(username=f"mearly_{tag}")
    await seeder.hands(early, [99] * 30, months_back=2)
    token = await create_session(seeder.pool, champ)
    auth = {"Authorization": f"Bearer {token}"}

    async def ours(params: dict, headers: dict | None = None):
        r = await client.get("/api/leaderboard", params=params, headers=headers)
        assert r.status_code == 200, r.text
        board = r.json()
        return board, {
            row["username"] for row in board["rows"] if row["username"].endswith(tag)
        }

    board, names = await ours({"period": "month"}, auth)
    assert (board["min_hands"], names) == (10, {f"mnow_{tag}"})
    assert board["period_start"] < board["period_end"]
    assert board["qualifies_in"] == 7
    # Half of the AI board's 40.
    board, _ = await ours({"period": "month", "board": "vs_ai", "sort": "sph"}, auth)
    assert (board["min_hands"], board["qualifies_in"]) == (20, 17)

    # The finished month: its own board, nothing left to chase.
    board, names = await ours({"period": "last_month"}, auth)
    assert names == {f"mold_{tag}"}
    assert board["period_end"] is not None
    assert board["qualifies_in"] is None

    board, names = await ours({})
    assert board["period"] == "all_time" and board["min_hands"] == 20
    assert names == {f"mold_{tag}", f"mearly_{tag}"}
    assert board["period_start"] is None

    # Nobody signed in: nothing to qualify for.
    board, _ = await ours({"period": "month"})
    assert board["qualifies_in"] is None

    bad = await client.get("/api/leaderboard", params={"period": "week"})
    assert bad.status_code == 422


async def test_pass_outs_count_only_toward_pick_rate(seeded):
    seeder, client = seeded
    tag = _tag()
    pid = await seeder.player(username=f"pass_{tag}")
    # 20 scored hands, 5 of them picked, plus 5 passed-out doublers deals.
    await seeder.hands(pid, [2] * 20, picker=[True] * 5 + [False] * 15)
    await seeder.hands(pid, [None] * 5)
    only = await seeder.player(username=f"onlypass_{tag}")
    await seeder.hands(only, [None] * 3)

    r = await client.get("/api/leaderboard")
    row = next(x for x in r.json()["rows"] if x["username"] == f"pass_{tag}")
    assert (row["hands"], row["total"]) == (20, 40)
    assert row["sph"] == pytest.approx(2.0)
    assert row["win_pct"] == pytest.approx(1.0)
    assert row["pick_pct"] == pytest.approx(5 / 25)

    # Pass-outs alone are no hands: no stats yet, and no 0% pick rate.
    token = await create_session(seeder.pool, only)
    r = await client.get(
        "/api/account/stats", headers={"Authorization": f"Bearer {token}"}
    )
    assert r.status_code == 200, r.text
    assert (r.json()["hands"], r.json()["pick_pct"]) == (0, None)


async def test_a_person_in_an_ai_seat_keeps_a_hand_off_the_ai_board(seeded):
    seeder, client = seeded
    tag = _tag()
    # 40 hands vs the AI, but in one a person bid in an AI-dealt seat: 39
    # count, one short of the board.
    bid = await seeder.player(username=f"tkbid_{tag}")
    await seeder.hands(bid, [1] * 40, ai_seat=["ai"] * 39 + ["human_bid"])
    # 40 clean hands, plus two where a person played in an AI seat.
    play = await seeder.player(username=f"tkplay_{tag}")
    await seeder.hands(play, [1] * 40, ai_seat=["ai"] * 40)
    await seeder.hands(play, [5, 5], ai_seat=["human_play"] * 2)

    r = await client.get("/api/leaderboard", params={"board": "vs_ai"})

    ours = {
        row["username"]: row
        for row in r.json()["rows"]
        if row["username"].endswith(tag)
    }
    assert set(ours) == {f"tkplay_{tag}"}
    assert (ours[f"tkplay_{tag}"]["hands"], ours[f"tkplay_{tag}"]["total"]) == (40, 40)


async def test_pick_when_offered_counts_deals_the_pick_reached(seeded):
    seeder, client = seeded
    pid = await seeder.player(username=f"offer_{_tag()}")
    # From seat 3: picked; seat 2 picked first (never offered); seat 4
    # picked after passing; a leaster; a passed-out doublers deal.
    await seeder.hands(
        pid,
        [2, -1, 1, -1, None],
        position=3,
        picker=[True, False, False, False, False],
        leaster=[False, False, False, True, False],
        other_picker=[None, 2, 4, None, None],
    )
    token = await create_session(seeder.pool, pid)

    r = await client.get(
        "/api/account/stats", headers={"Authorization": f"Bearer {token}"}
    )

    s = r.json()
    assert s["offered_hands"] == 4
    assert s["pick_offered_pct"] == pytest.approx(1 / 4)
    assert s["pick_pct"] == pytest.approx(1 / 5)
    assert s["pick_offers_by_position"] == [
        {"position": p, "offered_hands": 4 if p == 3 else 0, "picks": int(p == 3)}
        for p in range(1, 6)
    ]


async def test_pick_offers_split_by_bidding_position(seeded):
    seeder, client = seeded
    pid = await seeder.player(username=f"bypos_{_tag()}")
    # First to bid: always offered; picked one of two.
    await seeder.hands(
        pid, [2, -1], position=1, picker=[True, False], other_picker=[None, 3]
    )
    # Last to bid: offered only when nobody ahead picked.
    await seeder.hands(
        pid, [-1, 1], position=5, picker=[False, True], other_picker=[2, None]
    )
    token = await create_session(seeder.pool, pid)

    r = await client.get(
        "/api/account/stats", headers={"Authorization": f"Bearer {token}"}
    )

    by = {x["position"]: x for x in r.json()["pick_offers_by_position"]}
    assert (by[1]["offered_hands"], by[1]["picks"]) == (2, 1)
    assert (by[5]["offered_hands"], by[5]["picks"]) == (1, 1)
    assert all(by[p]["offered_hands"] == 0 for p in (2, 3, 4))
    assert r.json()["offered_hands"] == 3
    assert r.json()["pick_offered_pct"] == pytest.approx(2 / 3)


async def test_roles_split_scores_by_part_in_the_hand(seeded):
    seeder, client = seeded
    pid = await seeder.player(username=f"roles_{_tag()}")
    await seeder.hands(pid, [4, -4], picker=[True, True])
    await seeder.hands(pid, [2], partner=[True])
    await seeder.hands(pid, [1, 1, -1])
    await seeder.hands(pid, [None])  # a pass-out has no role or score
    token = await create_session(seeder.pool, pid)

    r = await client.get(
        "/api/account/stats", headers={"Authorization": f"Bearer {token}"}
    )

    roles = {x["role"]: x for x in r.json()["roles"]}
    assert list(roles) == ["picker", "partner", "defender", "leaster"]
    assert (roles["picker"]["hands"], roles["picker"]["sph"]) == (2, 0.0)
    assert roles["picker"]["win_pct"] == pytest.approx(0.5)
    assert (roles["partner"]["hands"], roles["partner"]["sph"]) == (1, 2.0)
    assert roles["defender"]["hands"] == 3
    assert roles["defender"]["sph"] == pytest.approx(1 / 3)
    assert roles["leaster"] == {
        "role": "leaster",
        "hands": 0,
        "sph": None,
        "sph_margin": None,
        "win_pct": None,
    }


async def test_running_score_lists_finished_hands_oldest_first(seeded):
    seeder, client = seeded
    pid = await seeder.player(username=f"running_{_tag()}")
    await seeder.hands(pid, [3], months_back=1, picker=[True])
    # An abandoned win counts as 0; a pass-out and an open hand are left out.
    await seeder.hands(pid, [2, -1], ai_actions=[3, 0])
    await seeder.hands(pid, [None])
    await seeder.hands(pid, [5], closed=False)
    token = await create_session(seeder.pool, pid)

    r = await client.get(
        "/api/account/running-score", headers={"Authorization": f"Bearer {token}"}
    )

    assert r.status_code == 200, r.text
    running = r.json()
    assert running["scores"][0] == 3 and sorted(running["scores"][1:]) == [-1, 0]
    assert running["roles"] == ["picker", "defender", "defender"]
    assert running["multipliers"] == [1, 1, 1]
    assert running["closed"] == sorted(running["closed"])
    assert running["closed"][-1] - running["closed"][0] > 86_400

    guest = await seeder.player()
    token = await create_session(seeder.pool, guest)
    r = await client.get(
        "/api/account/running-score", headers={"Authorization": f"Bearer {token}"}
    )
    assert r.status_code == 403


async def test_personal_stats_filter_by_partner_mode(seeded):
    seeder, client = seeded
    pid = await seeder.player(username=f"modes_{_tag()}")
    # 25 called-ace hands, one of them picked; 5 jack-of-diamonds hands,
    # all picked, plus a jack-of-diamonds pass-out.
    await seeder.hands(pid, [2] + [1] * 24, picker=[True] + [False] * 24)
    await seeder.hands(pid, [-3] * 5, called=False, picker=[True] * 5)
    await seeder.hands(pid, [None], called=False)
    headers = {"Authorization": f"Bearer {await create_session(seeder.pool, pid)}"}

    async def get(path: str, mode: str | None) -> dict:
        params = {"mode": mode} if mode else {}
        r = await client.get(path, params=params, headers=headers)
        assert r.status_code == 200, r.text
        return r.json()

    every = await get("/api/account/stats", None)
    assert (every["hands"], every["total"], every["picks"]) == (30, 11, 6)

    ace = await get("/api/account/stats", "called_ace")
    assert (ace["hands"], ace["total"], ace["picks"]) == (25, 26, 1)
    assert ace["pick_pct"] == 1 / 25
    assert ace["rank"] is not None  # on the called-ace board

    jd = await get("/api/account/stats", "jd")
    assert (jd["hands"], jd["total"], jd["picks"]) == (5, -15, 5)
    assert jd["pick_pct"] == 5 / 6  # the pass-out is a deal not picked
    assert jd["roles"][0] == {**jd["roles"][0], "role": "picker", "hands": 5}
    assert (jd["rank"], jd["qualifies_in"], jd["min_hands"]) == (None, 15, 20)

    assert (await get("/api/account/running-score", "jd"))["scores"] == [-3] * 5
    assert len((await get("/api/account/running-score", "called_ace"))["scores"]) == 25

    r = await client.get(
        "/api/account/stats", params={"mode": "vs_ai"}, headers=headers
    )
    assert r.status_code == 422
