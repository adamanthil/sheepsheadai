"""Site-wide game statistics for the admin dashboard.

Everything counts finished, scored hands (pass-outs left out) and the
people's seats in them; seats the AI was dealt don't count as people.
"Accounts" are seats whose player has an account now, verified or not.

A session is one player's run of hands at one table: hands grouped by
(player, table) inside the window. A player who leaves and rejoins the
same table continues the same session.

The windows roll: the last 24 hours, 7 days and 30 days. The chart's
days run midnight to midnight in LEADERBOARD_TZ, like the leaderboard's
months.
"""

from __future__ import annotations

from typing import Literal

import asyncpg

from server.services.persistence.stats import (
    COUNTED_SCORE_SQL,
    LEADERBOARD_TZ,
    PERSON_SEAT_SQL,
    sph_margin,
)

WindowKey = Literal["24h", "7d", "30d"]
# Each window and its span, shortest first; the last is the longest.
WINDOWS: tuple[tuple[WindowKey, str], ...] = (
    ("24h", "24 hours"),
    ("7d", "7 days"),
    ("30d", "30 days"),
)
CHART_DAYS = 30

# A constant, never caller-controlled: interpolated below.
_WINDOWS_VALUES = ", ".join(
    f"({i}, '{key}', interval '{span}')" for i, (key, span) in enumerate(WINDOWS)
)

# One row per window, in WINDOWS order. Every window gets its row: the
# seats are left-joined to the windows, so an empty window counts zeros
# (count(col) skips the NULL row) and averages NULL.
#
# Each hand is classed by its people's seats (PERSON_SEAT_SQL, the
# leaderboard's test) over only the longest window's games: "vs the AI"
# seats one person, "with people" two or more beside at least one AI
# seat. A hand of only people is neither, as no score in it is won from
# the AI.
#
# "With people" is also given per hand as an alone-equivalent score: the
# people's total × 4 / the AI's seats. A hand's scores sum to zero, so
# that is what one person alone with the AI would score against AI seats
# winning what these did, which makes it comparable with "vs the AI".
_WINDOW_STATS = f"""
    WITH win(ord, key, span) AS (
        VALUES {_WINDOWS_VALUES}
    ),
    seat AS (
        SELECT gp.game_id,
               gp.player_id,
               g.game_table_id,
               g.time_closed,
               (a.player_id IS NOT NULL) AS has_account,
               {COUNTED_SCORE_SQL} AS counted,
               g.is_called_partner,
               gt.is_doublers,
               (g.is_leaster IS TRUE) AS is_leaster,
               g.score_multiplier
        FROM game g
        JOIN game_table gt ON gt.game_table_id = g.game_table_id
        JOIN game_player gp ON gp.game_id = g.game_id
        LEFT JOIN account a ON a.player_id = gp.player_id
        WHERE g.time_closed >= localtimestamp - (SELECT max(span) FROM win)
          AND gp.player_id IS NOT NULL
          AND gp.score IS NOT NULL
    ),
    company AS (
        SELECT o.game_id,
               count(*) FILTER (WHERE {PERSON_SEAT_SQL}) AS people,
               count(*) AS seats
        FROM game_player o
        WHERE o.game_id IN (SELECT game_id FROM seat)
        GROUP BY o.game_id
    ),
    windowed AS (
        SELECT w.ord, w.key, s.*, c.people, c.seats AS table_seats,
               (c.people = 1) AS vs_ai,
               (c.people > 1 AND c.people < c.seats) AS with_people
        FROM win w
        LEFT JOIN seat s ON s.time_closed >= localtimestamp - w.span
        LEFT JOIN company c ON c.game_id = s.game_id
    ),
    totals AS (
        SELECT ord, key,
               count(DISTINCT game_id)::int                          AS hands,
               count(game_id) FILTER (WHERE has_account)::int        AS account_seats,
               count(game_id) FILTER (WHERE NOT has_account)::int    AS guest_seats,
               count(DISTINCT player_id)::int                        AS players,
               count(DISTINCT player_id) FILTER (WHERE has_account)::int
                                                                     AS account_players,
               count(DISTINCT game_id) FILTER (WHERE is_called_partner)::int
                                                                     AS called_ace_hands,
               count(DISTINCT game_id) FILTER (WHERE NOT is_called_partner)::int
                                                                     AS jd_hands,
               count(DISTINCT game_id) FILTER (WHERE is_doublers)::int
                                                                     AS doublers_hands,
               count(DISTINCT game_id) FILTER (WHERE NOT is_doublers)::int
                                                                     AS leasters_hands,
               count(DISTINCT game_id) FILTER (WHERE is_leaster)::int
                                                                     AS leasters_played,
               count(DISTINCT game_id) FILTER (WHERE score_multiplier > 1)::int
                                                                     AS doubled_hands,
               count(game_id) FILTER (WHERE vs_ai)::int              AS vs_ai_seats,
               (avg(counted) FILTER (WHERE vs_ai))::float8           AS vs_ai_sph,
               (stddev_samp(counted) FILTER (WHERE vs_ai))::float8   AS vs_ai_sd,
               count(game_id) FILTER (WHERE with_people)::int        AS people_seats,
               (avg(counted) FILTER (WHERE with_people))::float8     AS people_sph,
               (stddev_samp(counted) FILTER (WHERE with_people))::float8
                                                                     AS people_sd
        FROM windowed
        GROUP BY ord, key
    ),
    alone_equivalent AS (
        SELECT key,
               count(*)::int                      AS people_eq_hands,
               avg(eq)::float8                    AS people_eq_sph,
               stddev_samp(eq)::float8            AS people_eq_sd
        FROM (
            SELECT key,
                   sum(counted) * 4.0 / (min(table_seats) - min(people)) AS eq
            FROM windowed
            WHERE with_people
            GROUP BY key, game_id
        ) h
        GROUP BY key
    ),
    -- An empty window leaves one group of zero hands, filtered out here.
    sessions AS (
        SELECT key,
               count(*) FILTER (WHERE hands > 0)::int        AS sessions,
               (avg(hands) FILTER (WHERE hands > 0))::float8 AS hands_per_session,
               (percentile_cont(0.5) WITHIN GROUP (ORDER BY hands)
                   FILTER (WHERE hands > 0))::float8         AS median_hands_per_session
        FROM (
            SELECT key, count(game_id) AS hands
            FROM windowed
            GROUP BY key, player_id, game_table_id
        ) s
        GROUP BY key
    ),
    -- People at the table per hand: averaged, at most, and how many hands
    -- seated that most.
    per_hand AS (
        SELECT key,
               (avg(people) FILTER (WHERE people > 0))::float8   AS people_per_hand,
               (max(people) FILTER (WHERE people > 0))::int      AS max_people_per_hand,
               count(*) FILTER (WHERE people > 0 AND people = most)::int
                                                                 AS max_people_hands
        FROM (
            SELECT key, count(game_id) AS people,
                   max(count(game_id)) OVER (PARTITION BY key) AS most
            FROM windowed
            GROUP BY key, game_id
        ) h
        GROUP BY key
    )
    SELECT *
    FROM totals
    JOIN sessions USING (key)
    JOIN per_hand USING (key)
    LEFT JOIN alone_equivalent USING (key)
    ORDER BY ord
"""

# The naive time_closed (stamped by now() in the session zone) read as a
# local date in the zone $1.
_LOCAL_DAY = (
    "((g.time_closed AT TIME ZONE current_setting('TimeZone')) AT TIME ZONE $1)::date"
)

# People's seats per local day over the last $2 days, oldest first, empty
# days included. The seat scan reaches back a day further than the chart,
# as its first local midnight can fall before $2 days ago in server time.
_DAILY = f"""
    WITH days AS (
        SELECT generate_series(
                   (now() AT TIME ZONE $1)::date - ($2::int - 1),
                   (now() AT TIME ZONE $1)::date,
                   interval '1 day'
               )::date AS day
    ),
    seat AS (
        SELECT {_LOCAL_DAY} AS day,
               gp.game_id,
               (a.player_id IS NOT NULL) AS has_account
        FROM game g
        JOIN game_player gp ON gp.game_id = g.game_id
        LEFT JOIN account a ON a.player_id = gp.player_id
        WHERE g.time_closed >= localtimestamp - make_interval(days => $2::int + 1)
          AND gp.player_id IS NOT NULL
          AND gp.score IS NOT NULL
    )
    SELECT d.day,
           count(DISTINCT s.game_id)::int                         AS hands,
           count(s.game_id) FILTER (WHERE s.has_account)::int     AS account_seats,
           count(s.game_id) FILTER (WHERE NOT s.has_account)::int AS guest_seats
    FROM days d
    LEFT JOIN seat s ON s.day = d.day
    GROUP BY d.day
    ORDER BY d.day
"""

# Columns folded into a score split rather than passed through.
_SCORE_COLUMNS = {
    "ord",
    "vs_ai_seats",
    "vs_ai_sph",
    "vs_ai_sd",
    "people_seats",
    "people_sph",
    "people_sd",
    "people_eq_hands",
    "people_eq_sph",
    "people_eq_sd",
}


def _score(hands: int, sph: float | None, sd: float | None) -> dict:
    return {"hands": hands, "sph": sph, "sph_margin": sph_margin(hands, sd)}


def _window(row: asyncpg.Record) -> dict:
    return {
        **{k: v for k, v in row.items() if k not in _SCORE_COLUMNS},
        "vs_ai": _score(row["vs_ai_seats"], row["vs_ai_sph"], row["vs_ai_sd"]),
        "with_people": _score(row["people_seats"], row["people_sph"], row["people_sd"]),
        "with_people_alone_equivalent": _score(
            row["people_eq_hands"] or 0, row["people_eq_sph"], row["people_eq_sd"]
        ),
    }


async def game_stats(pool: asyncpg.Pool) -> dict:
    """The dashboard: per-window totals and the daily chart."""
    windows = await pool.fetch(_WINDOW_STATS)
    daily = await pool.fetch(_DAILY, LEADERBOARD_TZ, CHART_DAYS)
    return {
        "timezone": LEADERBOARD_TZ,
        "windows": [_window(r) for r in windows],
        "days": [dict(r) for r in daily],
    }
