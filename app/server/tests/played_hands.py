"""Hands played through the real persistence hooks, for the suites that
read them back from a migrated database (TEST_DATABASE_URL)."""

from __future__ import annotations

import random
import uuid

from server.runtime.seats import GAME_SEATS
from server.services.persistence.game_table import ensure_game_table
from server.services.persistence.games import fire_game_hooks
from server.services.persistence.hand_setup import persist_started_game
from server.services.persistence.players import ensure_player
from server.services.persistence.snapshots import (
    capture_post_state,
    capture_pre_state,
)
from server.tests.table_setup import ai_table, sit
from sheepshead.game import Game, turns


async def play_hand(
    pool,
    seed: int,
    partner_mode: int,
    ai_seats: tuple[int, ...] = (),
    seat_players: dict[int, uuid.UUID] | None = None,
) -> tuple[Game, dict[int, uuid.UUID]]:
    """Deal ``Game(seed)`` at a fresh table and play it out with uniformly
    random legal moves (seeded), firing the persistence hooks for every
    move. Returns the finished game and each human seat's player id.
    ``seat_players`` seats existing players; the rest are new guests."""
    table = ai_table(
        str(uuid.uuid4()), f"history {seed}", rules={"partnerMode": partner_mode}
    )
    players: dict[int, uuid.UUID] = {}
    for seat in GAME_SEATS:
        if seat in ai_seats:
            continue
        pid = (seat_players or {}).get(seat) or uuid.uuid4()
        await ensure_player(pool, pid, None)
        players[seat] = pid
        sit(table, seat, f"h{seat}", player_id=str(pid))
    game = Game(partner_selection_mode=partner_mode, seed=seed)
    table.game = game
    table.status = "playing"
    await ensure_game_table(pool, table.id, table.name, False)
    await persist_started_game(pool, table, game)

    rng = random.Random(seed)
    for player, valid in turns(game):
        seat = player.position
        pre = capture_pre_state(game)
        assert player.act(rng.choice(sorted(valid)))
        post = capture_post_state(game)
        await fire_game_hooks(table, pre, post, seat=seat, by_ai=seat in ai_seats)
    return game, players
