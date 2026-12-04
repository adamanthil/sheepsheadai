"""Starting and passing the deal: who sits where for each new hand, the
deal itself, and telling the table.

The host's two dealing requests (the first hand, then each next one) come
through here, so the API layer only checks who is asking. A deal that
can't go ahead raises DealRefused before anything has changed: no one's
seat has moved and the finished hand is still on the table.
"""

from __future__ import annotations

from server.realtime.broadcast import broadcast_table_state, broadcast_table_update
from server.realtime.chat import post_presence_notice
from server.runtime.ai_loop import schedule_ai_turns
from server.runtime.dealing import new_game_for_table, refresh_table_agent
from server.runtime.models import ClientConn, Table
from server.runtime.next_deal import pass_the_deal, seat_first_deal
from server.runtime.places import plays_next_deal
from server.runtime.rules import plays_doublers
from server.runtime.scores import assign_score_columns
from server.runtime.seating import schedule_ai_replacement_for_disconnected_human
from server.runtime.timing import FIRST_AI_MOVE_DELAY_SECONDS
from server.services.persistence.game_table import ensure_game_table
from server.services.persistence.hand_setup import persist_started_game
from server.services.persistence.pool import get_db_pool
from sheepshead.game import Game


class DealRefused(Exception):
    """The deal can't go ahead; ``reason`` is the client-facing code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


async def deal_first_hand(table: Table) -> None:
    """Deal the table's first hand, once the host has sat down."""
    async with table.state_lock:
        # Status is re-checked under the lock so a double-submit cannot
        # build two Games for one table.
        if table.status != "open":
            raise DealRefused("already_started")
        # Past five the first dealer sits out, host or not. A host who
        # asked out of the deal, or whose connection dropped, isn't seated.
        host_place = table.place_of(table.host_client_id)
        if host_place is None or not plays_next_deal(table, host_place):
            raise DealRefused("host_not_seated")
        seat_first_deal(table)
        game = _deal(table)
    await _announce_deal(table, game)


async def deal_next_hand(table: Table) -> None:
    """Pass the deal to the next player and deal them a hand."""
    async with table.state_lock:
        if table.settling:
            raise DealRefused("table_closing")
        # Mid-hand this would throw away a live deal unrecorded, letting a
        # host erase a losing hand. Also what a double-submit sees.
        if table.hand_in_play:
            raise DealRefused("hand_in_progress")
        # Only a hand finish_hand has recorded is followed by another.
        if table.status != "finished" or table.game is None:
            raise DealRefused("no_hand_finished")
        unplaced = [c for c in table.clients.values() if not _has_place(table, c)]
        pass_the_deal(table)
        joiners = [c for c in unplaced if _has_place(table, c)]
        game = _deal(table)

    # Back in by this request rather than a reconnect: if the host's socket
    # doesn't return, the AI takes the seat again after the usual grace.
    host = table.clients.get(table.host_client_id or "")
    if host is not None and not host.connected and _has_place(table, host):
        schedule_ai_replacement_for_disconnected_human(table, host.client_id)
    for conn in joiners:
        await post_presence_notice(table, conn, "took a seat", toast=False)
    await _announce_deal(table, game)


def _has_place(table: Table, conn: ClientConn) -> bool:
    return table.place_of(conn.client_id) is not None


def _deal(table: Table) -> Game:
    """Deal a fresh hand at the table. Caller holds ``state_lock``."""
    game = new_game_for_table(table)
    table.game = game
    table.status = "playing"
    table.ever_dealt = True
    table.hand_finished_at = None
    table.results_counted = False
    # A fresh hand is played for the base stake; only a passed-out
    # doublers deal raises it, and only until that hand is played out.
    table.doublings = 0
    table.pass_out_count = 0
    assign_score_columns(table)

    refresh_table_agent(table)
    return game


async def _announce_deal(table: Table, game: Game) -> None:
    """Show everyone the new hand, set the AI moving, and record it."""
    await broadcast_table_update(table)
    await broadcast_table_state(table)
    schedule_ai_turns(table, initial_delay=FIRST_AI_MOVE_DELAY_SECONDS)

    pool = get_db_pool()
    await ensure_game_table(
        pool,
        table.id,
        table.name,
        plays_doublers(table.rules),
        creator_player_id=table.creator_player_id,
    )
    await persist_started_game(pool, table, game)
