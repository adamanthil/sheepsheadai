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
from server.runtime.rules import plays_doublers
from server.runtime.scores import assign_score_columns, rotate_score_columns
from server.runtime.seating import (
    home_seat,
    pick_join_ai_seat,
    schedule_ai_replacement_for_disconnected_human,
    seat_queued_joiners,
)
from server.runtime.seats import GAME_SEATS, seat_after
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
        _require_full_table(table)
        if not table.host_client_id or all(
            table.seats[i] != table.host_client_id for i in GAME_SEATS
        ):
            raise DealRefused("host_not_seated")
        game = _deal(table)
    await _announce_deal(table, game)


async def deal_next_hand(table: Table) -> None:
    """Pass the deal to the next player and deal them a hand.

    A host who isn't seated is sat back down first: dealing on means they
    mean to play. The AI may hold their seat because their phone slept on
    the hand summary (and this request beat their reconnect), or the turn
    clock moved them out, or host passed to someone watching.
    """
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
        host = _seat_the_host(table)
        joiners = seat_queued_joiners(table)
        _require_full_table(table)
        _pass_the_deal(table)
        game = _deal(table)

    # Seated by this request rather than a reconnect: if the socket
    # doesn't come back, the AI takes the seat again after the usual grace.
    if host is not None and not host.connected:
        schedule_ai_replacement_for_disconnected_human(table, host.client_id)
    for conn, _ in joiners:
        await post_presence_notice(table, conn, "took a seat", toast=False)
    await _announce_deal(table, game)


def _seat_the_host(table: Table) -> ClientConn | None:
    """Sit an unseated host back down and return them, or None if the host
    is already seated or every seat is held by another human (the hand is
    then dealt with the host watching).

    Their own seat if the AI holds it for them, else the first AI seat not
    held for someone else. Caller holds ``state_lock``.
    """
    host = table.clients.get(table.host_client_id or "")
    if host is None or host.seat is not None:
        return None
    seat = home_seat(table, host) or pick_join_ai_seat(table)
    if seat is None:
        return None
    ai = table.seats[seat]
    table.seats[seat] = host.client_id
    host.seat = seat
    host.home_occupant = None
    host.timeout_strikes = 0
    # The AI they displaced is the one that stands in for them next time.
    if ai is not None:
        table.reserved_ai_by_human[host.client_id] = ai
    return host


def _require_full_table(table: Table) -> None:
    """Refuse a deal unless every seat is filled."""
    if not all(table.seats[i] for i in GAME_SEATS):
        raise DealRefused("not_enough_players")


def _pass_the_deal(table: Table) -> None:
    """Rotate every occupant down a seat, seat 1's into seat 5.

    The dealer is always seat 5, so this passes the deal to the left.
    """
    old = {i: table.seats[i] for i in GAME_SEATS}
    for i in GAME_SEATS:
        occ = old[seat_after(i)]
        table.seats[i] = occ
        if occ and occ in table.clients:
            table.clients[occ].seat = i
    rotate_score_columns(table)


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
