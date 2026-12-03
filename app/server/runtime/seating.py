from __future__ import annotations

import asyncio
import logging

from server.config import get_settings
from server.realtime.broadcast import broadcast_table_update
from server.realtime.chat import post_presence_notice
from server.runtime.ai_loop import schedule_ai_turns
from server.runtime.models import ClientConn, OwnerState, Table
from server.runtime.places import pick_join_seat, step_away, take_over
from server.runtime.timing import LOBBY_DISCONNECT_GRACE_SECONDS


def seat_queued_joiners(table: Table) -> list[tuple[ClientConn, int]]:
    """Seat each newcomer who has watched a hand through, before the next
    deal: in the AI seat they were promised, or another free one if it has
    gone. One who is offline stays queued for the deal after. Returns who
    sat where. Caller holds ``table.state_lock``."""
    seated: list[tuple[ClientConn, int]] = []
    for conn in table.clients.values():
        promised = next((p for p in table.places if p.incoming == conn.client_id), None)
        if promised is None or not conn.connected:
            continue
        promised.incoming = None
        if table.seat_of(conn.client_id) is not None:
            continue
        seat = (
            pick_join_seat(table)
            if promised.owner is not None
            else table.seat_of_place(promised)
        )
        if seat is None:
            continue
        take_over(table, table.lineup[seat], conn.client_id)
        seated.append((conn, seat))
    return seated


async def seat_over_ai(table: Table, seat: int, client_id: str) -> None:
    """Seat a human where the AI plays; that AI stands in for them if
    they drop."""
    if not table.lineup[seat].ai_plays:
        return
    take_over(table, table.lineup[seat], client_id)
    conn = table.clients.get(client_id)
    if conn is not None:
        await post_presence_notice(table, conn, f"joined and took seat {seat}")
    await broadcast_table_update(table)
    schedule_ai_turns(table)


def cancel_disconnect_task(table: Table, client_id: str) -> None:
    task = table.disconnect_tasks.get(client_id)
    if task and not task.done():
        task.cancel()
    table.disconnect_tasks.pop(client_id, None)


def schedule_ai_replacement_for_disconnected_human(
    table: Table, client_id: str
) -> None:
    """After a grace period, replace the disconnected human's seat with AI and broadcast."""

    async def _runner():
        try:
            delay = (
                LOBBY_DISCONNECT_GRACE_SECONDS
                if table.status == "open"
                else get_settings().sheepshead_disconnect_grace_seconds
            )
            if delay > 0:
                await asyncio.sleep(delay)
            async with table.state_lock:
                conn = table.clients.get(client_id)
                if not conn:
                    return
                if conn.connected:
                    return
                # A place sitting this hand out is marked too, so the next
                # deal doesn't seat someone who isn't there.
                if table.place_of(client_id) is None:
                    return
                seat = step_away(table, client_id, OwnerState.DROPPED)
            if seat is not None:
                await post_presence_notice(
                    table, conn, "disconnected. Seat filled by AI."
                )
            await broadcast_table_update(table)
            schedule_ai_turns(table)
        except asyncio.CancelledError:
            return
        except Exception:
            logging.exception(
                "disconnect replacement failed for table %s client %s",
                table.id,
                client_id,
            )
        finally:
            table.disconnect_tasks.pop(client_id, None)

    cancel_disconnect_task(table, client_id)
    table.disconnect_tasks[client_id] = asyncio.create_task(_runner())
