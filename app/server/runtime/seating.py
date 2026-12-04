"""A seated player's connection drops: the AI takes over after a grace."""

from __future__ import annotations

import asyncio
import logging

from server.config import get_settings
from server.realtime.broadcast import broadcast_table_update
from server.realtime.chat import post_presence_notice
from server.runtime.ai_loop import schedule_ai_turns
from server.runtime.models import OwnerState, Table
from server.runtime.next_deal import arrange_waiting_room
from server.runtime.places import step_away
from server.runtime.timing import LOBBY_DISCONNECT_GRACE_SECONDS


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
                # Anyone without a place may need this one.
                arrange_waiting_room(table)
            if seat is not None:
                # Before the first deal there is nothing for the AI to play.
                event = (
                    "disconnected"
                    if table.status == "open"
                    else "disconnected. Seat filled by AI."
                )
                await post_presence_notice(table, conn, event)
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
