from __future__ import annotations

import asyncio
import logging
from typing import Optional, Set

from server.config import get_settings
from server.realtime.broadcast import broadcast_table_update
from server.realtime.chat import post_presence_notice
from server.runtime.ai_loop import schedule_ai_turns
from server.runtime.models import ClientConn, Occupant, Table
from server.runtime.occupants import allocate_ai_occupant
from server.runtime.seats import GAME_SEATS
from server.runtime.timing import LOBBY_DISCONNECT_GRACE_SECONDS


def is_ai_occupant(table: Table, occ_id: Optional[str]) -> bool:
    if not occ_id:
        return False
    occ = table.occupants.get(occ_id)
    return bool(occ and occ.is_ai)


def reserved_ai_ids(table: Table) -> Set[str]:
    return {v for v in table.reserved_ai_by_human.values() if v}


def pick_join_ai_seat(table: Table) -> Optional[int]:
    """Pick a seat for a newcomer: the first takeable AI seat not reserved
    for a disconnected human's reclaim or promised to a queued joiner, or
    None to join unseated."""
    reserved_ids = reserved_ai_ids(table) | {
        c.queued_occupant for c in table.clients.values() if c.queued_occupant
    }
    for i in GAME_SEATS:
        occ = table.seats.get(i)
        if (
            is_ai_occupant(table, occ)
            and occ not in reserved_ids
            and table.seat_takeable(i)
        ):
            return i
    return None


def home_seat(table: Table, conn: ClientConn) -> Optional[int]:
    """The seat ``conn`` plays, or would take back if the AI holds it for
    them."""
    return conn.seat or next(
        (s for s in GAME_SEATS if may_reclaim_seat(table, conn, s)), None
    )


def may_reclaim_seat(table: Table, conn: ClientConn, seat: int) -> bool:
    """Whether ``conn`` owns the AI now holding ``seat``: the AI that took
    over when they disconnected or the turn timer moved them out."""
    occ = table.seats.get(seat)
    return occ is not None and occ in (
        conn.home_occupant,
        table.reserved_ai_by_human.get(conn.client_id),
    )


def lowest_ai_seat(table: Table) -> Optional[int]:
    """Return the lowest seat an AI holds, or None if every seat is human."""
    for i in GAME_SEATS:
        if is_ai_occupant(table, table.seats.get(i)):
            return i
    return None


def find_seat_of_occupant(table: Table, occ_id: str) -> Optional[int]:
    for i in GAME_SEATS:
        if table.seats.get(i) == occ_id:
            return i
    return None


def seat_over_ai(table: Table, seat: int, client_id: str) -> None:
    """Seat a human where the AI sits, keeping that AI to stand in for them
    if they drop. Caller holds ``table.state_lock``."""
    prev_occ = table.seats.get(seat)
    table.seats[seat] = client_id
    conn = table.clients.get(client_id)
    if conn is not None:
        conn.seat = seat
        conn.queued_occupant = None
    if is_ai_occupant(table, prev_occ):
        if prev_occ in reserved_ai_ids(table):
            placeholder = allocate_ai_occupant()
            table.occupants[placeholder.id] = placeholder
            table.reserved_ai_by_human[client_id] = placeholder.id
        else:
            table.reserved_ai_by_human[client_id] = prev_occ  # type: ignore[assignment]


def seat_queued_joiners(table: Table) -> list[tuple[ClientConn, int]]:
    """Seat each newcomer who has watched a hand through, before the next
    deal: in the AI seat they were promised, or another free one if it has
    gone. One who is offline stays queued for the deal after. Returns who
    sat where. Caller holds ``table.state_lock``."""
    seated: list[tuple[ClientConn, int]] = []
    for conn in table.clients.values():
        occ = conn.queued_occupant
        if occ is None or not conn.connected:
            continue
        conn.queued_occupant = None
        if conn.seat is not None:
            continue
        seat = find_seat_of_occupant(table, occ)
        if seat is None or occ in reserved_ai_ids(table):
            seat = pick_join_ai_seat(table)
        if seat is None:
            continue
        seat_over_ai(table, seat, conn.client_id)
        seated.append((conn, seat))
    return seated


async def replace_ai_with_human_and_reserve(
    table: Table, seat: int, client_id: str
) -> None:
    """Replace AI at seat with human client and remember the AI for future reclaim."""
    if not is_ai_occupant(table, table.seats.get(seat)):
        return
    seat_over_ai(table, seat, client_id)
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
                seat_idx: Optional[int] = None
                for i in GAME_SEATS:
                    if table.seats.get(i) == client_id:
                        seat_idx = i
                        break
                if not seat_idx:
                    return
                ai_id = table.reserved_ai_by_human.get(client_id)
                if not ai_id:
                    occ = allocate_ai_occupant()
                    table.occupants[occ.id] = occ
                    ai_id = occ.id
                    table.reserved_ai_by_human[client_id] = ai_id
                else:
                    if ai_id not in table.occupants:
                        table.occupants[ai_id] = Occupant(
                            id=ai_id, display_name="AI", is_ai=True
                        )
                table.seats[seat_idx] = ai_id
                conn.seat = None
            await post_presence_notice(table, conn, "disconnected. Seat filled by AI.")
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
