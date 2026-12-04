from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, Dict, Optional

from fastapi import WebSocket

from server.realtime.broadcast import broadcast_table_event, send_to_client
from server.runtime.models import ClientConn, Table
from server.runtime.table_view import public_table
from server.runtime.views import json_default
from sheepshead.game import CARD_FULL_NAMES

CHAT_MAX_LEN = 500
# A player's join/leave notices are posted at most once per this window, so
# rejoining or hopping seats in a loop can't flood the table.
PRESENCE_NOTICE_COOLDOWN_SECONDS = 60.0
_CHAT_RATE_LIMIT = 5  # max messages
_CHAT_RATE_WINDOW = 5.0  # seconds
# A typing client repeats "typing" every few seconds while it keeps typing
# (others drop a typist they stop hearing from); repeats closer together
# than this are not passed on.
TYPING_RELAY_INTERVAL_SECONDS = 2.0


def is_chat_rate_limited(conn: ClientConn) -> bool:
    """Return True and log if the client is sending chat messages too fast."""
    now = time.monotonic()
    while conn.chat_timestamps and conn.chat_timestamps[0] < now - _CHAT_RATE_WINDOW:
        conn.chat_timestamps.popleft()
    if len(conn.chat_timestamps) >= _CHAT_RATE_LIMIT:
        logging.debug("chat rate limit exceeded for client %s", conn.client_id)
        return True
    conn.chat_timestamps.append(now)
    return False


async def relay_typing(table: Table, conn: ClientConn, typing: bool) -> None:
    """Tell everyone else at the table that ``conn`` started (or is still)
    typing a chat message, or stopped.

    Nothing is kept beyond when it was last relayed: the client repeats
    "typing" while it types and expires a typist it stops hearing from, so
    a dropped "stopped" can't leave anyone typing forever.
    """
    now = time.monotonic()
    if typing:
        last = conn.typing_relayed_at
        if last is not None and now - last < TYPING_RELAY_INTERVAL_SECONDS:
            return
        conn.typing_relayed_at = now
    else:
        if conn.typing_relayed_at is None:
            return
        conn.typing_relayed_at = None
    payload = json.dumps(
        {
            "type": "chat:typing",
            "client_id": conn.client_id,
            "name": conn.display_name,
            "typing": typing,
        }
    )
    for other in list(table.clients.values()):
        if other is not conn:
            await send_to_client(table, other, payload)


async def add_chat_message(
    table: Table,
    msg_type: str,
    body: str,
    author: Optional[str] = None,
    author_id: Optional[str] = None,
    author_is_ai: bool = False,
) -> Dict[str, Any]:
    """Add a chat message to the table's chat log and return the message dict.

    On a player message ``author`` wrote it; ``author_id`` is their client
    id, so other clients can act on them (mute, or the host removing them).
    On a system message ``author`` is who the event is about, kept out of
    ``body`` so clients render the name apart from the event text and a
    display name can never pass as part of the event; ``author_is_ai``
    marks an AI occupant.
    """
    msg_id = str(uuid.uuid4())
    msg_dict: Dict[str, Any] = {
        "id": msg_id,
        "table_id": table.id,
        "type": msg_type,
        "author": author,
        "author_id": author_id,
        "author_is_ai": author_is_ai,
        "body": body,
        "timestamp": time.time(),
    }
    table.chat_log.append(msg_dict)
    return msg_dict


async def broadcast_chat_append(table: Table, msg_dict: Dict[str, Any]) -> None:
    """Broadcast a chat:append event to all connected clients."""
    await broadcast_table_event(
        table,
        {
            "type": "chat:append",
            "message": msg_dict,
        },
    )


async def post_presence_notice(
    table: Table,
    conn: ClientConn,
    event: str,
    *,
    chat: bool = True,
    toast: bool = True,
) -> None:
    """Announce a join/leave-type event about ``conn`` (e.g. "joined the
    table") as a chat line and/or a lobby toast -- unless this player had
    one within PRESENCE_NOTICE_COOLDOWN_SECONDS, in which case it is dropped
    (the seat display still updates through table_update)."""
    who = conn.player_id or conn.client_id
    now = time.monotonic()
    last = table.presence_notice_at.get(who)
    if last is not None and now - last < PRESENCE_NOTICE_COOLDOWN_SECONDS:
        return
    table.presence_notice_at[who] = now
    if chat:
        msg_dict = await add_chat_message(
            table, "system", event, author=conn.display_name
        )
        await broadcast_chat_append(table, msg_dict)
    if toast:
        await broadcast_table_event(
            table,
            {
                "type": "lobby_event",
                "message": f"{conn.display_name} {event}",
                "table": public_table(table),
            },
        )


async def emit_bid_chat_message(
    table: Table, action_str: str, display_name: str, is_ai: bool = False
) -> None:
    """Post + broadcast a system chat message for a bid/partner-call action.

    Covers PICK / PASS / ALONE / JD PARTNER / CALL <card> [UNDER]. No-op for
    any other action string (e.g. PLAY actions), so call sites can invoke
    this unconditionally after resolving an action.
    """
    if action_str == "PICK":
        body = "picked"
    elif action_str == "PASS":
        body = "passed"
    elif action_str == "ALONE":
        body = "goes alone"
    elif action_str == "JD PARTNER":
        body = "chose JD partner"
    elif action_str.startswith("CALL "):
        parts = action_str.split()
        called_card = parts[1] if len(parts) > 1 else ""
        under = "under" if len(parts) > 2 and parts[2] == "UNDER" else ""
        card_display = CARD_FULL_NAMES.get(called_card, called_card)
        body = f"calls {card_display}"
        if under:
            body += " under"
    else:
        return

    msg_dict = await add_chat_message(
        table, "system", body, author=display_name, author_is_ai=is_ai
    )
    await broadcast_chat_append(table, msg_dict)


async def emit_doubler_redeal_message(
    table: Table, multiplier: int, *, capped: bool = False
) -> None:
    """Post + broadcast the system message for a passed-out doublers deal.

    ``capped`` marks a redeal whose stake was already at the maximum and so
    did not double.
    """
    body = (
        f"All passed — hand thrown in, redealing at {multiplier}x (max)"
        if capped
        else f"All passed — hand thrown in, redealing at {multiplier}x"
    )
    msg_dict = await add_chat_message(table, "system", body)
    await broadcast_chat_append(table, msg_dict)


async def send_chat_init(table: Table, websocket: WebSocket) -> None:
    """Send the full chat history to a newly connected client."""
    messages = list(table.chat_log)
    await websocket.send_text(
        json.dumps(
            {
                "type": "chat:init",
                "messages": messages,
            },
            default=json_default,
        )
    )
