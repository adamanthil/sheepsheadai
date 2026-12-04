from __future__ import annotations

import secrets
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocketDisconnect

from server.api.auth import PlayerIdentity, current_player, optional_player
from server.api.ratelimit import (
    CREATE_JOIN,
    GAME_ACTIONS,
    HOST_ACTIONS,
    client_ip,
    limiter,
    remote_address,
)
from server.api.schemas import (
    AfterHandRequest,
    CloseTableRequest,
    CreateTableRequest,
    CreateTableResponse,
    DealOutRequest,
    JoinTableRequest,
    JoinTableResponse,
    KickRequest,
    LeaveRequest,
    OkResponse,
    RulesUpdateResponse,
    SeatRequest,
    TablePublic,
    TableSizeRequest,
    UpdateTableRulesRequest,
)
from server.config import get_settings
from server.realtime.broadcast import (
    broadcast_table_state,
    broadcast_table_update,
)
from server.realtime.chat import (
    add_chat_message,
    broadcast_chat_append,
    post_presence_notice,
)
from server.runtime.ai_loop import schedule_ai_turns
from server.runtime.departures import leave_now
from server.runtime.lifecycle import (
    close_table,
    is_draining,
    schedule_autoclose_if_no_humans,
)
from server.runtime.manager import (
    IpTableLimitError,
    PlayerTableLimitError,
    TableLimitError,
    prune_table_state,
    tables,
)
from server.runtime.models import ClientConn, Table
from server.runtime.places import (
    PlaceRefused,
    add_place,
    deal_out,
    forget,
    has_room,
    home_seat,
    lowest_ai_seat,
    may_reclaim_seat,
    pick_join_seat,
    seat_newcomer,
    take_over,
)
from server.runtime.seating import (
    cancel_disconnect_task,
    seat_over_ai,
)
from server.runtime.seats import DEALER_SEAT, GAME_SEATS
from server.runtime.table_view import public_table
from server.runtime.timing import NEW_TABLE_GRACE_SECONDS
from server.services.persistence import accounts as accounts_db
from server.services.persistence import players as players_db
from server.services.persistence import sessions as sessions_db
from server.services.persistence.pool import get_db_pool

router = APIRouter()


def require_client(
    table: Table, client_id: Optional[str], identity: PlayerIdentity
) -> ClientConn:
    """Return the table connection for ``client_id`` after verifying it
    belongs to the authenticated player. client_id in a request body is a
    routing hint, never a credential — the bearer token is."""
    conn = table.clients.get(client_id or "")
    if conn is None:
        raise HTTPException(status_code=400, detail="client_not_joined")
    if conn.player_id != str(identity.id):
        raise HTTPException(status_code=403, detail="client_mismatch")
    return conn


def require_host(
    table: Table, client_id: Optional[str], identity: PlayerIdentity
) -> None:
    """Raise the appropriate HTTPException unless the authenticated caller
    is the host connection of ``table``."""
    require_client(table, client_id, identity)
    if not table.host_client_id or client_id != table.host_client_id:
        raise HTTPException(status_code=403, detail="not_host")


@router.get("/api/tables", response_model=list[TablePublic])
def list_tables():
    return tables.list_tables()


@router.post("/api/tables", response_model=CreateTableResponse)
@limiter.limit(CREATE_JOIN)
async def create_table(request: Request, req: CreateTableRequest):
    if is_draining():
        raise HTTPException(status_code=503, detail="server_restarting")
    identity = await optional_player(request)
    settings = get_settings()
    try:
        table = await tables.create_table(
            req.name,
            req.rules.model_dump(),
            creator_ip=client_ip(request),
            creator_player_id=str(identity.id) if identity else None,
            max_per_player=settings.sheepshead_max_tables_per_player,
            max_per_ip=settings.sheepshead_max_tables_per_ip,
        )
    except PlayerTableLimitError:
        raise HTTPException(status_code=429, detail="table_limit_per_player")
    except IpTableLimitError:
        raise HTTPException(status_code=429, detail="table_limit_per_ip")
    except TableLimitError:
        raise HTTPException(status_code=503, detail="table_limit_reached")
    # A table whose players never open a websocket would otherwise linger
    # forever: the other autoclose triggers live in the ws connect/disconnect
    # paths. Give it a generous window to acquire its first connection.
    schedule_autoclose_if_no_humans(table, delay_seconds=NEW_TABLE_GRACE_SECONDS)
    return {**public_table(table), "host_key": table.host_key}


@router.post("/api/tables/{table_id}/join", response_model=JoinTableResponse)
@limiter.limit(CREATE_JOIN)
async def join_table(request: Request, table_id: str, req: JoinTableRequest):
    try:
        table = tables.get_table(table_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail="table_not_found") from e

    # Only a closing table refuses: between hands (status "finished" until
    # the next hand) a player joins like any other time, taking a free seat.
    if table.closed:
        raise HTTPException(status_code=400, detail="table_finished")

    pool = get_db_pool()
    # Identity comes from the bearer token, never from the request body: a
    # valid token maps to an existing player; otherwise the server mints a
    # fresh player + session token and returns the token once.
    identity = await optional_player(request)
    session_token: Optional[str] = None
    if identity is not None and str(identity.id) in table.banned_player_ids:
        raise HTTPException(status_code=403, detail="removed_from_table")
    ip = remote_address(request.client.host if request.client else None)
    if identity is not None:
        player_uuid = identity.id
        await players_db.ensure_player(pool, player_uuid, ip)
    else:
        player_uuid = uuid.uuid4()
        await players_db.ensure_player(pool, player_uuid, ip)
        session_token = await sessions_db.create_session(pool, player_uuid)

    account_username = await accounts_db.verified_username(pool, player_uuid)

    client_id = str(uuid.uuid4())
    conn = ClientConn(
        client_id=client_id,
        display_name=req.display_name,
        player_id=str(player_uuid),
        account_username=account_username,
    )
    async with table.state_lock:
        prune_table_state(table)
        # Idempotent for an already-present player (second tab, lost
        # localStorage): hand back the existing connection rather than
        # seating the same player twice — one player at two seats also
        # breaks hand persistence's (game, player) uniqueness.
        existing = next(
            (c for c in table.clients.values() if c.player_id == str(player_uuid)),
            None,
        )
        if existing is not None:
            existing.display_name = req.display_name
            existing.account_username = account_username
            return {
                "client_id": existing.client_id,
                "player_id": str(player_uuid),
                "session_token": session_token,
                "is_host": existing.client_id == table.host_client_id,
                "table": public_table(table),
            }
        table.clients[client_id] = conn
        if (
            not table.host_client_id
            and req.host_key
            and table.host_key
            and secrets.compare_digest(req.host_key, table.host_key)
        ):
            table.host_client_id = client_id
            table.host_key = None
            # A first-time creator had no identity to record at creation.
            if table.creator_player_id is None:
                table.creator_player_id = str(player_uuid)

        if table.status == "playing":
            # Mid-hand, a newcomer watches the hand through and is dealt in
            # at the next deal: over an AI (or sooner, with Take seat now),
            # or in a new place if the table has room.
            seat_newcomer(table, client_id, queue=True)
            await post_presence_notice(table, conn, "joined and is watching")
            # The others see a new place, or a seat spoken for.
            await broadcast_table_update(table)
        else:
            # Before the first deal the host sits at 5 and anyone else takes
            # over the lowest AI seat; between hands, the first nobody holds.
            # With no AI seat, a table with room gives them a new place.
            if table.status != "open":
                seat_to_take = pick_join_seat(table)
            elif (
                table.host_client_id == client_id and table.lineup[DEALER_SEAT].ai_plays
            ):
                seat_to_take = DEALER_SEAT
            else:
                seat_to_take = lowest_ai_seat(table)
            if seat_to_take is not None:
                await seat_over_ai(table, seat_to_take, client_id)
            elif has_room(table):
                add_place(table, client_id)
                await post_presence_notice(table, conn, "joined the table")
                await broadcast_table_update(table)
            else:
                await post_presence_notice(table, conn, "joined the table")

    return {
        "client_id": client_id,
        "player_id": str(player_uuid),
        # Present only when a fresh identity was minted; the client must
        # store it and send it as Authorization: Bearer from then on.
        "session_token": session_token,
        "is_host": client_id == table.host_client_id,
        "table": public_table(table),
    }


@router.post("/api/tables/{table_id}/seat", response_model=TablePublic)
@limiter.limit(HOST_ACTIONS)
async def choose_seat(
    request: Request,
    table_id: str,
    req: SeatRequest,
    identity: PlayerIdentity = Depends(current_player),
):
    try:
        table = tables.get_table(table_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail="table_not_found") from e

    if req.seat not in GAME_SEATS:
        raise HTTPException(status_code=400, detail="invalid_seat")
    async with table.state_lock:
        # Check and write under the same lock so two clients cannot both pass
        # the occupancy check and land in one seat.
        place = table.lineup[req.seat]
        if not place.ai_plays:
            raise HTTPException(status_code=409, detail="seat_taken")
        conn = require_client(table, req.client_id, identity)
        own = table.place_of(conn.client_id)

        # Once a hand is dealt, a seat change is only an unseated client
        # taking over from an AI. Letting a seated player move would show
        # them another seat's hand and strand their own seat empty, which
        # stalls the AI turn loop.
        in_play = table.status != "open"
        if in_play:
            if table.seat_of(conn.client_id) is not None:
                raise HTTPException(status_code=409, detail="seat_locked_in_play")
            if not table.seat_takeable(req.seat) and not may_reclaim_seat(
                table, conn, req.seat
            ):
                raise HTTPException(status_code=409, detail="seat_owned_by_player")

        # A player whose place the AI plays for them may only take that one
        # back, like a reconnect.
        if own is not None and own.ai_plays and own is not place:
            raise HTTPException(status_code=409, detail="not_your_seat")

        # Moving between seats before the deal: the AI the player took
        # their old seat from sits back down in it.
        take_over(table, place, conn.client_id)

    await post_presence_notice(
        table, table.clients[req.client_id], f"took seat {req.seat}", toast=False
    )
    await broadcast_table_update(table)
    if in_play:
        # The new occupant needs the seat's hand, and the AI loop must stop
        # acting for a seat a human now holds.
        await broadcast_table_state(table)
        schedule_ai_turns(table)

    return public_table(table)


@router.patch("/api/tables/{table_id}/rules", response_model=RulesUpdateResponse)
@limiter.limit(HOST_ACTIONS)
async def update_table_rules(
    request: Request,
    table_id: str,
    req: UpdateTableRulesRequest,
    identity: PlayerIdentity = Depends(current_player),
):
    try:
        table = tables.get_table(table_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="table_not_found")

    if table.status != "open":
        raise HTTPException(status_code=400, detail="game_already_started")

    require_host(table, req.client_id, identity)

    size = req.rules.tableSize
    if size is not None and size < len(table.live_places):
        raise HTTPException(status_code=409, detail="table_too_full")
    if not table.rules:
        table.rules = {}
    table.rules.update(req.rules.model_dump(exclude_none=True))
    await broadcast_table_update(table)

    return {"status": "success", "rules": table.rules}


@router.post("/api/tables/{table_id}/size", response_model=OkResponse)
@limiter.limit(HOST_ACTIONS)
async def set_table_size(
    request: Request,
    table_id: str,
    req: TableSizeRequest,
    identity: PlayerIdentity = Depends(current_player),
):
    """Host changes how many may sit at the table, mid-game too: never
    below the places already taken."""
    try:
        table = tables.get_table(table_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="table_not_found")

    require_host(table, req.client_id, identity)
    async with table.state_lock:
        if req.size < len(table.live_places):
            raise HTTPException(status_code=409, detail="table_too_full")
        table.rules = {**table.rules, "tableSize": req.size}
    await broadcast_table_update(table)
    return {"ok": True}


@router.post("/api/tables/{table_id}/close", response_model=OkResponse)
@limiter.limit(HOST_ACTIONS)
async def api_close_table(
    request: Request,
    table_id: str,
    req: CloseTableRequest,
    identity: PlayerIdentity = Depends(current_player),
):
    try:
        table = tables.get_table(table_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="table_not_found")

    require_host(table, req.client_id, identity)

    # Settlement of a live hand is the host's doing: it counts against the
    # host's own seat and is excused for everyone else.
    host_seat = home_seat(table, table.clients[req.client_id])
    await close_table(
        table, reason="host_closed", charge=lambda seat: seat == host_seat
    )
    return {"ok": True}


@router.post("/api/tables/{table_id}/leave_after_hand", response_model=OkResponse)
@limiter.limit(GAME_ACTIONS)
async def leave_after_hand(
    request: Request,
    table_id: str,
    req: AfterHandRequest,
    identity: PlayerIdentity = Depends(current_player),
):
    """Ask to leave once the hand in play ends (runtime.departures), or
    take the request back."""
    try:
        table = tables.get_table(table_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="table_not_found")

    conn = require_client(table, req.client_id, identity)
    async with table.state_lock:
        if req.on and not table.hand_in_play:
            raise HTTPException(status_code=409, detail="no_hand_in_play")
        if req.on and table.seat_of(conn.client_id) is None:
            raise HTTPException(status_code=400, detail="not_seated")
        conn.leave_after_hand = req.on
    await broadcast_table_update(table)
    return {"ok": True}


@router.post("/api/tables/{table_id}/deal_out", response_model=OkResponse)
@limiter.limit(GAME_ACTIONS)
async def deal_me_out(
    request: Request,
    table_id: str,
    req: DealOutRequest,
    identity: PlayerIdentity = Depends(current_player),
):
    """Sit out from the next deal on, or be dealt back in (runtime.places).

    A player keeps their place while they sit out, and the AI plays it
    only when fewer than five would play without it. Someone without a
    place gives up their wait for a seat, or asks for one at the next deal.
    """
    try:
        table = tables.get_table(table_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="table_not_found")

    conn = require_client(table, req.client_id, identity)
    async with table.state_lock:
        try:
            deal_out(table, conn.client_id, req.on)
        except PlaceRefused as refused:
            raise HTTPException(status_code=409, detail=refused.reason)
    await broadcast_table_update(table)
    # A spectator's view says whether they are waiting for a seat.
    await broadcast_table_state(table)
    return {"ok": True}


@router.post("/api/tables/{table_id}/leave", response_model=OkResponse)
@limiter.limit(GAME_ACTIONS)
async def leave_table(
    request: Request,
    table_id: str,
    req: LeaveRequest,
    identity: PlayerIdentity = Depends(current_player),
):
    """Leave the table now (runtime.departures): the AI takes the seat at
    once, where a dropped connection's seat is held for its return."""
    try:
        table = tables.get_table(table_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="table_not_found")

    conn = require_client(table, req.client_id, identity)
    cancel_disconnect_task(table, conn.client_id)
    seat = await leave_now(table, conn)
    if seat is not None and table.game is not None:
        # The seat's hand is the AI's now, mid-turn or not.
        await broadcast_table_state(table)
        schedule_ai_turns(table)
    schedule_autoclose_if_no_humans(table)
    return {"ok": True}


@router.post("/api/tables/{table_id}/close_after_hand", response_model=OkResponse)
@limiter.limit(HOST_ACTIONS)
async def close_after_hand(
    request: Request,
    table_id: str,
    req: AfterHandRequest,
    identity: PlayerIdentity = Depends(current_player),
):
    """Host asks to close the table once the hand in play ends, or takes
    the request back."""
    try:
        table = tables.get_table(table_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="table_not_found")

    require_host(table, req.client_id, identity)
    if req.on and not table.hand_in_play:
        raise HTTPException(status_code=409, detail="no_hand_in_play")
    table.close_after_hand = req.on
    await broadcast_table_update(table)
    return {"ok": True}


@router.post("/api/tables/{table_id}/kick", response_model=OkResponse)
@limiter.limit(HOST_ACTIONS)
async def kick_player(
    request: Request,
    table_id: str,
    req: KickRequest,
    identity: PlayerIdentity = Depends(current_player),
):
    """Host removes a player: an AI takes their seat, their tabs are closed,
    and their identity may not rejoin this table."""
    try:
        table = tables.get_table(table_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="table_not_found")

    require_host(table, req.client_id, identity)
    if req.target_client_id == req.client_id:
        raise HTTPException(status_code=400, detail="cannot_remove_self")

    async with table.state_lock:
        target = table.clients.get(req.target_client_id)
        if target is None:
            raise HTTPException(status_code=404, detail="client_not_found")
        if target.player_id:
            table.banned_player_ids.add(target.player_id)
        # The AI finishing a removed player's hand is the host's doing, so
        # a kick can't be used to turn their win into an abandon. They may
        # already be away, with their seat's AI playing it.
        owned = home_seat(table, target)
        if owned is not None and table.hand_in_play:
            table.excused_seats.add(owned)
        seat = forget(table, target.client_id)
        cancel_disconnect_task(table, target.client_id)
        del table.clients[target.client_id]
        sockets = list(target.sockets)
        target.sockets.clear()

    for ws in sockets:
        try:
            await ws.send_text('{"type": "kicked"}')
            await ws.close(code=4403)
        except WebSocketDisconnect:
            pass  # that tab was already gone

    msg_dict = await add_chat_message(
        table, "system", "was removed by the host", author=target.display_name
    )
    await broadcast_chat_append(table, msg_dict)
    await broadcast_table_update(table)
    if seat is not None and table.game is not None:
        await broadcast_table_state(table)
        schedule_ai_turns(table)
    return {"ok": True}
