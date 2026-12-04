from __future__ import annotations

import logging
import time
from typing import Any, Coroutine

from fastapi import APIRouter, Depends, HTTPException, Request

from server.api.auth import PlayerIdentity, current_player
from server.api.ratelimit import GAME_ACTIONS, HOST_ACTIONS, limiter
from server.api.schemas import (
    ActionRequest,
    NextHandRequest,
    OkResponse,
    StartGameRequest,
    TablePublic,
)
from server.api.tables import require_client, require_host
from server.realtime.broadcast import (
    broadcast_table_state,
)
from server.realtime.chat import emit_bid_chat_message
from server.runtime.ai_loop import schedule_ai_turns
from server.runtime.ai_move import observe_human_decision, observe_trick_end
from server.runtime.deal_flow import DealRefused, deal_first_hand, deal_next_hand
from server.runtime.dealing import (
    hand_passed_out,
    redeal_passed_out_hand,
)
from server.runtime.lifecycle import finish_hand, is_draining
from server.runtime.manager import tables
from server.runtime.table_view import public_table
from server.runtime.turn_timer import cancel_turn_timer
from server.runtime.views import (
    get_actor_seat,
    get_valid_action_ids_for_seat,
)
from server.services.persistence.games import fire_game_hooks
from server.services.persistence.snapshots import capture_post_state, capture_pre_state
from sheepshead.agent.observation import observation_for
from sheepshead.game import ACTION_LOOKUP

router = APIRouter()


@router.post("/api/tables/{table_id}/start", response_model=TablePublic)
@limiter.limit(HOST_ACTIONS)
async def start_game(
    request: Request,
    table_id: str,
    req: StartGameRequest,
    identity: PlayerIdentity = Depends(current_player),
):
    try:
        table = tables.get_table(table_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="table_not_found")

    if is_draining():
        raise HTTPException(status_code=503, detail="server_restarting")
    require_host(table, req.client_id, identity)

    await _deal_or_refuse(deal_first_hand(table))
    return public_table(table)


@router.post("/api/tables/{table_id}/next-hand", response_model=TablePublic)
@limiter.limit(HOST_ACTIONS)
async def next_hand(
    request: Request,
    table_id: str,
    req: NextHandRequest,
    identity: PlayerIdentity = Depends(current_player),
):
    """Pass the deal to the next player and deal them a hand.

    One step, so a refusal leaves the finished hand exactly as it was: the
    host is told why and can try again, and no one's seat has moved.

    A host who isn't seated is sat back down first: dealing on means they
    mean to play. The AI may hold their seat because their phone slept on
    the hand summary (and this request beat their reconnect), or the turn
    clock moved them out, or host passed to someone watching.
    """
    try:
        table = tables.get_table(table_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="table_not_found")

    if is_draining():
        raise HTTPException(status_code=503, detail="server_restarting")
    require_host(table, req.client_id, identity)

    await _deal_or_refuse(deal_next_hand(table))
    return public_table(table)


# A refusal is a 400 unless the request raced the table's own state.
_CONFLICTS = {"table_closing", "hand_in_progress"}


async def _deal_or_refuse(deal: Coroutine[Any, Any, None]) -> None:
    try:
        await deal
    except DealRefused as refused:
        status = 409 if refused.reason in _CONFLICTS else 400
        raise HTTPException(status_code=status, detail=refused.reason)


@router.post("/api/tables/{table_id}/action", response_model=OkResponse)
@limiter.limit(GAME_ACTIONS)
async def post_action(
    request: Request,
    table_id: str,
    req: ActionRequest,
    identity: PlayerIdentity = Depends(current_player),
):
    try:
        table = tables.get_table(table_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="table_not_found")

    if not table.game:
        raise HTTPException(status_code=400, detail="game_not_started")

    conn = require_client(table, req.client_id, identity)
    if table.seat_of(conn.client_id) is None:
        raise HTTPException(status_code=400, detail="client_not_joined")

    pre = None
    post = None
    t_start = time.perf_counter()
    async with table.game_lock:
        t_locked = time.perf_counter()
        # Validate under the lock: turn order and the valid-action set can
        # change between an unlocked check and the apply (e.g. a concurrent
        # AI move or a double-submitted request).
        if table.settling:
            raise HTTPException(status_code=409, detail="table_closing")
        seat = table.seat_of(conn.client_id)
        actor_seat = get_actor_seat(table)
        if seat is None or actor_seat != seat:
            raise HTTPException(status_code=400, detail="not_your_turn")

        valid = get_valid_action_ids_for_seat(table, seat)
        if req.action_id not in valid:
            raise HTTPException(status_code=400, detail="invalid_action")

        player = table.game.players[seat - 1]
        pre = capture_pre_state(table.game)
        decision_state = (
            observation_for(player, table.ai_agent) if table.ai_agent else None
        )
        ok = player.act(int(req.action_id))
        if not ok:
            raise HTTPException(status_code=400, detail="apply_failed")
        table.move_seq += 1
        post = capture_post_state(table.game)
        t_applied = time.perf_counter()
        # The AI's memory for this seat follows the human's play, in
        # training order: the decision, then any trick it completed.
        if decision_state is not None:
            await observe_human_decision(table, seat, decision_state)
        await observe_trick_end(table)
        # A hand that just ended is recorded before anyone is shown it ended,
        # and a passed-out doublers deal is replaced before its leaster state
        # can go out; every other move is shown before it is persisted.
        show_first = not table.game.is_done() and not hand_passed_out(table)
    t_observed = time.perf_counter()
    # Moving in time clears the player's timeout strikes.
    conn.timeout_strikes = 0
    cancel_turn_timer(table)

    if show_first:
        await broadcast_table_state(table)
    t_shown = time.perf_counter()

    if pre is not None and post is not None:
        await fire_game_hooks(table, pre, post, seat=seat, by_ai=False)

    action_str = ACTION_LOOKUP.get(req.action_id, "")
    await emit_bid_chat_message(table, action_str, conn.display_name)

    if not show_first:
        # A doublers table that just passed out swaps in a fresh deal here,
        # before anything is broadcast, so the momentary leaster state never
        # reaches a client.
        await redeal_passed_out_hand(table)

        if table.game and table.game.is_done():
            # Records the hand before broadcasting that it ended.
            await finish_hand(table)
        else:
            await broadcast_table_state(table)
    schedule_ai_turns(table)
    t_end = time.perf_counter()

    def ms(a: float, b: float) -> float:
        return round((b - a) * 1000, 1)

    # One line per human move, to see where the time before the player's
    # own move reaches the table goes (lock wait, inference, persistence).
    logging.info(
        "action timing table=%s seat=%s action=%r lock_wait=%s apply=%s "
        "observe=%s shown_at=%s after_shown=%s total=%s",
        table.id,
        seat,
        action_str,
        ms(t_start, t_locked),
        ms(t_locked, t_applied),
        ms(t_applied, t_observed),
        ms(t_start, t_shown) if show_first else None,
        ms(t_shown, t_end),
        ms(t_start, t_end),
    )

    return {"ok": True}
