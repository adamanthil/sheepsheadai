"""In-memory data model for live tables: connections, occupants, Table."""

from __future__ import annotations

import asyncio
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from fastapi import WebSocket

from server.runtime.rules import MAX_STACKED_DOUBLINGS
from server.runtime.seats import GAME_SEATS
from sheepshead.agent.ppo import PPOAgent
from sheepshead.game import Game


@dataclass
class ClientConn:
    client_id: str
    display_name: str
    seat: Optional[int] = None
    # Every tab the player has open shares this one ClientConn -- /join is
    # idempotent per player -- so connections are a set, not a slot. The
    # player is "connected" while at least one socket is live; seat reclaim
    # and AI replacement key off the 0->1 and 1->0 edges, never a single
    # socket. Capped by MAX_SOCKETS_PER_CLIENT in server.realtime.websocket.
    sockets: set[WebSocket] = field(default_factory=set)
    chat_timestamps: deque = field(default_factory=deque)
    # Long-lived cross-table identity (Phase 4). Set on /join.
    player_id: Optional[str] = None
    # The player's account username when the account is verified, else
    # None. Shown as the seat's account badge; the seat label stays the
    # (non-unique) display_name. Set on /join, updated on verification.
    account_username: Optional[str] = None
    # Wall-clock time the *last* socket dropped; None while any tab is open.
    # Drives pruning of clients that never came back (prune_table_state).
    disconnected_at: Optional[float] = None
    # Consecutive turns the AI had to play for this player (turn_timer).
    timeout_strikes: int = 0
    # The AI occupant that took this player's seat when the turn timer moved
    # them to spectator. While it holds a seat, that seat is the only one
    # they may take (an occupant id, not a seat number: each new hand rotates seats).
    home_occupant: Optional[str] = None
    # The player asked to leave once the hand in play ends
    # (runtime.departures); they are unseated before the next deal.
    leave_after_hand: bool = False
    # The AI occupant a mid-hand newcomer takes over from at the next deal
    # (seating.seat_queued_joiners); they watch the hand in play until then.
    queued_occupant: Optional[str] = None
    # When the others were last told this player is typing in the chat
    # (realtime.chat.relay_typing); None while they are not.
    typing_relayed_at: Optional[float] = None

    @property
    def connected(self) -> bool:
        return bool(self.sockets)


@dataclass
class Occupant:
    """Represents a player entity occupying a seat: human or AI.

    Humans use their client_id as occupant id; AIs are ephemeral UUIDs.
    """

    id: str
    display_name: str
    is_ai: bool = False


@dataclass
class Table:
    id: str
    name: str
    status: str = "open"  # open | playing | finished
    rules: Dict[str, Any] = field(default_factory=dict)
    host_client_id: Optional[str] = None
    # time.monotonic() stamps for the idle sweep (runtime.lifecycle): a
    # table never dealt expires some time after creation, and a finished
    # hand nobody follows some time after it ended.
    created_at: float = field(default_factory=time.monotonic)
    ever_dealt: bool = False
    hand_finished_at: Optional[float] = None
    # The chat has been told the finished hand's table is about to close
    # for want of a deal (runtime.lifecycle.sweep_idle_tables).
    idle_warning_sent: bool = False
    # Who opened the table, for the per-player and per-IP open-table caps.
    # The player is known at creation only if they already had a session;
    # otherwise it is recorded when they use the host key.
    creator_ip: Optional[str] = None
    creator_player_id: Optional[str] = None
    # Players the host removed; they may not rejoin this table.
    banned_player_ids: Set[str] = field(default_factory=set)
    # One-time key handed to the creator; cleared once used to take host.
    host_key: Optional[str] = field(default_factory=lambda: secrets.token_urlsafe(16))
    # seat index 1..5 → occupant_id (humans use client_id; AIs use ephemeral uuid)
    seats: Dict[int, Optional[str]] = field(
        default_factory=lambda: {i: None for i in GAME_SEATS}
    )
    # connected clients (client_id -> ClientConn)
    clients: Dict[str, ClientConn] = field(default_factory=dict)
    # all occupants by id (AI always present here; humans optional)
    occupants: Dict[str, Occupant] = field(default_factory=dict)
    # game/runtime
    game: Optional[Game] = None
    game_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Guards seat/occupant/client bookkeeping (join, seat choice, AI
    # replacement, reconnect reclaim). Distinct from game_lock so seat
    # operations never wait on AI inference. Never acquire game_lock while
    # holding this (or vice versa) — the two protect disjoint state.
    state_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    ai_agent: Optional[PPOAgent] = None
    ai_task: Optional[asyncio.Task] = None
    # The persistence hooks of the latest move (persistence.games).
    hooks_task: Optional[asyncio.Task] = None
    # background task to auto-close the table when humans disconnect
    autoclose_task: Optional[asyncio.Task] = None
    # pending host handoff after the host's last tab closed
    host_handoff_task: Optional[asyncio.Task] = None
    # Count of moves applied at this table; a turn is identified by the
    # game, this count, and the seat to act (runtime.turn_timer).
    move_seq: int = 0
    turn_timer_task: Optional[asyncio.Task] = None
    turn_timer_key: Optional[Tuple[int, int, int]] = None
    # time.monotonic() at which the running turn timer expires
    turn_deadline: Optional[float] = None
    # Full length of the running turn timer, for the client's clock bar
    turn_seconds: Optional[float] = None
    # Score column -> total over the current block of hands (runtime.scores)
    running_scores: Dict[str, int] = field(default_factory=dict)
    # Doublings stacked onto the stake of the hand in progress. Add to it only
    # through stack_doubling(), which enforces the cap shared by every
    # doubling rule; it resets to 0 once a hand is actually played out.
    doublings: int = 0
    # Consecutive passed-out deals behind the hand in progress; resets with
    # doublings. Lets clients see a throw-in even when the stake is capped.
    pass_out_count: int = 0
    results_counted: bool = False
    # History of completed hands at this table (in chronological order)
    results_history: List[Dict[str, Any]] = field(default_factory=list)
    # Blocks of hands played by one set of players, oldest first: each is
    # {"columns": [{"id", "name", "ai"}, ...]}, carried-over columns in their old
    # places and the rest in seat order at its first deal
    # (runtime.scores). Results-history entries name their block by index.
    score_segments: List[Dict[str, Any]] = field(default_factory=list)
    # Seat -> score column of the hand in play (or the last one)
    seat_columns: Dict[int, str] = field(default_factory=dict)
    # Pending disconnect replacement tasks keyed by human client_id
    disconnect_tasks: Dict[str, asyncio.Task] = field(default_factory=dict)
    # Reserved AI occupant id to reclaim per human client id
    reserved_ai_by_human: Dict[str, str] = field(default_factory=dict)
    # Last join/leave notice per player (monotonic), for the notice
    # cooldown in server.realtime.chat.post_presence_notice
    presence_notice_at: Dict[str, float] = field(default_factory=dict)
    # Chat log: bounded deque of chat messages (max 200 entries)
    chat_log: deque = field(default_factory=lambda: deque(maxlen=200))
    # Phase 5 persistence: game_id of the hand currently being persisted
    current_game_id: Optional[str] = None
    # Phase 5 persistence: seat (1-5) -> game_player_id (DB bigint) for current hand
    game_player_ids: Dict[int, int] = field(default_factory=dict)
    # Whether each seat's game_player row belongs to the AI. A move made by
    # the other kind of controller -- the AI for a disconnected or timed-out
    # human, or a human who took over an AI seat -- is flagged substituted.
    game_player_is_ai: Dict[int, bool] = field(default_factory=dict)
    # (trick index, seat) of substituted card plays, held until the trick's
    # trick_card rows are written.
    substituted_plays: Set[Tuple[int, int]] = field(default_factory=set)
    # Decisions the AI made for each human-dealt seat this hand, and the
    # subset excused -- made because of someone else's action (a kick, a
    # host close, a server restart) rather than the player's absence.
    # Written to game_player when the hand is finalized.
    ai_actions: Dict[int, int] = field(default_factory=dict)
    ai_actions_excused: Dict[int, int] = field(default_factory=dict)
    # Seats whose AI moves are excused for the rest of the hand.
    excused_seats: Set[int] = field(default_factory=set)
    # Set once the AI starts playing out the last hand before the table
    # closes or the server exits (runtime.settle); from then on no human
    # move or AI turn loop may touch the game.
    settling: bool = False
    # Set by runtime.lifecycle.close_table; the table takes no new players.
    closed: bool = False
    # The host asked to close the table once the hand in play ends.
    close_after_hand: bool = False

    @property
    def hand_in_play(self) -> bool:
        return (
            self.status == "playing"
            and self.game is not None
            and not self.game.is_done()
        )

    def seat_takeable(self, seat: int) -> bool:
        """Whether a player may move into ``seat``: it is empty or the AI
        holds it. While a hand is in play, the AI must also hold the seat's
        own row -- a seat dealt to a human stays with the AI until the hand
        ends, so nobody finishes (and is credited for) someone else's hand.
        Only its owner may take it back (seating.may_reclaim_seat).

        A hand whose deal was never persisted has no row owners recorded;
        its seats count as AI-dealt, since nothing about it reaches stats.
        """
        occ_id = self.seats.get(seat)
        if occ_id:
            occ = self.occupants.get(occ_id)
            if not (occ and occ.is_ai):
                return False
        if not self.hand_in_play:
            return True
        return self.game_player_is_ai.get(seat, True)

    def score_column_key(self, occ_id: str) -> str:
        """The score column a hand played by ``occ_id`` adds to on its
        own: a human's player identity, so the same person rejoining under
        a new client id keeps their column, else the occupant id."""
        conn = self.clients.get(occ_id)
        return (conn.player_id or occ_id) if conn else occ_id

    @property
    def score_multiplier(self) -> int:
        """Stake the hand in progress is played for: 1 doubled per doubling."""
        return 2**self.doublings

    def stack_doubling(self) -> bool:
        """Double the stake of the hand in progress, unless it is at the cap.

        The one entry point for every doubling rule, so they all share
        MAX_STACKED_DOUBLINGS. Returns whether the stake doubled.
        """
        if self.doublings >= MAX_STACKED_DOUBLINGS:
            return False
        self.doublings += 1
        return True

    def to_public_dict(self) -> Dict[str, Any]:
        def seat_name(occ_id: Optional[str]) -> Optional[str]:
            if not occ_id:
                return None
            if occ_id in self.clients:
                return self.clients[occ_id].display_name
            occ = self.occupants.get(occ_id)
            if occ:
                return occ.display_name
            return None

        seats_named = {i: seat_name(self.seats[i]) for i in self.seats}
        seats_ids = {i: self.seats[i] for i in self.seats}

        # A newcomer seated between hands starts at 0, not on the total of
        # the seat's column they will leave behind at the next deal.
        running_by_seat = {}
        for i in self.seats:
            occ = self.seats[i]
            column = self.seat_columns.get(i)
            if occ in self.clients and self.score_column_key(occ) != column:
                column = None
            running_by_seat[i] = int(self.running_scores.get(column or "", 0))

        seat_is_ai = {}
        for i in self.seats:
            occ_id = self.seats[i]
            occ = self.occupants.get(occ_id or "") if occ_id else None
            seat_is_ai[i] = bool(occ and occ.is_ai)

        # Humans only: a seat the AI took over shows no badge.
        seat_account = {
            i: (
                self.clients[occ_id].account_username
                if occ_id and occ_id in self.clients
                else None
            )
            for i, occ_id in self.seats.items()
        }

        host = self.clients.get(self.host_client_id or "")

        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "rules": self.rules,
            "scoreMultiplier": self.score_multiplier,
            "passOutCount": self.pass_out_count,
            "seats": seats_named,
            "runningBySeat": running_by_seat,
            "seatOccupants": seats_ids,
            "seatIsAI": seat_is_ai,
            "seatAccount": seat_account,
            "seatTakeable": {i: self.seat_takeable(i) for i in self.seats},
            "seatLeavingAfterHand": {
                i: bool(
                    occ_id
                    and occ_id in self.clients
                    and self.clients[occ_id].leave_after_hand
                )
                for i, occ_id in self.seats.items()
            },
            "closingAfterHand": self.close_after_hand,
            "host": host.display_name if host else None,
            "hostAccount": host.account_username if host else None,
            "resultsHistory": self.results_history,
            "scoreSegments": self.score_segments,
        }
