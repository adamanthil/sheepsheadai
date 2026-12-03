"""In-memory data model for live tables: connections, places, Table."""

from __future__ import annotations

import asyncio
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from fastapi import WebSocket

from server.runtime.lineup import Lineup, deal_lineup
from server.runtime.occupants import Occupant, opening_ai_occupant
from server.runtime.rules import MAX_STACKED_DOUBLINGS, table_size
from server.runtime.seats import GAME_SEATS, SEATS_PER_HAND
from sheepshead.agent.ppo import PPOAgent
from sheepshead.game import Game


@dataclass
class ClientConn:
    client_id: str
    display_name: str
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
    # The player asked to leave once the hand in play ends
    # (runtime.departures); they are unseated before the next deal.
    leave_after_hand: bool = False
    # When the others were last told this player is typing in the chat
    # (realtime.chat.relay_typing); None while they are not.
    typing_relayed_at: Optional[float] = None

    @property
    def connected(self) -> bool:
        return bool(self.sockets)


class OwnerState(StrEnum):
    """How a place's owner stands with it."""

    # They play it.
    PLAYING = "playing"
    # Their connection dropped: the AI plays it until they reconnect, when
    # it is theirs again at once.
    DROPPED = "dropped"
    # Out of this hand, dealt out: the AI plays it if it is in the hand.
    SITTING_OUT = "sitting_out"
    # The turn timer moved them out of the hand they were playing: the AI
    # plays it, until they take it back or the hand ends.
    TIMED_OUT = "timed_out"


class SitOut(StrEnum):
    """Why an owner is dealt out of the hands to come."""

    # They asked to be (Deal me out).
    CHOSEN = "chosen"
    # The turn timer moved them out; they may take their seat back.
    TIMED_OUT = "timed_out"


@dataclass(eq=False)
class Place:
    """A spot at the table: a person's, or the AI's.

    Each place has its own AI, which plays it whenever no human does: an
    AI place, or a person's while they are away. Places stay put as the
    deal goes round; the lineup says which seat each one has this hand.
    Compared by identity: two places are never the same place.
    """

    ai: Occupant
    # The place's number at the table, 1-8: kept while the place is, and
    # given to a later one once it is gone. Deal order is the ring's.
    number: int = 0
    # The client the place belongs to, if any.
    owner: Optional[str] = None
    owner_state: OwnerState = OwnerState.PLAYING
    # Set while the owner is dealt out of the hands to come. A place stays
    # its owner's while they sit out: nobody else may take it over.
    sits_out: Optional[SitOut] = None
    # A mid-hand newcomer who takes the place over from the AI at the next
    # deal (runtime.seating.seat_queued_joiners); they watch until then.
    incoming: Optional[str] = None
    # The score column the place's hands add to (runtime.scores); None
    # until it is first dealt in.
    column: Optional[str] = None
    # Its player left a table of more than five: it goes once the hand it
    # is in is over (runtime.places.forget).
    retired: bool = False

    @property
    def occupant_id(self) -> str:
        """Who plays the place now: its owner, or its AI."""
        if self.owner is not None and self.owner_state is OwnerState.PLAYING:
            return self.owner
        return self.ai.id

    @property
    def ai_plays(self) -> bool:
        return self.occupant_id == self.ai.id

    @property
    def reclaimable(self) -> bool:
        """The AI plays the owner's own hand for them, and they may take it
        back mid-hand: their connection dropped, or the turn timer moved
        them out (of this hand, or of an earlier one, and they have been
        dealt out since)."""
        return (
            self.owner is not None
            and self.ai_plays
            and (
                self.owner_state in (OwnerState.DROPPED, OwnerState.TIMED_OUT)
                or self.sits_out is SitOut.TIMED_OUT
            )
        )


def _opening_places() -> List[Place]:
    return [
        Place(ai=opening_ai_occupant(i), number=i + 1) for i in range(SEATS_PER_HAND)
    ]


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
    # The table's places, in deal order: the deal passes from each to the
    # next (runtime.lineup). A table opens with an AI in each; players take
    # them over.
    places: List[Place] = field(default_factory=_opening_places)
    # The place dealing the hand in play, or the next one before the first
    # deal; the last place by default, so places 1-5 open in seats 1-5.
    dealer: Optional[Place] = None
    # Game seat -> the place playing it this hand (or, before the first
    # deal, the place that will).
    lineup: Dict[int, Place] = field(default_factory=dict)
    # connected clients (client_id -> ClientConn)
    clients: Dict[str, ClientConn] = field(default_factory=dict)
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
    # Pending disconnect replacement tasks keyed by human client_id
    disconnect_tasks: Dict[str, asyncio.Task] = field(default_factory=dict)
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

    def __post_init__(self) -> None:
        for number, place in enumerate(self.places, start=1):
            place.number = place.number or number
        if not self.lineup:
            ring = self.places
            lineup = deal_lineup(len(ring), ring.index(self.dealer or ring[-1]))
            self.dealer = ring[lineup.dealer]
            self.lineup = {s: ring[i] for s, i in zip(GAME_SEATS, lineup.seats)}

    def plays_next_deal(self, place: Place) -> bool:
        """Whether a player will be dealt into ``place`` next deal: it is
        theirs, they haven't asked to sit out, and they aren't away."""
        return (
            place.owner in self.clients
            and place.sits_out is None
            and place.owner_state is not OwnerState.DROPPED
        )

    def deal_roles(self) -> tuple[list[Place], list[Place]]:
        """The places the AI plays for an absent owner next deal (filling
        the hand up to five), and the places left out of it altogether.

        An AI place always plays. A player who is dealt out or away has the
        AI stand in for them only when fewer than five would play without
        it, the first such places in deal order.
        """
        live = self.live_places
        absent = [
            p for p in live if p.owner is not None and not self.plays_next_deal(p)
        ]
        short = SEATS_PER_HAND - (len(live) - len(absent))
        return absent[: max(0, short)], absent[max(0, short) :]

    def lineup_for(self, dealer: Place) -> Lineup:
        """Who would play which seat next deal, were ``dealer`` (a place
        still at the table) to deal."""
        ring = self.live_places
        _, out = self.deal_roles()
        return deal_lineup(
            len(ring), ring.index(dealer), out={ring.index(p) for p in out}
        )

    def upcoming_dealer(self) -> Place:
        """The place the next deal passes to: the next one in play."""
        ring = self.places
        dealer = self.dealer or ring[-1]
        k = ring.index(dealer)
        candidate = next(
            p
            for p in (ring[(k + step) % len(ring)] for step in range(1, len(ring) + 1))
            if not p.retired
        )
        return self.live_places[self.lineup_for(candidate).dealer]

    @property
    def live_places(self) -> List[Place]:
        """The places still at the table, in deal order."""
        return [p for p in self.places if not p.retired]

    @property
    def size(self) -> int:
        """How many places the table may have (rules.tableSize)."""
        return table_size(self.rules)

    @property
    def seats(self) -> Mapping[int, str]:
        """Seat -> who plays it now: a human's client id or an AI's id.
        Read-only: change who plays a place through runtime.places."""
        return MappingProxyType(
            {seat: place.occupant_id for seat, place in self.lineup.items()}
        )

    @property
    def occupants(self) -> Mapping[str, Occupant]:
        """The table's AIs, by id."""
        return MappingProxyType({place.ai.id: place.ai for place in self.places})

    def seat_of(self, client_id: Optional[str]) -> Optional[int]:
        """The seat ``client_id`` plays this hand, if any."""
        for seat, place in self.lineup.items():
            if client_id is not None and place.occupant_id == client_id:
                return seat
        return None

    def place_of(self, client_id: Optional[str]) -> Optional[Place]:
        """The place that belongs to ``client_id``, if any."""
        if client_id is None:
            return None
        return next((p for p in self.places if p.owner == client_id), None)

    def seat_of_place(self, place: Place) -> Optional[int]:
        return next((s for s, p in self.lineup.items() if p is place), None)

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
        Only its owner may take it back (places.may_reclaim_seat).

        A hand whose deal was never persisted has no row owners recorded;
        its seats count as AI-dealt, since nothing about it reaches stats.
        """
        place = self.lineup.get(seat)
        # A place whose player left goes at the next deal: nobody moves in.
        if place is None or place.retired or not place.ai_plays:
            return False
        # Before the first deal any AI seat is free; after it, a player's
        # place stays theirs while they are away or sit out.
        if self.status == "open":
            return True
        if place.owner is not None:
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

    def occupant_name(self, occ_id: str) -> Optional[str]:
        if occ_id in self.clients:
            return self.clients[occ_id].display_name
        occ = self.occupants.get(occ_id)
        return occ.display_name if occ else None

    def public_place(self, place: Place) -> Dict[str, Any]:
        occ = place.occupant_id
        human = self.clients.get(occ)
        seat = self.seat_of_place(place)
        column = place.column
        # A newcomer seated between hands starts at 0, not on the total of
        # the column they will leave behind at the next deal.
        if human is not None and self.score_column_key(occ) != column:
            column = None
        owner = self.clients.get(place.owner or "")
        return {
            "place": place.number,
            "occupantId": occ,
            "name": self.occupant_name(occ) or f"Place {place.number}",
            "isAI": place.ai_plays,
            "ownerId": owner.client_id if owner else None,
            "ownerName": owner.display_name if owner else None,
            "state": self.place_state(place),
            "dealtOutNext": place.sits_out is not None,
            # Humans only: a place the AI took over shows no badge.
            "account": human.account_username if human else None,
            "seat": seat,
            "takeable": seat is not None and self.seat_takeable(seat),
            "leavingAfterHand": bool(human and human.leave_after_hand),
            "total": int(self.running_scores.get(column or "", 0)),
        }

    def stands_in_for(self, place: Place) -> Optional[ClientConn]:
        """The player whose place the AI plays this hand while they are
        dealt out or away, if they have played it before (the hand counts
        toward their running total)."""
        owner = self.clients.get(place.owner or "")
        if owner is None or not place.ai_plays:
            return None
        if place.column != self.score_column_key(owner.client_id):
            return None
        return owner

    def sit_outs(self) -> List[Tuple[str, Optional[int], str]]:
        """Everyone at the table not playing a seat this hand, as (client
        id, place number or None, reason) -- the reasons of game_sit_out."""
        out: List[Tuple[str, Optional[int], str]] = []
        for place in self.live_places:
            owner = place.owner
            if owner not in self.clients or self.seat_of(owner) is not None:
                continue
            if (
                place.owner_state is OwnerState.DROPPED
                or place.sits_out is SitOut.TIMED_OUT
            ):
                reason = "away"
            elif place.sits_out is SitOut.CHOSEN:
                reason = "dealt_out"
            elif place is self.dealer:
                reason = "dealing"
            else:
                reason = "rotation"
            out.append((owner, place.number, reason))
        for client_id, conn in self.clients.items():
            if conn.connected and self.place_of(client_id) is None:
                out.append((client_id, None, "watching"))
        return out

    def place_state(self, place: Place) -> str:
        """Where ``place`` stands this hand (PlacePublic.state)."""
        if place.retired:
            return "left"
        if self.seat_of_place(place) is not None:
            if place.owner is not None and place.ai_plays:
                return "ai_playing"
            return "dealing" if place is self.dealer else "dealt"
        if place is self.dealer:
            return "dealing"
        if place.owner is not None and place.owner_state is not OwnerState.PLAYING:
            return "watching"
        if place.owner is not None and place.column is None:
            return "joining"
        return "sitting_out"

    def to_public_dict(self) -> Dict[str, Any]:
        host = self.clients.get(self.host_client_id or "")

        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "rules": self.rules,
            "scoreMultiplier": self.score_multiplier,
            "passOutCount": self.pass_out_count,
            "places": [self.public_place(place) for place in self.places],
            "tableSize": self.size,
            "dealer": self.dealer.number if self.dealer else None,
            "nextDealer": self.upcoming_dealer().number,
            "closingAfterHand": self.close_after_hand,
            "host": host.display_name if host else None,
            "hostAccount": host.account_username if host else None,
            "resultsHistory": self.results_history,
            "scoreSegments": self.score_segments,
        }
