"""Whole evenings at a table, at random: people join, drop, come back, sit
out, leave, time out and change the size between deals, and after every
step the table must still make sense.

The hand-written tests pin down single rules; this one is for how they
combine. A failure prints the steps that led to it.
"""

from __future__ import annotations

import random
import time
from typing import Any, Callable, Optional, cast

import pytest

from server.runtime.host import pass_host
from server.runtime.models import OwnerState, Table
from server.runtime.next_deal import (
    arrange_waiting_room,
    pass_the_deal,
    preview_next_deal,
    seat_first_deal,
)
from server.runtime.places import (
    PlaceRefused,
    come_back,
    deal_out,
    forget,
    plays_next_deal,
    seats_open_to,
    step_away,
    take_over,
    time_out,
)
from server.runtime.scores import assign_score_columns
from server.runtime.seats import GAME_SEATS, SEATS_PER_HAND
from server.runtime.table_view import public_table, viewer_standings
from server.tests.table_setup import join


class _Hand:
    """Enough of a Game to say whether the hand is over."""

    done = False

    def is_done(self) -> bool:
        return self.done


class Session:
    """A table and the steps taken at it, as the API would take them."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        size = self.rng.randint(5, 8)
        self.table = Table(id="t", name="t", rules={"tableSize": size})
        self.steps: list[str] = [f"size {size}"]
        self.joined = 0

    def run(self) -> None:
        steps: list[tuple[Callable[[], Optional[str]], int]] = [
            (self.join, 4),
            (self.drop, 2),
            (self.return_, 2),
            (self.leave, 1),
            (self.sit_out, 2),
            (self.sit_in, 2),
            (self.run_out_of_time, 1),
            (self.sit_down, 2),
            (self.resize, 1),
            (self.deal, 6),
        ]
        self.join()
        for _ in range(self.rng.randint(10, 60)):
            step = self.rng.choices([s for s, _ in steps], [w for _, w in steps])[0]
            done = step()
            if done:
                self.steps.append(done)
                self.check()

    # --- The steps ----------------------------------------------------------

    def _someone(self, here: bool = True) -> Optional[str]:
        ids = [c.client_id for c in self.table.clients.values() if c.connected is here]
        return self.rng.choice(ids) if ids else None

    def _here(self) -> int:
        return sum(c.connected for c in self.table.clients.values())

    def join(self) -> str:
        client_id = f"p{self.joined}"
        self.joined += 1
        conn = join(self.table, client_id)
        conn.sockets.add(cast(Any, object()))
        conn.waiting = True
        self.table.host_client_id = self.table.host_client_id or client_id
        arrange_waiting_room(self.table)
        return f"{client_id} joins"

    def drop(self) -> Optional[str]:
        client_id = self._someone()
        if client_id is None or self._here() < 2:
            return None
        conn = self.table.clients[client_id]
        conn.sockets.clear()
        conn.disconnected_at = time.time()
        step_away(self.table, client_id, OwnerState.DROPPED)
        arrange_waiting_room(self.table)
        # Sometimes for long enough to lose host too.
        if client_id == self.table.host_client_id and self.rng.random() < 0.5:
            pass_host(self.table, set())
        return f"{client_id} drops"

    def return_(self) -> Optional[str]:
        client_id = self._someone(here=False)
        if client_id is None:
            return None
        conn = self.table.clients[client_id]
        conn.sockets.add(cast(Any, object()))
        conn.disconnected_at = None
        come_back(self.table, client_id)
        arrange_waiting_room(self.table)
        return f"{client_id} is back"

    def leave(self) -> Optional[str]:
        client_id = self._someone()
        if client_id is None or self._here() < 2:
            return None
        forget(self.table, client_id)
        if client_id == self.table.host_client_id:
            pass_host(self.table, {client_id})
        del self.table.clients[client_id]
        arrange_waiting_room(self.table)
        return f"{client_id} leaves"

    def sit_out(self) -> Optional[str]:
        return self._deal_out(True)

    def sit_in(self) -> Optional[str]:
        return self._deal_out(False)

    def _deal_out(self, out: bool) -> Optional[str]:
        client_id = self._someone()
        if client_id is None or self.table.status == "open":
            return None
        try:
            deal_out(self.table, client_id, out)
        except PlaceRefused:
            return None
        return f"{client_id} is dealt {'out' if out else 'in'}"

    def run_out_of_time(self) -> Optional[str]:
        playing = [c for c in self.table.clients if self.table.seat_of(c)]
        if not playing or not self.table.hand_in_play:
            return None
        client_id = self.rng.choice(playing)
        time_out(self.table, client_id)
        return f"{client_id} times out"

    def sit_down(self) -> Optional[str]:
        client_id = self._someone()
        seats = seats_open_to(self.table, client_id) if client_id else []
        if client_id is None or not seats:
            return None
        seat = self.rng.choice(seats)
        take_over(self.table, self.table.lineup[seat], client_id)
        return f"{client_id} sits in seat {seat}"

    def resize(self) -> Optional[str]:
        size = self.rng.randint(5, 8)
        if size < len(self.table.live_places):
            return None
        self.table.rules = {"tableSize": size}
        arrange_waiting_room(self.table)
        return f"size {size}"

    def deal(self) -> Optional[str]:
        """End the hand on the table, or deal the next."""
        table = self.table
        if table.hand_in_play:
            cast(_Hand, table.game).done = True
            table.status = "finished"
            return "hand over"
        if table.status == "open":
            host = table.place_of(table.host_client_id)
            if host is None or not plays_next_deal(table, host):
                return None
            seat_first_deal(table)
        else:
            foretold = preview_next_deal(table)
            pass_the_deal(table)
            assert table.seats.keys() == foretold.seats.keys()
            for seat in GAME_SEATS:
                assert table.lineup[seat].owner == foretold.lineup[seat].owner
        table.game = cast(Any, _Hand())
        table.status = "playing"
        assign_score_columns(table)
        table.game_player_is_ai = {s: table.lineup[s].ai_plays for s in GAME_SEATS}
        self.steps.append("deal")
        self.check_the_deal()
        return "dealt"

    # --- What must always hold ----------------------------------------------

    def check(self) -> None:
        table, live = self.table, self.table.live_places
        assert len(live) >= SEATS_PER_HAND
        assert len(live) <= max(table.size, SEATS_PER_HAND)
        assert len({id(p) for p in table.lineup.values()}) == SEATS_PER_HAND
        assert all(p in table.places for p in table.lineup.values())
        assert len({p.number for p in table.places}) == len(table.places)

        owners = [p.owner for p in table.places if p.owner]
        assert len(owners) == len(set(owners)), "one place each"
        assert set(owners) <= table.clients.keys(), "nobody who has left holds one"
        assert not any(table.clients[o].waiting for o in owners)
        if len(live) > SEATS_PER_HAND:
            assert all(p.owner for p in live), "nobody sits out for an AI"

        if table.status == "open":
            for client_id, conn in table.clients.items():
                if conn.connected and table.place_of(client_id) is None:
                    others = [table.clients[o] for o in owners]
                    assert len(live) == table.size and all(
                        c.connected or c.client_id == table.host_client_id
                        for c in others
                    ), f"{client_id} has no place though there is one"

        # What players are shown can always be worked out.
        public_table(table)
        standings = viewer_standings(table)
        assert standings.keys() == table.clients.keys()

    def check_the_deal(self) -> None:
        table = self.table
        assert any(table.seat_of(c) for c in table.clients), "someone is playing"
        for client_id, conn in table.clients.items():
            place = table.place_of(client_id)
            if place is not None and conn.connected and place.sits_out is None:
                assert place.owner_state is OwnerState.PLAYING
                if len(table.live_places) == SEATS_PER_HAND:
                    assert table.seat_of(client_id) is not None
            if place is None and conn.waiting and conn.connected:
                assert len(table.live_places) == table.size, "no room for them"


@pytest.mark.parametrize("batch", range(4))
def test_a_table_makes_sense_whatever_happens_at_it(batch: int) -> None:
    for seed in range(batch * 100, (batch + 1) * 100):
        session = Session(seed)
        try:
            session.run()
        except Exception as failure:
            steps = "; ".join(session.steps)
            raise AssertionError(f"seed {seed}: {failure}\n{steps}") from failure
