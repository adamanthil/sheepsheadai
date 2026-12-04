"""Table registry: creation (with a hard cap), lookup, and state pruning."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, Dict, List, Optional

from server.runtime.models import Table
from server.runtime.places import forget
from server.runtime.table_view import public_table
from server.runtime.timing import STALE_CLIENT_SECONDS

# DoS backstop: hard ceiling on concurrently open tables. Each table holds an
# in-memory Game plus (once started) its own PPOAgent, so unbounded creation
# is a memory exhaustion vector.
MAX_TABLES = 200


class TableLimitError(RuntimeError):
    """Raised when creating a table would exceed MAX_TABLES."""


class PlayerTableLimitError(TableLimitError):
    """The creating player already has their share of open tables."""


class IpTableLimitError(TableLimitError):
    """The creating IP already has its share of open tables."""


class TableManager:
    def __init__(self):
        self.tables: Dict[str, Table] = {}
        self._lock = asyncio.Lock()

    async def create_table(
        self,
        name: str,
        rules: Dict[str, Any],
        creator_ip: Optional[str] = None,
        creator_player_id: Optional[str] = None,
        max_per_player: Optional[int] = None,
        max_per_ip: Optional[int] = None,
    ) -> Table:
        """Register a new table. The optional per-creator shares keep any
        one client from using up MAX_TABLES."""
        async with self._lock:
            if len(self.tables) >= MAX_TABLES:
                raise TableLimitError()
            open_tables = list(self.tables.values())
            if (
                creator_player_id
                and max_per_player is not None
                and sum(t.creator_player_id == creator_player_id for t in open_tables)
                >= max_per_player
            ):
                raise PlayerTableLimitError()
            if (
                creator_ip
                and max_per_ip is not None
                and sum(t.creator_ip == creator_ip for t in open_tables) >= max_per_ip
            ):
                raise IpTableLimitError()
            tid = str(uuid.uuid4())
            table = Table(
                id=tid,
                name=name,
                rules=rules,
                creator_ip=creator_ip,
                creator_player_id=creator_player_id,
            )
            self.tables[tid] = table
            return table

    def get_table(self, table_id: str) -> Table:
        if table_id not in self.tables:
            raise KeyError("table_not_found")
        return self.tables[table_id]

    def list_tables(self) -> List[Dict[str, Any]]:
        return [public_table(t) for t in self.tables.values()]

    def delete_table(self, table_id: str) -> None:
        if table_id in self.tables:
            del self.tables[table_id]


tables = TableManager()


def prune_table_state(table: Table) -> None:
    """Sweep bookkeeping that only grows during a table's lifetime.

    Caller must hold ``table.state_lock``. Removes clients that disconnected
    long ago without a seat, giving back any place held for them.
    """
    now = time.time()
    for cid, conn in list(table.clients.items()):
        if (
            not conn.sockets
            and table.seat_of(cid) is None
            and conn.disconnected_at is not None
            and now - conn.disconnected_at > STALE_CLIENT_SECONDS
        ):
            forget(table, cid)
            del table.clients[cid]
