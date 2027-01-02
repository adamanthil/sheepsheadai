"""The host can remove a player: AI takes the seat, and they're banned."""

from __future__ import annotations

import json
import time
import uuid

from server.api import auth
from server.api import tables as tables_api
from server.runtime.models import ClientConn, OwnerState
from server.runtime.places import step_away
from server.services.persistence.sessions import hash_token
from server.tests.clients import as_player
from server.tests.table_setup import hosted_table


class _RecordingSocket:
    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.closed_with: int | None = None

    async def send_text(self, text: str) -> None:
        self.sent.append(json.loads(text))

    async def close(self, code: int = 1000) -> None:
        self.closed_with = code


def _as(conn: ClientConn) -> dict:
    return as_player(conn.player_id)


async def test_host_removes_a_seated_player(client):
    table = hosted_table("kick", guest="pest")
    host, pest = table.clients["host"], table.clients["pest"]
    ws = _RecordingSocket()
    pest.sockets.add(ws)  # type: ignore[arg-type]

    r = await client.post(
        "/api/tables/t/kick",
        json={"client_id": "host", "target_client_id": "pest"},
        headers=_as(host),
    )

    assert r.status_code == 200, r.text
    assert "pest" not in table.clients
    assert table.occupants[table.seats[2] or ""].is_ai
    assert pest.player_id in table.banned_player_ids
    assert ws.sent == [{"type": "kicked"}]
    assert ws.closed_with == 4403
    last = table.chat_log[-1]
    assert (last["author"], last["body"]) == ("pest", "was removed by the host")
    # The AI finishing their hand is the host's doing, not theirs.
    assert table.excused_seats == {2}


async def test_only_the_host_can_remove(client):
    table = hosted_table("kick", guest="pest")
    pest = table.clients["pest"]

    r = await client.post(
        "/api/tables/t/kick",
        json={"client_id": "pest", "target_client_id": "host"},
        headers=_as(pest),
    )

    assert r.status_code == 403
    assert "host" in table.clients


async def test_host_cannot_remove_themselves(client):
    table = hosted_table("kick", guest="pest")

    r = await client.post(
        "/api/tables/t/kick",
        json={"client_id": "host", "target_client_id": "host"},
        headers=_as(table.clients["host"]),
    )

    assert r.status_code == 400


async def test_removed_player_cannot_rejoin(client, monkeypatch):
    # The ban is checked before the join touches the database.
    monkeypatch.setattr(tables_api, "get_db_pool", lambda: object())
    table = hosted_table("kick", guest="pest")
    banned = str(uuid.uuid4())
    table.banned_player_ids.add(banned)
    # Their session token resolves from the auth cache, so no DB is needed.
    auth._cache[hash_token("banned-token")] = (uuid.UUID(banned), time.monotonic())

    r = await client.post(
        "/api/tables/t/join",
        json={"display_name": "back again"},
        headers={"Authorization": "Bearer banned-token"},
    )

    assert r.status_code == 403
    assert r.json()["detail"] == "removed_from_table"


async def test_removing_an_away_player_excuses_the_seat_their_ai_holds(client):
    table = hosted_table("kick", guest="pest")
    pest = table.clients["pest"]
    # They disconnected; their seat's AI plays it for them.
    step_away(table, pest.client_id, OwnerState.DROPPED)

    r = await client.post(
        "/api/tables/t/kick",
        json={"client_id": "host", "target_client_id": "pest"},
        headers=_as(table.clients["host"]),
    )

    assert r.status_code == 200, r.text
    assert table.excused_seats == {2}
    assert table.place_of("pest") is None
