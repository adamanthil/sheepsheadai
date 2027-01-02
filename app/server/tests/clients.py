"""HTTP clients on the app for async tests, and the header that names a
request's player to the ``client`` fixture (conftest.py)."""

from __future__ import annotations

import uuid

import httpx2
from fastapi import Request

from server.api.auth import PlayerIdentity

TEST_PLAYER = "x-test-player"


def asgi_client(app, base_url: str = "http://t") -> httpx2.AsyncClient:
    """An async client that calls ``app`` in process. ASGITransport does not
    run the lifespan; the ``db_app`` fixture does its database work."""
    return httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url=base_url
    )


def as_player(player_id: object) -> dict[str, str]:
    """Headers that make ``player_id`` the caller of a ``client`` request."""
    return {TEST_PLAYER: str(player_id or "")}


def header_player(request: Request) -> PlayerIdentity:
    """Stands in for ``current_player``: the player the header names."""
    return PlayerIdentity(id=uuid.UUID(request.headers[TEST_PLAYER]))
