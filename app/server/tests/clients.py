"""HTTP clients on the app for async tests."""

from __future__ import annotations

import httpx2


def asgi_client(app, base_url: str = "http://t") -> httpx2.AsyncClient:
    """An async client that calls ``app`` in process. ASGITransport does not
    run the lifespan; the ``db_app`` fixture does its database work."""
    return httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url=base_url
    )
