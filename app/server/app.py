from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
from contextlib import asynccontextmanager
from typing import cast

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from starlette.types import ExceptionHandler

from server.api import account as account_router
from server.api import actions as actions_router
from server.api import admin as admin_router
from server.api import analyze as analyze_router
from server.api import games as games_router
from server.api import health as health_router
from server.api import players as players_router
from server.api import review as review_router
from server.api import stats as stats_router
from server.api import tables as tables_router
from server.api.ratelimit import limiter
from server.config import get_settings
from server.error_reporting import init_error_reporting
from server.realtime import websocket as websocket_router
from server.runtime import lifecycle
from server.runtime.review_worker import run_review_worker
from server.runtime.tasks import spawn
from server.services.ai_loader import load_agent
from server.services.ai_sampling import SamplingSpec
from server.services.persistence.pool import close_pool, open_pool, set_db_state
from server.services.persistence.sessions import run_identity_purge

# Dev-only CORS: local Next.js dev servers. Anchored so hostile origins that
# merely *contain* a local-looking suffix (e.g. http://evil.com:3000) never match.
DEV_CORS_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"


def parse_cors_origins(raw: str) -> list[str]:
    """Split the comma-separated SHEEPSHEAD_CORS_ORIGINS setting.

    The setting means the same thing in both environments -- origins we
    explicitly trust. In production it is the entire allowlist; in dev it is
    additive on top of DEV_CORS_ORIGIN_REGEX, so listing a LAN hostname (e.g.
    http://andrews-macbook-pro.local:3000) lets a phone on the same network
    reach the API without loosening the default localhost-only posture.
    """
    return [o.strip() for o in raw.split(",") if o.strip()]


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data: dict = {
            "ts": self.formatTime(record),
            "level": record.levelname,
            "name": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            data["exc"] = self.formatException(record.exc_info)
        return json.dumps(data)


async def _upsert_ai_model(conn, label: str) -> int:
    """Return the ai_model_id for ``label``, inserting if novel."""
    row = await conn.fetchrow(
        "INSERT INTO ai_model (label, time_created) VALUES ($1, now()) "
        "ON CONFLICT (label) DO NOTHING RETURNING ai_model_id",
        label,
    )
    if row is not None:
        return row["ai_model_id"]
    return await conn.fetchval(
        "SELECT ai_model_id FROM ai_model WHERE label = $1", label
    )


async def _upsert_ai_player(conn, ai_model_id: int, sampling: SamplingSpec) -> int:
    """Return the ai_player_id for (model, deployment sampling), inserting if
    novel. The five sampling numbers are the identity (UNIQUE NULLS NOT
    DISTINCT), so an argmax deployment and a tempered one of the same model
    are different players."""
    cols = sampling.columns()
    row = await conn.fetchrow(
        "INSERT INTO ai_player (ai_model_id, temperature_pick, temperature_partner, "
        "temperature_bury, temperature_play, logit_band) "
        "VALUES ($1, $2, $3, $4, $5, $6) "
        "ON CONFLICT (ai_model_id, temperature_pick, temperature_partner, "
        "temperature_bury, temperature_play, logit_band) DO NOTHING "
        "RETURNING ai_player_id",
        ai_model_id,
        *cols,
    )
    if row is not None:
        return row["ai_player_id"]
    return await conn.fetchval(
        "SELECT ai_player_id FROM ai_player "
        "WHERE ai_model_id = $1 AND temperature_pick = $2 AND temperature_partner = $3 "
        "AND temperature_bury = $4 AND temperature_play = $5 "
        "AND logit_band IS NOT DISTINCT FROM $6",
        ai_model_id,
        *cols,
    )


def create_app() -> FastAPI:
    settings = get_settings()

    # Configure logging before anything else.
    if settings.log_format == "json":
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonFormatter())
        root = logging.getLogger()
        root.handlers = [handler]
        root.setLevel(logging.INFO)
    else:
        logging.basicConfig(level=logging.INFO)

    # Before the startup checks below, so a deploy that fails to boot can be
    # reported too, not only one that fails while running.
    if init_error_reporting(settings):
        logging.info("error reporting to Sentry enabled (env=%s)", settings.env)

    # Validate required config at startup so misconfiguration is caught immediately.
    if not settings.sheepshead_model_path:
        raise RuntimeError("SHEEPSHEAD_MODEL_PATH must be set")
    if not os.path.exists(settings.sheepshead_model_path):
        raise FileNotFoundError(
            f"SHEEPSHEAD_MODEL_PATH points to a missing file: {settings.sheepshead_model_path}"
        )
    if not settings.sheepshead_model_label:
        raise RuntimeError("SHEEPSHEAD_MODEL_LABEL must be set")
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL must be set")

    # Leave headroom for the event loop and Postgres: inference threads are
    # additionally bounded by ai_loader.inference_limit.
    import torch

    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    load_agent(settings.sheepshead_model_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Deploy story: SIGTERM → announce the restart to every table, stop
        # accepting new tables/games, then hand off to uvicorn's graceful
        # shutdown (via SIGINT — uvicorn's own handler stays bound to it).
        # Clients auto-reconnect once the new process is up.
        def _handle_sigterm() -> None:
            if lifecycle.is_draining():
                return
            lifecycle.set_draining()

            async def _drain() -> None:
                from server.realtime.broadcast import broadcast_table_event
                from server.runtime.manager import tables

                for table in list(tables.tables.values()):
                    try:
                        await broadcast_table_event(table, {"type": "server_restart"})
                    except Exception:
                        logging.exception(
                            "server_restart broadcast failed for %s", table.id
                        )
                await lifecycle.settle_all_for_restart()
                await asyncio.sleep(2.0)
                signal.raise_signal(signal.SIGINT)

            asyncio.get_running_loop().create_task(_drain())

        try:
            asyncio.get_running_loop().add_signal_handler(
                signal.SIGTERM, _handle_sigterm
            )
        except NotImplementedError, RuntimeError:
            pass  # non-unix / non-main-thread (tests)

        pool = await open_pool(settings.database_url)

        async with pool.acquire() as conn:
            ai_model_id = await _upsert_ai_model(conn, settings.sheepshead_model_label)
            ai_player_id = await _upsert_ai_player(
                conn, ai_model_id, SamplingSpec.from_settings(settings)
            )
        set_db_state(pool, ai_player_id)
        logging.getLogger(__name__).info(
            "AI model '%s' id=%s player_id=%s",
            settings.sheepshead_model_label,
            ai_model_id,
            ai_player_id,
        )

        background = [
            spawn(lifecycle.run_idle_sweeper(), "idle-sweeper"),
            spawn(run_identity_purge(pool), "identity-purge"),
        ]
        if settings.ai_review_enabled:
            background.append(
                spawn(
                    run_review_worker(
                        pool, settings.sheepshead_model_path, ai_model_id
                    ),
                    "review-worker",
                )
            )
        try:
            yield
        finally:
            for task in background:
                task.cancel()
            await close_pool()

    app = FastAPI(title="Sheepshead Realtime API", lifespan=lifespan)
    app.state.limiter = limiter
    # slowapi narrows its handler's second parameter to RateLimitExceeded;
    # Starlette's registry declares handlers over bare Exception, and the two
    # cannot be reconciled without weakening slowapi's own signature.
    app.add_exception_handler(
        RateLimitExceeded, cast(ExceptionHandler, _rate_limit_exceeded_handler)
    )

    if settings.env == "production" and not settings.resend_api_key:
        raise RuntimeError(
            "RESEND_API_KEY must be set in production (account verification "
            "and password reset emails)"
        )

    origins = parse_cors_origins(settings.sheepshead_cors_origins)
    if settings.env == "production":
        if not origins:
            raise RuntimeError(
                "SHEEPSHEAD_CORS_ORIGINS must be set in production (comma-separated list of allowed origins)"
            )
        cors_config = {
            "allow_origins": origins,
            "allow_credentials": True,
            "allow_methods": ["*"],
            "allow_headers": ["*"],
        }
    else:
        # Starlette checks the regex first, then the explicit list, so the two
        # compose as OR: localhost always works, and `origins` is opt-in extra.
        cors_config = {
            "allow_origin_regex": DEV_CORS_ORIGIN_REGEX,
            "allow_origins": origins,
            "allow_credentials": True,
            "allow_methods": ["*"],
            "allow_headers": ["*"],
        }
    app.add_middleware(CORSMiddleware, **cors_config)

    @app.middleware("http")
    async def security_headers(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        # API responses are per-player game state; never cache them.
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    app.include_router(health_router.router)
    app.include_router(tables_router.router)
    app.include_router(games_router.router)
    app.include_router(actions_router.router)
    app.include_router(analyze_router.router)
    app.include_router(players_router.router)
    app.include_router(account_router.router)
    app.include_router(stats_router.router)
    app.include_router(review_router.router)
    app.include_router(admin_router.router)
    app.include_router(websocket_router.router)

    return app
