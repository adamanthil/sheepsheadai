"""The admin dashboard: site-wide play, for administrators.

The AI review queue's own endpoint lives with the rest of AI review, in
server.api.review.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from server.api.auth import PlayerIdentity, admin_account, current_player
from server.api.schemas import GameStatsResponse
from server.services.persistence import admin_stats
from server.services.persistence.pool import get_db_pool

router = APIRouter()


@router.get("/api/admin/game-stats", response_model=GameStatsResponse)
async def game_stats(identity: PlayerIdentity = Depends(current_player)):
    """Site-wide play over the last 24 hours, 7 days and 30 days, for
    administrators."""
    await admin_account(identity)
    return await admin_stats.game_stats(get_db_pool())
