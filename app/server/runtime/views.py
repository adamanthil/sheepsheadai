"""Serialization of live game state into client-facing payloads."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

from server.runtime.models import Table
from server.runtime.scores import assign_score_columns
from server.runtime.seats import GAME_SEATS
from sheepshead.game import ACTION_IDS, Game
from sheepshead.views import build_player_state

ACTION_SIZE = len(ACTION_IDS)


def try_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except ValueError, TypeError:
        return default


def json_default(obj: Any):
    """JSON serializer for numpy types used in observation dicts."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


# View fields everyone at the table sees: bids, played cards, a revealed
# partner, and the result. An allowlist rather than a denylist so a private
# field added to the per-seat view never leaks to spectators by default.
_PUBLIC_VIEW_KEYS = (
    "picker",
    "partner",
    "alone",
    "called_card",
    "called_card_display",
    "called_under",
    "is_leaster",
    "current_trick_index",
    "current_trick",
    "last_trick_index",
    "last_trick",
    "last_trick_winner",
    "last_trick_points",
    "was_trick_just_completed",
    "leaders",
    "trick_points",
    "trick_winners",
    "history",
    "is_done",
    "final",
)


def build_spectator_state(game: Game, score_multiplier: int = 1) -> Dict[str, Any]:
    """The state payload for an unseated client: public fields only, with
    the private card lists present but empty so it shares the seat shape."""
    view = build_player_state(game.players[0], score_multiplier)["view"]
    public: Dict[str, Any] = {k: view[k] for k in _PUBLIC_VIEW_KEYS}
    public.update(hand=[], blind=[], bury=[])
    return {
        "state": {"play_started": int(bool(game.play_started))},
        "view": public,
    }


def get_valid_action_ids_for_seat(table: Table, seat: int) -> List[int]:
    if not table.game:
        return []
    player = table.game.players[seat - 1]
    return sorted(list(player.get_valid_action_ids()))


def get_actor_seat(table: Table) -> Optional[int]:
    if not table.game:
        return None
    for seat in GAME_SEATS:
        if get_valid_action_ids_for_seat(table, seat):
            return seat
    return None


def record_hand_result(table: Table) -> None:
    """Tally per-seat scores into running totals and append a results-history entry.

    Each seat's score adds to its score column (runtime.scores), and the
    entry names the block of hands it belongs to.

    Scores are scaled by the table's doublers stake, so a hand reached after
    two passed-out deals counts four times.

    Idempotent: a second call for the same hand is a no-op because
    ``results_counted`` is flipped on first call. Reset by ``start_game`` /
    ``next_hand``.
    """
    if not table.game or table.results_counted:
        return

    # A hand dealt outside deal_flow._deal (tests, mostly) has no columns yet.
    if any(place.column is None for place in table.lineup.values()):
        assign_score_columns(table)
    multiplier = int(table.score_multiplier)
    for i in GAME_SEATS:
        column = table.lineup[i].column or ""
        pscore = int(table.game.players[i - 1].get_score()) * multiplier
        table.running_scores[column] = table.running_scores.get(column, 0) + pscore
    table.results_counted = True
    table.hand_finished_at = time.monotonic()
    table.idle_warning_sent = False

    try:
        entry: Dict[str, Any] = {
            "hand": len(table.results_history) + 1,
            "timestamp": time.time(),
            "multiplier": multiplier,
            "segment": len(table.score_segments) - 1,
            "bySeat": {},
            "sum": 0,
        }
        game = table.game
        # Who picked, so the scores card can mark the hands they were set.
        entry["picker"] = (
            None if game.is_leaster or not game.picker else table.seats[game.picker]
        )
        for i in GAME_SEATS:
            score = int(table.game.players[i - 1].get_score()) * multiplier
            entry["bySeat"][i] = {
                "name": table.occupant_name(table.seats[i]),
                "id": table.seats[i],
                "column": table.lineup[i].column,
                "score": score,
            }
            entry["sum"] += score
        dealt = set(table.lineup.values())
        # Who dealt, who sat the hand out, and whose seat the AI played for
        # them: the scores mark those hands.
        entry["dealer"] = table.dealer.column if table.dealer else None
        entry["out"] = [
            p.column for p in table.live_places if p not in dealt and p.column
        ]
        entry["standIns"] = [
            p.column for p in dealt if p.owner is not None and p.ai_plays
        ]
        table.results_history.append(entry)
    except Exception:
        logging.exception("failed to record results history for table %s", table.id)
