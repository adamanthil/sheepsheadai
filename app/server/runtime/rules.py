"""House-rule readers for a table's ``rules`` dict.

Deliberately dependency-free so both the runtime and the persistence layer
can read a table's rules without either importing the other.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

ALL_PASS_LEASTERS = "leasters"
ALL_PASS_DOUBLERS = "doublers"

# Ceiling on the doublings stacked onto one hand's stake, from every source
# combined: passed-out deals today, and any later doubling rule (cracks,
# blitzes) as well. Three doublings is an 8x stake. Past the cap the event
# still happens -- a passed-out deal is still thrown in -- but the stake stays
# pinned, which keeps game.score_multiplier (a SMALLINT) from overflowing and
# stops a table from stacking its way to an absurd score on the leaderboard.
MAX_STACKED_DOUBLINGS = 3


# How many may sit at a table: five play each hand, and past five the
# dealer and those to their right sit it out (runtime.lineup).
MIN_TABLE_SIZE = 5
MAX_TABLE_SIZE = 8


def table_size(rules: Optional[Mapping[str, Any]]) -> int:
    """How many places the table may have; five unless the host chose more."""
    size = (rules or {}).get("tableSize", MIN_TABLE_SIZE)
    if not isinstance(size, int) or isinstance(size, bool):
        return MIN_TABLE_SIZE
    return min(max(size, MIN_TABLE_SIZE), MAX_TABLE_SIZE)


def all_pass_mode(rules: Optional[Mapping[str, Any]]) -> str:
    """What a table does when all five players pass.

    Anything unrecognised reads as leasters: that is the historical
    behaviour, so an old table (or a hand-written rules dict) keeps playing
    the way it always has.
    """
    mode = (rules or {}).get("allPassMode", ALL_PASS_LEASTERS)
    return ALL_PASS_DOUBLERS if mode == ALL_PASS_DOUBLERS else ALL_PASS_LEASTERS


def plays_doublers(rules: Optional[Mapping[str, Any]]) -> bool:
    return all_pass_mode(rules) == ALL_PASS_DOUBLERS
