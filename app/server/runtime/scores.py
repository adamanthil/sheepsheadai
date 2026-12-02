"""Score columns: whose running total each place's hands add to.

Running scores count over a block of hands played by one set of players.
A column belongs to a place, so it goes round the table with it, and
stays with it while the AI stands in for a player who dropped, timed out,
or left -- their place is kept, so their total carries on. Only a
newcomer dealt into a place starts a new block, from 0, at that deal; a
hand they took over mid-way stays in the block it was dealt in. Everyone
carried into the new block keeps their place in the scores table, so a
column can be read down across blocks; newcomers fill the places left.

A leaf module (it imports only the data model), so the dealing and
results code can both use it.
"""

from __future__ import annotations

from typing import Any, Dict, List

from server.runtime.models import Place, Table


def assign_score_columns(table: Table) -> None:
    """Give each place dealt in its score column for the hand, opening a
    new block when someone new is dealt in. Call once the lineup is final
    for the deal. Caller holds ``table.state_lock``."""
    if _newcomer_dealt_in(table):
        _open_block(table)
    for place in table.lineup.values():
        if place.column is None:
            place.column = place.occupant_id


def _newcomer_dealt_in(table: Table) -> bool:
    """Whether a player is dealt into a place whose column isn't theirs."""
    if not table.score_segments:
        return True
    return any(
        place.occupant_id in table.clients
        and table.score_column_key(place.occupant_id) != place.column
        for place in table.lineup.values()
    )


def _open_block(table: Table) -> None:
    """Start a new block of hands, every column from 0."""
    for place in table.places:
        place.column = _fresh_column(table, place)
    # A column held for a player still at the table is theirs, even while
    # the AI stands in for them.
    humans = {table.score_column_key(cid) for cid in table.clients}
    dealt = [
        {
            "id": place.column,
            "name": table.occupant_name(place.occupant_id) or f"Seat {seat}",
            "ai": place.column not in humans,
        }
        for seat, place in table.lineup.items()
    ]
    previous = table.score_segments[-1]["columns"] if table.score_segments else []
    table.score_segments.append({"columns": _keep_places(previous, dealt)})
    table.running_scores = {}


def _keep_places(
    previous: List[Dict[str, Any]], dealt: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """The new block's columns: each one carried over from ``previous`` at
    its old position, the rest in ``dealt``'s (seat) order in the places
    left. The deal rotates the seats every hand, so seat order alone would
    move a returning player to a different column."""
    by_id = {c["id"]: c for c in dealt}
    places: List[Dict[str, Any] | None] = [
        by_id.pop(c["id"], None) for c in previous[: len(dealt)]
    ]
    places += [None] * (len(dealt) - len(places))
    placed = {id(c) for c in places if c is not None}
    rest = iter([c for c in dealt if id(c) not in placed])
    return [c if c is not None else next(rest) for c in places]


def _fresh_column(table: Table, place: Place) -> str:
    """A place's column in a new block: its player's own, or, for an AI
    standing in for a player still at the table, that player's."""
    owner = place.owner if place.owner in table.clients else None
    return table.score_column_key(owner or place.occupant_id)
