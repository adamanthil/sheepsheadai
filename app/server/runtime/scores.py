"""Score columns: whose running total each place's hands add to.

Running scores count over a block of hands played by one set of players.
A column belongs to a place, so it goes round the table with it, and
stays with it while the AI stands in for a player who dropped, timed out,
or left, so their total carries on. Only a newcomer taking the place over
starts a new block, from 0, at the deal they get it; a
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
    """Give each place its score column for the hand, opening a new block
    when someone has taken a place over. Call once the lineup is final
    for the deal. Caller holds ``table.state_lock``."""
    if _place_taken_over(table):
        _open_block(table)
    lineup = set(table.lineup.values())
    for place in table.live_places:
        if place.column is None and (place in lineup or place.owner is not None):
            _join_block(table, place)


def _place_taken_over(table: Table) -> bool:
    """Whether a player has taken over a place whose column was someone
    else's: an AI's, or a player's it was no longer held for. It counts from
    the deal they get it, even one they sit out. A new place has no column
    yet; its player joins the block (_join_block) without restarting it."""
    if not table.score_segments:
        return True
    return any(
        place.owner in table.clients
        and place.column is not None
        and place.column != _fresh_column(table, place)
        for place in table.live_places
    )


def _open_block(table: Table) -> None:
    """Start a new block of hands, every column from 0."""
    ring = table.live_places
    first = table.lineup[min(table.lineup)]
    k = ring.index(first) if first in ring else 0
    # Seat 1's place first, then on round the table.
    ordered = ring[k:] + ring[:k]
    for place in ordered:
        place.column = _fresh_column(table, place)
    dealt = [_column_entry(table, place) for place in ordered]
    previous = table.score_segments[-1]["columns"] if table.score_segments else []
    table.score_segments.append({"columns": _keep_places(previous, dealt)})
    table.running_scores = {}


def _join_block(table: Table, place: Place) -> None:
    """A place at the table for its first deal in this block, a newcomer's
    new place: its column joins the block from 0, beside everyone else's
    running totals. Its earlier hands show it wasn't there yet."""
    place.column = _fresh_column(table, place)
    columns = table.score_segments[-1]["columns"]
    if all(c["id"] != place.column for c in columns):
        columns.append(_column_entry(table, place))


def _column_entry(table: Table, place: Place) -> Dict[str, Any]:
    # A column held for a player still at the table is theirs, even while
    # the AI stands in for them.
    humans = {table.score_column_key(cid) for cid in table.clients}
    owner = place.owner if place.owner in table.clients else None
    name = table.occupant_name(owner or place.occupant_id)
    return {
        "id": place.column,
        "name": name or f"Place {place.number}",
        "ai": place.column not in humans,
    }


def _keep_places(
    previous: List[Dict[str, Any]], dealt: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """The new block's columns: each one carried over from ``previous`` at
    its old position, the rest in ``dealt``'s order (round the table from
    seat 1) in the places left. The deal moves everyone round every hand,
    so that order alone would move a returning player to another column."""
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
