"""Score blocks: running totals restart only when someone new is dealt in."""

from __future__ import annotations

from server.runtime.dealing import new_game_for_table
from server.runtime.models import OwnerState, Table
from server.runtime.places import come_back, forget, step_away
from server.runtime.scores import assign_score_columns, rotate_score_columns
from server.runtime.seats import GAME_SEATS, seat_after
from server.runtime.views import record_hand_result
from server.tests.table_setup import ai_table, sit
from sheepshead.game import turns


def _table() -> Table:
    """ "ann" (player p-ann) in seat 2, the AI in the rest, first hand dealt."""
    table = ai_table("t", "scores", ai_name="AI {seat}")
    sit(table, 2, "ann", display_name="Ann", player_id="p-ann")
    _deal(table)
    return table


def _deal(table: Table) -> None:
    table.game = new_game_for_table(table)
    table.results_counted = False
    assign_score_columns(table)


def _play_hand(table: Table) -> None:
    game = table.game
    assert game is not None
    for player, valid in turns(game):
        assert player.act(min(valid))
    record_hand_result(table)


def _next_deal(table: Table) -> None:
    old = dict(table.lineup)
    table.lineup = {i: old[seat_after(i)] for i in GAME_SEATS}
    rotate_score_columns(table)
    _deal(table)


def test_the_first_deal_opens_a_block_named_for_who_sits_down():
    table = _table()

    assert table.score_segments == [
        {
            "columns": [
                {"id": "ai1", "name": "AI 1", "ai": True},
                {"id": "p-ann", "name": "Ann", "ai": False},
                {"id": "ai3", "name": "AI 3", "ai": True},
                {"id": "ai4", "name": "AI 4", "ai": True},
                {"id": "ai5", "name": "AI 5", "ai": True},
            ]
        }
    ]


def test_columns_follow_their_players_round_the_table():
    table = _table()
    _play_hand(table)
    _next_deal(table)
    _play_hand(table)

    first, second = table.results_history
    assert second["segment"] == 0
    assert first["bySeat"][2]["column"] == second["bySeat"][1]["column"] == "p-ann"
    assert table.to_public_dict()["runningBySeat"][1] == (
        first["bySeat"][2]["score"] + second["bySeat"][1]["score"]
    )


def test_the_ai_standing_in_for_a_player_who_left_keeps_their_total():
    table = _table()
    _play_hand(table)
    forget(table, "ann")
    del table.clients["ann"]
    _next_deal(table)
    _play_hand(table)

    assert len(table.score_segments) == 1
    assert table.results_history[-1]["bySeat"][1]["column"] == "p-ann"


def test_a_player_back_from_a_drop_keeps_their_block():
    table = _table()
    _play_hand(table)
    # Their socket dropped and the AI they took over from stands in.
    step_away(table, "ann", OwnerState.DROPPED)
    _next_deal(table)
    _play_hand(table)
    assert come_back(table, "ann") == 1
    _next_deal(table)

    assert len(table.score_segments) == 1
    assert table.seat_columns[5] == "p-ann"


def test_a_newcomer_dealt_in_opens_a_new_block_from_zero():
    table = _table()
    _play_hand(table)
    sit(table, 4, "bob", display_name="Bob", player_id="p-bob")
    # Seated between hands: Bob shows 0, not AI 4's total.
    assert table.to_public_dict()["runningBySeat"][4] == 0
    _next_deal(table)

    assert len(table.score_segments) == 2
    # Everyone carried over keeps their column; Bob takes AI 4's.
    assert [c["name"] for c in table.score_segments[1]["columns"]] == [
        "AI 1",
        "Ann",
        "AI 3",
        "Bob",
        "AI 5",
    ]
    assert table.to_public_dict()["runningBySeat"] == {i: 0 for i in GAME_SEATS}
    _play_hand(table)
    assert table.results_history[-1]["segment"] == 1


def test_players_keep_their_columns_across_blocks():
    table = _table()
    sit(table, 4, "bob", display_name="Bob", player_id="p-bob")
    _play_hand(table)
    _next_deal(table)  # Bob's first deal: block 2
    for _ in range(2):  # The seats rotate on under them.
        _play_hand(table)
        _next_deal(table)
    assert table.seats[3] == "ai1"  # Moved round from seat 1.
    sit(table, 3, "cat", display_name="Cat", player_id="p-cat")
    _play_hand(table)
    _next_deal(table)  # Cat's first deal: block 3

    names = [[c["name"] for c in s["columns"]] for s in table.score_segments]
    assert names == [
        ["AI 1", "Ann", "AI 3", "AI 4", "AI 5"],
        ["AI 1", "Ann", "AI 3", "Bob", "AI 5"],
        ["Cat", "Ann", "AI 3", "Bob", "AI 5"],
    ]


def test_a_hand_taken_over_mid_way_stays_in_the_block_it_was_dealt_in():
    table = _table()
    sit(table, 4, "bob", display_name="Bob", player_id="p-bob")  # Take seat now
    _play_hand(table)

    entry = table.results_history[-1]
    assert entry["segment"] == 0
    assert entry["bySeat"][4] | {"score": 0} == {
        "name": "Bob",
        "id": "bob",
        "column": "ai4",
        "score": 0,
    }
