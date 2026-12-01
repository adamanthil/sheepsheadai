"""What the hand page is served around a stored review."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from uuid import uuid4

from server.services.hand_review import HandRecord
from server.services.persistence.hand_records import StoredHand
from server.services.review_view import actual_finish, partner_card
from sheepshead.game import PARTNER_BY_CALLED_ACE, PARTNER_BY_JD

CALLED = HandRecord(
    partner_mode=PARTNER_BY_CALLED_ACE,
    double_on_the_bump=False,
    doublers=False,
    hands={},
    blind=[],
    picker=2,
    alone=False,
    called_card="AH",
    under_card=None,
    bury=[],
    tricks=[],
)


def test_the_partner_is_shown_by_the_called_ace_or_the_jack_of_diamonds():
    assert partner_card(CALLED) == "AH"
    jack = replace(CALLED, partner_mode=PARTNER_BY_JD, called_card=None)
    assert partner_card(jack) == "JD"


def test_no_card_shows_a_partner_where_there_is_none():
    assert partner_card(replace(CALLED, alone=True, called_card=None)) is None
    assert partner_card(replace(CALLED, picker=None, called_card=None)) is None


def stored(record: HandRecord, winners: list) -> StoredHand:
    return StoredHand(
        game_id=uuid4(),
        time_closed=datetime.now(timezone.utc),
        table="t",
        record=record,
        humans={},
        scores={},
        substituted_plays=set(),
        substituted_pick=set(),
        unflagged_ai=set(),
        trick_winners=winners,
    )


def test_what_happened_is_the_recorded_trick_with_its_winner():
    trick = [(3, "7C"), (4, "QS"), (5, "KC"), (1, "AC"), (2, "10C")]
    hand = stored(replace(CALLED, under_card="AC", tricks=[trick]), [4])

    finish = actual_finish(hand, 0)

    # The picker's under shows as the under, as it did on the table.
    assert finish == {
        "plays": [(3, "7C"), (4, "QS"), (5, "KC"), (1, "UNDER"), (2, "10C")],
        "winner": 4,
    }


def test_a_trick_not_played_out_has_no_finish():
    partial = [(3, "7C"), (4, "QS")]
    assert actual_finish(stored(replace(CALLED, tricks=[partial]), [None]), 0) is None
    assert actual_finish(stored(CALLED, []), 0) is None
