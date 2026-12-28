"""The fail-suit renaming the symmetry tests are built on."""

from sheepshead.game import ACTION_IDS, ACTIONS, DECK, TRUMP
from sheepshead.tests.suit_renaming_helpers import (
    FAIL_SUIT_RENAMINGS,
    rename_action,
    rename_card,
)


def test_renamings_permute_the_deck_and_the_actions():
    assert len(FAIL_SUIT_RENAMINGS) == 6
    assert all(a == b for a, b in FAIL_SUIT_RENAMINGS[0].items())
    for renaming in FAIL_SUIT_RENAMINGS:
        assert {rename_card(c, renaming) for c in DECK} == set(DECK)
        assert all(rename_card(c, renaming) == c for c in TRUMP)
        ids = {rename_action(a, renaming) for a in range(1, len(ACTIONS) + 1)}
        assert ids == set(range(1, len(ACTIONS) + 1))


def test_rename_action_moves_only_fail_suits():
    swap = {"C": "S", "S": "C", "H": "H"}
    for before, after in (
        ("CALL AC UNDER", "CALL AS UNDER"),
        ("CALL 10S", "CALL 10C"),
        ("UNDER QC", "UNDER QC"),
        ("PLAY UNDER", "PLAY UNDER"),
        ("ALONE", "ALONE"),
    ):
        assert rename_action(ACTION_IDS[before], swap) == ACTION_IDS[after]
