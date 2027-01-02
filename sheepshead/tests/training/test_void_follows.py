"""void_follow_class on positions built from the hand-scored scenarios. It
was checked against the audit's classifier (runs/label_audit_202612/
label_audit.py) on 48,000 of C1's play rows: identical in every class."""

from sheepshead.game import PARTNER_BY_JD
from sheepshead.tests.core.test_game_scenarios import (
    BLIND_A,
    BLIND_K,
    HANDS_A,
    HANDS_K,
)
from sheepshead.tests.game_test_utils import make_game, run_script
from sheepshead.training.void_follows import void_follow_class


def _row(game, seat):
    player = game.players[seat - 1]
    return {
        "state": player.get_state_dict(),
        "oracle_state": player.get_oracle_state_dict(),
    }


def _scenario_a():
    game = make_game(HANDS_A, BLIND_A)
    run_script(game, [(1, "PICK"), (1, "CALL AC"), (1, "BURY 7C"), (1, "BURY 10D")])
    return game


def test_the_called_suits_first_lead_with_a_defender_behind():
    game = _scenario_a()
    run_script(game, [(1, "PLAY 8C"), (2, "PLAY AC")])
    # Seat 3 is void in clubs and holds trump and fail; 4 and 5 defend after it.
    assert void_follow_class(_row(game, 3)) == "called_trick/defender_behind"


def test_the_called_king_is_the_called_trick_too():
    game = make_game(HANDS_K, BLIND_K)
    run_script(game, [(1, "PICK"), (1, "CALL KH"), (1, "BURY AC"), (1, "BURY AS")])
    run_script(game, [(1, "PLAY 10H"), (2, "PLAY KH"), (3, "PLAY 8H"), (4, "PLAY 7H")])
    assert void_follow_class(_row(game, 5)) == "called_trick/last_defender"


def test_rows_that_are_not_such_void_follows():
    game = _scenario_a()
    assert void_follow_class(_row(game, 1)) is None  # nothing led yet
    run_script(game, [(1, "PLAY 8C"), (2, "PLAY AC"), (3, "PLAY QD"), (4, "PLAY 9C")])
    assert void_follow_class(_row(game, 5)) is None  # seat 5 holds no trump
    jd = make_game(HANDS_A, BLIND_A, partner_selection_mode=PARTNER_BY_JD)
    run_script(jd, [(1, "PICK"), (1, "JD PARTNER"), (1, "BURY 7C"), (1, "BURY 10D")])
    run_script(jd, [(1, "PLAY 8C"), (2, "PLAY AC")])
    assert void_follow_class(_row(jd, 3)) is None  # JD mode
