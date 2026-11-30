"""The per-seat view built for the web client (sheepshead.views)."""

from sheepshead.game import UNDER_TOKEN, get_trick_points
from sheepshead.tests.game_test_utils import (
    act,
    make_game,
    run_script,
    sole_actor,
    valid_action_names,
)
from sheepshead.views import build_player_state

HANDS = [
    ["QC", "JC", "AD", "10D", "AC", "AS"],
    ["AH", "10H", "KH", "QS", "JS", "7C"],
    ["QH", "QD", "JH", "9H", "8H", "7H"],
    ["10C", "KC", "9C", "8C", "10S", "KS"],
    ["9S", "8S", "7S", "8D", "7D", "JD"],
]
BLIND = ["KD", "9D"]


def under_called_game():
    """P1 picks, calls AH under, tucks 10D under and buries the black aces."""
    game = make_game(HANDS, BLIND)
    run_script(
        game,
        [
            (1, "PICK"),
            (1, "CALL AH UNDER"),
            (1, "UNDER 10D"),
            (1, "BURY AC"),
            (1, "BURY AS"),
        ],
    )
    return game


def view_of(game, position):
    return build_player_state(game.players[position - 1])["view"]


class TestUnderCard:
    def test_picker_sees_the_under_while_holding_it(self):
        game = under_called_game()
        assert view_of(game, 1)["under_card"] == "10D"
        # Face down for everyone else.
        assert all(view_of(game, p)["under_card"] is None for p in range(2, 6))

    def test_under_card_clears_once_played(self):
        game = under_called_game()
        act(game, 1, f"PLAY {UNDER_TOKEN}")
        assert view_of(game, 1)["under_card"] is None

    def test_no_under_without_an_under_call(self):
        game = make_game(HANDS, BLIND)
        run_script(game, [(1, "PICK"), (1, "ALONE"), (1, "BURY AC"), (1, "BURY AS")])
        assert view_of(game, 1)["under_card"] is None


def play_trick(game):
    """Play one trick, each seat taking its first legal card."""
    trick = game.current_trick
    while game.current_trick == trick and not game.is_done():
        seat = sole_actor(game)
        act(game, seat, min(valid_action_names(game, seat)))


def leaster_game():
    game = make_game(HANDS, BLIND)
    run_script(game, [(seat, "PASS") for seat in range(1, 6)])
    assert game.is_leaster
    return game


class TestFaceDownPoints:
    """Points of cards the table cannot see stay out of the view until the
    hand is over (the client never showed them; the socket carried them)."""

    def test_leaster_first_trick_counts_only_its_cards(self):
        game = leaster_game()
        play_trick(game)
        shown = get_trick_points(game.history[0])
        assert game.trick_points[0] == shown + get_trick_points(BLIND)
        for seat in range(1, 6):
            view = view_of(game, seat)
            assert view["trick_points"][0] == shown
            assert view["last_trick_points"] == shown

    def test_played_under_adds_nothing_until_the_hand_ends(self):
        game = under_called_game()
        while not any(UNDER_TOKEN in trick for trick in game.history):
            seat = sole_actor(game)
            names = valid_action_names(game, seat)
            under = f"PLAY {UNDER_TOKEN}"
            act(game, seat, under if under in names else min(names))
        index = next(i for i, t in enumerate(game.history) if UNDER_TOKEN in t)
        while game.current_trick == index:
            seat = sole_actor(game)
            act(game, seat, min(valid_action_names(game, seat)))
        shown = get_trick_points(game.history[index])
        assert game.trick_points[index] == shown + 10  # the 10D under
        assert view_of(game, 2)["trick_points"][index] == shown

    def test_finished_hand_shows_the_engines_totals(self):
        game = leaster_game()
        while not game.is_done():
            play_trick(game)
        assert view_of(game, 1)["trick_points"] == game.trick_points


class TestLeasterBlindReveal:
    def test_result_turns_the_blind_over(self):
        game = leaster_game()
        play_trick(game)
        assert view_of(game, 1)["final"] is None
        while not game.is_done():
            play_trick(game)
        for seat in range(1, 6):
            final = view_of(game, seat)["final"]
            assert sorted(final["blind"]) == sorted(BLIND)
            assert final["blind_winner"] == game.trick_winners[0]

    def test_a_picked_hand_reveals_no_blind(self):
        game = under_called_game()
        while not game.is_done():
            play_trick(game)
        assert "blind" not in view_of(game, 1)["final"]
