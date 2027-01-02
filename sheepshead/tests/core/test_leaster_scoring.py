#!/usr/bin/env python3
"""Leaster scoring invariants.

Regression for a tie-break bug found during the July 2026 run review
(League_Run_Review_202607.md follow-up): ``Game.get_leaster_winner`` drew a
fresh ``rng.choice`` on every call for tied leasters, so each seat's
``get_score()`` could crown a different winner — hands scored two +4s (or
none) and stopped summing to zero, quietly contaminating every score-based
measurement (rigorous_eval, paired gates, terminal rewards) on ~tied
leasters. The winner was then drawn once and cached; since November 2026
there is no draw: a tie goes to the tied seat that took a trick first.
"""

from sheepshead.game import ACTION_IDS, Game, turns

# Seeds whose forced-pass games (everyone passes, then plays the lowest legal
# action id) end in a leaster with MULTIPLE tied minimum-point qualifiers.
TIE_SEEDS = [53, 66, 137, 166, 192]


def _play_forced_pass_game(seed: int) -> Game:
    game = Game(partner_selection_mode=1, seed=seed)
    for player, valid in turns(game):
        a = ACTION_IDS["PASS"] if ACTION_IDS["PASS"] in valid else sorted(valid)[0]
        player.act(a)
    return game


class TestLeasterTieScoring:
    def test_tied_leaster_has_one_stable_winner_and_zero_sum(self):
        for seed in TIE_SEEDS:
            game = _play_forced_pass_game(seed)
            assert game.is_leaster

            # The winner must be stable across calls (each seat's get_score,
            # __str__, and any re-query must agree).
            winner = game.get_leaster_winner()
            for _ in range(25):
                assert game.get_leaster_winner() == winner

            scores = [p.get_score() for p in game.players]
            assert sum(scores) == 0, f"seed {seed}: {scores}"
            assert sorted(scores) == [-1, -1, -1, -1, 4]
            assert scores.index(4) + 1 == winner

    def test_tie_goes_to_the_seat_that_took_a_trick_first(self):
        for seed in TIE_SEEDS:
            game = _play_forced_pass_game(seed)
            takers = {seat for seat in game.trick_winners}
            fewest = min(game.points_taken[seat - 1] for seat in takers)
            tied = [s for s in takers if game.points_taken[s - 1] == fewest]
            assert len(tied) > 1, f"seed {seed} no longer ties"
            first_trick = {s: game.trick_winners.index(s) for s in tied}
            assert game.get_leaster_winner() == min(tied, key=first_trick.__getitem__)

    def test_earliest_trick_among_the_tied_need_not_be_the_first(self):
        # Seat 5 takes the first trick and most of the points. Seats 2 and
        # 4 tie below it: whichever of the two took its trick earlier wins.
        game = _play_forced_pass_game(TIE_SEEDS[0])
        game.points_taken = [0, 11, 0, 11, 98]
        game._leaster_winner = None
        game.trick_winners = [5, 2, 5, 4, 5, 5]
        assert game.get_leaster_winner() == 2
        game._leaster_winner = None
        game.trick_winners = [5, 4, 5, 2, 5, 5]
        assert game.get_leaster_winner() == 4

    def test_a_tied_seat_that_took_the_first_trick_wins(self):
        game = _play_forced_pass_game(TIE_SEEDS[0])
        game.points_taken = [0, 11, 0, 11, 98]
        game._leaster_winner = None
        game.trick_winners = [4, 5, 5, 2, 5, 5]
        assert game.get_leaster_winner() == 4

    def test_a_seat_without_a_trick_cannot_win(self):
        game = _play_forced_pass_game(TIE_SEEDS[0])
        game._leaster_winner = None
        game.trick_winners = [2, 5, 5, 4, 5, 5]
        game.points_taken = [0, 30, 0, 12, 78]  # seats 1 and 3 took nothing
        assert game.get_leaster_winner() == 4

    def test_untied_leasters_also_zero_sum(self):
        # A broad sweep: every forced-pass leaster must produce exactly one
        # winner and zero-sum scores, tie or not.
        for seed in range(60):
            game = _play_forced_pass_game(seed)
            scores = [p.get_score() for p in game.players]
            assert sum(scores) == 0, f"seed {seed}: {scores}"
            assert sorted(scores) == [-1, -1, -1, -1, 4]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
