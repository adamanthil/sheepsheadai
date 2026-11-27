"""The shared situation predicates (sheepshead/situations.py)."""

import random

from sheepshead.game import PARTNER_BY_CALLED_ACE, TRUMP, Game, turns
from sheepshead.situations import (
    called_suit_lead_is_open,
    holds_trump_and_fail,
    is_called_suit_fail,
    is_defender_lead,
    is_leading,
    on_picking_side,
)


def test_called_suit_fail_excludes_trump_of_that_suit():
    assert is_called_suit_fail("10C", "AC") and is_called_suit_fail("AC", "AC")
    assert not is_called_suit_fail("QC", "AC")  # a queen is trump
    assert not is_called_suit_fail("JC", "AC")
    assert not is_called_suit_fail("10S", "AC")
    assert not is_called_suit_fail("AD", "AC")  # diamonds are trump


def test_predicates_agree_with_the_game_on_random_play():
    seen = {"lead": 0, "defender_lead": 0, "open": 0}
    for seed in range(120):
        rng = random.Random(seed)
        game = Game(partner_selection_mode=PARTNER_BY_CALLED_ACE, seed=seed)
        for player, valid in turns(game):
            leading = is_leading(game, player)
            assert leading == (
                game.play_started
                and all(c == "" for c in game.history[game.current_trick])
            )
            if leading:
                seen["lead"] += 1
            assert holds_trump_and_fail(player) == (
                0 < sum(c in TRUMP for c in player.hand) < len(player.hand)
            )
            if is_defender_lead(game, player):
                assert leading and not game.is_leaster and not on_picking_side(player)
                assert player.position not in (game.picker, game.partner)
                seen["defender_lead"] += 1
            if called_suit_lead_is_open(game, player):
                called = game.called_card
                assert called and not game.was_called_suit_played
                suit = [c for c in player.hand if is_called_suit_fail(c, called)]
                assert suit and len(suit) < len(player.hand)
                seen["open"] += 1
            # At most trick 2 when asked for the early leads only.
            assert not is_defender_lead(game, player, max_trick=2) or (
                game.current_trick <= 2
            )
            player.act(rng.choice(sorted(valid)))
    assert all(seen.values()), seen
