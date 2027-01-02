"""The play-decision record the blunder battery's rules read
(sheepshead/eval/blunder_battery/trick_context.py)."""

import random

from sheepshead.eval.blunder_battery.trick_context import trick_context
from sheepshead.game import (
    ACTION_LOOKUP,
    DECK,
    PARTNER_BY_CALLED_ACE,
    PARTNER_BY_JD,
    TRUMP,
    UNDER_TOKEN,
    Game,
    turns,
)
from sheepshead.tests.core.test_game_scenarios import (
    BLIND_A,
    BLIND_B,
    BLIND_K,
    HANDS_A,
    HANDS_B,
    HANDS_K,
    TRICKS_A,
    play_trick,
)
from sheepshead.tests.game_test_utils import act, make_game, run_script


def _scenario_a():
    game = make_game(HANDS_A, BLIND_A)
    run_script(game, [(1, "PICK"), (1, "CALL AC"), (1, "BURY 7C"), (1, "BURY 10D")])
    return game


def test_no_context_before_play_or_in_a_leaster():
    game = make_game(HANDS_A, BLIND_A)
    assert trick_context(game, game.players[0]) is None  # bidding
    act(game, 1, "PICK")
    assert trick_context(game, game.players[0]) is None  # partner call
    leaster = make_game(HANDS_A, BLIND_A)
    run_script(leaster, [(seat, "PASS") for seat in range(1, 6)])
    assert trick_context(leaster, leaster.players[0]) is None


def test_a_defender_void_in_the_called_suit():
    game = _scenario_a()
    lead = trick_context(game, game.players[0])
    assert lead is not None and lead.is_leading and lead.role == "picker"
    assert (lead.led, lead.led_suit, lead.winner) == ("", None, 0)
    assert "10D" not in lead.unseen_trump  # the picker buried it
    assert lead.true_partner == 2 and lead.partner == 0

    run_script(game, [(1, "PLAY 8C"), (2, "PLAY AC")])
    ctx = trick_context(game, game.players[2])
    assert ctx is not None
    assert (ctx.trick, ctx.seat, ctx.role) == (0, 3, "defender")
    assert ctx.plays == ((1, "8C"), (2, "AC"))
    assert (ctx.led_suit, ctx.winner, ctx.winning_card) == ("C", 2, "AC")
    assert ctx.seats_after == (4, 5) and ctx.points == 11
    assert ctx.partner == 2  # revealed by the ace
    assert ctx.is_void_in_led_suit
    assert set(ctx.legal) == set(HANDS_A[2])
    assert set(ctx.unseen_trump) == set(TRUMP) - {"QH", "QD", "JS", "9D"}
    assert ctx.beats_winner("9D") and not ctx.beats_winner("KS")
    assert ctx.would_win("9D") and not ctx.would_win("KS")

    run_script(game, [(3, "PLAY QD"), (4, "PLAY 9C")])
    last = trick_context(game, game.players[4])
    assert last is not None
    assert (last.winner, last.winning_card, last.seats_after) == (3, "QD", ())
    assert last.points == 14 and not last.trump_in_hand
    assert not any(last.would_win(c) for c in last.legal)


def test_the_partner_keeps_its_role_once_revealed():
    game = _scenario_a()
    hidden = trick_context(game, game.players[0])
    assert hidden is not None and hidden.partner == 0
    play_trick(game, TRICKS_A[0])  # seat 2 plays the called ace
    run_script(game, [(seat, f"PLAY {card}") for seat, card in TRICKS_A[1][:4]])
    ctx = trick_context(game, game.players[1])
    assert ctx is not None and ctx.seat == 2
    assert ctx.role == "partner" and ctx.partner == 2


def test_earlier_trump_leads_are_remembered():
    game = _scenario_a()
    for trick in TRICKS_A[:3]:
        play_trick(game, trick)
    ctx = trick_context(game, game.players[0])
    assert ctx is not None and ctx.trick == 3
    assert ctx.called_suit_played
    assert ctx.earlier_trump_leaders == (1,)  # the picker's QS at trick 2


def test_the_under_card_follows_the_called_suit_and_never_wins():
    game = make_game(HANDS_B, BLIND_B)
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
    picker = trick_context(game, game.players[0])
    assert picker is not None and "10D" not in picker.unseen_trump
    act(game, 1, f"PLAY {UNDER_TOKEN}")
    run_script(game, [(2, "PLAY AH")])
    ctx = trick_context(game, game.players[2])
    assert ctx is not None
    assert ctx.led == UNDER_TOKEN and ctx.led_suit == "H"
    assert (ctx.winner, ctx.winning_card) == (2, "AH")
    assert ctx.points == 11  # the under's points are not visible


def test_the_winner_agrees_with_the_engine_on_random_play():
    checked = 0
    for mode in (PARTNER_BY_CALLED_ACE, PARTNER_BY_JD):
        for seed in range(150):
            rng = random.Random(seed)
            game = Game(partner_selection_mode=mode, seed=seed)
            for player, valid in turns(game):
                ctx = trick_context(game, player)
                action = rng.choice(sorted(valid))
                trick = game.current_trick
                if ctx is None:
                    player.act(action)
                    continue
                assert ctx.seat == player.position
                assert len(ctx.plays) + 1 + len(ctx.seats_after) == 5
                assert (ctx.role == "picker") == player.is_picker
                if ctx.partner == ctx.seat and not player.is_picker:
                    assert ctx.role == "partner"
                card = ACTION_LOOKUP[action][5:]
                wins = ctx.would_win(card) if ctx.plays else None
                player.act(action)
                if not ctx.seats_after and wins is not None:
                    won = game.trick_winners[trick] == ctx.seat
                    assert wins == won, (mode, seed, trick, ctx)
                    checked += 1
    assert checked > 500


def test_a_called_king_takes_its_suit_the_first_time():
    game = make_game(HANDS_K, BLIND_K)
    run_script(game, [(1, "PICK"), (1, "CALL KH"), (1, "BURY AC"), (1, "BURY AS")])
    run_script(game, [(1, "PLAY 10H"), (2, "PLAY KH")])
    ctx = trick_context(game, game.players[2])
    assert ctx is not None
    assert (ctx.led_suit, ctx.winner, ctx.winning_card) == ("H", 2, "KH")
    assert not ctx.would_win("8H")


def test_the_winner_agrees_with_the_engine_after_a_king_call():
    """Random play from deals that give seat 1 every fail ace and 10, so
    that it calls a King (test_game_rules.TestKingCallGames)."""
    held = HANDS_K[0]
    rest = [c for c in DECK if c not in held]
    checked = 0
    for seed in range(150):
        rng = random.Random(seed)
        cards = rest[:]
        rng.shuffle(cards)
        game = make_game(
            [held] + [cards[6 * i : 6 * i + 6] for i in range(4)], cards[24:]
        )
        act(game, 1, "PICK")
        for player, valid in turns(game):
            ctx = trick_context(game, player)
            action = rng.choice(sorted(valid))
            trick = game.current_trick
            card = ACTION_LOOKUP[action][5:]
            wins = ctx.would_win(card) if ctx is not None and ctx.plays else None
            last = ctx is not None and not ctx.seats_after
            player.act(action)
            if last and wins is not None:
                assert wins == (game.trick_winners[trick] == player.position), seed
                checked += 1
    assert checked > 400
