"""Named situations at a play decision: who is leading, on which side, and
whether a convention has a choice to make there. Read off the game at the
decision, before the action; every instrument that counts a convention, and
the corpus's search schedule, shares these definitions.
"""

from sheepshead.game import TRUMP


def is_leading(game, player) -> bool:
    """``player`` is about to lead a trick: play is on, nothing has been
    played to the current trick, and the lead is theirs."""
    return (
        game.play_started and game.cards_played == 0 and game.leader == player.position
    )


def on_picking_side(player) -> bool:
    """The picker, a revealed partner, or the partner nobody has seen yet."""
    return player.is_picker or player.is_partner or player.is_secret_partner


def holds_trump_and_fail(player) -> bool:
    """A lead from this hand is a choice between trump and fail."""
    return any(c in TRUMP for c in player.hand) and any(
        c not in TRUMP for c in player.hand
    )


def is_called_suit_fail(card: str, called: str) -> bool:
    """``card`` is a fail card of the called card's suit."""
    return card not in TRUMP and card[-1] == called[-1]


def called_suit_lead_is_open(game, player) -> bool:
    """The called-suit convention has a choice in this hand: a card was
    called, its suit has not been played, and the hand holds both a fail
    card of that suit and something else to lead instead. Says nothing of
    whose lead it is or which side the seat is on."""
    called = game.called_card
    return (
        bool(called)
        and not game.was_called_suit_played
        and any(is_called_suit_fail(c, called) for c in player.hand)
        and any(not is_called_suit_fail(c, called) for c in player.hand)
    )


def is_defender_lead(game, player, max_trick: int | None = None) -> bool:
    """A defender leads in a picked game, at trick ``max_trick`` or earlier
    when given."""
    return (
        is_leading(game, player)
        and not game.is_leaster
        and (max_trick is None or game.current_trick <= max_trick)
        and not on_picking_side(player)
    )
