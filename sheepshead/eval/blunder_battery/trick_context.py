"""What one seat faces at a play decision in a picked hand.

``trick_context`` reads the game just before the seat acts and returns a
plain record: the trick so far, who is winning it, who is still to play,
and what the seat holds and has seen. The family rules are written against
this record alone, so each is a few comparisons and can be tested on a
record built by hand.

Seats are 1-5. Tricks are numbered from 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from sheepshead.game import (
    ACTION_LOOKUP,
    CALLED_10S,
    CARD_POINTS,
    DECK,
    PARTNER_BY_JD,
    TRUMP_POWER,
    TRUMP_SET,
    UNDER_TOKEN,
    Game,
    Player,
    get_card_suit,
    get_trick_winner,
)

Role = Literal["picker", "partner", "defender"]


@dataclass(frozen=True)
class TrickContext:
    """A play decision as the acting seat sees it, plus ``true_partner``.

    ``plays`` holds the trick so far in play order. The picker's face-down
    under card appears as ``UNDER_TOKEN``: it follows the called suit, never
    wins, and shows no points. ``led_suit`` is ``"T"`` for trump or a fail
    suit letter, and ``None`` when the seat is leading; then ``winner`` is 0
    and ``winning_card`` is empty.
    """

    mode: int
    trick: int
    seat: int
    # "partner" is the seat holding the partner card, revealed or not.
    role: Role
    hand: tuple[str, ...]
    legal: tuple[str, ...]
    picker: int
    # The revealed partner's seat; 0 while hidden or when there is none.
    partner: int
    alone: bool
    called_card: str | None
    called_suit_played: bool
    leader: int
    plays: tuple[tuple[int, str], ...]
    led_suit: str | None
    winner: int
    winning_card: str
    seats_after: tuple[int, ...]
    points: int
    # Cards the seat has not seen: not played, not in its hand, and for the
    # picker not in the bury or under.
    unseen: tuple[str, ...]
    # The leader of each earlier trick that opened with trump, in order.
    earlier_trump_leaders: tuple[int, ...]
    # Hidden from the seat: who holds the partner card (0 when nobody
    # outside the picker does).
    true_partner: int
    # Hidden from the seat: the hand of each seat in ``seats_after``.
    hands_after: tuple[tuple[str, ...], ...]

    @property
    def is_leading(self) -> bool:
        return not self.plays

    @property
    def led(self) -> str:
        """The led card (``UNDER_TOKEN`` for an under lead), or empty."""
        return self.plays[0][1] if self.plays else ""

    @property
    def unseen_trump(self) -> tuple[str, ...]:
        return tuple(c for c in self.unseen if c in TRUMP_SET)

    @property
    def trump_in_hand(self) -> tuple[str, ...]:
        return tuple(c for c in self.hand if c in TRUMP_SET)

    @property
    def fail_in_hand(self) -> tuple[str, ...]:
        return tuple(c for c in self.hand if c not in TRUMP_SET)

    @property
    def is_void_in_led_suit(self) -> bool:
        """The seat holds no card of the led suit, so it need not follow."""
        return self.led_suit is not None and not any(
            get_card_suit(c) == self.led_suit for c in self.hand
        )

    def beats_winner(self, card: str) -> bool:
        """``card`` is a trump that out-ranks a winning trump, or any trump
        when a fail card is winning."""
        if card not in TRUMP_SET:
            return False
        return TRUMP_POWER[card] > TRUMP_POWER.get(self.winning_card, 0)

    def would_win(self, card: str) -> bool:
        """Playing ``card`` now would put the seat ahead in the trick."""
        cards = [*_ranked_cards(self.plays, self.led_suit or ""), card]
        taker = self.called_card if self._called_10 else None
        return get_trick_winner(cards, self.led_suit, taker) == len(cards)

    @property
    def _called_10(self) -> bool:
        return _called_10_takes_suit(
            self.called_card, self.called_suit_played, self.led_suit
        )


def trick_context(game: Game, player: Player) -> TrickContext | None:
    """The context of ``player``'s pending play, or None when the decision
    is not a card play in a picked hand (bidding, bury, or a leaster)."""
    if not game.play_started or game.is_leaster or not game.picker:
        return None
    legal = tuple(
        name[5:]
        for name in (ACTION_LOOKUP[a] for a in sorted(player.get_valid_action_ids()))
        if name.startswith("PLAY ")
    )
    if not legal:
        return None
    trick = int(game.current_trick)
    row = game.history[trick]
    order = [((game.leader - 1 + k) % 5) + 1 for k in range(5)]
    plays = tuple((s, row[s - 1]) for s in order if row[s - 1])
    seats_after = tuple(s for s in order[len(plays) + 1 :])
    called = game.called_card
    led_suit = winner = None
    if plays:
        led = plays[0][1]
        led_suit = get_card_suit(called) if led == UNDER_TOKEN else get_card_suit(led)
        called_10 = _called_10_takes_suit(called, game.was_called_suit_played, led_suit)
        ranked = _ranked_cards(plays, led_suit)
        taker = called if called_10 else None
        winner = plays[get_trick_winner(ranked, led_suit, taker) - 1]
    return TrickContext(
        mode=int(game.partner_mode_flag),
        trick=trick,
        seat=player.position,
        role=_role(player),
        hand=tuple(player.hand),
        legal=legal,
        picker=int(game.picker),
        partner=0 if game.alone_called else int(game.partner),
        alone=bool(game.alone_called),
        called_card=called,
        called_suit_played=bool(game.was_called_suit_played),
        leader=int(game.leader),
        plays=plays,
        led_suit=led_suit,
        winner=winner[0] if winner else 0,
        winning_card=winner[1] if winner else "",
        seats_after=seats_after,
        points=sum(CARD_POINTS.get(c, 0) for _, c in plays),
        unseen=_unseen(game, player),
        earlier_trump_leaders=tuple(
            game.leaders[t]
            for t in range(trick)
            if game.history[t][game.leaders[t] - 1] in TRUMP_SET
        ),
        true_partner=_true_partner(game),
        hands_after=tuple(tuple(game.players[s - 1].hand) for s in seats_after),
    )


def _role(player: Player) -> Role:
    if player.is_picker:
        return "picker"
    # is_secret_partner means "still holds the partner card": it turns off
    # once the card is played and the partner is revealed.
    if player.is_partner or player.is_secret_partner:
        return "partner"
    return "defender"


def _true_partner(game: Game) -> int:
    if game.alone_called:
        return 0
    card = "JD" if game.partner_mode_flag == PARTNER_BY_JD else game.called_card
    if game.partner and game.partner != game.picker:
        return int(game.partner)
    for p in game.players:
        if card in p.hand and p.position != game.picker:
            return p.position
    return 0


def _unseen(game: Game, player: Player) -> tuple[str, ...]:
    seen = {c for row in game.history for c in row if c} | set(player.hand)
    if player.is_picker:
        seen |= set(game.bury)
        if game.under_card:
            seen.add(game.under_card)
    return tuple(c for c in DECK if c not in seen)


def _called_10_takes_suit(
    called: str | None, called_suit_played: bool, led_suit: str | None
) -> bool:
    """The engine's rule: a called 10 takes its suit the first time the suit
    is led, unless trumped."""
    return bool(
        called
        and called in CALLED_10S
        and not called_suit_played
        and led_suit == get_card_suit(called)
    )


def _ranked_cards(plays: tuple[tuple[int, str], ...], led_suit: str) -> list[str]:
    """The trick's cards for ranking, the face-down under card replaced by
    an off-suit seven (it never wins)."""
    filler = "7S" if led_suit == "C" else "7C"
    return [filler if c == UNDER_TOKEN else c for _, c in plays]
