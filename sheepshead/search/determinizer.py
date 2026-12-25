"""Deals the cards one seat cannot see, as the search's hidden worlds.

A deal is consistent with everything the observer knows: its own cards, how
many cards each seat holds, and what the plays so far give away. Replaying the
hand's public record in it is legal at every step (``test_determinizer``).

Deals are not drawn equally often: a seat that has shown a void leaves more
of the other cards to the seats after it, and the called card goes to any
seat that may hold it with the same chance however much room each has. Each
deal therefore carries ``log_q``, the log of the probability of the draws
that dealt it. A world weighted by ``exp(-log_q)`` counts as if every deal
consistent with the record were equally likely (``world_pool``).

Determinization for imperfect-information search: Cowling, Powley & Whitehouse,
"Information Set Monte Carlo Tree Search," IEEE TCIAIG 4(2), 2012.
"""

from __future__ import annotations

import math
from itertools import permutations
from typing import TypedDict

from sheepshead.game import (
    DECK,
    PARTNER_BY_CALLED_ACE,
    UNDER_TOKEN,
    Game,
    cards_a_call_proves_held,
    filter_by_suit,
    get_callable_cards,
    get_card_suit,
    get_playable_called_picker_cards,
)


class Deal(TypedDict):
    """One deal of the hidden cards. A fresh ``Game`` dealt this way can replay
    the whole recorded hand up to the observer's decision."""

    initial_hands: dict[int, list[str]]  # the six dealt cards of each seat
    blind: list[str]
    bury: list[str]  # the picker's; empty without one
    under_card: str | None
    # The log-probability of the draws that dealt it, leaving out factors
    # that are the same for every deal of the decision.
    log_q: float


class NoConsistentDeal(Exception):
    """No deal fitted the record within the allowed tries."""


class Determinizer:
    """Deals for ``observer``'s decision in ``game``, the action not yet taken.

    What the plays give away is worked out once, here:

    * a seat that did not follow a suit holds none of it;
    * the called card's holder must play it when its suit is led, and may lead
      no other card of that suit;
    * the picker may not throw off its last card of the called suit before
      that suit is led;
    * a 10 or King call proves the picker held every fail ace (and, for a
      King, every fail 10)."""

    def __init__(self, game: Game, observer: int, max_tries: int = 2000):
        self._game = game
        self._observer = observer
        self._max_tries = max_tries
        self._played_by = self._cards_played_by_seat()
        self.voids = self._play_revealed_voids()
        self.lacks_called_card = self._seats_without_called_card()
        self.picker_kept_called_suit = self._picker_kept_called_suit()
        self._seats = [seat for seat in range(1, 6) if seat != observer]
        self._counts = {seat: len(game.players[seat - 1].hand) for seat in self._seats}
        self._observer_hand = list(game.players[observer - 1].initial_hand)
        self._unseen = [card for card in DECK if card not in self._known_cards()]
        # The called card, while the observer cannot tell who holds it.
        self._hidden_called_card = (
            game.called_card
            if game.partner_mode_flag == PARTNER_BY_CALLED_ACE
            and game.called_card
            and not game.alone_called
            and not game.partner
            and game.called_card in self._unseen
            else None
        )
        # The unseen cards the call proves were among the picker's eight.
        self._picker_proven = (
            [
                card
                for card in cards_a_call_proves_held(game.called_card)
                if card in self._unseen
            ]
            if game.partner_mode_flag == PARTNER_BY_CALLED_ACE
            and game.picker
            and game.picker != observer
            else []
        )

    def deal(self, rng) -> Deal:
        """One deal. Raises ``NoConsistentDeal`` if every try fails."""
        game = self._game
        if not game.is_leaster and not game.picker:
            return self._prepick_deal(rng)
        attempt = self._leaster_attempt if game.is_leaster else self._picked_attempt
        for _ in range(self._max_tries):
            deal = attempt(rng)
            if deal is not None:
                return deal
        raise NoConsistentDeal(f"no deal fitted the record in {self._max_tries} tries")

    def discard_options(self, eight: list[str]) -> list[tuple[str, ...]]:
        """Every ordered discard the picker could have made from these eight
        cards (the under first, if one was called, then the two buried), given
        the plays since: it kept each card it has played, nothing in a suit it
        has shown void, and a card of the called suit if it had to."""
        game = self._game
        played = set(self._played_by[game.picker])
        void_suits = self.voids[game.picker]
        free = [card for card in eight if card not in played]
        gone = {card for card in free if get_card_suit(card) in void_suits}
        called_suit = (
            set(filter_by_suit(free, game.called_suit))
            if self.picker_kept_called_suit
            else None
        )
        options = []
        for discards in permutations(free, 3 if game.is_called_under else 2):
            under = discards[0] if game.is_called_under else None
            if called_suit is not None and called_suit.issubset(discards):
                continue
            if gone.issubset(discards) and self._discards_legal(
                eight, under, discards[-2:]
            ):
                options.append(discards)
        return options

    # ------------------------------------------------------------------
    # What the plays give away
    # ------------------------------------------------------------------
    def _led_suit(self, trick: int) -> str | None:
        """The suit led to ``trick``, or None if nothing has been led to it. A
        led under stands for the called suit."""
        game = self._game
        leader = game.leaders[trick]
        card = game.history[trick][leader - 1] if leader else None
        if not card:
            return None
        return game.called_suit if card == UNDER_TOKEN else get_card_suit(card)

    def _cards_played_by_seat(self) -> dict[int, list[str]]:
        """The real cards each seat has played. An under is face down."""
        played_by: dict[int, list[str]] = {seat: [] for seat in range(1, 6)}
        for trick in self._game.history:
            for seat, card in enumerate(trick, start=1):
                if card and card != UNDER_TOKEN:
                    played_by[seat].append(card)
        return played_by

    def _play_revealed_voids(self) -> dict[int, set[str]]:
        """The suits each seat did not follow. Trump is a suit of its own."""
        voids: dict[int, set[str]] = {seat: set() for seat in range(1, 6)}
        for trick, cards in enumerate(self._game.history):
            led_suit = self._led_suit(trick)
            if not led_suit:
                continue
            for seat, card in enumerate(cards, start=1):
                if not card or card == UNDER_TOKEN:
                    continue
                if (
                    seat != self._game.leaders[trick]
                    and get_card_suit(card) != led_suit
                ):
                    voids[seat].add(led_suit)
        return voids

    def _seats_without_called_card(self) -> set[int]:
        game = self._game
        return {
            seat
            for trick, cards in enumerate(game.history)
            if game.called_suit and self._led_suit(trick) == game.called_suit
            for seat, card in enumerate(cards, start=1)
            if card and card != game.called_card
        }

    def _picker_kept_called_suit(self) -> bool:
        """Whether the picker must still hold a card of the called suit. The
        last trick is exempt from the rule that it keeps one."""
        game = self._game
        kept = False
        for trick, cards in enumerate(game.history):
            card = cards[game.picker - 1]
            if not game.called_suit or not card:
                break
            if trick == 5 or self._led_suit(trick) == game.called_suit:
                return False
            if card != UNDER_TOKEN and get_card_suit(card) == game.called_suit:
                kept = True
        return kept

    # ------------------------------------------------------------------
    # Dealing
    # ------------------------------------------------------------------
    def _known_cards(self) -> set[str]:
        game = self._game
        known = set(self._observer_hand)
        if game.is_leaster or game.picker:
            known |= {card for cards in self._played_by.values() for card in cards}
        if game.picker and game.picker == self._observer and not game.is_leaster:
            known |= set(game.blind) | set(game.bury)
            if game.is_called_under and game.under_card is not None:
                known.add(game.under_card)
        return known

    @staticmethod
    def _draw(rng, pool, need, void_suits):
        """``need`` cards of ``pool`` whose suit is not in ``void_suits``, every
        such set equally likely. Returns (drawn, the rest of the pool, the log
        of the number of such sets), or None if too few cards are eligible."""
        eligible = [card for card in pool if get_card_suit(card) not in void_suits]
        if len(eligible) < need:
            return None
        drawn = rng.sample(eligible, need)
        rest = [card for card in pool if card not in drawn]
        return drawn, rest, math.log(math.comb(len(eligible), need))

    def _prepick_deal(self, rng) -> Deal:
        """Nobody has picked: nothing has been played or called, so every
        split of the unseen cards is possible, and equally likely."""
        unseen = self._unseen[:]
        rng.shuffle(unseen)
        initial_hands = {self._observer: self._observer_hand[:]}
        start = 0
        for seat in self._seats:
            end = start + self._counts[seat]
            initial_hands[seat] = unseen[start:end]
            start = end
        return Deal(
            initial_hands=initial_hands,
            blind=unseen[start : start + 2],
            bury=[],
            under_card=None,
            log_q=0.0,
        )

    def _leaster_attempt(self, rng) -> Deal | None:
        """Everyone passed: no picker, call or bury. The blind sits face down."""
        pool = self._unseen[:]
        log_q = 0.0
        dealt = {}
        for seat in self._seats:
            draw = self._draw(rng, pool, self._counts[seat], self.voids[seat])
            if draw is None:
                return None
            dealt[seat], pool, log_sets = draw
            log_q -= log_sets
        if len(pool) != 2:
            return None
        rng.shuffle(pool)
        initial_hands = {
            seat: self._played_by[seat] + cards for seat, cards in dealt.items()
        }
        initial_hands[self._observer] = self._observer_hand[:]
        return Deal(
            initial_hands=initial_hands,
            blind=pool,
            bury=[],
            under_card=None,
            log_q=log_q,
        )

    def _picked_attempt(self, rng) -> Deal | None:
        """The hidden hands drawn seat by seat, what is left being the
        picker's discards. None if it breaks a constraint."""
        game, picker = self._game, self._game.picker
        called = self._hidden_called_card
        pool = self._unseen[:]
        log_q = 0.0

        # Place the hidden called card with one eligible secret partner. Every
        # deal pays the same 1 / len(candidates), left out of log_q.
        forced = {}
        if called is not None:
            candidates = [
                seat
                for seat in self._seats
                if seat != picker
                and self._counts[seat] >= 1
                and game.called_suit not in self.voids[seat]
                and seat not in self.lacks_called_card
            ]
            if not candidates:
                return None
            forced[rng.choice(candidates)] = called
            pool.remove(called)

        # Cards the call proves the picker held sit out the other seats'
        # draws, then join the picker's: its hand or its discards. Waiting
        # for rejection to put them there fails nearly every try after a
        # King call (all six aces and 10s).
        proven = self._picker_proven
        seats = self._seats
        if proven:
            pool = [card for card in pool if card not in proven]
            seats = [seat for seat in seats if seat != picker] + [picker]

        # Deal each hidden seat its current hand, respecting voids.
        dealt = {}
        for seat in seats:
            if proven and seat == picker:
                pool = pool + proven
            seeded = [forced[seat]] if seat in forced else []
            draw = self._draw(
                rng, pool, self._counts[seat] - len(seeded), self.voids[seat]
            )
            if draw is None:
                return None
            drawn, pool, log_sets = draw
            log_q -= log_sets
            dealt[seat] = seeded + drawn
        rng.shuffle(pool)

        initial_hands = {
            seat: self._played_by[seat] + cards for seat, cards in dealt.items()
        }
        initial_hands[self._observer] = self._observer_hand[:]
        under_card = game.under_card if game.is_called_under else None
        if picker == self._observer:
            if pool:
                return None
            return Deal(
                initial_hands=initial_hands,
                blind=list(game.blind),
                bury=list(game.bury),
                under_card=under_card,
                log_q=log_q,
            )

        # What is left is the picker's discards.
        n_under = 1 if under_card is not None else 0
        if len(pool) != 2 + n_under:
            return None
        under = pool[0] if n_under else None
        bury = pool[n_under:]
        eight = initial_hands[picker] + bury + pool[:n_under]
        if called is not None and called in eight:
            return None
        if self.picker_kept_called_suit and not filter_by_suit(
            dealt[picker], game.called_suit
        ):
            return None
        if not self._call_legal(eight) or not self._discards_legal(eight, under, bury):
            return None
        blind = rng.sample(eight, 2)
        initial_hands[picker] = [card for card in eight if card not in blind]
        return Deal(
            initial_hands=initial_hands,
            blind=blind,
            bury=bury,
            under_card=under,
            log_q=log_q,
        )

    def _call_legal(self, eight) -> bool:
        """Whether the picker could have made its call from these eight cards.
        The call is replayed even once the partner is known."""
        game = self._game
        if (
            game.partner_mode_flag != PARTNER_BY_CALLED_ACE
            or not game.called_card
            or game.alone_called
        ):
            return True
        call = f"{game.called_card} UNDER" if game.is_called_under else game.called_card
        return call in get_callable_cards(eight)

    def _discards_legal(self, eight, under_card, bury) -> bool:
        """Whether the picker could have set aside this under and bury. Any
        card may be the under. It never buries its last called-suit card."""
        called_card = self._game.called_card
        if not called_card:
            return True
        hand = list(eight)
        if under_card is not None:
            if under_card not in hand:
                return False
            hand.remove(under_card)
        for card in bury:
            if card not in get_playable_called_picker_cards(hand, called_card):
                return False
            hand.remove(card)
        return True
