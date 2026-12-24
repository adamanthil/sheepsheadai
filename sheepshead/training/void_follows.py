"""The class of a stored corpus row where a defender, void in the led fail
suit, holds both trump and fail (Blunder_Battery_202612 sections 12.11 and
12.20), read off the row's observation and oracle state. The policy
iteration's update reads use it to report the called trick on its own;
nothing trains on it.

Classes, in called-ace hands not played alone:

  called_trick/defender_behind  the called suit's first lead, untrumped, a
                                defender still to play after this one
  called_trick/last_defender    the same, this defender playing last
  other/<holder>/untrumped      another fail lead, untrumped
  other/<holder>/trumped_can_win   trumped; the defender's best trump wins
  other/<holder>/trumped_cannot    trumped; it does not

where holder is ``teammate`` (another defender holds the trick) or
``picker_side``. Seats are relative to the acting one, which is 1.
"""

from __future__ import annotations

from sheepshead.game import (
    DECK,
    PARTNER_BY_CALLED_ACE,
    TRUMP_POWER,
    TRUMP_SET,
    UNDER_CARD_ID,
    called_card_takes_suit,
    get_card_suit,
    get_trick_winner,
)

CALLED_TRICK = "called_trick"
_CARD = {i + 1: card for i, card in enumerate(DECK)}


def void_follow_class(event: dict) -> str | None:
    """The row's class, or None when it is not such a void follow. A row
    without an oracle state (a corpus collected without one) has no class:
    who holds the called card is hidden in the observation."""
    s, oracle = event["state"], event.get("oracle_state")
    if oracle is None:
        return None
    if (
        int(s["partner_mode"]) != PARTNER_BY_CALLED_ACE
        or int(s["is_leaster"])
        or int(s["alone_called"])
        or not int(s["play_started"])
    ):
        return None
    picker = int(s["picker_rel"])
    # The secret partner reads 0 once the called card is played.
    partner = int(s["partner_rel"]) or int(oracle["secret_partner_rel"])
    if picker == 1 or partner in (0, 1):
        return None
    trick = [int(x) for x in s["trick_card_ids"]]
    leader = int(s["leader_rel"])
    if leader == 1 or trick[leader - 1] in (0, UNDER_CARD_ID):
        return None
    lead = _CARD[trick[leader - 1]]
    if lead in TRUMP_SET:
        return None
    suit = get_card_suit(lead)
    hand = [_CARD[int(c)] for c in s["hand_ids"] if int(c)]
    if any(c not in TRUMP_SET and get_card_suit(c) == suit for c in hand):
        return None
    trumps = [c for c in hand if c in TRUMP_SET]
    if not trumps or len(trumps) == len(hand):
        return None
    called_id = int(s["called_card_id"])
    called = _CARD[called_id]
    # The holder plays the called card the first time its suit is led, so
    # an unplayed called card means its suit has not been led before.
    called_unplayed = called_id in trick or any(
        called_id in [int(x) for x in row] for row in oracle["opp_hand_ids"]
    )
    order = [((leader - 1 + k) % 5) + 1 for k in range(5)]
    played = [r for r in order if trick[r - 1] != 0]
    cards = [
        ("7S" if suit == "C" else "7C")
        if trick[r - 1] == UNDER_CARD_ID
        else _CARD[trick[r - 1]]
        for r in played
    ]
    taker = called_card_takes_suit(called, not called_unplayed, suit)
    position = get_trick_winner(cards, suit, taker)
    win, win_card = played[position - 1], cards[position - 1]
    holder = "teammate" if win not in (picker, partner) else "picker_side"
    trumped = win_card in TRUMP_SET
    if suit == get_card_suit(called) and called_unplayed and not trumped:
        after = [r for r in range(2, 6) if trick[r - 1] == 0]
        behind = sum(r not in (picker, partner) for r in after)
        return f"{CALLED_TRICK}/{'defender_behind' if behind else 'last_defender'}"
    if not trumped:
        return f"other/{holder}/untrumped"
    can_win = max(TRUMP_POWER[c] for c in trumps) > TRUMP_POWER[win_card]
    return f"other/{holder}/trumped_{'can_win' if can_win else 'cannot'}"
