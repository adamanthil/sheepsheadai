"""The deal lineup: who plays which seat, and who sits out, each deal."""

from __future__ import annotations

import itertools

import pytest

from server.runtime.lineup import deal_lineup, in_play, next_dealer
from server.runtime.seats import GAME_SEATS, seat_after


def test_five_places_open_in_seats_one_to_five():
    lineup = deal_lineup(5, dealer=4)

    assert lineup.seats == (0, 1, 2, 3, 4)
    assert lineup.dealer == 4 and lineup.sitting_out == ()


def test_at_five_the_deal_moves_everyone_down_a_seat():
    # The rotation the table has always used: seat 1's player into seat 5,
    # everyone else down one, hand after hand.
    seats = deal_lineup(5, dealer=4).seats
    dealer = 4
    for _ in range(12):
        dealer = next_dealer(5, dealer)
        rotated = tuple(seats[seat_after(i) - 1] for i in GAME_SEATS)
        seats = deal_lineup(5, dealer).seats
        assert seats == rotated
        assert seats[-1] == dealer  # the dealer plays seat 5


@pytest.mark.parametrize(
    ("ring_size", "sitting_out"),
    [(6, (2,)), (7, (2, 1)), (8, (2, 1, 0))],
)
def test_past_five_the_dealer_and_those_to_their_right_sit_out(ring_size, sitting_out):
    lineup = deal_lineup(ring_size, dealer=2)

    assert lineup.sitting_out == sitting_out
    # The five to the dealer's left play seats 1-5.
    assert lineup.seats == tuple((2 + j) % ring_size for j in range(1, 6))


def test_dealt_out_places_are_skipped():
    # Eight places, two dealt out: six in play, so only the dealer sits out.
    lineup = deal_lineup(8, dealer=1, out={2, 5})

    assert lineup.sitting_out == (1,)
    assert lineup.seats == (3, 4, 6, 7, 0)


def test_a_dealt_out_dealer_passes_the_deal_on():
    lineup = deal_lineup(6, dealer=3, out={3})

    assert lineup.dealer == 4
    assert lineup.seats == (5, 0, 1, 2, 4)


def test_the_deal_passes_to_the_next_place_in_play():
    assert next_dealer(7, 6) == 0
    assert next_dealer(7, 1, out={2, 3}) == 4


def test_a_hand_needs_five_in_play():
    with pytest.raises(ValueError):
        deal_lineup(6, dealer=0, out={1, 2})


@pytest.mark.parametrize("ring_size", [5, 6, 7, 8])
def test_every_place_in_play_is_seated_or_sitting_out_once(ring_size):
    for dealer in range(ring_size):
        for k in range(ring_size - 4):
            for out in itertools.combinations(range(ring_size), k):
                lineup = deal_lineup(ring_size, dealer, set(out))
                placed = lineup.seats + lineup.sitting_out
                assert len(lineup.seats) == 5
                assert sorted(placed) == in_play(ring_size, set(out))


@pytest.mark.parametrize("ring_size", [6, 7, 8])
def test_over_a_round_everyone_sits_out_equally(ring_size):
    sat_out = dict.fromkeys(range(ring_size), 0)
    dealer = ring_size - 1
    for _ in range(ring_size):
        dealer = next_dealer(ring_size, dealer)
        for place in deal_lineup(ring_size, dealer).sitting_out:
            sat_out[place] += 1

    assert set(sat_out.values()) == {ring_size - 5}
