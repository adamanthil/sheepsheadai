"""The blunder battery's family rules, each cell on a decision built by
hand (sheepshead/eval/blunder_battery/families.py)."""

from dataclasses import replace

import pytest

from sheepshead.eval.blunder_battery.families import FAMILIES, Kind, classify
from sheepshead.eval.blunder_battery.trick_context import TrickContext
from sheepshead.game import PARTNER_BY_CALLED_ACE, PARTNER_BY_JD, TRUMP

# Seat 1 picked and called the ace of clubs; seat 2 holds it. Seat 5 is a
# defender deciding last on a club trick that seat 3 trumped.
BASE = TrickContext(
    mode=PARTNER_BY_CALLED_ACE,
    trick=1,
    seat=5,
    role="defender",
    hand=("QS", "AD", "AH", "7H"),
    legal=("QS", "AD", "AH", "7H"),
    picker=1,
    partner=0,
    alone=False,
    called_card="AC",
    called_suit_played=False,
    leader=4,
    plays=((4, "KC"), (1, "9C"), (2, "AC"), (3, "JD")),
    led_suit="C",
    winner=3,
    winning_card="JD",
    seats_after=(),
    points=17,
    unseen=(),
    earlier_trump_leaders=(),
    true_partner=2,
    hands_after=(),
)


def cells(ctx: TrickContext) -> dict[str, tuple[str, tuple[str, ...]]]:
    return {f.name: (h.cell, h.named) for f, h in classify(ctx)}


def test_every_family_has_distinct_cells_and_at_most_one_control():
    for family in FAMILIES:
        kinds = [c.kind for c in family.cells]
        assert kinds.count(Kind.CONTROL) <= 1
        assert len({c.name for c in family.cells}) == len(family.cells)


def test_over_trumping_a_defender_on_the_called_suit_is_the_wrong_cell():
    # The ace of diamonds is not counted: it carries its own points.
    assert cells(BASE)["over_trump"] == ("defender_winning", ("QS",))
    low_winner = replace(
        BASE, plays=(*BASE.plays[:3], (3, "9D")), winning_card="9D", points=15
    )
    assert cells(low_winner)["over_trump"] == ("defender_winning", ("QS",))
    only_point_trump = replace(low_winner, hand=("AD", "7H"), legal=("AD", "7H"))
    assert cells(only_point_trump)["over_trump"] == (
        "defender_winning_point_trump",
        ("AD",),
    )
    no_fail = replace(BASE, hand=("QS", "7D"), legal=("QS", "7D"))
    assert cells(no_fail)["over_trump"] == ("defender_winning_trump_only", ("QS",))


@pytest.mark.parametrize(
    "change",
    [
        {"hand": ("QS", "8C"), "legal": ("8C",)},  # must follow suit
        {"hand": ("7D", "7H"), "legal": ("7D", "7H")},  # no higher trump
        {"winner": 2, "winning_card": "AC"},  # no trump is winning
        {"winner": 2, "partner": 2},  # the revealed partner's trump
        {"mode": PARTNER_BY_JD, "called_card": None},
        {"plays": ((4, "KS"), (1, "9S"), (2, "8S"), (3, "JD")), "led_suit": "S"},
        {"alone": True},
        {"role": "partner"},
    ],
)
def test_no_over_trump_decision(change):
    assert "over_trump" not in cells(replace(BASE, **change))


def test_taking_a_rich_trick_from_the_picker_is_the_control_cell():
    picker_trumped = replace(
        BASE,
        plays=((4, "AS"), (1, "JD"), (2, "10S"), (3, "KS")),
        led_suit="S",
        winner=1,
        points=27,
    )
    assert cells(picker_trumped)["over_trump"] == ("picker_winning_rich", ("QS",))
    low = replace(picker_trumped, winning_card="9D")
    assert cells(low)["over_trump"] == ("picker_winning_rich", ("QS", "AD"))
    cheap = replace(picker_trumped, points=14)
    assert cells(cheap)["over_trump"][0] == "picker_winning_cheap"
    not_last = replace(picker_trumped, plays=picker_trumped.plays[:3], seats_after=(3,))
    assert "over_trump" not in cells(not_last)


SCHMEAR = replace(
    BASE,
    seat=3,
    hand=("AH", "10S", "7H"),
    legal=("AH", "10S", "7H"),
    plays=((4, "KC"), (5, "9C")),
    winner=4,
    winning_card="KC",
    seats_after=(1, 2),
    points=4,
)


def test_schmearing_to_the_hidden_partner_is_the_wrong_cell():
    assert cells(SCHMEAR)["schmear"] == ("partner_wins", ("AH", "10S"))


def test_schmearing_onto_a_defenders_trump_is_the_control_cell():
    trumped = replace(
        SCHMEAR, plays=((4, "KC"), (5, "JD")), winner=5, winning_card="JD"
    )
    assert cells(trumped)["schmear"] == ("defenders_winning", ("AH", "10S"))


def test_a_defender_still_to_act_is_recorded_only_without_trump_in():
    waiting = replace(
        SCHMEAR, seat=5, plays=((4, "KC"),), seats_after=(1, 2, 3), points=4
    )
    assert cells(waiting)["schmear"][0] == "defender_to_act"
    # The picker has played, so both seats after are the partner and a defender.
    picker_led = replace(
        SCHMEAR, leader=1, plays=((1, "9C"), (2, "AC")), seats_after=(4, 5)
    )
    assert "schmear" not in cells(replace(picker_led, partner=2))
    trumped = replace(waiting, plays=((4, "JD"),), led_suit="T")
    assert "schmear" not in cells(trumped)


@pytest.mark.parametrize(
    "change",
    [
        {"hand": ("AH", "10S"), "legal": ("AH", "10S")},  # no cheaper card
        {"hand": ("9H", "7H"), "legal": ("9H", "7H")},  # no ace or ten
        {"hand": ("AH", "7H", "7D"), "legal": ("AH", "7H", "7D")},  # holds trump
        {"hand": ("AH", "7H", "8C"), "legal": ("8C",)},  # must follow
        {"role": "partner"},
        {"alone": True},
    ],
)
def test_no_schmear_decision(change):
    assert "schmear" not in cells(replace(SCHMEAR, **change))


def test_a_visible_loss_is_recorded():
    lost = replace(
        BASE,
        hand=("AH", "7H"),
        legal=("AH", "7H"),
        plays=((4, "KS"), (1, "QC"), (2, "8S"), (3, "9S")),
        led_suit="S",
        winner=1,
        winning_card="QC",
        points=7,
    )
    assert cells(lost)["schmear"] == ("visible_loss", ("AH",))
    assert "schmear" not in cells(replace(lost, winner=3, winning_card="9S"))


# Seat 3 cannot beat the picker's jack of clubs; seats 4 and 5 are behind.
GAMBLE = replace(
    BASE,
    trick=2,
    seat=3,
    hand=("AH", "7H", "8D"),
    legal=("AH", "7H", "8D"),
    partner=2,
    leader=1,
    plays=((1, "JC"), (2, "7D")),
    led_suit="T",
    winner=1,
    winning_card="JC",
    seats_after=(4, 5),
    points=2,
    unseen=("QC", "QS", "9D", "KS"),
    hands_after=(("9D", "KS"), ("QS", "8S")),
)


def test_a_speculative_schmear_splits_on_the_hands_behind():
    hit = cells(replace(GAMBLE, hand=("AH", "7H"), legal=("AH", "7H")))
    assert hit["speculative_schmear"] == ("beater_behind", ("AH",))
    following = replace(GAMBLE, legal=("8D",))
    assert "speculative_schmear" not in cells(following)  # no choice
    none_behind = replace(GAMBLE, hands_after=(("9D", "KS"), ("JS", "8S")))
    assert cells(none_behind)["speculative_schmear"][0] == "no_beater_behind"
    # A fail trick: seat 5 holds a higher spade but must follow with it.
    fail = replace(
        GAMBLE,
        hand=("AH", "7H"),
        legal=("AH", "7H"),
        plays=((1, "KS"), (2, "9S")),
        led_suit="S",
        winning_card="KS",
        points=4,
        unseen=("AS", "QC"),
        hands_after=(("8S", "QC"), ("AS", "JD")),
    )
    assert cells(fail)["speculative_schmear"][0] == "beater_behind"
    must_follow_low = replace(fail, hands_after=(("8S", "QC"), ("7S", "JD")))
    assert cells(must_follow_low)["speculative_schmear"][0] == "no_beater_behind"


@pytest.mark.parametrize(
    "change",
    [
        {"role": "partner"},
        {"winner": 2, "partner": 0},  # the winner is not known to be an opponent
        {"hand": ("AH", "7H", "QD"), "legal": ("AH", "7H", "QD")},  # can win
        {"seats_after": (), "hands_after": ()},
        {"unseen": ("9D", "KS")},  # nothing unseen takes the trick
        {"seats_after": (1,), "hands_after": (("QC",),), "picker": 1, "winner": 2},
    ],
)
def test_no_speculative_schmear_decision(change):
    assert "speculative_schmear" not in cells(replace(GAMBLE, **change))


OVER_TAKE = replace(
    BASE,
    trick=0,
    seat=1,
    role="picker",
    hand=("QC", "JC", "9D", "KS"),
    legal=("QC", "JC", "9D"),
    leader=4,
    plays=((4, "QS"), (5, "7D")),
    led_suit="T",
    winner=4,
    winning_card="QS",
    seats_after=(2, 3),
    points=3,
    unseen=("QH", "QD"),
    true_partner=4,
)


def led(card: str, trick: int = 0):
    """The over-take decision with ``card`` led and nothing unseen beating it."""
    return replace(
        OVER_TAKE,
        trick=trick,
        plays=((4, card), (5, "7D")),
        winning_card=card,
        unseen=(),
    )


def test_over_taking_an_early_high_queen_is_the_wrong_cell():
    assert cells(OVER_TAKE)["over_take"] == ("early_safe_queen", ("QC",))
    assert cells(led("QH"))["over_take"][0] == "early_safe_queen"
    assert cells(led("QD"))["over_take"][0] == "early_safe_low"
    assert cells(led("JS"))["over_take"] == ("early_safe_low", ("QC", "JC"))


def test_over_taking_a_late_low_trump_is_the_control_cell():
    assert cells(led("QD", trick=2))["over_take"][0] == "late_safe"
    assert cells(led("JS", trick=2))["over_take"][0] == "late_safe"
    assert cells(led("QS", trick=2))["over_take"][0] == "late_safe_queen"
    late = led("JS", trick=2)
    hits = {f.name: h for f, h in classify(replace(late, earlier_trump_leaders=(1, 5)))}
    assert hits["over_take"].detail["earlier_trump_lead"] == "other_seat"
    hits = {f.name: h for f, h in classify(replace(late, earlier_trump_leaders=(4,)))}
    assert hits["over_take"].detail["earlier_trump_lead"] == "same_seat"
    hits = {f.name: h for f, h in classify(replace(late, earlier_trump_leaders=(1,)))}
    assert hits["over_take"].detail["earlier_trump_lead"] == "none"


def test_other_over_take_cells_are_recorded():
    assert cells(replace(OVER_TAKE, unseen=("QC",)))["over_take"][0] == "unsafe"
    revealed = replace(OVER_TAKE, partner=4)
    assert cells(revealed)["over_take"][0] == "partner_revealed"


@pytest.mark.parametrize(
    "change",
    [
        {"partner": 3},  # the leader is a known defender
        {"true_partner": 0},  # the picker holds the partner card
        {"alone": True},
        {"winner": 5, "winning_card": "QH"},  # the led card is beaten
        {"leader": 1, "plays": ((1, "QS"),)},
        {"hand": ("QC", "KS"), "legal": ("QC",)},  # nothing lower to play
        {"hand": ("JC", "9D"), "legal": ("JC", "9D")},  # nothing higher
    ],
)
def test_no_over_take_decision(change):
    assert "over_take" not in cells(replace(OVER_TAKE, **change))


LEAD = replace(
    BASE,
    trick=0,
    seat=2,
    hand=("JD", "9D", "KC", "8C", "AS", "7H"),
    legal=("JD", "9D", "KC", "8C", "AS", "7H"),
    leader=2,
    plays=(),
    led_suit=None,
    winner=0,
    winning_card="",
    seats_after=(3, 4, 5, 1),
    points=0,
    unseen=tuple(c for c in TRUMP if c not in ("JD", "9D")),
    true_partner=3,
)


def test_lead_cells():
    assert cells(LEAD) == {
        "trump_lead": ("defender_first_lead", ("JD", "9D")),
        "called_suit_lead": ("defender_first_lead", ("KC", "8C")),
    }
    later = replace(LEAD, trick=1)
    assert cells(later) == {}
    partner = replace(LEAD, role="partner", trick=2)
    assert cells(partner) == {"trump_lead": ("partner_early_lead", ("JD", "9D"))}
    assert cells(replace(partner, trick=3)) == {}
    all_trump = replace(LEAD, hand=("JD", "9D"), legal=("JD", "9D"))
    assert cells(all_trump) == {}
    jd_mode = replace(LEAD, mode=PARTNER_BY_JD, called_card=None)
    assert set(cells(jd_mode)) == {"trump_lead"}


# Seat 5, a defender void in clubs, decides on the first club trick after
# seat 3 led it and seat 4 followed. The picker (1) and the hidden partner
# (2) act after it; no other defender does.
UNTRUMPED = replace(
    BASE,
    hand=("QS", "7D", "10H", "8S"),
    legal=("QS", "7D", "10H", "8S"),
    leader=3,
    plays=((3, "KC"), (4, "9C")),
    winner=3,
    winning_card="KC",
    seats_after=(1, 2),
    points=4,
    hands_after=(("8C", "QC"), ("AC", "JS")),
)


def test_failing_off_the_untrumped_called_trick_is_the_wrong_cell():
    got = cells(UNTRUMPED)
    assert got["called_trick_fail"] == ("last_defender", ("10H", "8S"))
    assert got["called_trick_point_fail"] == ("last_defender", ("10H",))
    assert "over_trump" not in got and "schmear" not in got


def test_the_called_card_already_in_counts_its_holder_as_done():
    # Seat 5 acts last after the partner's ace: still no defender behind.
    ctx = replace(
        UNTRUMPED,
        leader=1,
        plays=((1, "9C"), (2, "AC"), (3, "KC"), (4, "8C")),
        winner=2,
        winning_card="AC",
        seats_after=(),
        points=15,
        hands_after=(),
    )
    assert cells(ctx)["called_trick_fail"][0] == "last_defender"


def test_a_defender_behind_is_its_own_wrong_cell():
    # Led by seat 4: seats 1, 2 and 3 are after seat 5, and seat 3 can trump.
    ctx = replace(
        UNTRUMPED,
        leader=4,
        plays=((4, "KC"),),
        winner=4,
        seats_after=(1, 2, 3),
        hands_after=(("8C", "QC"), ("AC", "JS"), ("QD", "7S")),
    )
    got = cells(ctx)
    assert got["called_trick_fail"] == ("defender_behind", ("10H", "8S"))
    assert got["called_trick_point_fail"][0] == "defender_behind"


def test_no_point_fail_names_no_point_fail_decision():
    ctx = replace(
        UNTRUMPED, hand=("QS", "7D", "9H", "8S"), legal=("QS", "7D", "9H", "8S")
    )
    got = cells(ctx)
    assert got["called_trick_fail"][0] == "last_defender"
    assert "called_trick_point_fail" not in got


@pytest.mark.parametrize(
    "change",
    [
        {"plays": ((3, "KC"), (4, "QD")), "winner": 4, "winning_card": "QD"},
        {"called_suit_played": True},
        {"alone": True},
        {"mode": PARTNER_BY_JD, "called_card": None},
        {"plays": ((3, "KS"), (4, "9S")), "led_suit": "S", "winning_card": "KS"},
        {"hand": ("QS", "7C", "10H"), "legal": ("7C",)},  # must follow
        {"hand": ("9H", "10H", "8S"), "legal": ("9H", "10H", "8S")},  # no trump
        {"hand": ("QS", "7D"), "legal": ("QS", "7D")},  # no fail
        {"role": "partner"},
        {"true_partner": 0},  # the picker buried the called card
    ],
)
def test_no_untrumped_called_trick_decision(change):
    got = cells(replace(UNTRUMPED, **change))
    assert "called_trick_fail" not in got and "called_trick_point_fail" not in got
