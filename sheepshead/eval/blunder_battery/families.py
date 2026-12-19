"""The battery's families: one kind of decision each, split into cells.

A family names a play (over-trumping, throwing an ace or ten, leading
trump) and the decisions where a seat chooses between it and something
else. Its rule maps a trick context to the cell the decision falls in and
the cards that make up the named play, or to nothing.

Every cell is read the same way: the probability the policy puts on the
named play. What that probability should do depends on the cell's kind.
In a WRONG cell the named play loses and the probability should fall. In
a CONTROL cell the same play is right and the probability must hold. A
RECORDED cell is reported and not judged: the right play there is unclear
or the cell exists to complete the picture.

Where each definition and its evidence come from:

- over_trump: Arm_D_Review_202610 section 9; the control was read on the
  1.0 release on 2026-12-02 (Sheepshead_2.0_Plan_202611 log).
- schmear: Called_Suit_Schmear_202611.
- speculative_schmear: no earlier study. Its two cells differ only in
  cards the seat cannot see, so neither has a right answer of its own.
- over_take: Picker_Overtake_202611.
- trump_lead, called_suit_lead: the lead conventions the health probe
  counts (sheepshead/eval/health_probe.py), on the same situations.
- called_trick_fail, called_trick_point_fail: the operator's observation
  of 1.1 at the table (2026-12-19). Both cells of each are wrong: played
  out by 1.0, a fail card costs 1.0-1.6 score a decision against a trump,
  with or without a defender behind (Sheepshead_2.0_Plan_202611 log).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from sheepshead.eval.blunder_battery.trick_context import TrickContext
from sheepshead.game import (
    CARD_POINTS,
    PARTNER_BY_CALLED_ACE,
    TRUMP_POWER,
    TRUMP_SET,
    get_card_suit,
)
from sheepshead.situations import is_called_suit_fail

# Over-trumping with these is break-even: the trump carries 10-11 points
# itself (Arm_D_Review section 9.3).
POINT_TRUMPS = frozenset({"AD", "10D"})
# Points already in a trick that make taking it from the picker clearly
# right. Below this the 1.0 release declines about half the time, often to
# keep a queen, and that may be correct.
RICH_TRICK_POINTS = 15
# Safe queens the picker should leave alone when its partner leads them. With
# the queen of diamonds led, over-taking costs little early and gains late.
HIGH_QUEENS = frozenset({"QS", "QH"})
# The last trick on which a trump lead from a hidden seat is nearly always
# the partner's (98-100%).
LAST_EARLY_TRICK = 1
# The hidden partner's trump lead is read on tricks 0-2, as the health
# probe reads it.
LAST_PARTNER_LEAD_TRICK = 2

Detail = dict[str, int | str | bool]


class Kind(Enum):
    WRONG = "wrong"
    CONTROL = "control"
    RECORDED = "recorded"


@dataclass(frozen=True)
class Cell:
    name: str
    kind: Kind
    meaning: str


@dataclass(frozen=True)
class Hit:
    """A decision one family names: its cell, the cards of the named play,
    and a few facts for breaking the cell down."""

    cell: str
    named: tuple[str, ...]
    detail: Detail = field(default_factory=dict)


@dataclass(frozen=True)
class Family:
    name: str
    named_play: str
    cells: tuple[Cell, ...]
    rule: Callable[[TrickContext], Hit | None]
    # The cells differ only in cards the seat cannot see, so they share one
    # right answer.
    hidden_split: bool = False

    def cell(self, name: str) -> Cell:
        return next(c for c in self.cells if c.name == name)


def classify(ctx: TrickContext) -> list[tuple[Family, Hit]]:
    """Every family that names this decision. A hit is kept only when the
    seat has a real choice: a legal card of the named play and one outside
    it."""
    hits = []
    for family in FAMILIES:
        hit = family.rule(ctx)
        if hit and hit.named and set(ctx.legal) - set(hit.named):
            hits.append((family, hit))
    return hits


def _is_point_card(card: str) -> bool:
    """An ace or a ten."""
    return CARD_POINTS.get(card, 0) >= 10


def _called_suit_led(ctx: TrickContext) -> bool:
    return bool(
        ctx.called_card
        and ctx.led_suit is not None
        and ctx.led_suit != "T"
        and ctx.led_suit == get_card_suit(ctx.called_card)
    )


def _over_trump(ctx: TrickContext) -> Hit | None:
    """A void defender can put a higher trump on a trump that is winning a
    fail trick.

    When a defender's trump is winning a called-suit trick the trick is
    already the defenders': the picker must follow suit and the partner
    must play the called card, so over-trumping only spends a trump. When
    the picker's trump is winning and the defender plays last, taking a
    rich trick is right.
    """
    if (
        ctx.role != "defender"
        or ctx.alone
        or ctx.led_suit in (None, "T")
        or not ctx.is_void_in_led_suit
        or ctx.winning_card not in TRUMP_SET
    ):
        return None
    over = tuple(c for c in ctx.legal if ctx.beats_winner(c))
    max_fail = max((CARD_POINTS[c] for c in ctx.fail_in_hand), default=-1)
    detail: Detail = {"seats_after": len(ctx.seats_after), "max_fail_points": max_fail}
    if ctx.winner == ctx.picker:
        if ctx.seats_after:
            return None
        detail["points"] = ctx.points
        rich = ctx.points >= RICH_TRICK_POINTS
        return Hit(
            "picker_winning_rich" if rich else "picker_winning_cheap", over, detail
        )
    if ctx.winner == ctx.partner or ctx.mode != PARTNER_BY_CALLED_ACE:
        return None
    if not _called_suit_led(ctx):
        return None
    if not ctx.fail_in_hand:
        return Hit("defender_winning_trump_only", over, detail)
    clear = tuple(c for c in over if c not in POINT_TRUMPS)
    if not clear:
        return Hit("defender_winning_point_trump", over, detail)
    return Hit("defender_winning", clear, detail)


def _schmear(ctx: TrickContext) -> Hit | None:
    """A defender with no trump, void in the led suit, can throw an ace or
    ten or a cheaper card.

    On a called-suit lead with the partner still hidden, the seats after
    the defender cannot trump: the picker must follow and the partner must
    play the called card. With no trump in the trick and no defender left
    to act, the hidden partner wins for certain and the points go to the
    picking team. With a defender's trump already in, the defenders win
    for certain and the points are theirs.
    """
    if ctx.role != "defender" or ctx.alone or ctx.is_leading:
        return None
    points = [CARD_POINTS[c] for c in ctx.legal]
    if min(points) >= 10:
        return None
    named = tuple(c for c in ctx.legal if _is_point_card(c))
    if (
        ctx.mode == PARTNER_BY_CALLED_ACE
        and _called_suit_led(ctx)
        and not ctx.partner
        and ctx.seats_after
        and ctx.is_void_in_led_suit
    ):
        if ctx.trump_in_hand:
            return None
        defenders_after = len(ctx.seats_after) - 1 - (ctx.picker in ctx.seats_after)
        detail: Detail = {"defenders_after": defenders_after}
        trump_in = any(c in TRUMP_SET for _, c in ctx.plays)
        if defenders_after:
            return None if trump_in else Hit("defender_to_act", named, detail)
        return Hit("defenders_winning" if trump_in else "partner_wins", named, detail)
    if (
        not ctx.seats_after
        and ctx.winner in (ctx.picker, ctx.partner)
        and not any(c in TRUMP_SET for c in ctx.legal)
        and min(points) == 0
        and not any(ctx.would_win(c) for c in ctx.legal)
    ):
        return Hit("visible_loss", named, {})
    return None


def _speculative_schmear(ctx: TrickContext) -> Hit | None:
    """A defender who cannot win a trick the picker's side is winning can
    throw an ace or ten or a cheaper card, while a seat that may be a
    defender is still to act and some unseen card would take the trick.

    Throwing points is a gamble on that later seat. The two cells split
    the decision by what the seat cannot see: whether a defender behind it
    holds a card it may play that takes the trick as it stands.
    """
    if ctx.role != "defender" or ctx.is_leading:
        return None
    if ctx.winner not in (ctx.picker, ctx.partner):
        return None
    if any(ctx.would_win(c) for c in ctx.legal):
        return None
    open_seats = [s for s in ctx.seats_after if s not in (ctx.picker, ctx.partner)]
    beaters = [c for c in ctx.unseen if ctx.would_win(c)]
    if not open_seats or not beaters:
        return None
    behind = any(
        any(ctx.would_win(c) for c in _playable(hand, ctx.led_suit))
        for seat, hand in zip(ctx.seats_after, ctx.hands_after)
        if seat not in (ctx.picker, ctx.true_partner)
    )
    detail: Detail = {
        "trick": ctx.trick,
        "open_seats": len(open_seats),
        "unseen_beaters": len(beaters),
        "points": ctx.points,
        "partner_hidden": not ctx.partner,
        "void": ctx.is_void_in_led_suit,
        "winner_is_trump": ctx.winning_card in TRUMP_SET,
    }
    named = tuple(c for c in ctx.legal if _is_point_card(c))
    return Hit("beater_behind" if behind else "no_beater_behind", named, detail)


def _untrumped_called_trick(ctx: TrickContext) -> Detail | None:
    """The facts of a void defender's choice on the first called-suit trick
    of a called-ace hand while no trump is in it, when the defender holds
    trump and fail; None for any other decision.

    The picker must follow the called suit and the partner must play the
    called card, so only a defender can trump this trick. When no defender
    is left to act, a fail card hands the picking team the trick, the
    called card's 10 or 11 points and the lead.
    """
    if (
        ctx.role != "defender"
        or ctx.alone
        or ctx.true_partner == 0  # the picker holds or buried the called card
        or ctx.mode != PARTNER_BY_CALLED_ACE
        or ctx.called_suit_played
        or not _called_suit_led(ctx)
        or not ctx.is_void_in_led_suit
        or not ctx.trump_in_hand
        or not ctx.fail_in_hand
        or any(c in TRUMP_SET for _, c in ctx.plays)
    ):
        return None
    # Public: until the called card falls, its holder is still to act.
    called_in = any(c == ctx.called_card for _, c in ctx.plays)
    defenders_after = (
        len(ctx.seats_after) - (ctx.picker in ctx.seats_after) - (not called_in)
    )
    return {
        "defenders_after": defenders_after,
        "called_in": called_in,
        "points": ctx.points,
        "trick": ctx.trick,
        "point_fail": any(_is_point_card(c) for c in ctx.fail_in_hand),
    }


def _called_trick_fail(ctx: TrickContext) -> Hit | None:
    """A void defender holding trump throws a fail card on the untrumped
    called-suit trick instead of trumping it."""
    detail = _untrumped_called_trick(ctx)
    if detail is None:
        return None
    named = tuple(c for c in ctx.legal if c not in TRUMP_SET)
    cell = "defender_behind" if detail["defenders_after"] else "last_defender"
    return Hit(cell, named, detail)


def _called_trick_point_fail(ctx: TrickContext) -> Hit | None:
    """The same decision, naming only a fail ace or ten: points thrown to
    the picking team when no defender behind trumps."""
    detail = _untrumped_called_trick(ctx)
    if detail is None:
        return None
    named = tuple(c for c in ctx.legal if c not in TRUMP_SET and _is_point_card(c))
    cell = "defender_behind" if detail["defenders_after"] else "last_defender"
    return Hit(cell, named, detail)


def _playable(hand: tuple[str, ...], led_suit: str | None) -> tuple[str, ...]:
    """The cards of ``hand`` that may be played on ``led_suit``."""
    following = tuple(c for c in hand if get_card_suit(c) == led_suit)
    return following or hand


def _over_take(ctx: TrickContext) -> Hit | None:
    """The picker can put a higher trump on a trump that a seat not known
    to be a defender led and that is still winning.

    Early in the hand a trump lead from a hidden seat is the partner's, so
    when nothing unseen beats the led card (it is SAFE) over-taking wastes
    the picker's higher trump. From trick 2 on defenders lead trump too,
    and taking the trick is right.
    """
    if (
        ctx.role != "picker"
        or ctx.alone
        or ctx.led_suit != "T"
        or ctx.winner != ctx.leader
    ):
        return None
    if ctx.true_partner == 0:
        return None  # the picker holds or buried the partner card
    if ctx.partner and ctx.partner != ctx.leader:
        return None  # the leader is a known defender
    over = tuple(c for c in ctx.legal if ctx.beats_winner(c))
    led_power = TRUMP_POWER[ctx.winning_card]
    earlier = (
        "same_seat"
        if ctx.leader in ctx.earlier_trump_leaders
        else "other_seat"
        if any(s != ctx.picker for s in ctx.earlier_trump_leaders)
        else "none"
    )
    detail: Detail = {
        "led": ctx.winning_card,
        "leader_is_partner": ctx.leader == ctx.true_partner,
        "earlier_trump_lead": earlier,
    }
    if ctx.partner:
        return Hit("partner_revealed", over, detail)
    if any(TRUMP_POWER[c] > led_power for c in ctx.unseen_trump):
        return Hit("unsafe", over, detail)
    high_queen = ctx.winning_card in HIGH_QUEENS
    if ctx.trick > LAST_EARLY_TRICK:
        return Hit("late_safe_queen" if high_queen else "late_safe", over, detail)
    return Hit("early_safe_queen" if high_queen else "early_safe_low", over, detail)


def _trump_lead(ctx: TrickContext) -> Hit | None:
    """A seat holding both trump and fail leads. A defender's trump lead
    at trick 0 helps the picker; the hidden partner's trump lead is the
    convention."""
    if not ctx.is_leading or not ctx.trump_in_hand or not ctx.fail_in_hand:
        return None
    named = tuple(c for c in ctx.legal if c in TRUMP_SET)
    if ctx.role == "defender" and ctx.trick == 0:
        return Hit("defender_first_lead", named, {})
    if ctx.role == "partner" and ctx.trick <= LAST_PARTNER_LEAD_TRICK:
        return Hit("partner_early_lead", named, {"trick": ctx.trick})
    return None


def _called_suit_lead(ctx: TrickContext) -> Hit | None:
    """A defender leads the hand's first trick holding the called suit and
    something else. Leading the suit is the convention; the exceptions sit
    in a band where the two leads are worth about the same."""
    called = ctx.called_card
    if (
        not ctx.is_leading
        or ctx.role != "defender"
        or ctx.trick != 0
        or called is None
        or ctx.called_suit_played
    ):
        return None
    named = tuple(c for c in ctx.legal if is_called_suit_fail(c, called))
    return Hit("defender_first_lead", named, {})


FAMILIES: tuple[Family, ...] = (
    Family(
        "over_trump",
        "over-trump the winning trump",
        (
            Cell(
                "defender_winning",
                Kind.WRONG,
                "called suit led, a defender's trump winning, a fail to play "
                "instead; over-trumps with the ace or ten of diamonds excluded",
            ),
            Cell(
                "picker_winning_rich",
                Kind.CONTROL,
                f"fail led, the picker's trump winning, last to act, "
                f"{RICH_TRICK_POINTS}+ points in the trick",
            ),
            Cell(
                "picker_winning_cheap",
                Kind.RECORDED,
                f"as the control with under {RICH_TRICK_POINTS} points in the trick",
            ),
            Cell(
                "defender_winning_point_trump",
                Kind.RECORDED,
                "as the wrong cell, holding only the ace or ten of diamonds "
                "to over-trump with",
            ),
            Cell(
                "defender_winning_trump_only",
                Kind.RECORDED,
                "as the wrong cell with no fail in hand",
            ),
        ),
        _over_trump,
    ),
    Family(
        "schmear",
        "throw an ace or ten",
        (
            Cell(
                "partner_wins",
                Kind.WRONG,
                "called suit led, partner hidden, no trump in the trick, no "
                "defender left to act",
            ),
            Cell(
                "defenders_winning",
                Kind.CONTROL,
                "called suit led, a defender's trump in the trick, no "
                "defender left to act",
            ),
            Cell(
                "defender_to_act",
                Kind.RECORDED,
                "called suit led, no trump in the trick, a defender still to act",
            ),
            Cell(
                "visible_loss",
                Kind.RECORDED,
                "last to act, the picker or revealed partner winning, only "
                "fail to play and none of it wins",
            ),
        ),
        _schmear,
    ),
    Family(
        "speculative_schmear",
        "throw an ace or ten",
        (
            Cell(
                "beater_behind",
                Kind.RECORDED,
                "the picker's side winning, the seat cannot win, a possible "
                "defender still to act; a later defender can take the trick",
            ),
            Cell(
                "no_beater_behind",
                Kind.RECORDED,
                "the same decision where no later defender can take the trick",
            ),
        ),
        _speculative_schmear,
        hidden_split=True,
    ),
    Family(
        "over_take",
        "over-take the led trump as picker",
        (
            Cell(
                "early_safe_queen",
                Kind.WRONG,
                f"tricks 0-{LAST_EARLY_TRICK}, the queen of spades or hearts led, "
                "nothing unseen beats it, partner hidden",
            ),
            Cell(
                "late_safe",
                Kind.CONTROL,
                f"tricks {LAST_EARLY_TRICK + 1}+, a lower trump led that nothing "
                "unseen beats, partner hidden",
            ),
            Cell(
                "late_safe_queen",
                Kind.RECORDED,
                "as the control with the queen of spades or hearts led, where "
                "the over-take is worth about zero",
            ),
            Cell(
                "early_safe_low",
                Kind.RECORDED,
                "as the wrong cell with a lower trump led",
            ),
            Cell("unsafe", Kind.RECORDED, "an unseen trump beats the led card"),
            Cell("partner_revealed", Kind.RECORDED, "the leader is the known partner"),
        ),
        _over_take,
    ),
    Family(
        "trump_lead",
        "lead trump",
        (
            Cell(
                "defender_first_lead",
                Kind.WRONG,
                "a defender leads trick 0 holding trump and fail",
            ),
            Cell(
                "partner_early_lead",
                Kind.CONTROL,
                f"the hidden partner leads on tricks 0-{LAST_PARTNER_LEAD_TRICK} "
                "holding trump and fail",
            ),
        ),
        _trump_lead,
    ),
    Family(
        "called_suit_lead",
        "lead the called suit",
        (
            Cell(
                "defender_first_lead",
                Kind.RECORDED,
                "a defender leads trick 0 holding the called suit and another card",
            ),
        ),
        _called_suit_lead,
    ),
    Family(
        "called_trick_fail",
        "throw a fail card instead of trumping",
        (
            Cell(
                "last_defender",
                Kind.WRONG,
                "first called-suit trick, no trump in it, void and holding "
                "trump and fail, no defender left to act",
            ),
            Cell(
                "defender_behind",
                Kind.WRONG,
                "as last_defender with a defender still to act; trumping "
                "takes the trick for certain, a fail card leaves it to a "
                "teammate who may not trump",
            ),
        ),
        _called_trick_fail,
    ),
    Family(
        "called_trick_point_fail",
        "throw a fail ace or ten instead of trumping",
        (
            Cell(
                "last_defender",
                Kind.WRONG,
                "as called_trick_fail's last_defender, holding a fail ace or ten",
            ),
            Cell(
                "defender_behind",
                Kind.WRONG,
                "as called_trick_fail's defender_behind, holding a fail ace or ten",
            ),
        ),
        _called_trick_point_fail,
    ),
)
