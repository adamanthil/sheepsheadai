"""Every world the determinizer deals must be one the real hand could have been
played in: replaying the public record in it is legal at every step. A world
that fails is dropped, so the search gets fewer worlds than it asked for."""

import itertools
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping

import pytest

from sheepshead.game import (
    ACTION_IDS,
    ACTIONS,
    DECK,
    PARTNER_BY_CALLED_ACE,
    PARTNER_BY_JD,
    UNDER_TOKEN,
    Game,
    cards_a_call_proves_held,
    get_card_suit,
    turns,
)
from sheepshead.search.decisions import is_private_decision
from sheepshead.search.determinizer import Deal, Determinizer
from sheepshead.search.world_pool import deal_world, hand_steps
from sheepshead.tests.game_test_utils import make_game


def _play_nodes(mode, seeds, leaster=False):
    """Every play decision of randomly played hands, most of them picked (all
    passed, with ``leaster``): (rng, game, observer, public record), the game
    stopped at the decision."""
    for seed in range(seeds):
        rng = random.Random(seed)
        game = Game(partner_selection_mode=mode, seed=seed)
        public: list[tuple[int, int]] = []
        for player, valid in turns(game):
            names = {ACTIONS[action_id - 1] for action_id in valid}
            if any(name.startswith("PLAY ") for name in names):
                yield rng, game, player.position, public
            action_id = rng.choice(sorted(valid))
            if "PICK" in names and rng.random() < 0.7:
                action_id = ACTION_IDS["PICK"]
            if leaster and "PASS" in names:
                action_id = ACTION_IDS["PASS"]
            if not is_private_decision(valid):
                public.append((player.position, action_id))
            player.act(action_id)


def _illegal_step(game, deal, public, observer, discards=None):
    """The first recorded action that is illegal in the dealt world, or None.
    ``discards`` replaces the deal's own bury and under (action ids)."""
    world = deal_world(game, deal)
    under = [f"UNDER {deal['under_card']}"] if deal["under_card"] else []
    own = [ACTION_IDS[name] for name in under + [f"BURY {c}" for c in deal["bury"]]]
    hidden = iter(discards or own)
    for seat, action_id in hand_steps(game, public):
        action_id = next(hidden) if action_id is None else action_id
        player = world.players[seat - 1]
        if action_id not in player.get_valid_action_ids():
            return seat, action_id
        player.act(action_id)
    assert world.history == game.history
    return None


@pytest.mark.parametrize("mode", [PARTNER_BY_JD, PARTNER_BY_CALLED_ACE])
def test_a_sampled_world_can_replay_the_record(mode):
    for rng, game, observer, public in _play_nodes(mode, 150):
        if rng.random() < 0.5:
            continue
        deal = Determinizer(game, observer).deal(rng)
        assert _illegal_step(game, deal, public, observer) is None
        if game.picker in (0, observer):
            continue
        # The policy may bury something else from the picker's eight.
        eight = deal["initial_hands"][game.picker] + deal["blind"]
        options = Determinizer(game, game.picker).discard_options(eight)
        kinds = ("UNDER", "BURY", "BURY")[0 if game.is_called_under else 1 :]
        option = rng.choice(options)
        discards = [ACTION_IDS[f"{kind} {card}"] for kind, card in zip(kinds, option)]
        assert _illegal_step(game, deal, public, observer, discards) is None


def test_the_rules_about_the_called_suit_never_exclude_the_real_deal():
    """The determinizer keeps the called card from the seats that showed they
    lack it, and a called-suit card with a picker that showed it kept one."""
    lacking = kept = 0
    for _, game, observer, _ in _play_nodes(PARTNER_BY_CALLED_ACE, 400):
        if not game.picker or not game.called_card:
            continue
        determinizer = Determinizer(game, observer)
        for seat in determinizer.lacks_called_card:
            lacking += 1
            assert game.called_card not in game.players[seat - 1].hand
        if determinizer.picker_kept_called_suit:
            kept += 1
            hand = game.players[game.picker - 1].hand
            assert game.called_suit in {get_card_suit(card) for card in hand}
    assert lacking and kept


def test_discard_options_fit_the_record():
    """The picker's real discards are always an option. Every option keeps the
    cards the picker has played since and empties the suits it has shown void."""
    unders = voids = 0
    for mode in (PARTNER_BY_JD, PARTNER_BY_CALLED_ACE):
        for _, game, observer, _ in _play_nodes(mode, 120):
            if game.picker in (0, observer) or game.current_trick < 1:
                continue
            picker = game.players[game.picker - 1]
            eight = list(picker.initial_hand) + list(game.blind)
            determinizer = Determinizer(game, observer)
            options = determinizer.discard_options(eight)
            under = [game.under_card] if game.is_called_under else []
            assert tuple(under + list(game.bury)) in options
            assert len(set(options)) == len(options)
            played = {trick[game.picker - 1] for trick in game.history}
            played -= {"", UNDER_TOKEN}
            void_suits = determinizer.voids[game.picker]
            for option in options:
                kept = set(eight) - set(option)
                assert played <= kept
                assert not {get_card_suit(c) for c in kept - played} & void_suits
            unders += game.is_called_under
            voids += bool(void_suits)
    assert unders and voids


def _three_ace_nodes(seeds, tens):
    """Play decisions of random hands whose seat 1 holds every fail ace
    (and every fail 10 too when ``tens``), picks, and so calls a 10 or a
    King: (rng, game, observer, public record)."""
    held = ["AC", "AS", "AH"] + (["10C", "10S", "10H"] if tens else [])
    rest = [card for card in DECK if card not in held]
    for seed in range(seeds):
        rng = random.Random(seed)
        cards = rest[:]
        rng.shuffle(cards)
        six = held + cards[: 6 - len(held)]
        cards = cards[6 - len(held) :]
        game = make_game(
            [six] + [cards[6 * i : 6 * i + 6] for i in range(4)], cards[24:]
        )
        public: list[tuple[int, int]] = []
        for player, valid in turns(game):
            names = {ACTIONS[action_id - 1] for action_id in valid}
            if any(name.startswith("PLAY ") for name in names) and game.called_card:
                yield rng, game, player.position, public
            action_id = (
                ACTION_IDS["PICK"] if "PICK" in names else rng.choice(sorted(valid))
            )
            if "ALONE" in names:
                action_id = rng.choice(sorted(set(valid) - {ACTION_IDS["ALONE"]}))
            if not is_private_decision(valid):
                public.append((player.position, action_id))
            player.act(action_id)


@pytest.mark.parametrize("tens", [False, True], ids=["called-10", "called-King"])
def test_a_10_or_king_call_deals_the_picker_what_it_proves(tens):
    """Every deal fits the record and gives the picker's eight the cards its
    call proves it held (cards_a_call_proves_held), in its hand or its
    discards. Rejection alone found a deal after a King call in about one
    attempt of ten."""
    nodes = buried = 0
    calls = set()
    for rng, game, observer, public in _three_ace_nodes(60, tens):
        if observer == game.picker:
            continue
        proven = cards_a_call_proves_held(game.called_card)
        # The blind can complete the 10s, and then seat 1 calls a King.
        assert len(proven) in ((6,) if tens else (3, 6))
        calls.add(len(proven))
        determinizer = Determinizer(game, observer, max_tries=50)
        for _ in range(3):
            deal = determinizer.deal(rng)
            assert _illegal_step(game, deal, public, observer) is None
            eight = deal["initial_hands"][game.picker] + deal["blind"]
            assert set(proven) <= set(eight)
            buried += bool(set(proven) & set(deal["bury"]))
        nodes += 1
    assert nodes > 300 and buried
    assert 6 in calls if tens else 3 in calls


# ---------------------------------------------------------------------------
# Weighted by exp(-log_q), every deal consistent with the record counts alike
# ---------------------------------------------------------------------------
DEALS_PER_NODE = 20_000


def _played_by(game) -> dict[int, list[str]]:
    played: dict[int, list[str]] = {seat: [] for seat in range(1, 6)}
    for trick in game.history:
        for seat, card in enumerate(trick, start=1):
            if card and card != UNDER_TOKEN:
                played[seat].append(card)
    return played


def _hidden(game, observer):
    """What the observer cannot see, worked out from the game alone: the
    unseen cards, the hidden seats' card counts, and how many unseen cards
    are left over after the hands (the picker's discards, or the blind)."""
    known = set(game.players[observer - 1].initial_hand)
    known |= {card for cards in _played_by(game).values() for card in cards}
    if game.picker == observer:
        known |= set(game.blind) | set(game.bury)
        if game.is_called_under:
            known.add(game.under_card)
    unseen = [card for card in DECK if card not in known]
    counts = {
        seat: len(game.players[seat - 1].hand)
        for seat in range(1, 6)
        if seat != observer
    }
    return unseen, counts, len(unseen) - sum(counts.values())


def _key(game, observer, deal):
    """A deal as the hidden seats' current hands, the under and the rest
    (the bury, or the leaster's blind)."""
    played = _played_by(game)
    hands = []
    for seat in sorted(deal["initial_hands"]):
        if seat == observer:
            continue
        cards = set(deal["initial_hands"][seat])
        if seat == game.picker:
            # The blind is two of the picker's eight, played cards included.
            cards |= set(deal["blind"])
            cards -= set(deal["bury"]) | {deal["under_card"]}
        hands.append(tuple(sorted(cards - set(played[seat]))))
    if game.is_leaster:
        return tuple(hands), None, frozenset(deal["blind"])
    if game.picker == observer:
        return tuple(hands), None, frozenset()
    return tuple(hands), deal["under_card"], frozenset(deal["bury"])


def _consistent_deals(game, observer, public) -> list:
    """Every assignment of the unseen cards that the record replays in."""
    unseen, counts, _ = _hidden(game, observer)
    seats, played = sorted(counts), _played_by(game)
    found = []

    def deal_of(hands, rest, under):
        initial = {seat: played[seat] + list(hands[seat]) for seat in seats}
        initial[observer] = list(game.players[observer - 1].initial_hand)
        if game.is_leaster:
            return Deal(
                initial_hands=initial, blind=rest, bury=[], under_card=None, log_q=0.0
            )
        if game.picker == observer:
            under_card = game.under_card if game.is_called_under else None
            return Deal(
                initial_hands=initial,
                blind=list(game.blind),
                bury=list(game.bury),
                under_card=under_card,
                log_q=0.0,
            )
        bury = [card for card in rest if card != under]
        initial[game.picker] += [under] if under else []
        return Deal(
            initial_hands=initial, blind=bury, bury=bury, under_card=under, log_q=0.0
        )

    def assign(i, pool, hands):
        if i == len(seats):
            unders = (
                pool if game.is_called_under and game.picker != observer else [None]
            )
            for under in unders:
                deal = deal_of(hands, sorted(pool), under)
                if _illegal_step(game, deal, public, observer) is None:
                    found.append(_key(game, observer, deal))
            return
        seat = seats[i]
        for hand in itertools.combinations(pool, counts[seat]):
            assign(
                i + 1,
                [card for card in pool if card not in hand],
                {**hands, seat: hand},
            )

    assign(0, unseen, {})
    return found


def _log_q(game, observer, key, voids) -> float:
    """The log-probability of the draws that deal ``key``: each seat a set of
    its eligible cards, every such set alike. The called card is held out
    and dealt first; the cards a 10 or King call proves the picker held sit
    out the other seats' draws, the picker drawing last."""
    unseen, counts, _ = _hidden(game, observer)
    hands = dict(zip(sorted(counts), key[0]))
    called = (
        game.called_card
        if game.called_card in unseen and not game.alone_called and not game.partner
        else None
    )
    proven = (
        [card for card in cards_a_call_proves_held(game.called_card) if card in unseen]
        if game.picker not in (0, observer)
        else []
    )
    order = sorted(counts)
    if proven:
        order = [seat for seat in order if seat != game.picker] + [game.picker]
    pool = set(unseen) - {called} - set(proven)
    log_q = 0.0
    for seat in order:
        if proven and seat == game.picker:
            pool |= set(proven)
        drawn = set(hands[seat]) - {called}
        eligible = [card for card in pool if get_card_suit(card) not in voids[seat]]
        log_q -= math.log(math.comb(len(eligible), len(drawn)))
        pool -= drawn
    return log_q


def _holders(key) -> dict[str, int]:
    """Which hidden seat (in order, from 1) holds each unseen card, 0 for the
    under, bury or blind."""
    holders = {card: 0 for card in key[2] | ({key[1]} if key[1] else set())}
    for i, hand in enumerate(key[0], start=1):
        holders.update({card: i for card in hand})
    return holders


def _max_marginal_gap(mass: Mapping, uniform: list) -> float:
    """The largest gap, over cards and holders, between P(card with holder)
    under ``mass`` and under every key of ``uniform`` alike."""

    def marginals(weights):
        total = sum(weights.values())
        out: Counter = Counter()
        for key, weight in weights.items():
            for card, holder in _holders(key).items():
                out[card, holder] += weight / total
        return out

    want, got = marginals(Counter(uniform)), marginals(mass)
    return max(abs(got[cell] - want[cell]) for cell in set(want) | set(got))


def _first(nodes, keep):
    """The first node of ``nodes`` at trick 4 with a void shown by a hidden
    seat, at most eight unseen cards, ``keep``, and consistent deals whose
    draws differ in probability: (game, observer, public record, every
    consistent deal). The node generator is left there, so the game stays at
    that decision."""
    for _, game, observer, public in nodes:
        if game.current_trick != 4 or len(_hidden(game, observer)[0]) > 8:
            continue
        voids = Determinizer(game, observer).voids
        if not any(voids[seat] for seat in range(1, 6) if seat != observer):
            continue
        if not keep(game, observer):
            continue
        consistent = _consistent_deals(game, observer, list(public))
        log_qs = {round(_log_q(game, observer, key, voids), 9) for key in consistent}
        if len(log_qs) > 1:
            return game, observer, list(public), consistent
    raise AssertionError("no such node")


def _hidden_called(game, observer):
    return bool(game.called_card) and not game.alone_called and not game.partner


ENUMERATED_NODES = {
    "hidden called card": lambda: _first(
        _play_nodes(PARTNER_BY_CALLED_ACE, 300),
        lambda g, o: g.picker not in (0, o) and _hidden_called(g, o),
    ),
    "observer is the picker": lambda: _first(
        _play_nodes(PARTNER_BY_CALLED_ACE, 300),
        lambda g, o: g.picker == o and _hidden_called(g, o),
    ),
    "called under": lambda: _first(
        _play_nodes(PARTNER_BY_CALLED_ACE, 300),
        lambda g, o: g.picker not in (0, o) and g.is_called_under,
    ),
    "leaster": lambda: _first(
        _play_nodes(PARTNER_BY_CALLED_ACE, 60, leaster=True),
        lambda g, o: g.is_leaster,
    ),
    "10 call": lambda: _first(
        (node for node in _three_ace_nodes(60, tens=False)),
        lambda g, o: g.picker != o,
    ),
    "King call": lambda: _first(
        (node for node in _three_ace_nodes(60, tens=True)),
        lambda g, o: g.picker != o and g.called_card.startswith("K"),
    ),
    "JD": lambda: _first(
        _play_nodes(PARTNER_BY_JD, 300), lambda g, o: g.picker not in (0, o)
    ),
}


@pytest.mark.slow
def test_weighted_deals_match_every_consistent_deal_alike():
    """On small late-hand nodes, every deal of the unseen cards that the
    record replays in, listed in full: each deal drawn is one of them, its
    log_q is the probability of its draws, and weighted by exp(-log_q) the
    deals put each card with each holder as often as the full list does.
    Unweighted, they do not."""
    unweighted = {}
    for name, node in ENUMERATED_NODES.items():
        game, observer, _, consistent = node()
        listed = set(consistent)
        assert len(listed) == len(consistent) > 1, name
        determinizer = Determinizer(game, observer)
        rng = random.Random(7)
        weighted: defaultdict = defaultdict(float)
        counts: Counter = Counter()
        for _ in range(DEALS_PER_NODE):
            deal = determinizer.deal(rng)
            key = _key(game, observer, deal)
            assert key in listed, name
            want = _log_q(game, observer, key, determinizer.voids)
            assert deal["log_q"] == pytest.approx(want, abs=1e-9), name
            weighted[key] += math.exp(-deal["log_q"])
            counts[key] += 1
        assert _max_marginal_gap(weighted, consistent) < 0.02, name
        unweighted[name] = _max_marginal_gap(counts, consistent)
    assert min(unweighted.values()) > 0.02, unweighted


def test_redrawn_discards_weigh_each_eight_alike():
    """With the picker's discards left to the policy, a world counts as its
    eight (its hand and blind) over the number of discards that fit it
    (``PolicyDiscards``). Weighted by exp(-log_q) as well, the deals put
    each card in the picker's eight, or with another seat, as often as a
    list of every consistent eight does; without exp(-log_q), they do not."""
    game, observer, _, consistent = ENUMERATED_NODES["hidden called card"]()
    determinizer = Determinizer(game, observer)
    picker_index = sorted(set(range(1, 6)) - {observer}).index(game.picker)

    def eight_key(key):
        hands = list(key[0])
        eight = set(hands[picker_index]) | key[2] | ({key[1]} if key[1] else set())
        hands[picker_index] = tuple(sorted(eight))
        return tuple(hands), None, frozenset()

    played = set(_played_by(game)[game.picker])
    options = {}

    def n_options(eight):
        if eight not in options:
            options[eight] = len(
                determinizer.discard_options(sorted(set(eight) | played))
            )
        return options[eight]

    eights = sorted({eight_key(key) for key in consistent}, key=repr)
    rng = random.Random(11)
    weighted: defaultdict = defaultdict(float)
    unweighted: defaultdict = defaultdict(float)
    for _ in range(DEALS_PER_NODE):
        deal = determinizer.deal(rng)
        key = eight_key(_key(game, observer, deal))
        share = 1 / n_options(key[0][picker_index])
        weighted[key] += math.exp(-deal["log_q"]) * share
        unweighted[key] += share
    assert len(eights) > 1
    assert _max_marginal_gap(weighted, eights) < 0.02
    assert _max_marginal_gap(unweighted, eights) > 0.02
