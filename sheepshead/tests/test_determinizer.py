"""Every world the determinizer deals must be one the real hand could have been
played in: replaying the public record in it is legal at every step. A world
that fails is dropped, so the search gets fewer worlds than it asked for."""

import random

import pytest

from sheepshead.game import (
    ACTION_IDS,
    ACTIONS,
    PARTNER_BY_CALLED_ACE,
    PARTNER_BY_JD,
    UNDER_TOKEN,
    Game,
    get_card_suit,
    turns,
)
from sheepshead.search.decisions import is_private_decision
from sheepshead.search.determinizer import Determinizer
from sheepshead.search.world_pool import deal_world, hand_steps


def _play_nodes(mode, seeds):
    """Every play decision of randomly played hands, most of them picked:
    (game, observer, public record), the game stopped at the decision."""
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
