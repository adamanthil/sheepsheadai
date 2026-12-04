"""Every world the determinizer deals must be one the real hand could have been
played in: replaying the public record in it is legal at every step. A world
that fails costs the search a slow rebuild of its whole pool."""

import random
from collections import deque

import pytest

from sheepshead.game import (
    ACTION_IDS,
    ACTIONS,
    PARTNER_BY_CALLED_ACE,
    PARTNER_BY_JD,
    Game,
    get_card_suit,
    turns,
)
from sheepshead.search.determinizer import Determinizer
from sheepshead.search.ismcts import (
    ISMCTSTeacher,
    PrivateDecision,
    is_private_decision,
    replay_events,
)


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
    world = ISMCTSTeacher._fresh_world(game, deal)
    bury, under = deque(deal["bury"]), deal["under_card"]
    own = deque(discards or ())
    for event in replay_events(game, world, public, observer):
        player = world.players[event.seat - 1]
        valid = player.get_valid_action_ids()
        if isinstance(event, PrivateDecision):
            action_id = (
                own.popleft()
                if discards
                else ISMCTSTeacher._forced_private(valid, bury, under)
            )
        else:
            action_id = event.action_id
        if action_id not in valid:
            return event.seat, action_id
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
