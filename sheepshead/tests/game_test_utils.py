"""Shared helpers for the Game-engine test suite.

Not collected by pytest (no ``test_`` prefix). Provides fixed-deal game
construction and a scripted-action driver so scenario tests can assert
hand-computed expectations against fully deterministic games, a seeded
random game, and a decision's stored row.
"""

import random

from sheepshead.game import ACTION_IDS, DECK, Game, turns


def make_game(hands, blind, **kwargs):
    """Build a Game with exactly the given five 6-card hands and 2-card blind.

    The Game is constructed normally (seed=0) and then the deal is overridden,
    which is safe because dealing is pure list assignment in ``Game.__init__``.
    Validates the deal is a partition of the 32-card deck.
    """
    cards = [c for h in hands for c in h] + list(blind)
    assert len(hands) == 5 and all(len(h) == 6 for h in hands), "need five 6-card hands"
    assert len(blind) == 2, "blind must be 2 cards"
    assert sorted(cards) == sorted(DECK), (
        f"deal is not a deck partition (missing {set(DECK) - set(cards)}, "
        f"dup/extra {sorted(c for c in cards if cards.count(c) > 1 or c not in DECK)})"
    )
    game = Game(seed=0, **kwargs)
    for player, hand in zip(game.players, hands):
        player.initial_hand = list(hand)
        player.hand = list(hand)
    game.blind = list(blind)
    return game


def act(game, position, action_name):
    """Have the seat at ``position`` perform the named action, asserting it is
    currently legal (and that no other action path silently rejects it)."""
    player = game.players[position - 1]
    action_id = ACTION_IDS[action_name]
    valid = player.get_valid_action_ids()
    assert action_id in valid, (
        f"P{position}: {action_name!r} not legal; legal now: {sorted(a for a in valid)}"
    )
    assert player.act(action_id) is True
    return player


def run_script(game, script):
    """Run a list of (position, action_name) steps through ``act``."""
    for position, action_name in script:
        act(game, position, action_name)


def valid_action_names(game, position):
    """The set of legal action strings for a seat right now."""
    player = game.players[position - 1]
    from sheepshead.game import ACTION_LOOKUP

    return {ACTION_LOOKUP[a] for a in player.get_valid_action_ids()}


def sole_actor(game):
    """Position (1-5) of the unique seat with any legal action, asserting
    exactly one seat can act (the engine's turn invariant)."""
    actors = [p.position for p in game.players if p.get_valid_action_ids()]
    assert len(actors) == 1, f"expected exactly one actor, got {actors}"
    return actors[0]


def decision_row(game, seat):
    """What a stored decision row keeps of the position for ``seat``: its
    observed state and the full-information oracle state."""
    player = game.players[seat - 1]
    return {
        "state": player.get_state_dict(),
        "oracle_state": player.get_oracle_state_dict(),
    }


def play_random_game(seed: int, mode: int, on_decision=None):
    """A full game of uniformly random legal actions. Returns the game and
    one oracle event stream per seat, in the dataset schema of
    ``pretrain_oracle generate`` (``obs`` + ``is_action``): the seat's
    decisions, with a last-trick frame after every completed trick."""
    rng = random.Random(seed)
    game = Game(partner_selection_mode=mode, seed=seed)
    streams = {
        seat: {"obs": [], "is_action": []} for seat in range(1, len(game.players) + 1)
    }
    for player, valid in turns(game):
        if on_decision is not None:
            on_decision(game, player)
        stream = streams[player.position]
        stream["obs"].append(player.get_oracle_state_dict())
        stream["is_action"].append(True)
        player.act(rng.choice(sorted(valid)))
        if game.was_trick_just_completed and not game.is_done():
            for seat in game.players:
                frames = streams[seat.position]
                frames["obs"].append(seat.get_last_trick_oracle_state_dict())
                frames["is_action"].append(False)
    return game, streams
