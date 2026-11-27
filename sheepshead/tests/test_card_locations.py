"""The oracle's card-location table (``Player.get_card_locations``): every
card located at every decision, and the table equal to an independent
rebuild from the hero's own event stream."""

import random

import numpy as np

from sheepshead.game import (
    COL_LOCATION,
    COL_ORDER,
    COL_SEAT,
    COL_TRICK,
    COL_UNDER,
    DECK,
    DECK_IDS,
    LOC_BLIND,
    LOC_BURY,
    LOC_HAND,
    LOC_NONE,
    LOC_PLAYED,
    LOC_TRICK,
    LOC_UNDER,
    PARTNER_BY_CALLED_ACE,
    PARTNER_BY_JD,
    UNDER_TOKEN,
    Game,
)
from sheepshead.research.oracle_history_probe import build_card_locations

GAMES_PER_MODE = 400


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
    while not game.is_done():
        for player in game.players:
            valid = player.get_valid_action_ids()
            while valid:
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
                valid = player.get_valid_action_ids()
    return game, streams


def test_every_card_is_located_once_and_where_the_game_holds_it():
    seen = {"alone": 0, "leaster": 0, "under_held": 0, "under_played": 0, "bury": 0}

    def check(game, player):
        table = player.get_card_locations()
        assert table.shape == (len(DECK), 5) and table.dtype == np.uint8
        assert (table[:, COL_LOCATION] != LOC_NONE).all()

        def rel(seat):
            return ((seat - player.position) % 5) + 1

        def row(card):
            return table[DECK_IDS[card] - 1]

        picker_rel = rel(game.picker) if game.picker else 0
        for seat in game.players:
            for card in seat.hand:
                assert tuple(row(card)[:COL_UNDER]) == (
                    LOC_HAND,
                    rel(seat.position),
                    0,
                    0,
                )
        for card in game.bury:
            assert tuple(row(card)[:COL_UNDER]) == (LOC_BURY, picker_rel, 0, 0)
        if game.is_leaster or not game.picker:
            for card in game.blind:
                assert tuple(row(card)[:COL_UNDER]) == (LOC_BLIND, 0, 0, 0)
        played_under = any(UNDER_TOKEN in trick for trick in game.history)
        for trick_index, trick in enumerate(game.history):
            for seat, card in enumerate(trick, start=1):
                if not card:
                    continue
                if card == UNDER_TOKEN:
                    card = game.under_card
                assert row(card)[COL_LOCATION] == (
                    LOC_TRICK if trick_index == game.current_trick else LOC_PLAYED
                )
                assert row(card)[COL_SEAT] == rel(seat)
                assert row(card)[COL_TRICK] == trick_index + 1
                assert (
                    row(card)[COL_ORDER] == ((seat - game.leaders[trick_index]) % 5) + 1
                )
        under_flags = table[:, COL_UNDER]
        if game.under_card:
            assert under_flags.sum() == 1 and row(game.under_card)[COL_UNDER] == 1
            if not played_under:
                assert tuple(row(game.under_card)[:COL_UNDER]) == (
                    LOC_UNDER,
                    picker_rel,
                    0,
                    0,
                )
            seen["under_played" if played_under else "under_held"] += 1
        else:
            assert under_flags.sum() == 0
        seen["alone"] += int(game.alone_called)
        seen["leaster"] += int(game.is_leaster)
        seen["bury"] += int(len(game.bury) == 2)

    for mode in (PARTNER_BY_CALLED_ACE, PARTNER_BY_JD):
        for seed in range(GAMES_PER_MODE):
            play_random_game(seed, mode, on_decision=check)
    assert all(seen.values()), seen


def test_table_equals_the_rebuild_from_the_event_stream():
    """The probe that motivated the layout rebuilt the table from each
    hero's oracle event stream; the game-side table must be bit-equal to it
    at every decision (Sheepshead_2.0_Plan_202611 section 5, table gate)."""
    decisions = 0
    kinds = {"alone": 0, "leaster": 0, "under": 0}
    for mode in (PARTNER_BY_CALLED_ACE, PARTNER_BY_JD):
        for seed in range(GAMES_PER_MODE):
            game, streams = play_random_game(seed, mode)
            kinds["alone"] += int(game.alone_called)
            kinds["leaster"] += int(game.is_leaster)
            kinds["under"] += int(game.is_called_under)
            for stream in streams.values():
                rebuilt = build_card_locations(stream)
                for obs, is_action, table in zip(
                    stream["obs"], stream["is_action"], rebuilt
                ):
                    if not is_action:
                        assert table is None
                        continue
                    np.testing.assert_array_equal(obs["card_locations"], table)
                    decisions += 1
    assert decisions > 20_000 and all(kinds.values()), (decisions, kinds)
