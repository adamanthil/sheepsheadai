"""Renaming the fail suits of a saved game: the renamed rows are the rows
the renamed game would have written."""

import random

import numpy as np
import pytest

from sheepshead.agent.observation import (
    last_trick_observation_for,
    last_trick_oracle_observation_for,
    observation_for,
    oracle_observation_for,
)
from sheepshead.game import (
    ACTION_IDS,
    ACTIONS,
    DECK,
    PARTNER_BY_CALLED_ACE,
    TRUMP,
    turns,
)
from sheepshead.tests.distill_test_helpers import (
    as_targeted,
    fresh_agent,
    generate_game,
)
from sheepshead.training.distill_corpus import corpus_game
from sheepshead.training.suit_renaming import (
    FAIL_SUIT_RENAMINGS,
    PER_ACTION_FIELDS,
    rename_action,
    rename_card,
    rename_episode,
)

SEED = 7  # the seed distill_test_helpers.worker_state plays under
GAMES = range(8)


@pytest.fixture(scope="module")
def corpus():
    """An untrained agent and the games it plays, targeted."""
    agent = fresh_agent()
    games = [
        as_targeted(
            generate_game(agent, game_idx=i, collect_oracle=True, search_calls=True)[
                "episodes"
            ]
        )
        for i in GAMES
    ]
    rows = [e for eps in games for ep in eps for e in ep if e["kind"] == "action"]
    assert any(e["state"]["called_card_id"] for e in rows)
    assert any(e.get("conv_cs_ids") for e in rows)
    return agent, games


def _rename_deal(game, renaming):
    """Rename the fail suits of a deal nobody has acted on yet, in place."""

    def renamed(cards):
        return [rename_card(card, renaming) for card in cards]

    game.deck = renamed(game.deck)
    game.blind = renamed(game.blind)
    for player in game.players:
        player.initial_hand = renamed(player.initial_hand)
        player.hand = renamed(player.hand)


def _replay(agent, game_idx, episodes, renaming):
    """The game played again from the renamed deal by the renamed actions:
    each seat's (kind, state, oracle state, legal actions) stream."""
    game, _ = corpus_game(SEED, game_idx, PARTNER_BY_CALLED_ACE)
    _rename_deal(game, renaming)
    actions = [
        iter(
            [rename_action(e["action"], renaming) for e in ep if e["kind"] == "action"]
        )
        for ep in episodes
    ]
    streams = [[] for _ in episodes]
    for player, valid in turns(game):
        streams[player.position - 1].append(
            (
                "action",
                observation_for(player, agent),
                oracle_observation_for(player, agent),
                set(valid),
            )
        )
        player.act(next(actions[player.position - 1]))
        if game.was_trick_just_completed and not game.is_done():
            for seat in game.players:
                streams[seat.position - 1].append(
                    (
                        "observation",
                        last_trick_observation_for(seat, agent),
                        last_trick_oracle_observation_for(seat, agent),
                        None,
                    )
                )
    return streams


def _assert_same_observation(got, want):
    if want is None:
        assert got is None
        return
    assert got.keys() == want.keys()
    for name in want:
        a, b = np.asarray(got[name]), np.asarray(want[name])
        assert a.dtype == b.dtype, name
        np.testing.assert_array_equal(a, b, err_msg=name)


def test_renamings_permute_the_deck_and_the_actions():
    assert len(FAIL_SUIT_RENAMINGS) == 6
    assert all(a == b for a, b in FAIL_SUIT_RENAMINGS[0].items())
    for renaming in FAIL_SUIT_RENAMINGS:
        assert {rename_card(c, renaming) for c in DECK} == set(DECK)
        assert all(rename_card(c, renaming) == c for c in TRUMP)
        ids = {rename_action(a, renaming) for a in range(1, len(ACTIONS) + 1)}
        assert ids == set(range(1, len(ACTIONS) + 1))


def test_rename_action_moves_only_fail_suits():
    swap = {"C": "S", "S": "C", "H": "H"}
    for before, after in (
        ("CALL AC UNDER", "CALL AS UNDER"),
        ("CALL 10S", "CALL 10C"),
        ("UNDER QC", "UNDER QC"),
        ("PLAY UNDER", "PLAY UNDER"),
        ("ALONE", "ALONE"),
    ):
        assert rename_action(ACTION_IDS[before], swap) == ACTION_IDS[after]


@pytest.mark.parametrize("renaming", FAIL_SUIT_RENAMINGS, ids=str)
def test_renamed_rows_are_the_renamed_games(corpus, renaming):
    """Every observation and legal set matches a replay of the renamed deal,
    so no field that names a card or an action is left out."""
    agent, games = corpus
    for game_idx, episodes in zip(GAMES, games):
        streams = _replay(agent, game_idx, episodes, renaming)
        for episode, stream in zip(episodes, streams):
            renamed = rename_episode(episode, renaming)
            assert len(renamed) == len(stream)
            for event, (kind, state, oracle, valid) in zip(renamed, stream):
                assert event["kind"] == kind
                _assert_same_observation(event["state"], state)
                _assert_same_observation(event["oracle_state"], oracle)
                if kind == "action":
                    assert event["valid_actions"] == valid
                    assert event["action"] in valid


def test_recorded_values_follow_their_actions(corpus):
    _, games = corpus
    for episode in (ep for eps in games for ep in eps):
        for renaming in FAIL_SUIT_RENAMINGS:
            for old, new in zip(episode, rename_episode(episode, renaming)):
                if old["kind"] != "action":
                    continue
                assert old.keys() == new.keys()
                for name in PER_ACTION_FIELDS:
                    if old.get(name) is None:
                        assert new.get(name) is None
                        continue
                    was = dict(zip(sorted(old["valid_actions"]), old[name]))
                    now = dict(zip(sorted(new["valid_actions"]), new[name]))
                    assert now == {
                        rename_action(a, renaming): v for a, v in was.items()
                    }


def test_every_per_action_field_is_renamed(corpus):
    """A list as long as the legal set that the module does not know of is a
    field it would leave in the old order."""
    _, games = corpus
    known = {*PER_ACTION_FIELDS, "conv_cs_ids"}
    fixed = {"points_label", "seen_trump_mask_label"}
    for event in (e for eps in games for ep in eps for e in ep):
        lists = {k for k, v in event.items() if isinstance(v, (list, np.ndarray))}
        assert lists <= known | fixed


def test_renaming_leaves_the_episode_alone_and_undoes(corpus):
    _, games = corpus
    episode = max((ep for eps in games for ep in eps), key=len)

    def written(events):  # sets print in no fixed order
        return repr(
            [
                {k: sorted(v) if isinstance(v, set) else v for k, v in e.items()}
                for e in events
            ]
        )

    before = written(episode)
    renaming = random.Random(0).choice(FAIL_SUIT_RENAMINGS[1:])
    back = {new: old for old, new in renaming.items()}
    assert written(rename_episode(rename_episode(episode, renaming), back)) == before
    assert written(episode) == before
