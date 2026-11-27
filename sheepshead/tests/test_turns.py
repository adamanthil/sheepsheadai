"""The shared game driver (``game.turns``) and the agents' side of a trick
end (``observation.observe_trick_end``)."""

import random

import pytest

from sheepshead.agent.observation import observe_trick_end
from sheepshead.game import PARTNER_BY_CALLED_ACE, PARTNER_BY_JD, Game, turns


def _nested(game, choose):
    """The loop every driver used to write out."""
    log = []
    while not game.is_done():
        for player in game.players:
            valid = player.get_valid_action_ids()
            while valid:
                action = choose(valid)
                log.append((player.position, action))
                player.act(action)
                valid = player.get_valid_action_ids()
    return log


@pytest.mark.parametrize("mode", [PARTNER_BY_CALLED_ACE, PARTNER_BY_JD])
def test_turns_is_the_nested_loop_and_one_seat_acts_at_a_time(mode):
    for seed in range(150):
        rng_a, rng_b = random.Random(seed), random.Random(seed)
        reference = _nested(
            Game(partner_selection_mode=mode, seed=seed),
            lambda valid: rng_a.choice(sorted(valid)),
        )
        game = Game(partner_selection_mode=mode, seed=seed)
        log = []
        for player, valid in turns(game):
            # Exactly one seat has a legal action at any decision.
            assert [p.position for p in game.players if p.get_valid_action_ids()] == [
                player.position
            ]
            action = rng_b.choice(sorted(valid))
            log.append((player.position, action))
            player.act(action)
        assert log == reference and game.is_done()


def test_leaving_early_is_a_break():
    game = Game(partner_selection_mode=PARTNER_BY_JD, seed=1)
    for count, (player, valid) in enumerate(turns(game), start=1):
        player.act(min(valid))
        if count == 3:
            break
    assert not game.is_done()


class _Recorder:
    def __init__(self):
        self.seen = []

    def observe(self, state, player_id):
        self.seen.append((player_id, int(state["current_trick"])))


def _play(agent_at, after_last_trick):
    game = Game(partner_selection_mode=PARTNER_BY_JD, seed=4)
    rng = random.Random(4)
    ends = 0
    for player, valid in turns(game):
        player.act(rng.choice(sorted(valid)))
        ends += observe_trick_end(game, agent_at, after_last_trick=after_last_trick)
    return ends


def test_every_seat_observes_each_completed_trick_once():
    one = _Recorder()
    assert _play(one, after_last_trick=True) == 6
    # Six tricks, five seats each, the completed trick's index in the state.
    assert one.seen == [(seat, trick) for trick in range(6) for seat in range(1, 6)]
    skipped = _Recorder()
    assert _play(skipped, after_last_trick=False) == 5
    assert skipped.seen == one.seen[:25]


def test_per_seat_agents_observe_their_own_seat():
    agents = {seat: _Recorder() for seat in range(1, 6)}
    _play(lambda position: agents[position], after_last_trick=True)
    for seat, agent in agents.items():
        assert [s for s, _ in agent.seen] == [seat] * 6
