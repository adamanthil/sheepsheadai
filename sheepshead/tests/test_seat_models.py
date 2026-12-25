"""SeatModels.encode_rows: rows with the same observation and memory are
encoded once and their output shared."""

import torch

from sheepshead.agent.observation import observation_for
from sheepshead.agent.ppo import PPOAgent
from sheepshead.game import ACTIONS, Game
from sheepshead.search.seat_models import SeatModels
from sheepshead.tests.ppo_test_helpers import seed_all


def _agent():
    seed_all(0)
    return PPOAgent(len(ACTIONS), arch="perceiver-recall-v2")


def test_repeated_rows_get_the_output_of_encoding_each():
    agent = _agent()
    models = SeatModels(agent)
    states = [observation_for(Game(seed=s).players[0], agent) for s in (1, 2)]
    memory = torch.randn(2, agent.state_size)
    rows = [0, 1, 0, 0, 1]
    shared = models.encode_rows(agent, [states[i] for i in rows], memory[rows])
    with torch.no_grad():
        alone = [
            agent.encoder.encode_batch([states[i]], memory_in=memory[i : i + 1])
            for i in (0, 1)
        ]
    for key, value in shared.items():
        if not isinstance(value, torch.Tensor):
            continue
        assert value.shape[0] == len(rows)
        for row, i in enumerate(rows):
            torch.testing.assert_close(value[row], alone[i][key][0])


def test_the_same_observation_from_another_memory_is_encoded_apart():
    agent = _agent()
    models = SeatModels(agent)
    state = observation_for(Game(seed=1).players[0], agent)
    memory = torch.randn(2, agent.state_size)
    out = models.encode_rows(agent, [state, state], memory)
    assert not torch.equal(out["memory_out"][0], out["memory_out"][1])


def test_distinct_rows_take_the_plain_batch():
    agent = _agent()
    models = SeatModels(agent)
    states = [observation_for(Game(seed=s).players[0], agent) for s in (1, 2, 3)]
    memory = torch.zeros(3, agent.state_size)
    out = models.encode_rows(agent, states, memory)
    with torch.no_grad():
        plain = agent.encoder.encode_batch(states, memory_in=memory)
    for key, value in out.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, plain[key])
