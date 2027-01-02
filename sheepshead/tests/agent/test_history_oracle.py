"""The history oracle (Sheepshead_2.0_Plan_202611 section 2): the
feed-forward card-location layout, its selection by architecture, the
layout guard on checkpoint loads, and the event-frame plumbing that lets a
frameless oracle skip the post-trick observations."""

import random
from types import SimpleNamespace

import pytest
import torch

from sheepshead.agent.architectures.registry import get_spec
from sheepshead.agent.oracle import (
    HistoryOracleValueNetwork,
    OracleValueNetwork,
    load_oracle_state,
)
from sheepshead.agent.ppo import PPOAgent, load_agent
from sheepshead.game import ACTIONS, PARTNER_BY_CALLED_ACE, PARTNER_BY_JD
from sheepshead.rl.pfsp_runtime import play_population_game
from sheepshead.search.ismcts import ISMCTSConfig, ISMCTSTeacher
from sheepshead.search.oracle_streams import OracleStreams
from sheepshead.tests.core.test_card_locations import play_random_game
from sheepshead.tests.ppo_test_helpers import play_episodes
from sheepshead.tests.search.test_ismcts_oracle_leaves import _to_first_play_node
from sheepshead.tests.seeding import seed_all
from sheepshead.training import pretrain_oracle

pytestmark = pytest.mark.slow

V2 = "perceiver-recall-v2"
V2_GRU = "perceiver-recall-v2-gru-oracle"


def _streams(seed=3, mode=PARTNER_BY_CALLED_ACE):
    _, streams = play_random_game(seed, mode)
    return list(streams.values())


def _decision_mask(streams, values):
    mask = torch.zeros_like(values, dtype=torch.bool)
    for b, stream in enumerate(streams):
        for t, is_action in enumerate(stream["is_action"]):
            mask[b, t] = is_action
    return mask


# --------------------------------------------------------------------------- #
# The network
# --------------------------------------------------------------------------- #
def test_layout_is_33_tokens_and_smaller_than_the_recurrent_oracle():
    history = HistoryOracleValueNetwork(use_aux_heads=True)
    recurrent = OracleValueNetwork(use_aux_heads=True)
    assert history.encoder.TOKEN_COUNT == 33
    n_history = sum(p.numel() for p in history.parameters())
    n_recurrent = sum(p.numel() for p in recurrent.parameters())
    assert n_history == 357_444
    assert n_history < 0.6 * n_recurrent
    assert not history.uses_event_frames and recurrent.uses_event_frames
    obs = _streams()[0]["obs"][:1]
    tokens, mask = history.encoder.encode_rows(obs)
    assert tokens.shape == (1, 33, history.encoder.d_token_dim)
    assert bool(mask.all())


def test_a_row_is_valued_alone_and_empty_rows_are_skipped():
    """No recurrence: a decision's value does not depend on the rows around
    it, and the post-trick frames may be None."""
    seed_all(0)
    net = HistoryOracleValueNetwork(use_aux_heads=True).eval()
    streams = _streams()
    full = [s["obs"] for s in streams]
    decisions_only = [
        [ob if is_action else None for ob, is_action in zip(s["obs"], s["is_action"])]
        for s in streams
    ]
    with torch.no_grad():
        v_full, _ = net.forward_sequences_full(full)
        v_sparse, trunk_sparse = net.forward_sequences_full(decisions_only)
        mask = _decision_mask(streams, v_full)
        assert v_sparse.shape == v_full.shape
        assert torch.allclose(v_full[mask], v_sparse[mask], atol=1e-5)
        assert float(v_sparse[~mask].abs().max()) == 0.0
        assert float(trunk_sparse[~mask].abs().max()) == 0.0
        alone = net.forward_sequences([[full[2][0]]])
        assert float((alone[0, 0] - v_full[2, 0]).abs()) < 1e-5
        empty = net.forward_sequences([[None, None], [None]])
        assert empty.shape == (2, 2) and float(empty.abs().max()) == 0.0


def test_value_and_aux_losses_train_every_parameter():
    seed_all(1)
    net = HistoryOracleValueNetwork(use_aux_heads=True)
    streams = _streams(seed=5, mode=PARTNER_BY_JD) + _streams(seed=6)
    seqs = [
        [ob if is_action else None for ob, is_action in zip(s["obs"], s["is_action"])]
        for s in streams
    ]
    values, trunk = net.forward_sequences_full(seqs)
    mask = _decision_mask(streams, values)
    membership, points = net.aux_losses(trunk, seqs, mask)
    (values[mask].pow(2).mean() + membership + points).backward()
    silent = [
        name
        for name, p in net.named_parameters()
        if p.grad is None or float(p.grad.abs().sum()) == 0.0
    ]
    # Embedding rows for values a short sample never shows still get a
    # (zero-row) gradient tensor; a parameter with no gradient at all would
    # be a module the forward never reaches.
    assert silent == []


# --------------------------------------------------------------------------- #
# Selection and loading
# --------------------------------------------------------------------------- #
def test_the_architecture_names_the_oracle_layout():
    assert get_spec(V2).build_oracle is HistoryOracleValueNetwork
    assert get_spec(V2_GRU).build_oracle is OracleValueNetwork
    assert get_spec("perceiver-recall").build_oracle is OracleValueNetwork
    history = PPOAgent(len(ACTIONS), critic_mode="oracle", arch=V2)
    control = PPOAgent(len(ACTIONS), critic_mode="oracle", arch=V2_GRU)
    assert isinstance(history.oracle_critic, HistoryOracleValueNetwork)
    assert isinstance(control.oracle_critic, OracleValueNetwork)
    # Answered off the spec, so a limited-mode worker agent knows too.
    assert not PPOAgent(len(ACTIONS), arch=V2).oracle_uses_event_frames
    assert PPOAgent(len(ACTIONS), arch=V2_GRU).oracle_uses_event_frames


def test_the_control_architecture_shares_every_policy_tensor(tmp_path):
    seed_all(2)
    history = PPOAgent(len(ACTIONS), arch=V2)
    seed_all(2)
    control = PPOAgent(len(ACTIONS), arch=V2_GRU)
    for name in ("encoder", "actor", "critic"):
        a = getattr(history, name).state_dict()
        b = getattr(control, name).state_dict()
        assert list(a) == list(b)
        assert all(torch.equal(a[k], b[k]) for k in a), name


def test_a_checkpoint_of_the_other_layout_is_refused():
    history = HistoryOracleValueNetwork(use_aux_heads=True)
    recurrent = OracleValueNetwork(use_aux_heads=True)
    with pytest.raises(RuntimeError, match="does not fit"):
        load_oracle_state(history, recurrent.state_dict())
    with pytest.raises(RuntimeError, match="does not fit"):
        load_oracle_state(recurrent, history.state_dict())


def test_aux_heads_may_differ_between_checkpoint_and_network():
    headed = HistoryOracleValueNetwork(use_aux_heads=True)
    headless = HistoryOracleValueNetwork(use_aux_heads=False)
    missing, unexpected = load_oracle_state(headed, headless.state_dict())
    assert missing and not unexpected
    assert all(k.startswith(("team_membership.", "team_points.")) for k in missing)
    missing, unexpected = load_oracle_state(headless, headed.state_dict())
    assert unexpected and not missing
    for key, value in headless.state_dict().items():
        assert torch.equal(value, headed.state_dict()[key])


def test_agent_save_and_load_round_trip_the_history_oracle(tmp_path):
    seed_all(3)
    agent = PPOAgent(len(ACTIONS), critic_mode="oracle", arch=V2, oracle_aux_heads=True)
    path = str(tmp_path / "v2.pt")
    agent.save(path)
    back = load_agent(path)
    assert isinstance(back.oracle_critic, HistoryOracleValueNetwork)
    for key, value in agent.oracle_critic.state_dict().items():
        assert torch.equal(value, back.oracle_critic.state_dict()[key])
    # A worker refresh payload with the other layout's oracle must not
    # half-load.
    other = PPOAgent(len(ACTIONS), critic_mode="oracle", arch=V2_GRU)
    payload = {
        "encoder_state_dict": other.encoder.state_dict(),
        "actor_state_dict": other.actor.state_dict(),
        "critic_state_dict": other.critic.state_dict(),
        "oracle_state_dict": other.oracle_critic.state_dict(),
    }
    with pytest.raises(RuntimeError, match="does not fit"):
        back.load_network_states(payload)


# --------------------------------------------------------------------------- #
# Collection and the update
# --------------------------------------------------------------------------- #
def _collect(agent, **kwargs):
    opponents = [SimpleNamespace(agent=agent)] * 4
    _, events, _, _, _ = play_population_game(
        agent,
        opponents,
        PARTNER_BY_CALLED_ACE,
        training_agent_position=2,
        reward_mode="terminal",
        collect_oracle=True,
        game_seed=17,
        **kwargs,
    )
    return events


def test_collection_stores_frames_only_for_an_oracle_that_reads_them():
    seed_all(4)
    history = PPOAgent(len(ACTIONS), arch=V2)
    control = PPOAgent(len(ACTIONS), arch=V2_GRU)
    for agent, wants_frames in ((history, False), (control, True)):
        events = _collect(agent)
        observations = [e for e in events if e["kind"] == "observation"]
        actions = [e for e in events if e["kind"] == "action"]
        assert observations and actions
        assert all(
            e["oracle_state"]["card_locations"].shape == (32, 5) for e in actions
        )
        # The key is always there; only the frame is withheld.
        assert all("oracle_state" in e for e in observations)
        assert all(
            (e["oracle_state"] is not None) == wants_frames for e in observations
        )
        agent.reset_storage()
        agent.store_episode_events(events)
        stored = [e for e in agent.events if e["kind"] == "observation"]
        assert all("oracle_state" in e for e in stored)
    forced = _collect(history, oracle_event_frames=True)
    assert all(
        e["oracle_state"] is not None for e in forced if e["kind"] == "observation"
    )


def test_update_trains_the_history_oracle_on_decision_rows_alone():
    seed_all(5)
    agent = PPOAgent(len(ACTIONS), critic_mode="oracle", arch=V2, oracle_aux_heads=True)
    play_episodes(agent, 6, collect_oracle=True, seed0=50)
    assert all(
        e["oracle_state"] is None for e in agent.events if e["kind"] == "observation"
    )
    before = {k: v.clone() for k, v in agent.oracle_critic.state_dict().items()}
    stats = agent.update(epochs=1, batch_size=8)
    assert stats["oracle"] is not None and "ev_oracle" in stats["oracle"]
    after = agent.oracle_critic.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)


def test_a_missing_decision_state_is_an_error_not_a_skip():
    seed_all(6)
    agent = PPOAgent(len(ACTIONS), critic_mode="oracle", arch=V2)
    play_episodes(agent, 2, collect_oracle=True, seed0=60)
    victim = next(e for e in agent.events if e["kind"] == "action")
    victim["oracle_state"] = None
    with pytest.raises(ValueError, match="action event"):
        agent.update(epochs=1, batch_size=8)


def test_a_recurrent_oracle_still_requires_every_frame():
    seed_all(7)
    agent = PPOAgent(len(ACTIONS), critic_mode="oracle", arch=V2_GRU)
    play_episodes(agent, 2, collect_oracle=True, seed0=70)
    victim = next(e for e in agent.events if e["kind"] == "observation")
    victim["oracle_state"] = None
    with pytest.raises(ValueError, match="every event"):
        agent.update(epochs=1, batch_size=8)


# --------------------------------------------------------------------------- #
# Search leaves
# --------------------------------------------------------------------------- #
def test_search_evaluates_history_leaves_without_capturing_a_stream():
    seed_all(8)
    agent = PPOAgent(len(ACTIONS), critic_mode="oracle", arch=V2)
    game, observer, forced_public = _to_first_play_node(agent)
    teacher = ISMCTSTeacher(
        agent, ISMCTSConfig(iters={h: 16 for h in ("pick", "partner", "bury", "play")})
    )
    seen = []
    forward = agent.oracle_critic.forward_sequences

    def spy(seqs, device=None):
        seen.extend(len(seq) for seq in seqs)
        return forward(seqs, device=device)

    agent.oracle_critic.forward_sequences = spy
    result = teacher.search(game, observer, forced_public, random.Random(1))
    assert result["ok"]
    assert teacher.oracle_leaves() and not OracleStreams(True, agent).records
    # Every leaf stream is the leaf state alone.
    assert seen and set(seen) == {1}


# --------------------------------------------------------------------------- #
# Pretraining
# --------------------------------------------------------------------------- #
def test_one_dataset_fits_either_layout(tmp_path):
    torch.manual_seed(0)
    ckpt = tmp_path / "seed.pt"
    PPOAgent(len(ACTIONS), arch=V2).save(str(ckpt))
    dataset = tmp_path / "dataset.pt"
    assert (
        pretrain_oracle.main(
            [
                "generate",
                "--ckpt",
                str(ckpt),
                "--episodes",
                "4",
                "--workers",
                "1",
                "--out",
                str(dataset),
            ]
        )
        == 0
    )
    data = torch.load(dataset, weights_only=False)
    assert data["arch"] == V2
    episode = data["episodes"][0]
    # Frames are stored although this architecture's own oracle skips them.
    assert not all(episode["is_action"])
    assert all(ob is not None for ob in episode["obs"])
    for arch, cls in ((None, HistoryOracleValueNetwork), (V2_GRU, OracleValueNetwork)):
        out = tmp_path / f"oracle_{arch}.pt"
        argv = [
            "pretrain",
            "--dataset",
            str(dataset),
            "--max-epochs",
            "1",
            "--batch-size",
            "4",
            "--out",
            str(out),
        ]
        if arch:
            argv += ["--arch", arch]
        assert pretrain_oracle.main(argv) == 0
        net = cls(use_aux_heads=True)
        net.load_state_dict(torch.load(out, weights_only=True), strict=True)
