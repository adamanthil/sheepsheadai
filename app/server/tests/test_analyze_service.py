"""Service-level tests for the analyze simulation."""

from __future__ import annotations

import pytest

from server.api.schemas import AnalyzePickRequest, AnalyzeSimulateRequest
from server.config import get_settings


@pytest.fixture
def analyze_env(monkeypatch, tmp_path):
    """Hermetic settings for direct service calls (no app, no checkpoint):
    load_agent is patched per-test, but get_settings still needs a model
    path that exists."""
    model_file = tmp_path / "model.pt"
    model_file.write_bytes(b"stub checkpoint")
    monkeypatch.setenv("SHEEPSHEAD_MODEL_PATH", str(model_file))
    monkeypatch.setenv("SHEEPSHEAD_MODEL_LABEL", "test-model")
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@127.0.0.1:1/test")
    monkeypatch.setenv("ENV", "development")
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


def _no_aux_agent(monkeypatch):
    """An agent whose critic has no auxiliary heads (``use_aux_heads=False``);
    no registered architecture is built that way, so the spec is derived."""
    import dataclasses

    from sheepshead.agent.architectures.critics import RecurrentCriticNetwork
    from sheepshead.agent.architectures.registry import ARCHITECTURES, get_spec
    from sheepshead.agent.ppo import PPOAgent
    from sheepshead.game import ACTIONS

    spec = dataclasses.replace(
        get_spec("full"),
        name="full-no-aux",
        build_critic=lambda enc: RecurrentCriticNetwork(
            d_card=enc.d_card_dim, d_model=enc.d_model, use_aux_heads=False
        ),
        has_aux_heads=False,
    )
    monkeypatch.setitem(ARCHITECTURES, spec.name, spec)
    return PPOAgent(len(ACTIONS), arch=spec.name)


def test_simulate_with_no_aux_critic(analyze_env, monkeypatch):
    """Critics without auxiliary heads must
    simulate cleanly with every aux-derived field left None, instead of
    crashing on the missing critic_adapter."""
    import server.services.analyze as analyze_mod

    agent = _no_aux_agent(monkeypatch)
    monkeypatch.setattr(analyze_mod, "load_agent", lambda path: agent)

    resp = analyze_mod.simulate_game(AnalyzeSimulateRequest(seed=7, deterministic=True))

    assert resp.trace, "expected at least one simulated decision"
    for step in resp.trace:
        assert step.winProb is None
        assert step.expectedFinalReturn is None
        assert step.secretPartnerProb is None
        assert step.pointEstimates is None
        assert step.pointActuals is None
        assert step.trumpSeenMask is None
        assert step.unseenTrumpHigherThanHandProb is None
        assert step.unseenTrumpHigherThanHandActual is None
        # Non-aux essentials still populated
        assert step.probabilities
        assert step.valueEstimate == step.valueEstimate  # not NaN
        assert step.memoryNorm is not None

    # Memory drift: a None distance can only happen on a seat's first
    # decision (zero memory going in); afterwards the seat's own previous
    # encode guarantees non-zero memory, so a distance is always reported.
    seen_seats: set[int] = set()
    for step in resp.trace:
        if step.seat in seen_seats:
            assert step.memoryCosineDistance is not None
        seen_seats.add(step.seat)
    # The very first decision of the game always starts from zero memory.
    assert resp.trace[0].memoryCosineDistance is None

    # Trick-completion observes are tracked for every seat on every
    # completed trick (a finished game has 6 tricks x 5 seats), and by the
    # first observe every seat has already encoded at least once (it played
    # a card), so the distance is always measurable.
    assert len(resp.memoryObserves) == 30
    assert {o.trick for o in resp.memoryObserves} == set(range(6))
    for obs in resp.memoryObserves:
        assert obs.memoryCosineDistance is not None
        assert obs.memoryNorm > 0
        assert resp.trace[obs.afterStepIndex].phase == "play"

    # No aux heads -> no calibration rollup.
    assert resp.calibration is None


def test_simulate_calibration_summary(analyze_env, monkeypatch):
    """With aux heads, a finished game gets a calibration rollup covering
    every seat that acted, with sane metric ranges."""
    import server.services.analyze as analyze_mod
    from sheepshead.agent.ppo import PPOAgent
    from sheepshead.game import ACTIONS

    agent = PPOAgent(len(ACTIONS), arch="full")
    monkeypatch.setattr(analyze_mod, "load_agent", lambda path: agent)

    resp = analyze_mod.simulate_game(AnalyzeSimulateRequest(seed=3, deterministic=True))

    cal = resp.calibration
    assert cal is not None
    acting_seats = {step.seat for step in resp.trace}
    assert {s.seat for s in cal.seats} == acting_seats
    assert 0.0 <= cal.overallBrier <= 1.0
    assert cal.overallPointsMae >= 0.0
    assert cal.trumpMaskCount > 0
    assert cal.trumpMaskAccuracy is not None
    assert 0.0 <= cal.trumpMaskAccuracy <= 1.0
    for seat_cal in cal.seats:
        assert 0.0 <= seat_cal.brierScore <= 1.0
        assert 0.0 <= seat_cal.meanWinProb <= 1.0
        assert seat_cal.decisionCount > 0


def test_simulate_with_oracle_critic(analyze_env, monkeypatch):
    """An oracle-mode agent must report a privileged value on every
    decision; a limited agent must not (covered by the no-aux-critic test's
    schema default)."""
    import server.services.analyze as analyze_mod
    from sheepshead.agent.ppo import PPOAgent
    from sheepshead.game import ACTIONS

    agent = PPOAgent(len(ACTIONS), critic_mode="oracle")
    monkeypatch.setattr(analyze_mod, "load_agent", lambda path: agent)

    resp = analyze_mod.simulate_game(
        AnalyzeSimulateRequest(seed=11, deterministic=True)
    )

    assert resp.meta.hasOracle is True
    assert resp.meta.criticMode == "oracle"
    assert resp.trace
    for step in resp.trace:
        assert step.oracleValue is not None
        assert step.oracleValue == step.oracleValue  # not NaN


def test_simulate_with_perceiver_shared_v2(analyze_env, monkeypatch):
    """Token-readout critics source their aux features from a cross-attention
    readout, not critic_adapter(features) — the simulate path must go through
    the critic's _aux_features_single seam so perceiver archs get real
    trump-tracking numbers instead of the vestigial memory vector."""
    import server.services.analyze as analyze_mod
    from sheepshead.agent.ppo import PPOAgent
    from sheepshead.game import ACTIONS

    agent = PPOAgent(len(ACTIONS), arch="perceiver-shared-v2")
    monkeypatch.setattr(analyze_mod, "load_agent", lambda path: agent)

    resp = analyze_mod.simulate_game(
        AnalyzeSimulateRequest(seed=13, deterministic=True)
    )

    assert resp.trace
    for step in resp.trace:
        assert step.winProb is not None
        assert step.trumpSeenMask is not None
        assert step.unseenTrumpHigherThanHandProb is not None
        assert step.probabilities
    assert resp.calibration is not None


def test_pick_with_perceiver_shared_v2(analyze_env, monkeypatch):
    import server.services.pick_analysis as pick_mod
    from server.api.schemas import AnalyzePickRequest
    from sheepshead.agent.ppo import PPOAgent
    from sheepshead.game import ACTIONS

    agent = PPOAgent(len(ACTIONS), arch="perceiver-shared-v2")
    monkeypatch.setattr(pick_mod, "load_agent", lambda path: agent)

    resp = pick_mod.analyze_pick(AnalyzePickRequest(seat=2, seed=3))
    assert resp.decisions
    assert resp.decisions[0].seat == 2
    assert resp.decisions[0].phase == "pick"
    assert resp.decisions[0].winProb is not None


def test_model_info_with_perceiver_shared_v2(analyze_env, monkeypatch):
    import server.services.model_info as model_info_mod
    from sheepshead.agent.ppo import PPOAgent
    from sheepshead.game import ACTIONS

    agent = PPOAgent(len(ACTIONS), arch="perceiver-shared-v2")
    monkeypatch.setattr(model_info_mod, "load_agent", lambda path: agent)
    model_info_mod._model_info.cache_clear()

    info = model_info_mod.get_model_info()
    assert info.arch == "perceiver-shared-v2"
    assert info.hasAuxHeads is True
    assert info.cardEmbeddings is not None
    assert len(info.cardEmbeddings.cards) == 33


def test_model_info_card_embeddings(analyze_env, monkeypatch):
    """The model-info payload must describe the full card table (32 cards +
    UNDER, pad row dropped) with consistent geometry shapes."""
    import server.services.model_info as model_info_mod
    from sheepshead.agent.ppo import PPOAgent
    from sheepshead.game import ACTIONS, DECK

    agent = PPOAgent(len(ACTIONS), arch="full")
    monkeypatch.setattr(model_info_mod, "load_agent", lambda path: agent)
    model_info_mod._model_info.cache_clear()

    info = model_info_mod.get_model_info()

    assert info.arch == "full"
    assert info.hasAuxHeads is True
    assert info.hasOracle is False
    emb = info.cardEmbeddings
    assert emb is not None
    assert emb.dims == 16
    assert len(emb.cards) == 33
    assert [e.card for e in emb.cards[:32]] == DECK
    assert emb.cards[32].card == "UNDER"
    assert len(emb.cosineSim) == 33 and len(emb.cosineSim[0]) == 33
    assert all(abs(emb.cosineSim[i][i] - 1.0) < 1e-5 for i in range(33))
    assert len(emb.pcaCoords) == 33 and len(emb.pcaCoords[0]) == 2
    assert len(emb.pcaExplainedVariance) == 2
    assert 0.0 < sum(emb.pcaExplainedVariance) <= 1.0 + 1e-6


def test_simulate_with_supplied_agent_skips_the_loader(analyze_env, monkeypatch):
    """A caller-supplied agent replaces the configured model without the
    service touching the loader, and replays the same deterministic game."""
    import server.services.analyze as analyze_mod
    from sheepshead.agent.ppo import PPOAgent
    from sheepshead.game import ACTIONS

    agent = PPOAgent(len(ACTIONS))
    monkeypatch.setattr(analyze_mod, "load_agent", lambda path: agent)
    req = AnalyzeSimulateRequest(seed=11, deterministic=True)
    via_loader = analyze_mod.simulate_game(req)

    def fail_load(path):
        raise AssertionError("load_agent must not run when an agent is supplied")

    monkeypatch.setattr(analyze_mod, "load_agent", fail_load)
    supplied = analyze_mod.simulate_game(req, agent=agent)

    assert supplied.model_dump() == via_loader.model_dump()


def test_stochastic_default_uses_the_deployed_sampling(analyze_env, monkeypatch):
    """Unchecked 'deterministic' samples the deployed (tuned) policy, reseeded
    from the request seed so a seeded run replays; with no tuned
    temperatures it falls back to the raw policy at T = 1."""
    import server.services.analyze as analyze_mod
    import server.services.pick_analysis as pick_mod
    from server.config import get_settings

    agent = _no_aux_agent(monkeypatch)
    monkeypatch.setattr(analyze_mod, "load_agent", lambda path: agent)
    monkeypatch.setattr(pick_mod, "load_agent", lambda path: agent)

    assert AnalyzeSimulateRequest().deterministic is False
    assert AnalyzePickRequest().deterministic is False

    raw = analyze_mod.simulate_game(AnalyzeSimulateRequest(seed=5))
    assert raw.meta.sampling == "raw policy (T=1)"

    monkeypatch.setenv("SHEEPSHEAD_TEMPERATURE_PLAY", "0.5")
    monkeypatch.setenv("SHEEPSHEAD_LOGIT_BAND", "1.0")
    get_settings.cache_clear()
    try:
        a = analyze_mod.simulate_game(AnalyzeSimulateRequest(seed=5))
        b = analyze_mod.simulate_game(AnalyzeSimulateRequest(seed=5))
        assert a.meta.sampling == "play=0.5 band=1"
        assert [s.action for s in a.trace] == [s.action for s in b.trace]
        argmax = analyze_mod.simulate_game(
            AnalyzeSimulateRequest(seed=5, deterministic=True)
        )
        assert argmax.meta.sampling == "argmax"
        pick = pick_mod.analyze_pick(AnalyzePickRequest(seed=5))
        assert pick.meta.sampling == "play=0.5 band=1"
    finally:
        get_settings.cache_clear()
