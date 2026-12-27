"""Shared fixtures for the search-corpus and policy-iteration suites: a
seeded recall agent, a deterministic committee stand-in for the ISMCTS
teacher, and the worker-state install the corpus generator expects."""

from types import SimpleNamespace

from sheepshead.agent.ppo import PPOAgent
from sheepshead.game import ACTIONS, PARTNER_BY_CALLED_ACE
from sheepshead.tests.ppo_test_helpers import seed_all
from sheepshead.training.distill_corpus import play_corpus_game, set_worker_state

ARCH = "perceiver-recall"


class ScriptedCommittee:
    """ISMCTSTeacher stand-in: deterministic committee replicates with a
    LARGE Q spread (always material under the real shrinkage) favoring the
    lowest-id valid action. Carries the engine config the target builder
    reads readout constants from."""

    def __init__(self, replicates=3):
        self.replicates = replicates
        self.config = SimpleNamespace(gumbel_c_visit=50.0, gumbel_c_scale=0.1)
        # (is_leaster, d_rollout) of every search asked for.
        self.calls: list[tuple[bool, int | None]] = []

    def search_committee(self, game, observer, forced_public, rngs, d_rollout=None):
        player = game.players[observer - 1]
        valid = sorted(player.get_valid_action_ids())
        self.calls.append((bool(game.is_leaster), d_rollout))
        out = []
        for rep in range(self.replicates):
            q = {a: 1.0 - 0.5 * i + 1e-4 * rep for i, a in enumerate(valid)}
            out.append(
                {
                    "ok": True,
                    "root_q": q,
                    "root_n": {a: 256.0 for a in valid},
                    "root_prior": {a: 1.0 / len(valid) for a in valid},
                }
            )
        return out


def worker_state(agent, **overrides):
    args = {
        "seed": 7,
        "collect_oracle": overrides.pop("collect_oracle", False),
        "iters": 8,
        "replicates": 3,
        "d_rollout": 1,
        "shrink_nu": 4.0,
        "shrink_s2_global": 6.95e-4,
        "p_base": overrides.pop("p_base", 1.0),
        "boost_lead": 1.0,
        "boost_cs": 1.0,
        "p_min": overrides.pop("p_min", 1.0),
        "p_max": overrides.pop("p_max", 1.0),
    }
    args.update(overrides)
    set_worker_state(agent, ScriptedCommittee(), args)
    return args


def always_pass(agent):
    """Make ``agent`` pass whenever it may, so every deal is a leaster. The
    policy's own forward still runs (memory and the act-time stash are the
    real ones); only the chosen action is replaced."""
    pass_id = ACTIONS.index("PASS") + 1
    act = agent.act

    def passing_act(state, valid_actions, *args, **kwargs):
        action, log_prob, value = act(state, valid_actions, *args, **kwargs)
        return (pass_id if pass_id in valid_actions else action), log_prob, value

    agent.act = passing_act
    return agent


def fresh_agent():
    seed_all(0)
    agent = PPOAgent(len(ACTIONS), arch=ARCH)
    agent.stash_action_probs = True
    return agent


def generate_game(agent, game_idx=0, **overrides):
    worker_state(agent, **overrides)
    return play_corpus_game((game_idx, PARTNER_BY_CALLED_ACE))


def as_targeted(episodes, eta=0.014, tilt_max=16.0):
    """Give every searched row its target and the "targeted" label, as the
    target stage does, so the trainer's channels can run on a generated
    game without going through the stage. Mutates and returns
    ``episodes``."""
    from sheepshead.training.policy_iteration import searched_rows, tilt_target

    rows = searched_rows([{"episodes": episodes}], len(ACTIONS))
    if rows["refs"]:
        target, _ = tilt_target(
            rows["prior"], rows["advantage"], rows["legal"], eta=eta, tilt_max=tilt_max
        )
        for r, (_, ep_idx, ev_idx) in enumerate(rows["refs"]):
            ev = episodes[ep_idx][ev_idx]
            valid = sorted(ev["valid_actions"])
            ev["search_target"] = [float(target[r][a - 1]) for a in valid]
            ev["has_search_target"] = True
            ev["distill_set"] = "targeted"
    return episodes
