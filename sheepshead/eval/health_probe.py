"""The greedy health probe: deterministic play of a checkpoint against
itself, read out as behavioral health and convention-adherence columns
(the trainer's greedy_health.csv, the cert's probe battery).

The probe plays the games and hands every decision to a set of reads, each
a small class that counts one thing: ``record(decision)`` sees the game as
it stood before the action together with the greedy action and, at play
nodes, the network's outputs; ``summary()`` returns its columns. A new read
is a new class in ``READS``.
"""

import random
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import torch

from sheepshead.agent.observation import observation_for, observe_trick_end
from sheepshead.game import (
    ACTION_IDS,
    ACTIONS,
    PARTNER_BY_JD,
    TRUMP,
    Game,
    get_partner_selection_mode,
    turns,
)
from sheepshead.rewards import (
    compute_any_unseen_trump_higher_than_hand,
    compute_known_points_rel,
    compute_seen_trump_mask,
)
from sheepshead.situations import (
    called_suit_lead_is_open,
    holds_trump_and_fail,
    is_called_suit_fail,
    is_defender_lead,
    is_leading,
)

JD_PLAY_ID = ACTION_IDS["PLAY JD"]
# The deployed sampler's logit band on play (models/manifest.json): cards
# more than this many nats under the best are never drawn.
DEPLOY_PLAY_BAND = 1.0


@dataclass
class Decision:
    """One greedy decision, as a read sees it: the game BEFORE the action
    (reads look at ``game`` and ``player`` directly), the legal ids, the
    greedy action, and at play nodes the network's outputs."""

    game: Game
    player: Any
    valid: set
    action: int  # 1-indexed action id
    name: str
    # Play nodes only (None at bidding nodes): post-mix probabilities and
    # logits over the full action vector, shape (1, A), and the aux heads'
    # read (None for a critic without aux heads).
    probs: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    aux: dict | None = None

    @property
    def is_play(self) -> bool:
        return self.logits is not None

    @property
    def card(self) -> str:
        """The card played ("" for a non-play action)."""
        return self.name[5:] if self.name.startswith("PLAY ") else ""

    @property
    def led_trump(self) -> bool:
        return self.card in TRUMP

    def legal_logits(self) -> torch.Tensor:
        assert self.logits is not None
        return self.logits[0][[x - 1 for x in self.valid]]


def _rate(count: float, total: float) -> float:
    return 100.0 * count / max(total, 1)


class BiddingRates:
    """PICK rate, ALONE rate (of partner decisions) and leaster rate: the
    argmax-policy rates a bidding collapse shows up in. A flattened policy
    still samples ~30% PICK while its argmax is PASS."""

    def __init__(self):
        self.picks = self.passes = 0
        self.alone = self.partner_decisions = 0
        self.leasters = self.games = 0

    def record(self, d: Decision) -> None:
        if d.name == "PICK":
            self.picks += 1
        elif d.name == "PASS":
            self.passes += 1
        elif d.name == "ALONE":
            self.alone += 1
            self.partner_decisions += 1
        elif d.name == "JD PARTNER" or d.name.startswith("CALL "):
            self.partner_decisions += 1

    def end_game(self, game: Game) -> None:
        self.games += 1
        self.leasters += int(game.is_leaster)

    def summary(self) -> Dict:
        return {
            "games": self.games,
            "pick_rate": _rate(self.picks, self.picks + self.passes),
            "alone_rate": _rate(self.alone, self.partner_decisions),
            "leaster_rate": _rate(self.leasters, self.games),
        }


class LeadConventions:
    """The three lead conventions at the nodes where each has a choice.

    Defender trump lead at trick 0 (the original partial-observation leak;
    lower is better), also in JD-partner games alone, the read a
    policy-sampled corpus is watched on (Acting_Mode_Twin_202611). The
    hidden partner's trump lead at tricks 0-2 (B2's other half; its absence
    from this probe hid the 2026-07 batch-arm convention collapse for 850k
    episodes). A defender leading the called suit while it has not been
    led (C2; ``called_suit_probe`` is the calibrated instrument, this the
    cheap in-training canary), over all tricks and at trick 0 alone, where
    a non-lead cannot be a defender out of trump."""

    def __init__(self):
        self.t0_def_leads = self.t0_def_trump = 0
        self.t0_def_leads_jd = self.t0_def_trump_jd = 0
        self.partner_leads = self.partner_trump = 0
        self.called_leads = self.called_adherent = 0
        self.t0_called_leads = self.t0_called_adherent = 0

    def record(self, d: Decision) -> None:
        game, player = d.game, d.player
        if not is_leading(game, player) or game.is_leaster:
            return
        defender = is_defender_lead(game, player)
        both = holds_trump_and_fail(player)
        if defender and game.current_trick == 0 and both:
            self.t0_def_leads += 1
            self.t0_def_trump += int(d.led_trump)
            if game.partner_mode_flag == PARTNER_BY_JD:
                self.t0_def_leads_jd += 1
                self.t0_def_trump_jd += int(d.led_trump)
        if (
            game.current_trick <= 2
            and player.is_secret_partner
            and not player.is_picker
            and both
        ):
            self.partner_leads += 1
            self.partner_trump += int(d.led_trump)
        if defender and called_suit_lead_is_open(game, player):
            adherent = bool(d.card) and is_called_suit_fail(
                d.card, game.called_card or ""
            )
            self.called_leads += 1
            self.called_adherent += int(adherent)
            if game.current_trick == 0:
                self.t0_called_leads += 1
                self.t0_called_adherent += int(adherent)

    def summary(self) -> Dict:
        return {
            "t0_trump_lead_rate": _rate(self.t0_def_trump, self.t0_def_leads),
            "t0_def_leads": self.t0_def_leads,
            "partner_trump_lead_rate": _rate(self.partner_trump, self.partner_leads),
            "partner_leads": self.partner_leads,
            "called_suit_lead_rate": _rate(self.called_adherent, self.called_leads),
            "called_leads": self.called_leads,
            "t0_called_suit_lead_rate": _rate(
                self.t0_called_adherent, self.t0_called_leads
            ),
            "t0_called_leads": self.t0_called_leads,
            "t0_trump_lead_rate_jd": _rate(self.t0_def_trump_jd, self.t0_def_leads_jd),
            "t0_def_leads_jd": self.t0_def_leads_jd,
        }


class DefenderLeadShape:
    """Early defender leads (tricks 0-2), the search teacher's target nodes
    (Search_Teacher_Design §12.7): what the greedy FAIL lead is made of
    (policy bias = fat A/10, taught direction = no-point 7/8/9) and the
    top-minus-worst logit at those nodes, the conviction floor that
    separates benign top-compression from erosion (8M baseline about
    9.7/9.5/6.9 nats at tricks 0/1/2; a damaged head read 5.2/3.9/2.8)."""

    def __init__(self):
        self.fail = self.fat = self.nopoint = 0
        self.top1min: list[float] = []

    def record(self, d: Decision) -> None:
        if not (d.is_play and len(d.valid) >= 2):
            return
        if not is_defender_lead(d.game, d.player, max_trick=2):
            return
        legal = d.legal_logits()
        self.top1min.append(float(legal.max() - legal.min()))
        if not d.led_trump:
            self.fail += 1
            rank = d.card[:-1]
            if rank in ("A", "10"):
                self.fat += 1
            elif rank in ("7", "8", "9"):
                self.nopoint += 1

    def summary(self) -> Dict:
        return {
            "deflead_fail_leads": self.fail,
            "deflead_fat_lead_rate": _rate(self.fat, self.fail),
            "deflead_nopoint_lead_rate": _rate(self.nopoint, self.fail),
            "deflead_top1min_med": (
                float(np.median(self.top1min)) if self.top1min else 0.0
            ),
        }


class PlaySharpness:
    """How separated the play head is at nodes with two or more legal
    cards. The spread (best minus worst logit) is the cheap canary for a
    play head collapsing toward uniform: healthy is well separated, a
    collapsed head reads near 0. It is set by the worst legal card and can
    hold while the top cards close up, so the reads a deployed sampler
    feels sit beside it: the top card's probability, the top-two logit gap
    (nats), and the share of nodes where a second card is inside the deploy
    band of the best, i.e. where the sampler can play something other than
    the argmax. A head that distillation leaves softer shows there first."""

    def __init__(self):
        self.spreads: list[float] = []
        self.top_probs: list[float] = []
        self.top2_gaps: list[float] = []
        self.band_multi = 0

    def record(self, d: Decision) -> None:
        if not (d.is_play and len(d.valid) >= 2):
            return
        assert d.probs is not None
        legal = d.legal_logits()
        self.spreads.append(float(legal.max() - legal.min()))
        top2 = torch.topk(legal, 2).values
        gap = float(top2[0] - top2[1])
        self.top2_gaps.append(gap)
        self.band_multi += int(gap <= DEPLOY_PLAY_BAND)
        self.top_probs.append(float(d.probs.max()))

    def summary(self) -> Dict:
        def median(values):
            return float(np.median(values)) if values else 0.0

        return {
            "play_logit_spread_med": median(self.spreads),
            "play_nodes": len(self.spreads),
            "play_top_prob_med": median(self.top_probs),
            "play_top2_gap_med": median(self.top2_gaps),
            "play_band_multi_rate": _rate(self.band_multi, len(self.spreads)),
        }


class AuxHeadReads:
    """The deterministic aux heads against the truth, at every play node of
    every seat (single-legal last-trick nodes included). All 0 for a critic
    without aux heads.

    Seen-trump memory (Training_Program_Redesign §7.1): accuracy over the
    14 seen/known bits; recall over the trumps the seat must REMEMBER
    (``seen_trump_recall_cards``), overall and per trick 0-5 (forgetting
    reads as decay across tricks; trick 0 is the picker's bury and
    discarded blind alone); and the false-seen rate on trumps the seat has
    not seen, overall and per trick. Read the two together: a head that
    says "seen" for more and more as the deal goes on scores rising recall
    AND rising false-seen; memory scores rising recall at flat false-seen.
    Recall is also split by source: trumps played in an earlier trick, per
    trick 1-5, and the picker's own bury or under card pooled over tricks
    (only about 7% of deals bury a trump, so its entries are few).

    The other heads at the same nodes (§5.4): the secret-partner self
    label, known points per relative seat (exact after rounding, and the
    mean absolute error in points), and unseen-trump-higher."""

    def __init__(self):
        self.nodes = 0
        self.seen_correct = self.seen_total = 0
        self.recall_correct = self.recall_total = 0
        self.recall_by_trick = [[0, 0] for _ in range(6)]  # [correct, total]
        self.recall_hist_by_trick = [[0, 0] for _ in range(6)]
        self.recall_bury_correct = self.recall_bury_total = 0
        self.false_seen = self.unseen_total = 0
        self.false_seen_by_trick = [[0, 0] for _ in range(6)]  # [false, unseen]
        self.secret_correct = 0
        self.points_abs_err = 0.0
        self.points_exact = self.points_total = 0
        self.unseen_higher_correct = 0

    def record(self, d: Decision) -> None:
        aux = d.aux
        if aux is None:
            return
        game, player = d.game, d.player
        truth = compute_seen_trump_mask(player)
        pred = [int(x > 0.5) for x in aux["seen_trump"].tolist()]
        self.secret_correct += int(
            (float(aux["secret"]) > 0.5) == bool(player.is_secret_partner)
        )
        self.unseen_higher_correct += int(
            (float(aux["unseen_higher"]) > 0.5)
            == bool(compute_any_unseen_trump_higher_than_hand(player))
        )
        for p_pred, p_true in zip(
            aux["points"].tolist(), compute_known_points_rel(player)
        ):
            err = abs(float(p_pred) - float(p_true))
            self.points_abs_err += err
            self.points_exact += int(err < 0.5)
            self.points_total += 1
        must_recall = seen_trump_recall_cards(player)
        trick = min(int(game.current_trick), 5)
        played = {c for tr in game.history[: int(game.current_trick)] for c in tr}
        self.nodes += 1
        for i, card in enumerate(TRUMP):
            ok = int(pred[i] == int(truth[i]))
            self.seen_total += 1
            self.seen_correct += ok
            if card in must_recall:
                self.recall_total += 1
                self.recall_correct += ok
                self.recall_by_trick[trick][0] += ok
                self.recall_by_trick[trick][1] += 1
                if card in played:
                    self.recall_hist_by_trick[trick][0] += ok
                    self.recall_hist_by_trick[trick][1] += 1
                else:
                    self.recall_bury_correct += ok
                    self.recall_bury_total += 1
            elif not truth[i]:
                self.unseen_total += 1
                self.false_seen += pred[i]
                self.false_seen_by_trick[trick][0] += pred[i]
                self.false_seen_by_trick[trick][1] += 1

    def summary(self) -> Dict:
        return {
            "seen_trump_acc": _rate(self.seen_correct, self.seen_total),
            "seen_trump_recall": _rate(self.recall_correct, self.recall_total),
            "seen_trump_recall_by_trick": [
                _rate(c, n) for c, n in self.recall_by_trick
            ],
            "seen_trump_recall_hist_by_trick": [
                _rate(c, n) for c, n in self.recall_hist_by_trick[1:]
            ],
            "seen_trump_recall_bury": _rate(
                self.recall_bury_correct, self.recall_bury_total
            ),
            "seen_trump_bury_cards": self.recall_bury_total,
            "seen_trump_false_seen": _rate(self.false_seen, self.unseen_total),
            "seen_trump_false_seen_by_trick": [
                _rate(c, n) for c, n in self.false_seen_by_trick
            ],
            "seen_trump_nodes": self.nodes,
            "seen_trump_recall_cards": self.recall_total,
            "aux_secret_acc": _rate(self.secret_correct, self.nodes),
            "aux_points_exact": _rate(self.points_exact, self.points_total),
            "aux_points_mae": self.points_abs_err / max(self.points_total, 1),
            "aux_unseen_higher_acc": _rate(self.unseen_higher_correct, self.nodes),
        }


class JDReveal:
    """When the hidden partner gives itself away (informational;
    JD_Concealment_202611 section 5): in JD-partner games, the play nodes
    of a non-picker seat that holds the JD while the partner is still
    unrevealed. The reveal is the node where it plays the JD — forced when
    the JD was its only legal card — and a "choice" node is one where
    another card was legal. Counts come first so seeds pool exactly
    (``pooled_jd_reveal``). Reference on 1.1 over 100,000 greedy deals:
    mean reveal trick 2.57, 39.8% forced, trick-0 JD rate 16.6% (11.7%
    when leading)."""

    def __init__(self):
        self.reveal_tricks = [0] * 6
        self.reveals_forced = 0
        self.t0_choice = self.t0_choice_jd = 0
        self.t0_lead = self.t0_lead_jd = 0

    def record(self, d: Decision) -> None:
        game, player = d.game, d.player
        if not (
            game.play_started
            and not game.is_leaster
            and game.partner_mode_flag == PARTNER_BY_JD
            and not game.alone_called
            and not game.partner
            and not player.is_picker
            and JD_PLAY_ID in d.valid
        ):
            return
        trick = min(int(game.current_trick), 5)
        played_jd = d.action == JD_PLAY_ID
        forced = len(d.valid) == 1
        if played_jd:
            self.reveal_tricks[trick] += 1
            self.reveals_forced += int(forced)
        if trick == 0 and not forced:
            self.t0_choice += 1
            self.t0_choice_jd += int(played_jd)
            if game.cards_played == 0:
                self.t0_lead += 1
                self.t0_lead_jd += int(played_jd)

    def summary(self) -> Dict:
        return {
            "jd_reveal_trick_counts": list(self.reveal_tricks),
            "jd_reveals": sum(self.reveal_tricks),
            "jd_reveals_forced": self.reveals_forced,
            "jd_t0_choice_nodes": self.t0_choice,
            "jd_t0_choice_jd": self.t0_choice_jd,
            "jd_t0_lead_nodes": self.t0_lead,
            "jd_t0_lead_jd": self.t0_lead_jd,
            **jd_reveal_summary(
                self.reveal_tricks,
                self.reveals_forced,
                self.t0_choice,
                self.t0_choice_jd,
                self.t0_lead,
                self.t0_lead_jd,
            ),
        }


# Every read of the probe, in the order their columns are reported.
READS = (
    BiddingRates,
    LeadConventions,
    DefenderLeadShape,
    PlaySharpness,
    AuxHeadReads,
    JDReveal,
)


def greedy_decision(agent, game: Game, player, valid) -> Decision:
    """``agent``'s greedy action for ``player``, advancing its memory for
    that seat once. At a play node one forward yields the action, the aux
    heads' read and the logits: calling ``act`` as well would advance the
    recurrent memory a second time (the argmax over the post-mix
    probabilities is ``act(deterministic=True)``)."""
    state = observation_for(player, agent)
    if game.play_started and all(ACTIONS[x - 1].startswith("PLAY ") for x in valid):
        probs, logits, encoder_out = agent.get_action_probs_logits_and_encoder_out(
            state, valid, player_id=player.position
        )
        action = int(torch.argmax(probs, dim=1).item()) + 1
        return Decision(
            game,
            player,
            valid,
            action,
            ACTIONS[action - 1],
            probs=probs,
            logits=logits,
            aux=agent.aux_probe(encoder_out),
        )
    action, _, _ = agent.act(state, valid, player.position, deterministic=True)
    return Decision(game, player, valid, action, ACTIONS[action - 1])


def greedy_health_probe(agent, n_games: int = 200, seed: int = 0) -> Dict:
    """Deterministic-greedy self-play health metrics: ``n_games`` with
    ``agent`` in all five seats, every decision handed to ``READS``, their
    summaries merged into one dict.

    Side-effect free with respect to training: the agent's recurrent
    memories and the global ``random`` state are snapshotted and restored,
    and nothing is written into the training buffer.
    """
    rng_state = random.getstate()
    saved_memories = agent.snapshot_player_memories()
    random.seed(seed)
    # Game deals from its own generator, which an unseeded Game takes from
    # the OS: the deals follow ``seed`` only when each game is handed one.
    deals = random.Random(seed)
    reads = [read() for read in READS]
    try:
        for g in range(n_games):
            game = Game(
                partner_selection_mode=get_partner_selection_mode(g),
                seed=deals.randrange(2**31),
            )
            agent.reset_recurrent_state()
            for player, valid in turns(game):
                decision = greedy_decision(agent, game, player, valid)
                for read in reads:
                    read.record(decision)
                player.act(decision.action)
                observe_trick_end(game, agent)
            reads[0].end_game(game)
    finally:
        agent.restore_player_memories(saved_memories)
        random.setstate(rng_state)
    out: Dict = {}
    for read in reads:
        out.update(read.summary())
    return out


def jd_reveal_summary(
    reveal_trick_counts,
    reveals_forced: int,
    t0_choice_nodes: int,
    t0_choice_jd: int,
    t0_lead_nodes: int,
    t0_lead_jd: int,
) -> Dict:
    """The JD reveal reads as rates, from counts (one probe's, or several
    probes' summed): mean reveal trick (0-5), share of reveals per trick
    and forced share in %, and the trick-0 JD rate in % at nodes with a
    choice, overall and when leading."""
    reveals = sum(reveal_trick_counts)
    return {
        "jd_reveal_trick_mean": (
            sum(t * n for t, n in enumerate(reveal_trick_counts)) / reveals
            if reveals
            else 0.0
        ),
        "jd_reveal_trick_share": [
            100.0 * n / max(reveals, 1) for n in reveal_trick_counts
        ],
        "jd_reveal_forced_rate": 100.0 * reveals_forced / max(reveals, 1),
        "jd_t0_jd_rate": 100.0 * t0_choice_jd / max(t0_choice_nodes, 1),
        "jd_t0_lead_jd_rate": 100.0 * t0_lead_jd / max(t0_lead_nodes, 1),
    }


def pooled_jd_reveal(probes: list) -> Dict:
    """``jd_reveal_summary`` over several probes' counts, with the counts."""
    tricks = [sum(p["jd_reveal_trick_counts"][t] for p in probes) for t in range(6)]
    totals = {
        key: sum(p[key] for p in probes)
        for key in (
            "jd_reveals_forced",
            "jd_t0_choice_nodes",
            "jd_t0_choice_jd",
            "jd_t0_lead_nodes",
            "jd_t0_lead_jd",
        )
    }
    return {
        "jd_reveals": sum(tricks),
        "jd_reveal_trick_counts": tricks,
        **totals,
        **jd_reveal_summary(tricks, *totals.values()),
    }


def seen_trump_recall_cards(player) -> set[str]:
    """The trumps ``player`` has seen (compute_seen_trump_mask's truth) that
    its observation does not show right now: neither in hand nor on the
    table in the current trick. Every one of these the network can only
    know from its own memory — trumps played in earlier tricks for every
    seat, plus the bury and the discarded blind for the picker
    (Training_Program_Redesign §3.2: play history is never re-shown)."""
    game = player.game
    idx = int(game.current_trick)
    on_table = set(game.history[idx]) if idx < len(game.history) else set()
    truth = compute_seen_trump_mask(player)
    return {
        card
        for card, seen in zip(TRUMP, truth)
        if seen and card not in player.hand and card not in on_table
    }
