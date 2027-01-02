#!/usr/bin/env python3
"""LeasterWatchdog invariants: min-sample gating, engage/release hysteresis,
re-engagement, the tick() kick application, and the trainer's default-on
wiring."""

from collections import deque
from types import SimpleNamespace

from sheepshead.rl.leaster_watchdog import LeasterWatchdog
from sheepshead.training.stage_args import parse
from sheepshead.training.train_ppo import TrainArgs, build_arg_parser


def _window(rate, n=3000):
    ones = int(round(n * rate))
    return deque([1] * ones + [0] * (n - ones), maxlen=n)


class TestLeasterWatchdog:
    def test_no_engage_below_min_samples(self):
        wd = LeasterWatchdog()
        tiny = deque([1] * (LeasterWatchdog.MIN_SAMPLES - 1))
        assert wd.observe(tiny) is None
        assert not wd.engaged

    def test_engage_release_hysteresis(self):
        wd = LeasterWatchdog()
        assert wd.observe(_window(0.95)) == "engaged"
        assert wd.engaged
        # Repeated high rate: no duplicate transition, stays engaged.
        assert wd.observe(_window(0.95)) is None
        # In the hysteresis band (30-90%): still engaged, no transition.
        assert wd.observe(_window(0.50)) is None
        assert wd.engaged
        # Below the release threshold: releases.
        assert wd.observe(_window(0.10)) == "released"
        assert not wd.engaged
        # Healthy rate never re-engages...
        assert wd.observe(_window(0.05)) is None
        # ...but a relapse does.
        assert wd.observe(_window(0.92)) == "engaged"

    def test_no_engage_at_healthy_rates(self):
        wd = LeasterWatchdog()
        for rate in (0.0, 0.05, 0.30, 0.89):
            assert wd.observe(_window(rate)) is None
            assert not wd.engaged

    def test_tick_kicks_only_while_engaged(self):
        wd = LeasterWatchdog()
        agent = SimpleNamespace(entropy_coeff_pick=0.02)

        wd.tick(agent, _window(0.50))
        assert agent.entropy_coeff_pick == 0.02
        assert wd.engaged_updates == 0

        # Engaged: each tick applies a flat ×KICK to the freshly scheduled
        # coefficient (the schedules reset it before every tick in the
        # trainers, so re-assign here to mirror that).
        wd.tick(agent, _window(0.95))
        assert agent.entropy_coeff_pick == 0.02 * LeasterWatchdog.KICK
        assert wd.engaged_updates == 1
        agent.entropy_coeff_pick = 0.02
        wd.tick(agent, _window(0.50))
        assert agent.entropy_coeff_pick == 0.02 * LeasterWatchdog.KICK
        assert wd.engaged_updates == 2

        # Released: coefficient left at its scheduled value again.
        agent.entropy_coeff_pick = 0.02
        wd.tick(agent, _window(0.10))
        assert agent.entropy_coeff_pick == 0.02
        assert wd.engaged_updates == 2

    def test_trainer_default_on(self):
        # Every phase runs the watchdog unless opted out: the from-scratch
        # bootstrap enters the all-PASS attractor (Architecture_Ablation §4.5)
        # and anchor-free league generations re-entered it (stage 1).
        base = ["--phase", "bootstrap", "--run-name", "x", "--until", "10"]
        assert parse(build_arg_parser(), TrainArgs, base).leaster_watchdog is True
        off = parse(build_arg_parser(), TrainArgs, base + ["--no-leaster-watchdog"])
        assert off.leaster_watchdog is False


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
