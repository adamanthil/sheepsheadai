"""The program orchestrator's test doubles: a program in a scratch
directory, with the 2.0 run's oracle gates or without, and fake stages
that write what each update step would."""

import json
import os

from sheepshead.training.distill_corpus import file_sha16
from sheepshead.training.program_config import ProgramConfig
from sheepshead.training.program_run import StopAfter
from sheepshead.training.run_training_program import Program


def make_program(tmp_path, monkeypatch, cfg=None):
    monkeypatch.chdir(tmp_path)
    return Program(cfg or ProgramConfig(run_name="t"))


def make_gated_program(tmp_path, monkeypatch):
    """A program with the 2.0 run's oracle gates on."""
    cfg = ProgramConfig(run_name="t", arch="perceiver-recall-v2")
    cfg.oracle.control_arch = "perceiver-recall-v2-gru-oracle"
    return make_program(tmp_path, monkeypatch, cfg)


def touch(path: str, text: str = "") -> str:
    with open(path, "w") as f:
        f.write(text or path)
    return path


class FakeStages:
    """Stands in for ``Program._run`` on an update's steps: writes what each
    step would, read off its command. The corpus's manifest names its
    player's hash and the config's search, as distill_corpus's does.
    ``checkpoint`` names each update's trained policy; ``partial`` writes a
    corpus one game short and raises, as a search cut short would."""

    def __init__(self, p, checkpoint=lambda k, j: f"u{j}.pt", partial=False):
        self.p, self.calls = p, []
        self.checkpoint, self.partial = checkpoint, partial

    def __call__(self, label, cmd, log_name):
        self.calls.append((label, cmd))
        pi = self.p.cfg.policy_iteration

        def flag(name):
            return cmd[cmd.index(name) + 1]

        if label.endswith(" corpus"):
            out = flag("--out-dir")
            os.makedirs(out, exist_ok=True)
            manifest = {
                "kept_games": pi.update_games - self.partial,
                "ckpt_sha256_16": file_sha16(flag("--ckpt")),
                "config": {"seed": int(flag("--seed")), **self.p._search_settings()},
            }
            with open(os.path.join(out, "manifest.json"), "w") as f:
                json.dump(manifest, f)
            if self.partial:
                raise StopAfter("search cut short")
        elif label.endswith(" targets"):
            out = os.path.join(flag("--out-dir"), "targeted")
            os.makedirs(out, exist_ok=True)
            touch(os.path.join(out, "manifest.json"), flag("--corpus-dir"))
        elif label.endswith(" distill"):
            k, j = int(label.split()[1]), int(label.split()[3])
            out = flag("--out-dir")
            ckpt = touch(self.checkpoint(k, j))
            touch(os.path.join(out, "distill_epoch1.pt"))
            if flag("--holdout-frac") != "0.0":
                with open(os.path.join(out, "holdout_games.json"), "w") as f:
                    json.dump({"targeted": out, "games": [1]}, f)
            with open(os.path.join(out, "distill_best.json"), "w") as f:
                json.dump({"checkpoint": ckpt}, f)
        elif label.endswith(" check"):
            stats = {"mean": 0.1, "se": 0.01, "rows": 5, "games": 2}
            group = {"in": stats} | ({"prev": stats} if "--previous" in cmd else {})
            with open(flag("--out"), "w") as f:
                json.dump({"rows": 5, "all": group, "called_trick": group}, f)
        elif label.endswith(" sharpness"):
            group = {
                "rows": 5,
                "entropy_out": 0.5,
                "entropy_target": 0.6,
                "kl_out_in": 0.01,
            }
            with open(flag("--out"), "w") as f:
                json.dump(
                    {
                        "all": group,
                        "called_trick": group,
                        "bidding_kl_out_in": {"pick": {"rows": 3, "mean": 0.001}},
                        "fixed": {
                            "all": {
                                "rows": 2,
                                "entropy_out": 0.4,
                                "kl_out_theta0": 0.02,
                            }
                        },
                    },
                    f,
                )
        elif label.endswith(" cert"):
            raise StopAfter(flag("--candidate"))

    def of(self, step):
        return [cmd for label, cmd in self.calls if label.endswith(f" {step}")]


def earlier_updates(p, k):
    """Run every update of the iterations before ``k`` through the fake
    stages, so ``k``'s window has its chunks."""
    iterations = p.state["policy_iteration"]["iterations"]
    for kk in range(1, k):
        for j in range(1, p.cfg.policy_iteration.updates_in(kk) + 1):
            p.run_update(kk, j, touch("theta.pt"), iterations.setdefault(str(kk), {}))
