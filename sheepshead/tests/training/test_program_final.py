"""The program's final phase: the release review and the reads under the
reference sampling."""

import os

import sheepshead.training.run_training_program as rtp
from sheepshead.tests.program_test_helpers import (
    make_program,
)


def test_release_review_reads_strength_and_conventions(tmp_path, monkeypatch):
    p = make_program(tmp_path, monkeypatch)
    rec = {
        "h2h_vs_v1_1": {"edge": -0.008, "se": 0.006},
        "conventions": {
            "t0_trump_lead_rate": 1.5,
            "partner_trump_lead_rate": 96.2,
            "called_suit_lead_rate": 92.0,
        },
    }
    review = p._release_review(rec, "runs/t/final/release.pt")
    # -0.008 +- 0.006 is not worse at 2 SE; 0.7 points of trump lead and of
    # partner lead are inside the probe's noise; 1.6 of called-suit is not.
    assert review["strength"]["clean"] is True
    assert review["conventions"]["t0_trump_lead_rate"]["clean"] is True
    assert review["conventions"]["partner_trump_lead_rate"]["clean"] is True
    assert review["conventions"]["called_suit_lead_rate"]["clean"] is False
    assert review["automated_reads_clean"] is False
    assert "--model runs/t/final/release.pt" in review["overtrump_scan"]
    rec["h2h_vs_v1_1"] = {"edge": -0.013, "se": 0.006}
    assert p._release_review(rec, "r.pt")["strength"]["clean"] is False


def test_the_final_phase_reads_the_release_under_the_reference_sampling(
    tmp_path, monkeypatch
):
    p = make_program(tmp_path, monkeypatch)
    final_dir = os.path.join(p.run_dir, "final")
    os.makedirs(final_dir)
    ref = p.cfg.final.references["v1_1"]
    os.makedirs(os.path.dirname(ref))
    open(ref, "w").close()
    calls = []

    def fake_h2h(release, reference, **kwargs):
        calls.append((release, reference, kwargs))
        return {"edge": -0.004, "se": 0.006}

    monkeypatch.setattr(rtp, "h2h_duplicate", fake_h2h)
    rec = {"h2h_vs_v1_1": {"edge": 0.002, "se": 0.006}}
    p._sampled_release_read(rec, "release.pt", final_dir)
    assert rec["h2h_sampled_vs_reference"] == {"edge": -0.004, "se": 0.006}
    (release, reference, kwargs) = calls[0]
    assert (release, reference) == ("release.pt", ref)
    # 1.1's deployed settings, on both sides, each with its own sampler.
    hero, field = kwargs["hero_sampling"], kwargs["field_sampling"]
    assert hero is not field
    for sampler in (hero, field):
        assert sampler.temperature == {
            "pick": 0.5,
            "partner": 0.5,
            "bury": 0.0,
            "play": 0.5,
        }
        assert sampler.band == 1.0
    # Cached: a relaunch does not play it again. Informational in the review.
    p._sampled_release_read(rec, "release.pt", final_dir)
    assert len(calls) == 1
    review = p._release_review(rec, "release.pt")
    assert review["sampled_lower_bound"]["edge"] == -0.004
    assert review["strength"]["clean"] is True  # the criterion reads greedy
    # Not configured: not read.
    p.cfg.final.release_sampling = {}
    rec2: dict = {}
    p._sampled_release_read(rec2, "release.pt", final_dir)
    assert rec2 == {}
