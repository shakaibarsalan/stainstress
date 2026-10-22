import numpy as np

from mehndiprint.pad import metrics


def test_threshold_respects_apcer():
    rng = np.random.default_rng(0)
    att = rng.normal(0, 1, 1000)
    for a in (0.01, 0.05, 0.10):
        t = metrics.threshold_at_apcer(att, a)
        assert metrics.apcer(att, t) <= a
        # one step more permissive would break the target
        assert np.mean(att >= np.nextafter(t, -np.inf) - 1e-9) > a or np.isclose(metrics.apcer(att, t), a)


def test_threshold_with_ties_and_zero_budget():
    att = np.array([0.5] * 10 + [0.1] * 10)
    t = metrics.threshold_at_apcer(att, 0.05)  # k = 1, but ten tied scores
    assert metrics.apcer(att, t) == 0.0
    assert metrics.threshold_at_apcer([0.2, 0.3], 0.0) > 0.3


def test_bpcer_and_eer_on_separable_scores():
    bona = np.linspace(0.6, 1.0, 100)
    att = np.linspace(0.0, 0.4, 100)
    assert metrics.bpcer_at_apcer(bona, att, 0.05) == 0.0
    eer, _ = metrics.detection_eer(bona, att)
    assert eer == 0.0


def test_bpcer20_known_overlap():
    att = np.arange(100) / 100.0           # threshold at APCER 5 % -> just above 0.94
    bona = np.array([0.90] * 30 + [0.99] * 70)
    assert np.isclose(metrics.bpcer_at_apcer(bona, att, 0.05), 0.30)


def test_species_threshold_is_stricter():
    att = np.r_[np.zeros(95), np.ones(5) * 0.9, np.ones(100) * 0.2]
    sp = np.r_[["a"] * 100, ["b"] * 100]
    pooled = metrics.threshold_at_apcer(att, 0.05)
    worst = metrics.threshold_at_max_species_apcer(att, sp, 0.05)
    assert worst >= pooled
    assert max(metrics.apcer_by_species(att, sp, worst).values()) <= 0.05
