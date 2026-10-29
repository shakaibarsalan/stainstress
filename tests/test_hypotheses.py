import numpy as np
import pandas as pd
import pytest

from mehndiprint.stats import analysis, hypotheses as hy, simulate

COLFISPOOF_COLORED_SILICONE = [  # the 18 species of the COLFISPOOF baseline partition CSV (dasec/COLFISPOOF)
    "ds_brown", "ds_brown_darkred", "ds_brown_darkred_yellow", "ds_darkred", "ds_darkred_brown", "ds_orange",
    "ds_orange_brown", "ds_orange_brown_dark", "ds_orange_brown_darkred", "ds_orange_brown_light",
    "ds_orange_dirty", "ds_red", "ds_red_brown", "ds_yellow", "ds_yellow_brown", "ef_brown_yellow_darkred",
    "ef_brown_yellow_darkred_orange", "ef_yellow_brown_dirty",
]


def _systems(effects: dict, n=30, seed=0, **kw):
    """One bona fide table per system label with its own effect size, plus matching attacks."""
    bona, att = [], []
    for k, (name, eff) in enumerate(effects.items()):
        b = simulate.simulate_cohort(n, effect=eff, phones=("P1",), repeats=2, seed=seed + k, system=name, **kw)
        bona.append(b)
        att.append(simulate.simulate_attacks(2000, seed=seed + k, system=name))
    return pd.concat(bona, ignore_index=True), pd.concat(att, ignore_index=True)


# ---------------------------------------------------------------- analysis.py changes
def test_primary_endpoint_filters_partition_and_refuses_pooled_seeds():
    bona = simulate.simulate_cohort(10, effect=0.25, phones=("P1",), repeats=1, seed=1)
    att = simulate.simulate_attacks(1000)
    train = att.assign(partition="train", score=att.score + 5)  # would move the threshold if not filtered
    res = analysis.primary_endpoint(bona, pd.concat([att, train]), n_boot=200)
    ref = analysis.primary_endpoint(bona, att, n_boot=200)
    assert res.threshold.iloc[0] == ref.threshold.iloc[0]
    two_seeds = pd.concat([bona.assign(seed=0), bona.assign(seed=1, score=bona.score - 1)])
    with pytest.raises(ValueError, match="several"):
        analysis.primary_endpoint(two_seeds, att, n_boot=200)
    one = analysis.primary_endpoint(two_seeds, pd.concat([att, att.assign(seed=1)]), n_boot=200, seed=0)
    assert one.delta_bpcer.iloc[0] == ref.delta_bpcer.iloc[0]
    assert one.threshold.iloc[0] == ref.threshold.iloc[0]


def test_primary_endpoint_halts_on_frozen_threshold_mismatch():
    bona = simulate.simulate_cohort(6, phones=("P1",), repeats=1)
    att = simulate.simulate_attacks(1000)
    thr = analysis.primary_endpoint(bona, att, n_boot=100).threshold.iloc[0]
    frozen = pd.DataFrame({"system": ["SIM"], "variant": ["sim"], "seed": [0], "apcer_target": [0.05],
                           "threshold": [thr]})
    analysis.primary_endpoint(bona, att, n_boot=100, frozen_thresholds=frozen)
    with pytest.raises(ValueError, match="halted"):
        analysis.primary_endpoint(bona, att, n_boot=100, frozen_thresholds=frozen.assign(threshold=thr + 1e-9))


def test_h1_decision_counts_systems():
    p = pd.DataFrame({"system": list("ABCDE"), "p_holm": [0.01, 0.01, 0.01, 0.2, 0.01],
                      "ci_lo": [0.05, 0.02, 0.01, 0.0, -0.01], "delta_bpcer": [0.2, 0.15, 0.05, 0.3, 0.2]})
    d = analysis.h1_decision(p)
    assert d["systems_meeting"] == ["A", "B", "C"] and d["supported"]
    assert d["systems_meeting_relevance"] == ["A", "B"]  # C: significant, but below 10 pp


def test_full_did_model_recovers_effect_and_converges():
    b = simulate.simulate_cohort(20, effect=0.2, phones=("P1",), repeats=1, seed=3, arm_sd=0.04, finger_sd=0.03)
    res = analysis.did_mixed_model(b)
    true = -0.2 * np.mean([0.5 ** ((t - 1) / 4) for t in (1, 3, 7, 14)])
    assert res.params["arm:post"] == pytest.approx(true, abs=0.02)
    assert res.pvalues["arm:post"] < 0.001 and res.converged
    assert "C(hand)[T.R]" in res.params and "finger Var" in res.params
    assert res.logit is False  # "SIM" is not a bounded system
    lg = analysis.did_mixed_model(b, logit=True, full=False)
    assert lg.logit and lg.params["arm:post"] < 0


def test_per_subject_delta_bpcer_thumbs():
    b = simulate.simulate_cohort(4, phones=("P1",), repeats=1)
    th = analysis.per_subject_delta_bpcer(b, threshold=0.8, fingers=("thumb",))
    assert len(th) == 4 and th["delta"].notna().all()


# ---------------------------------------------------------------- dose (pilot)
def test_attach_dose_is_per_subject(tmp_path):
    from mehndiprint.pilot import attach_dose, dose_by_day
    pd.DataFrame({"subject": ["S1", "S1", "S2", "S1"], "day": [1, 1, 1, 0], "finger": ["index"] * 4,
                  "de00": [10.0, 12.0, 4.0, 1.0]}).to_csv(tmp_path / "colorimetry_pairs.csv", index=False)
    crops = pd.DataFrame({"subject": ["S1", "S2", "S1", "S1", "S2"], "day": [1, 1, 1, 0, 3],
                          "finger": ["index"] * 5, "treated": [1, 1, 0, 1, 1]})
    d = attach_dose(crops, tmp_path)["dose"].tolist()
    assert d[:4] == [11.0, 4.0, 0.0, 0.0] and np.isnan(d[4])
    assert dose_by_day(tmp_path).set_index("day").loc[1, "de00"] == 7.5  # median of the subject medians


# ---------------------------------------------------------------- H2
def test_dose_response_detects_dose_effect_and_spline_runs():
    b = simulate.simulate_cohort(15, effect=0.2, phones=("P1",), repeats=1, seed=4, dose_cv=0.4)
    r = hy.dose_response(b)
    assert r["coef"] < 0 and r["supported"]
    null = hy.dose_response(simulate.simulate_cohort(15, effect=0.0, phones=("P1",), repeats=1, seed=5, dose_cv=0.4))
    assert not null["supported"]
    assert hy.dose_response(b, spline=True)["converged"] is not None


def test_fade_ratio_near_one_when_effect_tracks_dose():
    b = simulate.simulate_cohort(30, effect=0.3, phones=("P1",), repeats=2, seed=6, half_life=3.0)
    thr = analysis.threshold_at_apcer(simulate.simulate_attacks(2000).score, 0.05)
    r = hy.fade(b, thr, n_boot=300)
    assert r["h_stain"] == pytest.approx(3.0, rel=0.01)
    assert r["converged"] and r["supported"] and r["ci_lo"] < r["R"] < r["ci_hi"]


# ---------------------------------------------------------------- H3, H7
def test_h3_and_h7():
    effects = {"PAD-A": 0.35, "PAD-B": 0.25, "PAD-C": 0.15, "PAD-D": 0.15, "PAD-E-qwen25vl": 0.0}
    bona, att = _systems(effects)
    primary = analysis.primary_endpoint(bona, att, n_boot=1000)
    deltas = hy.per_subject_deltas(bona, att)
    r = hy.h3(deltas, primary, n_boot=1000)
    assert r["colour_system"] == "PAD-A" and r["a"] and r["b"] and r["c"]
    h1 = analysis.h1_decision(primary)["systems_meeting"]
    assert "PAD-A" in h1 and "PAD-E-qwen25vl" not in h1
    assert hy.h7_placebo(bona, att, [], n_boot=200)["supported"] is None


def test_h7_placebo_equivalence_and_stained_thumb():
    # 18 thumb crops per subject and hand at D1 (3 phones x 2 torch x 3 repeats), as now registered
    bona = simulate.simulate_cohort(40, effect=0.3, seed=7)
    att = simulate.simulate_attacks(2000, seed=7)
    r = hy.h7_placebo(bona, att, ["SIM"], n_boot=1000)
    assert r["supported"] is True and r["margin"] == 0.05
    assert r["per_system"]["SIM"]["score_equivalent"] is True
    th = analysis.treated_hand_by_subject(bona)
    hit = (bona.finger == "thumb") & (bona.hand.values == th.reindex(bona.subject).values) & (bona.day == 1)
    stained = bona.copy()
    stained.loc[hit, "score"] -= 0.4
    r = hy.h7_placebo(stained, att, ["SIM"], n_boot=1000)
    assert r["supported"] is False and r["per_system"]["SIM"]["score_equivalent"] is False


# ---------------------------------------------------------------- H4
def _matching(effect, n=40, seed=0):
    g = simulate.simulate_cohort(n, effect=effect, repeats=3, seed=seed)
    rng = np.random.default_rng(seed + 10)
    imp = g.sample(n=6000, replace=True, random_state=seed).assign(score=lambda d: rng.normal(0.3, 0.1, len(d)))
    return g, imp


def test_h4a_equivalent_without_effect_and_not_with_effect():
    g, imp = _matching(0.0)
    r = hy.h4a_fnmr_tost(g, imp, n_boot=1000)
    assert r["rule_of_three_ok"] and r["equivalent"]
    g2, imp2 = _matching(0.6, seed=1)
    assert not hy.h4a_fnmr_tost(g2, imp2, n_boot=1000)["equivalent"]


def test_h4b_dz_and_fta():
    g, _ = _matching(0.15, seed=2)
    r = hy.h4b_genuine_dz(g, n_boot=1000)
    assert r["dz"] < -0.3 and r["supported"] and not r["tost_equivalent"]
    crops = g.drop_duplicates("image_id").assign(path="x.png")
    rng = np.random.default_rng(0)
    crops["ok"] = (rng.random(len(crops)) > np.where(crops.treated == 1, 0.3, 0.02)).astype(int)
    f = hy.fta_paired(crops, n_boot=1000)
    assert f["delta_fta"] > 0.1 and f["ci_lo"] > 0 and f["p_wilcoxon"] < 0.001


# ---------------------------------------------------------------- H5
def test_colour_matched_species_is_17_of_18():
    att = pd.DataFrame({"pai": COLFISPOOF_COLORED_SILICONE + ["playdoh"],
                        "loo_group": ["colored_silicone"] * 18 + ["default_color"]})
    sp = hy.colour_matched_species(att)
    assert len(sp) == 17 and "ds_red" not in sp and "ds_red_brown" in sp


def test_mitigation_reduction_and_noninferiority():
    rng = np.random.default_rng(0)
    subj = [f"S{i}" for i in range(40)]
    m0 = pd.DataFrame([{"subject": s, "seed": k, "delta": rng.normal(0.2, 0.05)} for s in subj for k in range(3)])
    mx = m0.assign(delta=m0.delta * 0.3)
    r = hy.mitigation_reduction(m0, mx, n_boot=500)
    assert r["R"] == pytest.approx(0.7, abs=1e-9) and r["seeds"] == [0, 1, 2]
    att = simulate.simulate_attacks(3000)
    att["pai"] = rng.choice(COLFISPOOF_COLORED_SILICONE[:5], len(att))
    thr = analysis.threshold_at_apcer(att.score, 0.05)
    same = hy.apcer_noninferiority(att, att, thr, thr, n_boot=500)
    assert same["delta"] == 0 and same["non_inferior"]
    worse = hy.apcer_noninferiority(att, att.assign(score=att.score + 0.1), thr, thr, n_boot=500)
    assert worse["delta"] > 0.02 and not worse["non_inferior"]
    b = simulate.simulate_cohort(20, phones=("P1",), repeats=2)
    ok = hy.control_bpcer_noninferiority(b, b, 0.7, 0.7, n_boot=500)
    bad = hy.control_bpcer_noninferiority(b, b, 0.7, 0.8, n_boot=500)
    assert ok["non_inferior"] and not bad["non_inferior"]
    assert hy.h5_decision(r, same, ok) and not hy.h5_decision(r, worse, ok)


# ---------------------------------------------------------------- H6
def test_stainstress_validation():
    rng = np.random.default_rng(1)
    rows = []
    for k, sysname in enumerate(["PAD-A", "PAD-B", "PAD-C", "PAD-D", "PAD-E"]):
        for s in range(30):
            real = 0.05 + 0.05 * k + rng.uniform(0, 0.3)
            rows.append({"subject": f"S{s}", "system": sysname, "real_bpcer": real,
                         "pred_bpcer": real + rng.normal(0, 0.03), "control_bpcer": 0.05})
    r = hy.stainstress_validation(pd.DataFrame(rows), n_boot=300)
    assert r["median_rho"] > 0.8 and r["kendall_tau"] == pytest.approx(1.0) and r["supported"]
    shuffled = pd.DataFrame(rows).assign(pred_bpcer=lambda d: rng.permutation(d.pred_bpcer.to_numpy()))
    assert not hy.stainstress_validation(shuffled, n_boot=300)["supported"]


def test_notebook_label_is_mapped_to_prereg_label():
    bona = simulate.simulate_cohort(4, phones=("P1",), repeats=1, system="PAD-E-qwen")
    att = simulate.simulate_attacks(500, system="PAD-E-qwen")
    assert analysis.primary_endpoint(bona, att, n_boot=100).system.tolist() == ["PAD-E-qwen25vl"]
    assert analysis.did_mixed_model(bona.assign(score=bona.score.clip(0, 1))).logit is True
