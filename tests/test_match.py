import numpy as np
import pandas as pd
import pytest
import cv2

from mehndiprint.match import metrics, preprocess, protocol
from mehndiprint.match import attendify, sourceafis

SKIN = np.array([120, 150, 200], np.float32)  # BGR


# ---------------------------------------------------------------- synthetic fingertips
def fingertip_mask(h=378, w=252):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = 0.46 * w
    yc = a + 6
    dx = xx - w / 2
    cap = (dx / a) ** 2 + ((yy - yc) / (1.15 * a)) ** 2 <= 1
    return cap | ((np.abs(dx) <= a) & (yy >= yc) & (yy < h - 4))


def ridge_field(seed, h=378, w=252, period=8.0):
    """Curved (loop/whorl-like) sinusoidal ridges + smooth phase warp + spiral-phase minutiae."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * rng.uniform(0.35, 0.65), h * rng.uniform(0.3, 0.55)
    phase = 2 * np.pi * np.hypot(xx - cx, (yy - cy) * rng.uniform(0.6, 1.0)) / period + np.arctan2(yy - cy, xx - cx)
    g = rng.normal(size=(h // 40 + 3, w // 40 + 3)).astype(np.float32)
    phase += 4.0 * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(14):
        px, py = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
        phase += rng.choice([-1.0, 1.0]) * np.arctan2(yy - py, xx - px)
    return 0.5 + 0.5 * np.cos(phase)


def synthetic_finger(seed, angle=0.0, shift=(0.0, 0.0), noise_seed=0, h=378, w=252):
    m = fingertip_mask(h, w)
    img = SKIN[None, None, :] * (0.55 + 0.45 * ridge_field(seed, h, w)[..., None]) * m[..., None]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[:, 2] += shift
    img = cv2.warpAffine(img.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    mk = cv2.warpAffine(m.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0
    rng = np.random.default_rng(noise_seed)
    img = cv2.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 4, img.shape).astype(np.float32) * mk[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def fingers():
    return {"ref": synthetic_finger(1, noise_seed=10),
            "same": synthetic_finger(1, angle=6, shift=(5, -4), noise_seed=11),
            "other": synthetic_finger(2, noise_seed=12),
            "other2": synthetic_finger(3, angle=3, shift=(2, 2), noise_seed=13)}


# ---------------------------------------------------------------- preprocessing
def test_preprocess_shapes_scale_and_polarity(fingers):
    img = fingers["ref"]
    g, meta = preprocess.preprocess(img, return_meta=True)
    assert g.dtype == np.uint8 and g.ndim == 2
    # fallback: finger ~232 px wide = 16 mm -> 14.5 px/mm; 500 ppi = 19.69 px/mm
    assert meta["px_per_mm_source"] == "fingertip_width_fallback"
    assert abs(meta["ppi_out"] - 500) < 1e-6
    assert g.shape == (round(378 * meta["scale"]), round(252 * meta["scale"]))
    assert g[0, 0] == 255  # background filled white
    # explicit px/mm: 252 px over 12.8 mm -> exactly 500 ppi already -> no resize
    g2 = preprocess.preprocess(img, px_per_mm=500 / 25.4)
    assert g2.shape == img.shape[:2]
    # inversion flips the finger's grey levels
    fg = preprocess.foreground(img)
    a = preprocess.preprocess(img, px_per_mm=500 / 25.4, invert=False, background=None)
    assert np.allclose(255 - a[fg], g2[fg])
    assert preprocess.px_per_mm_from_ppi(254, 2.0) == pytest.approx(20.0)


# ---------------------------------------------------------------- Attendify
ATT_OK, ATT_WHY = attendify.available()
needs_attendify = pytest.mark.skipif(not ATT_OK, reason=f"Attendify code cannot run here: {ATT_WHY}")


@needs_attendify
def test_attendify_genuine_beats_impostor(fingers):
    m = attendify.AttendifyMatcher()
    t = {k: m.template(v) for k, v in fingers.items()}
    assert t["ref"].shape == (400, 400) and t["ref"].dtype == np.uint8
    gen = m.match(t["same"], t["ref"])
    imps = [m.match(t[k], t["ref"])["inliers"] for k in ("other", "other2")] + [m.match(t["other"], t["other2"])["inliers"]]
    assert gen["decision"] and gen["inliers"] >= 3 * max(max(imps), 12), (gen, imps)
    fused = m.compare_many(t["same"], [t["other"], t["ref"]])
    assert fused["best_index"] == 1 and fused["decision"] and fused["score"] == gen["inliers"]
    q = m.quality(fingers["ref"])
    assert q["passed"] and {"q_brightness", "q_sharpness", "q_ridge_peak_ratio"} <= set(q)
    assert m.provenance["sha256_service.py"]


@needs_attendify
def test_attendify_feature_cache_is_exact(fingers):
    cached, plain = attendify.AttendifyMatcher(), attendify.AttendifyMatcher(cache_size=0)
    a, b = cached.template(fingers["same"]), cached.template(fingers["ref"])
    first = cached.match(a, b)
    again = cached.match(a, b)  # served from the cache
    assert cached.service._detector.hits >= 2
    assert first == again == plain.match(a, b)


def test_attendify_leaves_no_stub_behind():
    import sys
    if ATT_OK:
        attendify.load_production()
    assert "app.fingerprint.service" not in sys.modules
    if "sqlalchemy" in sys.modules:
        assert hasattr(sys.modules["sqlalchemy"], "__version__")  # the real package, not our stub


# ---------------------------------------------------------------- SourceAFIS (optional)
SA_OK, SA_WHY = sourceafis.available()


@pytest.mark.skipif(not SA_OK, reason=f"SourceAFIS unavailable: {SA_WHY}")
def test_sourceafis_genuine_beats_impostor(fingers):
    m = sourceafis.SourceAFISMatcher()
    t = {k: m.template(v) for k, v in fingers.items()}
    gen = m.compare(t["same"], t["ref"])["score"]
    imp = max(m.compare(t[k], t["ref"])["score"] for k in ("other", "other2"))
    assert gen > imp + 10, (gen, imp)


# ---------------------------------------------------------------- protocol
def fake_manifest(subjects=("S1",), days=(0, 1, 3), repeats=2, phones=("P1",)):
    rows = []
    for s in subjects:
        for d in days:
            for ph in phones:
                for hand in ("L", "R"):
                    for f in ("index", "thumb"):
                        for torch in ("on", "off"):
                            for r in range(repeats):
                                iid = f"{s}_D{d}_{ph}_{hand}_{f}_{torch}{r}"
                                rows.append({"image_id": iid, "subject": s, "session": f"D{d}", "day": d,
                                             "hand": hand, "finger": f, "treated": int(hand == "L" and f != "thumb"),
                                             "phone": ph, "torch": torch, "repeat": r, "ok": 1, "path": iid})
    df = pd.DataFrame(rows)
    df.loc[df.image_id == f"{subjects[0]}_D1_P1_R_index_on0", "ok"] = 0  # one segmentation failure
    return df


class FakeMatcher:
    """Template = (subject, hand, finger); score 100 for the same finger, 1 otherwise."""
    name = "fake"

    def template(self, path, px_per_mm=None):
        return tuple(path.split("_")[i] for i in (0, 3, 4))

    def compare_many(self, probe, refs):
        s = [100.0 if probe == r else 1.0 for r in refs]
        return {"score": max(s), "best_index": int(np.argmax(s)), "decision": max(s) >= 50}


def test_genuine_protocol_table():
    crops = fake_manifest()
    pairs = protocol.genuine_pairs(crops)
    n_d0 = 2 * 2 * 2 * 2  # hands x fingers x torch x repeats
    assert len(pairs) == len(protocol.usable(crops))  # every usable crop is a probe (D0 as leave-one-out)
    d0 = pairs[pairs.day == 0]
    assert len(d0) == n_d0 and all(len(r) == 3 and p not in r for p, r in zip(d0.probe_id, d0.ref_ids))
    post = pairs[pairs.day > 0]
    assert all(len(r) == 4 for r in post.ref_ids)
    assert "S1_D1_P1_R_index_on0" not in set(pairs.probe_id)
    assert post.groupby("treated").size().to_dict() == {0: 23, 1: 8}  # thumbs + right index are control
    assert len(protocol.genuine_pairs(crops, include_d0=False)) == len(pairs) - n_d0

    out = protocol.score_pairs(pairs, FakeMatcher(), crops, loader=lambda p: p)
    assert list(out.columns[:12]) == protocol.SCORE_COLUMNS
    assert (out.score == 100).all() and (out.genuine == 1).all() and out.decision.all()
    assert set(out.ref_id) <= set(crops.loc[crops.day == 0, "image_id"])


def test_impostor_protocol_table():
    single = protocol.impostor_pairs(fake_manifest())
    assert single.empty and single.attrs["flag"] == protocol.FLAG_SINGLE_SUBJECT
    crops = fake_manifest(subjects=("S1", "S2", "S3"), days=(0, 1))
    imp = protocol.impostor_pairs(crops)
    assert (imp.day == 0).all() and (imp.subject != imp.ref_subject).all()
    assert len(imp) == 3 * 16 * 2  # 3 subjects x 16 D0 probes x 2 other subjects
    out = protocol.score_pairs(imp, FakeMatcher(), crops, loader=lambda p: p)
    assert (out.score == 1).all() and (out.genuine == 0).all()
    assert all(r.split("_")[3:5] == [h, f] for r, h, f in zip(out.ref_id, out.hand, out.finger))
    assert len(protocol.impostor_pairs(crops, max_pairs=10)) == 10


# ---------------------------------------------------------------- metrics on toy data
def test_fnmr_at_fmr_and_eer():
    imp = np.arange(1000.0)  # impostor scores 0..999
    t = metrics.threshold_at_fmr(imp, 1e-2)
    assert t["fmr_achieved"] == pytest.approx(0.01) and 989 < t["threshold"] <= 990
    gen = np.r_[np.full(5, 500.0), np.full(95, 2000.0)]
    assert metrics.fnmr_at_fmr(gen, imp, 1e-2)["fnmr"] == pytest.approx(0.05)
    assert not metrics.threshold_at_fmr(imp, 1e-3)["rule_of_three_ok"]
    assert metrics.eer([2, 3, 4, 5], [0, 1, 2, 3])["eer"] == pytest.approx(0.25)
    assert metrics.eer([5, 6], [0, 1])["eer"] == 0.0


def _toy_genuine(n_subjects=12, shift=0.0, fail_treated=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_subjects):
        base = 50 + rng.normal(0, 8)  # between-subject spread sets the D0 SD unit
        for day in (0, 1):
            for treated in (0, 1):
                for k in range(20):
                    eff = shift if (treated and day) else 0.0
                    sc = base + rng.normal(0, 2) + eff
                    if treated and day and k < fail_treated * 20:
                        sc = 0.0
                    rows.append({"subject": f"S{s}", "day": day, "treated": treated, "finger": "index",
                                 "hand": "L" if treated else "R", "phone": "P1", "torch": "on", "score": sc,
                                 "decision": sc >= 12, "matcher": "toy"})
    return pd.DataFrame(rows)


def test_tost_fnmr_and_score_shift():
    g = _toy_genuine()
    eq = metrics.tost_fnmr(g, threshold=12.0, margin=0.02)
    assert eq["estimate"] == 0 and eq["equivalent"]
    worse = metrics.tost_fnmr(_toy_genuine(fail_treated=0.1), threshold=12.0, margin=0.02)
    assert worse["estimate"] == pytest.approx(0.10) and not worse["equivalent"] and worse["p_upper"] > 0.05
    same = metrics.tost_score_shift(g, margin_sd=0.3)
    assert same["equivalent"] and abs(same["estimate_sd_units"]) < 0.3
    shifted = metrics.tost_score_shift(_toy_genuine(shift=-5.0), margin_sd=0.3)
    assert not shifted["equivalent"] and shifted["estimate_sd_units"] < -0.3
    one = metrics.tost_fnmr(g[g.subject == "S0"], threshold=12.0)
    assert "flag" in one


def test_did_model_and_pilot_and_fta():
    g = _toy_genuine(shift=-5.0)
    did = metrics.did_model(g)
    est = did["did"]["treated:post"]["estimate"]
    assert did["method"].startswith("mixedlm") and est == pytest.approx(-5.0, abs=1.0)
    single = metrics.did_model(g[g.subject == "S0"])
    assert single["method"] == "ols_hc3" and "flag" in single
    pil = metrics.pilot_by_day(g[g.subject == "S0"])
    assert list(pil.day) == [0, 1] and pil.loc[1, "did_mean_vs_d0"] < 0 and pil.pass_treated.eq(1).all()

    crops = fake_manifest(subjects=("S1", "S2"), days=(0, 1))
    crops.loc[(crops.treated == 1) & (crops.day == 1) & (crops.repeat == 0), "ok"] = 0
    f = metrics.fta_mcnemar(crops)
    # 4 treated failures; S1's R_index_on0 also failed, so that pair is concordant
    assert f["n_pairs"] == 8 and f["b"] == 3 and f["c"] == 0 and f["delta"] == pytest.approx(3 / 8)
    one = metrics.fta_mcnemar(crops[crops.subject == "S1"])
    assert one["method"] == "exact McNemar" and "flag" in one
    s = metrics.summarize(g[g.subject == "S0"], None, None)
    assert "impostor_flag" in s and s["tost_score_shift"]["flag"]
