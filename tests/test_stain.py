import json
import random

import cv2
import numpy as np
import pandas as pd
import pytest

from mehndiprint.colorimetry import card
from mehndiprint.colorimetry.measure import srgb01_to_lab
from mehndiprint.segment import roi_200x100
from mehndiprint.stain import mitigations as mit
from mehndiprint.stain import model as sm
from mehndiprint.stain import remove, stress, synth


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


@pytest.fixture(scope="module")
def crop():
    return synth.synthetic_crop(7, tone=0.3)


# ---------------------------------------------------------------- model

def test_od_roundtrip_and_prior():
    rng = np.random.default_rng(0)
    rgb = rng.uniform(0.01, 1.0, (5000, 3))
    assert np.abs(sm.od_to_srgb(sm.srgb_to_od(rgb)) - rgb).max() < 1e-9
    codes = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, 1)
    assert np.array_equal(sm.od_to_u8(sm.srgb_to_od(codes)), codes)          # every 8-bit code survives
    assert np.allclose(sm.srgb_to_od(codes), sm.srgb_to_od(codes / 255.0))    # LUT == float path
    img = rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)
    assert np.array_equal(sm.od_to_img(sm.img_to_od(img)), img)
    assert np.allclose(sm.srgb_to_od(np.ones(3)), 0)                          # white has zero OD
    assert np.allclose(sm.lab_u8(codes), srgb01_to_lab(codes[None] / 255.0)[0])
    k = sm.DEFAULT_K_HENNA
    assert np.isclose(np.linalg.norm(k), 1) and k[2] > k[1] > k[0] >= 0      # lawsone: B > G > R
    assert np.allclose(k, sm.k_henna_from_card())


def paired_pixels(k_true, n_pairs=12, n_px=1500, seed=0):
    """Treated / control pad pixels for n_pairs people with a natural skin-tone spread, ridge and
    pigment texture, hand asymmetry, per-pixel dose variation, sensor noise and 8-bit quantisation."""
    rng = np.random.default_rng(seed)
    base = sm.srgb_to_od(np.array(dict((n, c) for n, c, _ in card.PATCHES)["S2"]) / 255.0)
    ones = np.ones(3)

    def texture(n):
        return (rng.normal(0, 0.05, n)[:, None] * ones + rng.normal(0, 0.02, n)[:, None] * sm.MELANIN_OD
                + rng.normal(0, 0.02, n)[:, None] * sm.HEMOGLOBIN_OD)

    def to_px(od):
        return np.clip(np.round((sm.od_to_srgb(od) + rng.normal(0, 0.01, od.shape)) * 255), 0, 255).astype(np.uint8)

    T, C = [], []
    for _ in range(n_pairs):
        skin = base + rng.uniform(-0.3, 1.0) * sm.MELANIN_OD + rng.normal(0, 0.05) * sm.HEMOGLOBIN_OD
        asym = rng.normal(0, 0.02) * sm.MELANIN_OD + rng.normal(0, 0.02) * ones
        d = rng.uniform(0.1, 0.7) * rng.lognormal(0, 0.25, n_px)
        C.append(to_px(skin + texture(n_px)))
        T.append(to_px(skin + asym + texture(n_px) + d[:, None] * k_true))
    return T, C


def test_fit_recovers_known_k():
    k_true = unit([0.25, 0.55, 0.80])
    T, C = paired_pixels(k_true)
    fit = sm.fit_henna_vector(T, C, melanin=sm.MELANIN_OD)
    assert fit.k @ k_true > 0.98, fit.diagnostics
    assert fit.k_median @ k_true > 0.98 and fit.k_pixel @ k_true > 0.98
    assert np.isclose(fit.decoder @ fit.k, 1) and abs(fit.decoder @ sm.MELANIN_OD) < 1e-9
    # a single pooled pair also works (one array per side)
    one = sm.fit_henna_vector(np.concatenate(T), np.concatenate(C))
    assert one.k @ k_true > 0.98


def test_estimate_dose_reads_constant_dose(crop):
    img, mask = crop
    stained = synth.apply_stain(img, mask, sm.DEFAULT_K_HENNA, 0.3)
    est = sm.estimate_dose(stained, mask, sm.DEFAULT_K_HENNA, sm.median_od(img, mask))
    assert abs(est.median - 0.3) < 0.03
    assert np.isnan(est.dose_map[~mask]).all()


def test_fade_fit_recovers_half_life():
    rng = np.random.default_rng(1)
    days = np.repeat([0, 1, 3, 7, 14], 4)
    lam = np.log(2) / 5.0
    doses = np.where(days == 0, 0.0, 10 * np.exp(-lam * (days - 1)) * rng.lognormal(0, 0.03, len(days)))
    f = sm.fit_fade(days, doses)
    assert abs(f.half_life - 5.0) / 5.0 < 0.1 and abs(f.d1 - 10) < 1.0 and f.n == 16


# ---------------------------------------------------------------- synthesis

@pytest.mark.parametrize("target", [4.0, 12.0])
def test_stain_to_target_hits_delta_e(crop, target):
    img, mask = crop
    res = synth.stain_to_target(img, mask, sm.DEFAULT_K_HENNA, target, np.random.default_rng(3))
    assert abs(res.de00 - target) <= 0.3 and res.reached
    assert res.img.shape == img.shape and res.img.dtype == np.uint8
    assert np.array_equal(res.img[~mask], img[~mask])            # background untouched
    assert (res.img[img.max(-1) == 0] == 0).all()                 # black stays black
    assert (res.img[mask].max(-1) > 1).all()                       # no finger pixel turns background-black
    # henna absorbs blue most: B drops more than R on the pad
    pad = sm.pad_region(mask)
    drop = img[pad].astype(float).mean(0) - res.img[pad].astype(float).mean(0)   # BGR
    assert drop[0] > drop[2] > 0 or drop[0] > 0 >= drop[2]
    # furrow pooling: the dose field is not constant and correlates with darker (higher OD) pixels
    y_od = sm.img_to_od(img).mean(-1)
    assert np.corrcoef(res.dose_field[pad], y_od[pad])[0, 1] > 0.2


# ---------------------------------------------------------------- removal / detector

def test_removal_reduces_delta_e(crop):
    img, mask = crop
    pad = sm.pad_region(mask)
    k = sm.DEFAULT_K_HENNA
    # population baseline fitted on other people's unstained crops (tones around this one)
    pop = [synth.synthetic_crop(20 + i, width=126, height=189, tone=t)[0]
           for i, t in enumerate((0.0, 0.15, 0.3, 0.45, 0.6))]
    rem = remove.StainRemover.fit(pop, k, decoder="gls")
    for target in (8.0, 12.0):
        st = synth.stain_to_target(img, mask, k, target, 1).img
        before = synth.pad_delta_e(img, st, pad)
        # per-subject reference (unstained D0 capture of the same finger)
        after = synth.pad_delta_e(img, remove.remove_stain(st, k, mask, reference_od=sm.median_od(img, mask)), pad)
        assert after <= 0.3 * before, (before, after)
        out = rem(st)
        assert np.array_equal(out[~mask], img[~mask])
        assert synth.pad_delta_e(img, out, pad) <= 0.3 * before
    # stain-invariant projection (no baseline): stained and unstained map to nearly the same image
    a = remove.remove_stain(img, k, mask)
    b = remove.remove_stain(synth.stain_to_target(img, mask, k, 8.0, 2).img, k, mask)
    assert synth.pad_delta_e(a, b, pad) < 1.5


def test_condition_detector_and_m5_threshold():
    def roi(seed, tone):
        return roi_200x100(synth.synthetic_crop(seed, width=120, height=220, tone=tone)[0])

    imgs = [roi(40 + i, t) for i, t in enumerate(np.linspace(-0.2, 0.8, 6))]
    det = remove.ConditionDetector.fit_synthetic(imgs, sm.DEFAULT_K_HENNA, mit.uniform_dose_sampler(4, 16), 0)
    test = roi(99, 0.3)
    stained = synth.stain_to_target(test, None, sm.DEFAULT_K_HENNA, 8.0, 5).img
    assert det.p_stained(stained) > 0.5 > det.p_stained(test)
    assert remove.ConditionDetector.from_dict(json.loads(json.dumps(det.to_dict()))).p_stained(stained) > 0.5

    rng = np.random.default_rng(0)
    att = rng.normal(0.2, 0.1, 2000)
    p_att = rng.uniform(0, 1, 2000)
    bona = rng.normal(0.65, 0.15, 1000)
    synth_bona = rng.normal(0.55, 0.12, 1000)
    # loose attack cap: the threshold equalises BPCER on synthetic stained bona fide
    th = mit.condition_aware_threshold(att, synth_bona, bona_unstained_scores=bona, attack_p_stained=p_att,
                                       max_apcer=0.5)
    assert th.t_stained < th.t_unstained
    assert 0 < th.target_bpcer < 0.1
    assert th.info["bpcer_synth_at_t_stained"] <= th.target_bpcer + 1e-9
    acc = th.accept([0.3, 0.3], [0.9, 0.1])
    assert acc[0] == (0.3 >= th.t_stained) and acc[1] == (0.3 >= th.t_unstained)
    # default cap (APCER 10 % on attacks flagged as stained) binds and bounds the attack risk
    th2 = mit.condition_aware_threshold(att, synth_bona, bona_unstained_scores=bona, attack_p_stained=p_att)
    assert th.t_stained <= th2.t_stained == th2.info["t_floor"] < th2.t_unstained
    assert th2.info["apcer_flagged_at_t_stained"] <= 0.10 + 1e-9


# ---------------------------------------------------------------- mitigations

def test_augmentations_keep_shape_and_dtype(crop):
    from mehndiprint.pad.pad_a import geometric_augment

    roi = roi_200x100(crop[0])
    f = mit.stain_augment(random.Random(0), sm.DEFAULT_K_HENNA, mit.uniform_dose_sampler(2, 16), p=1.0)
    out = f(roi)
    assert out.shape == roi.shape and out.dtype == np.uint8 and not np.array_equal(out, roi)
    assert np.array_equal(mit.stain_augment(random.Random(0), p=0.0)(roi), roi)
    g = mit.grayscale()(roi)
    assert g.shape == roi.shape and g.dtype == np.uint8
    assert np.array_equal(g[..., 0], g[..., 1]) and np.array_equal(g[..., 1], g[..., 2])
    chain = mit.compose(f, geometric_augment(random.Random(1)), mit.grayscale())
    c = chain(roi)
    assert c.shape == roi.shape and c.dtype == np.uint8
    # full crop with black background: background untouched
    full = f(crop[0])
    assert np.array_equal(full[~crop[1]], crop[0][~crop[1]])
    # label-aware wrapper: attacks (label 0) are never stained
    lab = mit.labelled(mit.bona_fide_only(f), geometric_augment(random.Random(2)))
    assert lab(roi, 0).shape == roi.shape
    assert np.array_equal(mit.bona_fide_only(f)(roi, 0), roi)
    rem = remove.StainRemover.from_reference(sm.DEFAULT_K_HENNA, sm.median_od(roi))
    r = mit.compose(rem)(out)
    assert r.shape == roi.shape and r.dtype == np.uint8


# ---------------------------------------------------------------- StainStress

def _crops_manifest(tmp_path):
    rows = []
    for i, (tone, hand, finger, day, treated) in enumerate(
            [(0.0, "R", "index", 1, 0), (0.6, "L", "ring", 0, 1), (0.3, "L", "middle", 3, 1)]):
        img, _ = synth.synthetic_crop(100 + i, width=126, height=189, tone=tone)  # smaller: keeps the test fast
        p = tmp_path / "crops" / f"c{i}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img)
        rows.append({"image_id": f"SP01_D{day}_P1_{hand}_slap4_off_r1_{finger}", "src_image_id": f"SP01_D{day}_P1_{hand}",
                     "subject": "SP01", "session": f"D{day}", "day": day, "hand": hand, "finger": finger,
                     "treated": treated, "phone": "P1", "torch": "off", "repeat": 1, "ok": 1, "fail_reason": "",
                     "L_px": 300.0, "path": str(p), "split": "train" if day == 0 else "test"})
    path = tmp_path / "crops_manifest.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_stress_runner_schema_and_determinism(tmp_path):
    man = _crops_manifest(tmp_path)
    out = stress.run_stress(man, tmp_path / "ss", seed=11)
    src = pd.read_csv(man)
    assert len(out) == 2 * len(stress.STRESS_LEVELS)        # the treated D3 crop is excluded
    for c in ("image_id", "src_image_id", "src_photo_id", "path", "dose", "stress_level", "treated", "split",
              "dose_od", "subject", "day", "hand", "finger", "phone", "torch", "repeat"):
        assert c in out.columns, c
    assert (out.treated == 1).all() and (out.split == "stress").all()
    assert set(out.src_image_id) == set(src.image_id[:2])
    assert sorted(out.stress_level.unique()) == list(stress.STRESS_LEVELS)
    assert (abs(out.dose - out.stress_level) <= 0.3).all()
    on_disk = pd.read_csv(tmp_path / "ss" / "stress_manifest.csv")
    assert len(on_disk) == len(out) and json.loads((tmp_path / "ss" / "stress_meta.json").read_text())["n_rows"] == 12
    for r in out.itertuples():
        a, b = cv2.imread(r.path), cv2.imread(src.set_index("image_id").loc[r.src_image_id, "path"])
        assert a.shape == b.shape and (a[b.max(-1) == 0] == 0).all()
    # deterministic given the seed, independent of which levels / rows are run
    again = stress.run_stress(man, tmp_path / "ss2", levels=(4,), seed=11)
    for r in again.itertuples():
        first = out[out.image_id == r.image_id].iloc[0]
        assert np.array_equal(cv2.imread(r.path), cv2.imread(first.path)) and r.dose == first.dose


def test_cli_fit_stress_remove(tmp_path):
    from mehndiprint.stain import cli

    T, C = paired_pixels(unit([0.1, 0.5, 0.86]), n_pairs=6, n_px=500, seed=4)
    np.savez(tmp_path / "pairs.npz", **{f"treated_{i}": t for i, t in enumerate(T)},
             **{f"control_{i}": c for i, c in enumerate(C)})
    man = _crops_manifest(tmp_path)
    cli.main(["fit", "--pairs", str(tmp_path / "pairs.npz"), "--out", str(tmp_path / "k.json"),
              "--orthogonalise", "melanin", "--unstained", str(man)])
    doc = sm.load_model(tmp_path / "k.json")
    assert doc["k_henna"] @ unit([0.1, 0.5, 0.86]) > 0.98 and "remover" in doc and "decoder" in doc
    cli.main(["stress", "--manifest", str(man), "--out", str(tmp_path / "ss"), "--model", str(tmp_path / "k.json"),
              "--levels", "6", "--limit", "1"])
    ss = pd.read_csv(tmp_path / "ss" / "stress_manifest.csv")
    assert len(ss) == 1 and abs(ss.dose.iloc[0] - 6) <= 0.3
    for mode in ("population", "project"):
        cli.main(["remove", "--manifest", str(tmp_path / "ss" / "stress_manifest.csv"), "--out",
                  str(tmp_path / f"rm_{mode}"), "--model", str(tmp_path / "k.json"), "--mode", mode])
        rm = pd.read_csv(tmp_path / f"rm_{mode}" / "removed_manifest.csv")
        assert len(rm) == 1 and (rm.mitigation == "M2").all() and rm.m2_dose_od.iloc[0] >= 0
        assert cv2.imread(rm.path.iloc[0]).shape == cv2.imread(ss.path.iloc[0]).shape
    assert rm.m2_dose_od.iloc[0] > 0  # the invariant projection always removes something
