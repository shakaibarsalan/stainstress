import cv2
import numpy as np
import pandas as pd
import pytest

from mehndiprint.stain.model import DEFAULT_K_HENNA
from mehndiprint.stain.stress import run_matched
from mehndiprint.stain.synth import synthetic_crop
from mehndiprint.stats import e5, hypotheses as hy, simulate


def test_subject_folds_balanced_and_deterministic():
    subs = [f"S{i:02d}" for i in range(23)]
    a, b = e5.subject_folds(subs), e5.subject_folds(list(reversed(subs)))
    assert a.equals(b) and a.subject.is_unique and sorted(a.subject) == subs
    assert a.fold.value_counts().max() - a.fold.value_counts().min() <= 1
    assert not a.equals(e5.subject_folds(subs, seed=1))
    with pytest.raises(ValueError):
        e5.subject_folds(subs[:3])


def _crops(tmp_path, subjects=("S1", "S2"), days=(0, 1)):
    rows = []
    for si, s in enumerate(subjects):
        for day in days:
            for hand in ("L", "R"):
                for finger in ("thumb", "index", "middle"):
                    img, _ = synthetic_crop(rng=si * 100 + day * 10 + len(rows))
                    p = tmp_path / f"{s}_{day}_{hand}_{finger}.png"
                    cv2.imwrite(str(p), img)
                    rows.append({"image_id": p.stem, "subject": s, "day": day, "session": f"D{day}", "hand": hand,
                                 "finger": finger, "treated": int(hand == "L" and finger != "thumb"),
                                 "phone": "P1", "torch": "off", "repeat": 0, "ok": 1, "path": str(p),
                                 "split": "train" if day == 0 else "test"})
    m = pd.DataFrame(rows)
    m.to_csv(tmp_path / "crops_manifest.csv", index=False)
    return m


def test_run_matched_hits_each_subjects_dose(tmp_path):
    _crops(tmp_path)
    dose = pd.DataFrame({"subject": ["S1", "S1", "S2"], "day": [1, 1, 1], "finger": ["index", "middle", "index"],
                         "de00": [6.0, 9.0, 4.0]})
    out = run_matched(tmp_path / "crops_manifest.csv", dose, tmp_path / "ss", DEFAULT_K_HENNA)
    # D0 allocated-hand stainable crops: S1 index+middle, S2 index (S2 middle has no dose -> skipped)
    assert sorted(out.src_image_id) == ["S1_0_L_index", "S1_0_L_middle", "S2_0_L_index"]
    assert (out.day == 1).all() and (out.treated == 1).all() and (out.split == "stainstress").all()
    assert np.allclose(out.dose, out.target_dose, atol=0.3)
    import json
    meta = json.loads((tmp_path / "ss" / "stainstress_meta.json").read_text())
    assert [x["image_id"] for x in meta["skipped_no_dose"]] == ["S2_0_L_middle"]


def test_prepare_folds_writes_disjoint_manifests_and_commands(tmp_path):
    crops = _crops(tmp_path, subjects=[f"S{i}" for i in range(5)])
    pairs = pd.DataFrame({"subject": [f"S{i}" for i in range(5)], "day": 1, "finger": "index", "de00": 5.0})
    pairs.to_csv(tmp_path / "pairs.csv", index=False)
    pool = crops.head(2).assign(subject="POOL", image_id=lambda d: "pool_" + d.image_id)
    pool.to_csv(tmp_path / "pool.csv", index=False)
    folds = e5.subject_folds(crops.subject.unique(), n_folds=5)
    script = e5.prepare_folds(tmp_path / "crops_manifest.csv", tmp_path / "pairs.csv", folds, tmp_path / "pool.csv",
                              tmp_path / "e5", mitigations=("M0", "M3"), seeds=(0,))
    text = script.read_text()
    for k in range(5):
        m = pd.read_csv(tmp_path / "e5" / f"fold{k}" / "test_manifest.csv")
        test_subj = set(folds.loc[folds.fold == k, "subject"])
        assert set(m.loc[m.split == "test", "subject"]) == test_subj
        assert set(m.loc[m.split == "train", "subject"]) == {"POOL"}  # Arm A never in training
        tp = pd.read_csv(tmp_path / "e5" / f"fold{k}" / "train_pairs.csv")
        assert not set(tp.subject) & test_subj
    assert text.count("mehndiprint.stain.cli fit") == 5 and text.count("--mitigation M3") == 5
    assert "--dose-from" in text and text.count("--mitigation M0") == 5


def test_collect_deltas_feeds_mitigation_reduction(tmp_path):
    bona = simulate.simulate_cohort(10, effect=0.3, phones=("P1",), repeats=1, system="PAD-A")
    bona["split"] = "test"
    folds = e5.subject_folds(bona.subject.unique(), n_folds=2)
    for k in (0, 1):
        subj = set(folds.loc[folds.fold == k, "subject"])
        for m, shrink in (("M0", 1.0), ("M3", 0.4)):
            for s in (0, 1):
                d = tmp_path / f"fold{k}" / f"PAD-A-{m}-s{s}"
                d.mkdir(parents=True)
                b = bona[bona.subject.isin(subj)].copy()
                b["score"] = b.score + (1 - shrink) * 0.3 * b.treated * (b.day > 0) * (b.dose / 12.0)
                b.to_csv(d / "bonafide_scores.csv", index=False)
                simulate.simulate_attacks(1000, seed=s, system="PAD-A").to_csv(d / "attack_scores.csv", index=False)
    deltas = e5.collect_deltas(tmp_path, folds)
    assert set(deltas.mitigation) == {"M0", "M3"} and deltas.subject.nunique() == 10
    r = hy.mitigation_reduction(deltas[deltas.mitigation == "M0"], deltas[deltas.mitigation == "M3"], n_boot=200)
    assert r["R"] > 0.3 and r["seeds"] == [0, 1]


def test_h6_input_table():
    real = simulate.simulate_cohort(8, effect=0.3, phones=("P1",), repeats=1, system="PAD-A")
    pred = real[(real.day == 1) & (real.treated == 1)].copy()
    t = e5.h6_input(pred, real, {"PAD-A": 0.7})
    assert len(t) == 8 and np.allclose(t.pred_bpcer, t.real_bpcer)
    assert hy.stainstress_validation(t.assign(system="PAD-A"), n_boot=100)["per_system"]["PAD-A"]["rho"] == pytest.approx(1.0)
