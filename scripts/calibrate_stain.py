"""Step 4: calibrate StainStress (synthetic henna) against the real self-pilot henna.

    uv run python scripts/calibrate_stain.py

Three questions:
1. Dose scale. StainStress levels are crop-space pad Delta-E00 (same crop before vs after synthetic
   staining). The G0 `dose` is the whole-hand mirror Delta-E00 from the colorimetry photos. Here the
   real treated crops get a crop-space dose on the StainStress scale: pad-median Lab of each treated
   (L) crop vs the median pad Lab of the same finger, phone and torch at D0, minus the same shift on the
   control (R) hand (difference-in-differences removes session lighting). Also the OD dose along k.
2. Effect at matched dose. For each PAD system: the real treated-vs-control score shift (in SD of D0
   bona fide scores) and BPCER, against the synthetic dose-response curve interpolated at the real
   crop dose. Ratio real/predicted = how much harsher the synthetic stain is.
3. Appearance. Lab shift direction (dL, da, db) of real vs synthetic at matched dose, and the spatial
   spread (pad IQR of b*) - real henna is patchy, synthetic is smoother or rougher.
Writes <selfpilot>/stain/calibration/{real_crop_dose.csv, calibration.csv, CALIBRATION.md}.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mehndiprint.colorimetry.measure import delta_e00  # noqa: F401  (import check)
from mehndiprint.pad import metrics
from mehndiprint.paths import SELFPILOT_DIR
from mehndiprint.stain import model as sm

ROOT = Path(SELFPILOT_DIR)
OUT = ROOT / "stain" / "calibration"
SYSTEMS = ["PAD-D", "PAD-E-qwen", "PAD-E-siglip2"]


def de00(a, b):
    return float(sm.delta_e00(np.asarray(a, float)[None], np.asarray(b, float)[None])[0])


def crop_stats(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    px = sm.pad_pixels(img)
    lab = sm.lab_u8(px)
    od = sm.srgb_to_od(px)
    return np.median(lab, 0), np.median(od, 0), float(np.subtract(*np.percentile(lab[:, 2], [75, 25])))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stress-dir", default="stain/stress")
    ap.add_argument("--scores-dir", default="stain/stress_scores")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global OUT
    OUT = OUT / a.tag if a.tag else OUT
    OUT.mkdir(parents=True, exist_ok=True)
    k = sm.load_k(ROOT / "stain" / "k_henna_SP01.json")
    w = sm.unit(k)
    crops = pd.read_csv(ROOT / "crops_manifest.csv")
    crops = crops[crops.ok == 1].copy()
    st = [crop_stats(p) for p in crops.path]
    crops[["L", "a", "b"]] = np.array([s[0] for s in st])
    crops["od_k"] = np.array([s[1] for s in st]) @ w
    crops["b_iqr"] = [s[2] for s in st]

    key = ["hand", "finger", "phone", "torch"]
    d0 = crops[crops.day == 0].groupby(key)[["L", "a", "b", "od_k", "b_iqr"]].median()
    rows = []
    for r in crops[(crops.day > 0) & (crops.finger != "thumb")].itertuples():
        kk = (r.hand, r.finger, r.phone, r.torch)
        if kk not in d0.index:
            continue
        ref = d0.loc[kk]
        rows.append({"image_id": r.image_id, "day": r.day, "hand": r.hand, "finger": r.finger, "torch": r.torch,
                     "dL": r.L - ref.L, "da": r.a - ref.a, "db": r.b - ref.b,
                     "dod_k": r.od_k - ref.od_k, "b_iqr": r.b_iqr, "b_iqr_d0": ref.b_iqr,
                     "de00_vs_d0": de00([r.L, r.a, r.b], ref[["L", "a", "b"]].values)})
    real = pd.DataFrame(rows)
    # difference in differences: subtract the control hand's median shift for the same day/finger/torch
    ctl = real[real.hand == "R"].groupby(["day", "finger", "torch"])[["dL", "da", "db", "dod_k"]].median()
    tr = real[real.hand == "L"].copy()
    for c in ["dL", "da", "db", "dod_k"]:
        tr[c + "_did"] = [r[c] - ctl.loc[(r.day, r.finger, r.torch), c] if (r.day, r.finger, r.torch) in ctl.index
                          else np.nan for _, r in tr.iterrows()]
    # crop-space DiD Delta-E00: apply the DiD shift to the D0 treated-finger reference colour
    de = []
    for _, r in tr.iterrows():
        ref = d0.loc[(r.hand, r.finger, crops.phone.iloc[0], r.torch)][["L", "a", "b"]].values.astype(float)
        de.append(de00(ref + [r.dL_did, r.da_did, r.db_did], ref))
    tr["de00_did"] = de
    real.to_csv(OUT / "real_crop_dose.csv", index=False)
    tr.to_csv(OUT / "real_treated_did.csv", index=False)

    # synthetic: Lab shift and IQR at each level, same statistic
    ss = pd.read_csv(ROOT / a.stress_dir / "stress_manifest.csv")
    ss = ss[ss.finger != "thumb"]
    sst = [crop_stats(p) for p in ss.path]
    ss[["L", "a", "b"]] = np.array([s[0] for s in sst])
    ss["b_iqr"] = [s[2] for s in sst]
    ss["src_crop_id"] = ss.image_id.str.replace(r"_ss\d+$", "", regex=True)
    base = crops.set_index("image_id")
    for c in ["L", "a", "b", "b_iqr"]:
        ss[c + "_0"] = ss.src_crop_id.map(base[c])
    ss["dL"], ss["da"], ss["db"] = ss.L - ss.L_0, ss.a - ss.a_0, ss.b - ss.b_0
    syn_dir = ss.groupby("stress_level")[["dose", "dL", "da", "db", "dose_od", "b_iqr", "b_iqr_0"]].median()

    day_tab = tr.groupby("day").agg(n=("de00_did", "size"), de00_did=("de00_did", "median"),
                                    de00_raw=("de00_vs_d0", "median"), dL=("dL_did", "median"),
                                    da=("da_did", "median"), db=("db_did", "median"),
                                    dod_k=("dod_k_did", "median"), b_iqr=("b_iqr", "median"))
    ctl_tab = real[real.hand == "R"].groupby("day")["de00_vs_d0"].median().rename("ctl_de00_vs_d0")
    day_tab = day_tab.join(ctl_tab)

    # effect: synthetic curve (test_src) vs real treated-control difference
    cal = []
    for system in SYSTEMS:
        bf = pd.read_csv(ROOT / "scores" / system / "bonafide_scores.csv")
        att = pd.read_csv(ROOT / "scores" / system / "attack_scores.csv")
        thr = metrics.threshold_at_apcer(att["score"], 0.05)
        sd0 = bf[(bf.hand == "R") & (bf.day > 0) & (bf.finger != "thumb")].score.std()  # control-hand spread, same for every system
        p = ROOT / a.scores_dir / f"{system}.csv"
        if not p.exists():
            continue
        sc = pd.read_csv(p)
        sc = sc[(sc.src_split == "test") & (sc.finger != "thumb")]
        base_mean = sc[sc.stress_level == 0].score.mean()
        curve = sc.groupby("stress_level").score.apply(lambda s: metrics.bpcer(s, thr)).rename("bpcer_apcer5").to_frame()
        lv = curve.index.values.astype(float)
        shift_curve = (sc.groupby("stress_level").score.mean() - base_mean).reindex(lv).values / sd0
        for day in sorted(tr.day.unique()):
            t = bf[(bf.day == day) & (bf.hand == "L") & (bf.finger != "thumb")]
            c = bf[(bf.day == day) & (bf.hand == "R") & (bf.finger != "thumb")]
            if t.empty or c.empty:
                continue
            dose = float(day_tab.loc[day, "de00_did"])
            real_shift = (t.score.mean() - c.score.mean()) / sd0
            real_dbpcer = metrics.bpcer(t.score, thr) - metrics.bpcer(c.score, thr)
            pred_dbpcer = np.interp(dose, lv, curve.bpcer_apcer5.values) - curve.bpcer_apcer5.iloc[0]
            pred_shift = np.interp(dose, lv, shift_curve)
            # effective synthetic dose that reproduces the real score shift (monotone part of the curve)
            mono = np.maximum.accumulate(-shift_curve) if shift_curve[-1] < 0 else np.maximum.accumulate(shift_curve)
            target = -real_shift if shift_curve[-1] < 0 else real_shift
            eff = float(np.interp(target, mono, lv)) if target > 0 else 0.0
            cal.append({"system": system, "day": day, "crop_dose_de00": round(dose, 2),
                        "real_shift_sd": round(real_shift, 2), "pred_shift_sd": round(pred_shift, 2),
                        "real_dBPCER_pp": round(100 * real_dbpcer, 1), "pred_dBPCER_pp": round(100 * pred_dbpcer, 1),
                        "effective_synth_dE00": round(eff, 2), "n_t": len(t), "n_c": len(c)})
    cal = pd.DataFrame(cal)
    cal.to_csv(OUT / "calibration.csv", index=False)
    day_tab.round(3).to_csv(OUT / "real_dose_by_day.csv")
    syn_dir.round(3).to_csv(OUT / "synthetic_shift_by_level.csv")
    print(day_tab.round(2).to_string())
    print(syn_dir.round(2).to_string())
    print(cal.to_string(index=False))
    json.dump({"k": [float(x) for x in w]}, open(OUT / "k_used.json", "w"))


if __name__ == "__main__":
    main()
