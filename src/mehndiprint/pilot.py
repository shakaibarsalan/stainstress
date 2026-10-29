"""Self-pilot plumbing: crops manifest, colorimetry tables, scoring and the G0 report.

Layout under SELFPILOT_DIR (outside git):
  raw/D<day>/<phone>/*.jpg            photos straight from the phone
  clean/D<day>/<phone>/               ingested, metadata-free, labelled  (+ manifest.csv)
  crops/D<day>/<phone>/*.png          COLFISPOOF-style fingertip crops
  crops_manifest.csv                  one row per crop (split: D0 -> train, later days -> test)
  colorimetry.csv, colorimetry_pairs.csv
  scores/<system>/{attack,bonafide}_scores.csv
  g0_report.md
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mehndiprint.colorimetry.measure import measure_colorimetry, mirror_delta_e
from mehndiprint.paths import SELFPILOT_DIR
from mehndiprint.schema import STAINABLE_FINGERS
from mehndiprint.segment import crops_from_photo

SUBJECT = "SP01"


def _merge_csv(new: pd.DataFrame, path: Path, key: str) -> pd.DataFrame:
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old[key].isin(new[key])], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def _read_manifest(manifest: Path) -> pd.DataFrame:
    """Manifests from the capture app store bare file names; resolve them next to the manifest."""
    m = pd.read_csv(manifest, dtype={"hand": str, "torch": str}, keep_default_na=False)
    base = Path(manifest).parent
    m["path"] = [p if Path(p).is_absolute() else str(base / p) for p in m["path"]]
    m["day"] = m["day"].astype(int)
    m["repeat"] = m["repeat"].astype(int)
    return m


def crop_session(manifest: Path, treated_hand: str = "L", root: Path = SELFPILOT_DIR, detector=None) -> pd.DataFrame:
    from mehndiprint.hands import HandDetector

    detector = detector or HandDetector(num_hands=2)
    m = _read_manifest(manifest)
    m = m[m.shot.isin(["slap4", "thumb"])]
    rows = []
    for r in m.itertuples():
        img = cv2.imread(r.path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(r.path)
        hand = detector.largest(img)
        fingers = ("index", "middle", "ring", "little") if r.shot == "slap4" else ("thumb",)
        crops = crops_from_photo(img, hand, r.shot) if hand is not None else []
        if hand is None:
            crops = [None] * len(fingers)
        out_dir = root / "crops" / f"D{r.day}" / r.phone
        out_dir.mkdir(parents=True, exist_ok=True)
        for finger, c in zip(fingers, crops):
            crop_id = f"{r.image_id}_{finger}"
            path = out_dir / f"{crop_id}.png"
            ok = c is not None and c.ok
            if c is not None and c.crop is not None:
                cv2.imwrite(str(path), c.crop)
            rows.append({
                "image_id": crop_id, "src_image_id": r.image_id, "subject": r.subject, "session": f"D{r.day}",
                "day": r.day, "hand": r.hand, "finger": finger,
                "treated": int(r.hand == treated_hand and finger in STAINABLE_FINGERS),
                "phone": r.phone, "torch": r.torch, "repeat": r.repeat, "ok": int(ok),
                "fail_reason": "no_hand" if c is None else c.qc.get("reason", ""),
                # QC only: MediaPipe's handedness is unreliable for palm-facing rear-camera shots
                "mp_side": hand.side_rear_camera() if hand is not None else "",
                **({k: v for k, v in c.qc.items() if k != "reason"} if c is not None else {}),
                "path": str(path) if (c is not None and c.crop is not None) else "",
                "split": "train" if r.day == 0 else "test",
            })
    df = pd.DataFrame(rows)
    _merge_csv(df, root / "crops_manifest.csv", "image_id")
    return df


def colorimetry_session(manifest: Path, treated_hand: str = "L", root: Path = SELFPILOT_DIR, detector=None):
    m = _read_manifest(manifest)
    m = m[m.shot == "color"]
    fingers, pairs = [], []
    for r in m.itertuples():
        res = measure_colorimetry(cv2.imread(r.path, cv2.IMREAD_COLOR), detector=detector)
        meta = {"src_image_id": r.image_id, "subject": r.subject, "day": r.day, "phone": r.phone, "ok": res["ok"],
                "ppi": res.get("ppi_card_plane"), "corr_residual_de00": res.get("correction_residual_de00"),
                "n_hands": res.get("n_hands", 0)}
        for f in res["fingers"]:
            fingers.append({**meta, **f})
        for p in mirror_delta_e(res["fingers"], treated_hand):
            pairs.append({**meta, **p})
    f_df, p_df = pd.DataFrame(fingers), pd.DataFrame(pairs)
    if len(f_df):
        f_df["row_id"] = f_df.src_image_id + "_" + f_df.hand + "_" + f_df.finger
        _merge_csv(f_df, root / "colorimetry.csv", "row_id")
    if len(p_df):
        p_df["row_id"] = p_df.src_image_id + "_" + p_df.finger
        _merge_csv(p_df, root / "colorimetry_pairs.csv", "row_id")
    return f_df, p_df


def _pairs(root: Path) -> pd.DataFrame:
    p = pd.read_csv(root / "colorimetry_pairs.csv")
    if "subject" not in p.columns:  # tables written before the subject column existed: the one pilot subject
        p["subject"] = SUBJECT
    return p[p.finger.isin(STAINABLE_FINGERS)]


def dose_by_subject_day(root: Path = SELFPILOT_DIR) -> pd.DataFrame:
    """Per (subject, day, finger): median mirror Delta-E00 over that session's colorimetry frames
    (prereg 4.2, the `dose` of every treated image of that subject, day and finger)."""
    return _pairs(root).groupby(["subject", "day", "finger"])["de00"].median().reset_index()


def dose_by_day(root: Path = SELFPILOT_DIR) -> pd.DataFrame:
    """Per (day, finger): median over subjects of the per-subject dose. With the one-subject
    pilot this is that subject's dose; G0 then takes the median over fingers."""
    return dose_by_subject_day(root).groupby(["day", "finger"])["de00"].median().reset_index()


def attach_dose(crops: pd.DataFrame, root: Path = SELFPILOT_DIR) -> pd.DataFrame:
    """dose = the (subject, day, finger) mirror Delta-E00 for treated crops, 0 for control crops and D0,
    NaN for a treated crop whose (subject, day, finger) has no colorimetry value."""
    path = root / "colorimetry_pairs.csv"
    crops = crops.copy()
    crops["dose"] = 0.0
    if path.exists():
        d = dose_by_subject_day(root).set_index(["subject", "day", "finger"])["de00"]
        t = (crops.treated == 1) & (crops.day > 0)
        keys = zip(crops.loc[t, "subject"], crops.loc[t, "day"], crops.loc[t, "finger"])
        crops.loc[t, "dose"] = [d.get(k, np.nan) for k in keys]
    return crops


def load_scores(root: Path = SELFPILOT_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    att, bona = [], []
    for d in sorted((root / "scores").glob("*")):
        if (d / "attack_scores.csv").exists():
            att.append(pd.read_csv(d / "attack_scores.csv"))
            bona.append(pd.read_csv(d / "bonafide_scores.csv"))
    return pd.concat(att, ignore_index=True), pd.concat(bona, ignore_index=True)
