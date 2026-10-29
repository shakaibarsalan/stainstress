"""StainStress: synthetic henna at fixed Delta-E00 levels on unstained bona fide crops (plan J).

Input: a crops manifest (columns as written by `pilot.crop_session`: image_id, src_image_id,
subject, session, day, hand, finger, treated, phone, torch, repeat, ok, ..., path, split).
Output folder:
  images/L<level>/<image_id>_ss<level>.png   stained crops (black background untouched)
  stress_manifest.csv                          one row per (source crop, level)
  stress_meta.json                             k_henna, levels, seed, counts
Each output row keeps the source columns and overrides:
  image_id = <src crop id>_ss<level>, src_image_id = <src crop id> (the photo id moves to
  src_photo_id), path, dose = achieved pad Delta-E00, stress_level, treated = 1,
  split = "stress", plus dose_od (median pad OD dose), stress_reached, stress_seed.
Deterministic: each (crop, level) draws its dose field from a generator seeded by
(seed, crc32(image_id), level), so results do not depend on row order or on --limit.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mehndiprint.stain.model import DEFAULT_K_HENNA, unit
from mehndiprint.stain.synth import stain_to_target

STRESS_LEVELS = (2, 4, 6, 8, 12, 16)


def select_unstained(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that show unstained skin: treated == 0, or day 0 (pre-application), usable crops only."""
    keep = pd.Series(True, index=df.index)
    if "ok" in df.columns:
        keep &= df["ok"].fillna(0).astype(int) == 1
    if "path" in df.columns:
        keep &= df["path"].fillna("").astype(str).str.len() > 0
    if "treated" in df.columns:
        unst = df["treated"].fillna(0).astype(int) == 0
        if "day" in df.columns:
            unst |= pd.to_numeric(df["day"], errors="coerce").fillna(-1) == 0
        keep &= unst
    return df[keep]


def _rng_for(seed: int, image_id: str, level: float) -> np.random.Generator:
    return np.random.default_rng([int(seed), zlib.crc32(str(image_id).encode("utf-8")), int(round(level * 100))])


def _resolve(path: str, base: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else base / p


def run_stress(manifest, out_dir, k=None, levels=STRESS_LEVELS, seed: int = 0, select: str = "unstained",
               furrow_pool: bool = True, limit: int | None = None, tol: float = 0.05) -> pd.DataFrame:
    """Write stained copies of the selected crops at each Delta-E00 level; return the new manifest."""
    manifest = Path(manifest)
    out_dir = Path(out_dir)
    k = unit(DEFAULT_K_HENNA if k is None else k)
    df = pd.read_csv(manifest)
    if select == "unstained":
        src = select_unstained(df)
    elif select == "all":
        src = df[df["path"].fillna("").astype(str).str.len() > 0]
    else:
        raise ValueError(f"select must be 'unstained' or 'all', got {select!r}")
    if limit:
        src = src.head(int(limit))
    rows, failures = [], []
    for r in src.to_dict("records"):
        crop_id = str(r["image_id"])
        img = cv2.imread(str(_resolve(str(r["path"]), manifest.parent)), cv2.IMREAD_COLOR)
        if img is None:
            failures.append({"image_id": crop_id, "reason": "unreadable"})
            continue
        for lvl in levels:
            res = stain_to_target(img, None, k, float(lvl), _rng_for(seed, crop_id, lvl), furrow_pool, tol=tol)
            d = out_dir / "images" / f"L{int(lvl):02d}"
            d.mkdir(parents=True, exist_ok=True)
            new_id = f"{crop_id}_ss{int(lvl):02d}"
            path = d / f"{new_id}.png"
            cv2.imwrite(str(path), res.img)
            row = dict(r)
            if "src_image_id" in row:
                row["src_photo_id"] = row["src_image_id"]
            row.update({
                "image_id": new_id, "src_image_id": crop_id, "path": str(path),
                "dose": round(res.de00, 4), "stress_level": lvl, "treated": 1, "split": "stress",
                "dose_od": round(res.scale, 5), "stress_reached": int(res.reached), "stress_seed": seed,
            })
            rows.append(row)
    out = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "stress_manifest.csv", index=False)
    meta = {"k_henna": [float(x) for x in k], "levels": list(levels), "seed": seed, "select": select,
            "furrow_pool": furrow_pool, "source_manifest": str(manifest), "n_source": int(len(src)),
            "n_rows": int(len(out)), "failures": failures,
            "n_not_reached": int((out["stress_reached"] == 0).sum()) if len(out) else 0}
    (out_dir / "stress_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


def run_matched(manifest, dose_table: pd.DataFrame, out_dir, k_by_subject, day: int = 1, seed: int = 0,
                furrow_pool: bool = True, tol: float = 0.05) -> pd.DataFrame:
    """H6 StainStress prediction: stain each subject's D0 allocated-hand stainable-finger crops to that
    subject's measured dose on `day` for the same finger (prereg 5.4, H6).

    dose_table: columns subject, day, finger, de00 (`pilot.dose_by_subject_day`).
    k_by_subject: {subject: k_henna} from a stain model fitted on the OTHER folds, or one vector for all.
    Output rows copy the source crop and set day = `day`, treated = 1, split = "stainstress",
    dose = achieved pad Delta-E00, target_dose; written to <out_dir>/stainstress_manifest.csv.
    (subject, finger) pairs with no measured dose are skipped and listed in stainstress_meta.json."""
    from mehndiprint.schema import STAINABLE_FINGERS

    manifest, out_dir = Path(manifest), Path(out_dir)
    df = pd.read_csv(manifest)
    ok = df["ok"].fillna(0).astype(int) == 1 if "ok" in df.columns else pd.Series(True, index=df.index)
    src = df[ok & (df["day"] == 0) & (df["treated"] == 1) & df["finger"].isin(STAINABLE_FINGERS)
             & (df["path"].fillna("").astype(str).str.len() > 0)]
    target = dose_table[dose_table["day"] == day].set_index(["subject", "finger"])["de00"]
    rows, skipped, failures = [], [], []
    for r in src.to_dict("records"):
        key = (r["subject"], r["finger"])
        if key not in target.index or not np.isfinite(target[key]):
            skipped.append({"image_id": r["image_id"], "subject": r["subject"], "finger": r["finger"]})
            continue
        k = k_by_subject[r["subject"]] if isinstance(k_by_subject, dict) else k_by_subject
        img = cv2.imread(str(_resolve(str(r["path"]), manifest.parent)), cv2.IMREAD_COLOR)
        if img is None:
            failures.append({"image_id": r["image_id"], "reason": "unreadable"})
            continue
        lvl = float(target[key])
        res = stain_to_target(img, None, unit(k), lvl, _rng_for(seed, r["image_id"], lvl), furrow_pool, tol=tol)
        new_id = f"{r['image_id']}_sm{day}"
        d = out_dir / "images" / str(r["subject"])
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{new_id}.png"
        cv2.imwrite(str(path), res.img)
        row = dict(r)
        if "src_image_id" in row:
            row["src_photo_id"] = row["src_image_id"]
        row.update({"image_id": new_id, "src_image_id": r["image_id"], "path": str(path), "day": day,
                    "session": f"D{day}", "treated": 1, "split": "stainstress", "dose": round(res.de00, 4),
                    "target_dose": round(lvl, 4), "stress_reached": int(res.reached), "stress_seed": seed})
        rows.append(row)
    out = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "stainstress_manifest.csv", index=False)
    meta = {"day": day, "seed": seed, "source_manifest": str(manifest), "n_source": int(len(src)),
            "n_rows": int(len(out)), "skipped_no_dose": skipped, "failures": failures,
            "n_not_reached": int((out["stress_reached"] == 0).sum()) if len(out) else 0}
    (out_dir / "stainstress_meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return out


__all__ = ["STRESS_LEVELS", "select_unstained", "run_stress", "run_matched"]
