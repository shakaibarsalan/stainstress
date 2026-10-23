"""Stain-model command line: `uv run python -m mehndiprint.stain.cli fit|stress|remove ...`

  fit     estimate k_henna from paired treated / control data and save a stain-model JSON
          (--colorimetry colorimetry.csv | --crops crops_manifest.csv | --pairs file.npz ...);
          optionally also a population removal baseline (M2) and a stain detector (M5)
          from unstained crops (--unstained), and a fade fit (--fade-pairs)
  stress  StainStress: stained copies of unstained crops at Delta-E00 2/4/6/8/12/16
  remove  M2 stain removal over a manifest (population baseline, per-subject D0 reference,
          or the stain-invariant projection)

Fit on training-fold subjects only (--subjects) when the result feeds a cross-validated test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mehndiprint.stain import model as sm


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def _subjects(df: pd.DataFrame, subjects: str | None) -> pd.DataFrame:
    if not subjects or "subject" not in df.columns:
        return df
    keep = {s.strip() for s in subjects.split(",") if s.strip()}
    return df[df["subject"].astype(str).isin(keep)]


def _read(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    base = Path(path).parent
    if "path" in df.columns:
        df["path"] = [p if (not isinstance(p, str) or not p or Path(p).is_absolute()) else str(base / p)
                      for p in df["path"]]
    return df


def _load_model_or_prior(path: str | None) -> dict:
    if path:
        return sm.load_model(path)
    return {"k_henna": sm.DEFAULT_K_HENNA.copy(), "source": "DEFAULT_K_HENNA (colour-card prior)"}


# ---------------------------------------------------------------- fit inputs

def pairs_from_colorimetry(path, treated_hand: str = "L", min_day: int = 1, subjects=None):
    """One (1, 3) sRGB 'pixel' per side per (frame, stainable finger): the pad median Lab."""
    from skimage.color import lab2rgb
    from mehndiprint.schema import STAINABLE_FINGERS

    df = _subjects(pd.read_csv(path), subjects)
    if "ok" in df.columns:
        df = df[df["ok"].astype(str).isin(["True", "1", "true"])]
    df = df[(df["day"] >= min_day) & df["finger"].isin(STAINABLE_FINGERS)].dropna(subset=["L", "a", "b"])
    control = "R" if treated_hand == "L" else "L"
    T, C = [], []
    for (_, finger), g in df.groupby(["src_image_id", "finger"]):
        t, c = g[g.hand == treated_hand], g[g.hand == control]
        if len(t) and len(c):
            T.append(lab2rgb(t[["L", "a", "b"]].to_numpy(float)[:1][None])[0])
            C.append(lab2rgb(c[["L", "a", "b"]].to_numpy(float)[:1][None])[0])
    return T, C


def _pair_key_cols(df):
    return [c for c in ("subject", "day", "phone", "torch", "repeat", "finger") if c in df.columns]


def pairs_from_crops(path, min_day: int = 1, subjects=None, max_px: int = 3000, seed: int = 0):
    """Treated crops (treated == 1, day >= min_day) paired with the other hand's crop of the same
    finger / day / phone / torch / repeat; pad pixels subsampled to max_px per side."""
    df = _subjects(_read(path), subjects)
    if "ok" in df.columns:
        df = df[df["ok"].fillna(0).astype(int) == 1]
    df = df[df["path"].fillna("").astype(str).str.len() > 0]
    keys = _pair_key_cols(df)
    kdf = df[keys].astype(str)
    df = df.assign(pair_key=kdf.agg("|".join, axis=1))
    treated = df[(df["treated"].astype(int) == 1) & (df["day"] >= min_day)]
    rng = np.random.default_rng(seed)
    T, C, ids = [], [], []
    for r in treated.itertuples():
        ctrl = df[(df["pair_key"] == r.pair_key) & (df["hand"] != r.hand)]
        if not len(ctrl):
            continue
        a = cv2.imread(r.path, cv2.IMREAD_COLOR)
        b = cv2.imread(ctrl.iloc[0]["path"], cv2.IMREAD_COLOR)
        if a is None or b is None:
            continue
        pa, pb = sm.pad_pixels(a), sm.pad_pixels(b)
        if len(pa) > max_px:
            pa = pa[rng.choice(len(pa), max_px, replace=False)]
        if len(pb) > max_px:
            pb = pb[rng.choice(len(pb), max_px, replace=False)]
        T.append(pa)
        C.append(pb)
        ids.append((r.image_id, ctrl.iloc[0]["image_id"]))
    return T, C, ids


def pairs_from_npz(paths):
    """npz files with arrays `treated` / `control`, or `treated_<i>` / `control_<i>`; RGB order."""
    T, C = [], []
    for p in paths:
        z = np.load(p, allow_pickle=False)
        if "treated" in z.files and "control" in z.files:
            T.append(z["treated"].reshape(-1, 3))
            C.append(z["control"].reshape(-1, 3))
        idx = sorted({f.split("_", 1)[1] for f in z.files if f.startswith("treated_")})
        for i in idx:
            if f"control_{i}" in z.files:
                T.append(z[f"treated_{i}"].reshape(-1, 3))
                C.append(z[f"control_{i}"].reshape(-1, 3))
    return T, C


def _unstained_images(path, subjects=None, limit: int | None = None):
    from mehndiprint.stain.stress import select_unstained

    df = select_unstained(_subjects(_read(path), subjects))
    if limit:
        df = df.head(limit)
    imgs = [cv2.imread(p, cv2.IMREAD_COLOR) for p in df["path"]]
    return [im for im in imgs if im is not None]


# ---------------------------------------------------------------- commands

def cmd_fit(a):
    sources = [x for x in (a.colorimetry, a.crops, a.pairs) if x]
    if len(sources) != 1:
        raise SystemExit("give exactly one of --colorimetry, --crops, --pairs")
    extra: dict = {}
    if a.colorimetry:
        T, C = pairs_from_colorimetry(a.colorimetry, a.treated_hand, a.min_day, a.subjects)
        extra["source"] = {"kind": "colorimetry", "path": a.colorimetry}
    elif a.crops:
        T, C, ids = pairs_from_crops(a.crops, a.min_day, a.subjects, a.max_px, a.seed)
        extra["source"] = {"kind": "crops", "path": a.crops, "pairs": [list(p) for p in ids]}
    else:
        T, C = pairs_from_npz(a.pairs)
        extra["source"] = {"kind": "npz", "paths": a.pairs}
    if not T:
        raise SystemExit("no treated / control pairs found")
    nuis = {"melanin": sm.MELANIN_OD, "hemoglobin": sm.HEMOGLOBIN_OD}
    chosen = [s.strip() for s in (a.orthogonalise or "").split(",") if s.strip()]
    fit = sm.fit_henna_vector(T, C, melanin=nuis["melanin"] if "melanin" in chosen else None,
                              hemoglobin=nuis["hemoglobin"] if "hemoglobin" in chosen else None)
    extra["fit"] = fit.to_dict()
    extra["decoder"] = fit.decoder
    extra["subjects"] = a.subjects

    if a.unstained:
        from mehndiprint.stain.remove import ConditionDetector, StainRemover
        from mehndiprint.stain.mitigations import uniform_dose_sampler
        imgs = _unstained_images(a.unstained, a.subjects, a.limit_unstained)
        if imgs:
            extra["remover"] = StainRemover.fit(imgs, fit.k, decoder=a.remover_decoder).to_dict()
            if a.detector:
                det = ConditionDetector.fit_synthetic(imgs, fit.k, uniform_dose_sampler(2, 16), a.seed)
                extra["detector"] = det.to_dict()
    if a.fade_pairs:
        from mehndiprint.schema import STAINABLE_FINGERS
        p = pd.read_csv(a.fade_pairs)
        p = p[p.finger.isin(STAINABLE_FINGERS)]
        extra["fade"] = sm.fit_fade(p["day"], p["de00"], a.min_day).to_dict()
    out = sm.save_model(a.out, fit.k, **extra)
    print(json.dumps({"out": str(out), "k_henna": [round(float(x), 4) for x in fit.k],
                      "n_pairs": len(T), "diagnostics": fit.diagnostics}, indent=1))


def cmd_stress(a):
    from mehndiprint.stain.stress import STRESS_LEVELS, run_stress
    m = _load_model_or_prior(a.model)
    levels = _floats(a.levels) if a.levels else STRESS_LEVELS
    levels = [int(x) if float(x).is_integer() else x for x in levels]
    df = run_stress(a.manifest, a.out, m["k_henna"], levels, a.seed, a.select, not a.no_furrow, a.limit)
    summary = df.groupby("stress_level")["dose"].agg(["count", "median", "min", "max"]) if len(df) else df
    print(summary.to_string() if len(df) else "no rows written")
    print(Path(a.out) / "stress_manifest.csv")


def _reference_table(df: pd.DataFrame) -> dict:
    """Per (subject, hand, finger, phone): median pad OD of the unstained day-0 crops."""
    keys = [c for c in ("subject", "hand", "finger", "phone") if c in df.columns]
    if "day" not in df.columns or not keys:
        raise SystemExit("reference mode needs day and subject/hand/finger/phone columns")
    d0 = df[pd.to_numeric(df["day"], errors="coerce") == 0]
    if "ok" in d0.columns:
        d0 = d0[d0["ok"].fillna(0).astype(int) == 1]
    ref = {}
    for key, g in d0.groupby(keys):
        ods = []
        for p in g["path"]:
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is not None:
                ods.append(sm.median_od(im))
        if ods:
            ref[key if isinstance(key, tuple) else (key,)] = np.median(np.array(ods), axis=0)
    return {"keys": keys, "ref": ref}


def cmd_remove(a):
    from mehndiprint.stain.remove import StainRemover, remove_stain, removal_dose
    m = _load_model_or_prior(a.model)
    k = m["k_henna"]
    df = _read(a.manifest)
    df = df[df["path"].fillna("").astype(str).str.len() > 0]
    if a.limit:
        df = df.head(a.limit)
    remover, refs = None, None
    if a.mode == "population":
        if a.unstained:
            remover = StainRemover.fit(_unstained_images(a.unstained, a.subjects), k, decoder=a.remover_decoder)
        elif "remover" in m:
            remover = StainRemover.from_dict(m["remover"])
        else:
            raise SystemExit("population mode needs a model JSON with a 'remover' block or --unstained")
    elif a.mode == "reference":
        refs = _reference_table(_read(a.reference_manifest) if a.reference_manifest else df)
    out_dir = Path(a.out)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in df.to_dict("records"):
        img = cv2.imread(str(r["path"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        kw: dict = {}
        if a.mode == "population":
            kw = {"baseline": remover.baseline, "decoder": remover.decoder, "smooth_sigma": remover.smooth_sigma}
        elif a.mode == "reference":
            key = tuple(r.get(c) for c in refs["keys"])
            ref = refs["ref"].get(key)
            if ref is None:
                continue
            kw = {"reference_od": ref}
        out = remove_stain(img, k, **kw)
        dose = removal_dose(img, k, **kw)
        pad = sm.pad_region(sm.foreground(img))
        path = img_dir / f"{r['image_id']}.png"
        cv2.imwrite(str(path), out)
        rows.append({**r, "src_path": r["path"], "path": str(path), "mitigation": "M2", "m2_mode": a.mode,
                     "m2_dose_od": round(float(np.median(dose[pad])) if pad.any() else 0.0, 5)})
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "removed_manifest.csv", index=False)
    print(f"{len(res)} images -> {out_dir / 'removed_manifest.csv'}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m mehndiprint.stain.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("fit", help="fit k_henna and save a stain-model JSON")
    s.add_argument("--out", required=True, help="output JSON, e.g. k_henna.json")
    s.add_argument("--colorimetry", help="pilot colorimetry.csv (per-finger pad Lab)")
    s.add_argument("--crops", help="crops manifest CSV (treated vs mirror-control crops)")
    s.add_argument("--pairs", nargs="+", help=".npz files with treated / control RGB pixel arrays")
    s.add_argument("--treated-hand", default="L")
    s.add_argument("--min-day", type=int, default=1)
    s.add_argument("--subjects", help="comma-separated training-fold subjects (default: all)")
    s.add_argument("--max-px", type=int, default=3000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--orthogonalise", default="", help="decoder nuisance: melanin,hemoglobin")
    s.add_argument("--unstained", help="crops manifest: fit the M2 population baseline on its unstained rows")
    s.add_argument("--limit-unstained", type=int, default=None)
    s.add_argument("--remover-decoder", default="k", choices=["k", "gls"])
    s.add_argument("--detector", action="store_true", help="also fit the M5 stain detector (synthetic)")
    s.add_argument("--fade-pairs", help="colorimetry_pairs.csv: fit the Delta-E00 fade d1*exp(-lambda(t-1))")
    s.set_defaults(f=cmd_fit)

    s = sub.add_parser("stress", help="StainStress stained copies of unstained crops")
    s.add_argument("--manifest", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--model", help="stain-model JSON (default: DEFAULT_K_HENNA prior)")
    s.add_argument("--levels", default="", help="comma-separated Delta-E00 levels (default 2,4,6,8,12,16)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--select", default="unstained", choices=["unstained", "all"])
    s.add_argument("--no-furrow", action="store_true", help="disable furrow pooling")
    s.add_argument("--limit", type=int, default=None)
    s.set_defaults(f=cmd_stress)

    s = sub.add_parser("remove", help="M2 stain removal over a manifest")
    s.add_argument("--manifest", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--model", help="stain-model JSON (default: DEFAULT_K_HENNA prior)")
    s.add_argument("--mode", default="population", choices=["population", "reference", "project"],
                   help="population baseline | per-subject day-0 reference | stain-invariant projection")
    s.add_argument("--unstained", help="crops manifest to fit the population baseline on")
    s.add_argument("--subjects", help="training-fold subjects for the population baseline")
    s.add_argument("--remover-decoder", default="k", choices=["k", "gls"])
    s.add_argument("--reference-manifest", help="manifest holding the day-0 reference crops (default: --manifest)")
    s.add_argument("--limit", type=int, default=None)
    s.set_defaults(f=cmd_remove)

    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
