"""Fingertip colour on the colour-card photo WITHOUT a hand detector (fallback for D5/D7).

On D5/D7 the hands were partly outside the frame (no wrist), so MediaPipe found 0-1 hands and
the per-finger mirror Delta-E could not be computed. This measures the same quantity a
different way, identically for every day so the days stay comparable:

1. find the card (ArUco), warp to card mm, colour-correct with the patches (as `measure`);
2. skin = zone pixels far from the grey background (dE00 > 8), not shadow/specular;
3. per card row, the skin pixel nearest the midline is that row's local finger tip; keep the
   distal BAND_MM of skin behind it, only for rows whose tip lies within 30 mm of the
   most advanced tip on that side (drops palm/thumb rows);
4. median Lab per side, for the tip band and for the middle phalanx (PROX_MM) of the same rows;
   dose_within = dE00(tip, prox) on the henna hand (L) minus the same on the control hand.
   Lighting is uneven across the card, so this within-finger contrast is the robust number;
   mirror_de00 (L tip vs R tip) is kept for comparison with `measure`.

    uv run python scripts/card_tip_band.py --days 0 1 3 5 7 [--debug DIR]
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from mehndiprint.colorimetry import card
from mehndiprint.colorimetry.measure import (delta_e00, detect_card, fit_correction, ita_degrees,
                                             sample_patches, srgb01_to_lab, warp_card, zone_rgb)
from mehndiprint.paths import SELFPILOT_DIR

PPM = 8.0
BAND_MM = 12.0
PROX_MM = (22.0, 38.0)  # middle phalanx: same finger, no henna (applied to the tips only)


def side_band(lab, skin, side, near_mm=(0.0, BAND_MM)):
    x0, y0, x1, y1 = (int(v * PPM) for v in card.ZONE)
    mid = int(card.MIDLINE_X * PPM)
    rows = []
    for y in range(y0, y1):
        if side == "L":
            xs = np.flatnonzero(skin[y, x0:mid]) + x0
            if len(xs): rows.append((y, xs.max()))
        else:
            xs = np.flatnonzero(skin[y, mid:x1]) + mid
            if len(xs): rows.append((y, xs.min()))
    if not rows:
        return None, None
    tips = np.array([t for _, t in rows])
    best = tips.max() if side == "L" else tips.min()
    m = np.zeros_like(skin)
    lo, hi, near = int(near_mm[0] * PPM), int(near_mm[1] * PPM), int(30 * PPM)
    for y, t in rows:
        if abs(t - best) > near:
            continue
        a, b = (t - hi, t - lo + 1) if side == "L" else (t + lo, t + hi + 1)
        m[y, max(a, 0):b] = skin[y, max(a, 0):b]
    return (np.median(lab[m], axis=0) if m.sum() > 200 else None), m


def measure(path: Path, debug: Path | None = None):
    img = cv2.imread(str(path))
    fit = detect_card(img)
    if fit is None:
        return {"ok": False}
    w = warp_card(img, fit, PPM)
    corr = fit_correction(sample_patches(w, PPM))
    rgb = cv2.cvtColor(w, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    lab = srgb01_to_lab(corr.apply_srgb(rgb.reshape(-1, 3))[None])[0].reshape(rgb.shape)
    bg = srgb01_to_lab(corr.apply_srgb(zone_rgb(w, PPM)[None, None, :]))[0, 0]
    de_bg = delta_e00(lab.reshape(-1, 3), np.broadcast_to(bg, (lab.size // 3, 3))).reshape(lab.shape[:2])
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    # skin hue (warm), so the card's shadows (neutral/blue-grey) are not taken as skin
    skin = (de_bg > 10) & (lab[..., 0] > 15) & (chroma > 10) & (lab[..., 1] > 4) & (lab[..., 2] > 6)
    skin = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    out = {"ok": True, "residual": corr.residual_de00}
    masks = {}
    for s in ("L", "R"):
        med, masks[s] = side_band(lab, skin, s)
        out[s] = med
        out[s + "_prox"], _ = side_band(lab, skin, s, PROX_MM)
    if debug is not None and masks["L"] is not None:
        ov = w.copy()
        for s, col in (("L", (0, 0, 255)), ("R", (255, 0, 0))):
            if masks[s] is not None:
                ov[masks[s]] = (0.5 * ov[masks[s]] + 0.5 * np.array(col)).astype(np.uint8)
        cv2.imwrite(str(debug), cv2.resize(ov, None, fx=0.3, fy=0.3))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="+", default=[0, 1, 3, 5, 7])
    ap.add_argument("--phone", default="P1")
    ap.add_argument("--debug")
    a = ap.parse_args()
    rows = []
    for d in a.days:
        p = SELFPILOT_DIR / "clean" / f"D{d}" / a.phone / "both_color_na_r1.jpg"
        r = measure(p, Path(a.debug) / f"band_D{d}.jpg" if a.debug else None)
        if not r["ok"] or r["L"] is None or r["R"] is None:
            print(f"D{d}: not measurable"); continue
        L, R, Lp, Rp = r["L"], r["R"], r["L_prox"], r["R_prox"]
        cL, cR = float(delta_e00(L, Lp)), float(delta_e00(R, Rp))
        row = {"day": d,
               "mirror_de00": float(delta_e00(L, R)),       # treated vs control tip (lighting-sensitive)
               "tip_vs_prox_L": cL, "tip_vs_prox_R": cR,   # within-finger contrast per hand
               "dose_within": cL - cR,                     # henna part of the tip contrast
               # chroma-only (a*, b*): shadows and curled tips change L*, much less the hue, so
               # this is the number reported for the dose (20 Nov deviation, see g0_notes_final.md)
               "dose_ab": float(np.hypot(L[1] - Lp[1], L[2] - Lp[2]) - np.hypot(R[1] - Rp[1], R[2] - Rp[2])),
               "db_L": L[2] - Lp[2], "db_R": R[2] - Rp[2], "da_L": L[1] - Lp[1], "da_R": R[1] - Rp[1],
               "card_residual_de00": r["residual"]}
        rows.append(row)
        print(" ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    out = SELFPILOT_DIR / "colorimetry_tipband.csv"
    with out.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
