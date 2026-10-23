"""Synthetic henna staining of fingertip crops (plan sections F and J).

dose field = scale x smooth base dose x furrow-pooling map, then OD += dose * k in the finger
mask only. Henna paste pools in the ridge furrows and flexion creases, so the pooling map is
driven by the luminance high-pass (darker, i.e. higher-OD, furrows receive more dye). The scale
is binary-searched so the pad Delta-E00 against the original hits a target.

Background pixels (outside the mask; black in COLFISPOOF crops) are copied unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from mehndiprint.colorimetry.measure import delta_e00, srgb01_to_lab
from mehndiprint.stain.model import (
    HEMOGLOBIN_OD, MELANIN_OD, SHADING, WHITE, _as_np_rng, foreground, lab_u8, od_to_srgb, od_to_u8,
    pad_region, srgb_to_od, unit,
)
from mehndiprint.colorimetry import card

MIN_FG = 2  # stained finger pixels never become pure black (roi_200x100 treats gray <= 1 as background)


# ---------------------------------------------------------------- dose field

def _masked_blur(f: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised convolution: Gaussian blur of f restricted to the mask (no bleed from background)."""
    if sigma <= 0:
        return f.astype(np.float64)
    m = mask.astype(np.float64)
    num = cv2.GaussianBlur(f * m, (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)


def furrow_pooling_map(img_bgr: np.ndarray, mask: np.ndarray, strength: float = 0.35,
                       sigma_hp: float | None = None, smooth: float = 1.0) -> np.ndarray:
    """Multiplicative pooling map (median 1 on the mask) from the luminance high-pass.

    hp = log-luminance OD minus its masked Gaussian low-pass (sigma ~2 % of the finger width,
    which keeps ridges ~7 px and creases ~10-25 px at COLFISPOOF scale). z = hp / robust std;
    pool = exp(strength * clip(z, -3, 3)), lightly smoothed (`smooth` px) for spatial coherence."""
    mask = np.asarray(mask, bool)
    if mask.sum() < 10:
        return np.where(mask, 1.0, 0.0)
    od = srgb_to_od(img_bgr[..., ::-1])
    y_od = od.mean(axis=-1)  # achromatic OD ~ -log luminance
    cols = np.flatnonzero(mask.any(0))
    width = cols[-1] - cols[0] + 1
    if sigma_hp is None:
        sigma_hp = max(1.5, 0.02 * width)
    hp = y_od - _masked_blur(y_od, mask, sigma_hp)
    v = hp[mask]
    s = 1.4826 * np.median(np.abs(v - np.median(v))) + 1e-9
    z = np.clip((hp - np.median(v)) / s, -3, 3)
    pool = np.exp(strength * z)
    pool = _masked_blur(pool, mask, smooth)
    pool = pool / np.median(pool[mask])
    return np.where(mask, pool, 0.0)


def smooth_base_dose(mask: np.ndarray, rng, amplitude: float | tuple = (0.05, 0.2),
                     cells: int = 6) -> np.ndarray:
    """Low-frequency multiplicative field 1 + a * n (n: smooth unit-variance noise), median ~1.
    `amplitude` is a number or a (lo, hi) range sampled from rng."""
    rng = _as_np_rng(rng)
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    a = rng.uniform(*amplitude) if isinstance(amplitude, tuple) else float(amplitude)
    gh, gw = max(2, int(round(cells * h / max(w, 1)))), cells
    n = cv2.resize(rng.standard_normal((gh, gw)), (w, h), interpolation=cv2.INTER_CUBIC)
    v = n[mask] if mask.any() else n.ravel()
    n = (n - v.mean()) / (v.std() + 1e-9)
    return np.clip(1.0 + a * n, 0.3, None)


def dose_template(img_bgr: np.ndarray, mask: np.ndarray, rng, furrow_pool: bool = True,
                  pool_strength: float = 0.35, base_amplitude=(0.05, 0.2), smooth: float = 1.0,
                  pad: np.ndarray | None = None) -> np.ndarray:
    """Unit dose template: smooth base x furrow pooling, normalised to median 1 over the pad,
    zero outside the mask. Multiply by a scale (OD units) to get a dose field."""
    mask = np.asarray(mask, bool)
    t = smooth_base_dose(mask, rng, base_amplitude)
    if furrow_pool:
        t = t * furrow_pooling_map(img_bgr, mask, pool_strength, smooth=smooth)
    else:
        t = _masked_blur(t, mask, smooth)
    pad = pad_region(mask) if pad is None else pad
    ref = np.median(t[pad]) if pad.any() else 1.0
    return np.where(mask, t / ref, 0.0)


# ---------------------------------------------------------------- staining

def _stain_od(od0: np.ndarray, dose: np.ndarray, k: np.ndarray, white=WHITE) -> np.ndarray:
    """(N, 3) OD + (N,) dose -> stained (N, 3) uint8 RGB."""
    out = od_to_u8(od0 + np.maximum(dose, 0.0)[:, None] * k[None, :], white)
    dark = out.max(axis=1) < MIN_FG
    out[dark] = MIN_FG
    return out


def _stain_pixels(rgb_u8: np.ndarray, dose: np.ndarray, k: np.ndarray, white=WHITE) -> np.ndarray:
    """(N, 3) uint8 RGB + (N,) dose -> stained (N, 3) uint8 RGB."""
    return _stain_od(srgb_to_od(rgb_u8, white), dose, k, white)


def apply_stain(img_bgr: np.ndarray, mask: np.ndarray | None, k, dose_field, white=WHITE) -> np.ndarray:
    """Add dose_field * k in OD space inside `mask`; pixels outside the mask are copied untouched.
    dose_field: (H, W) array or a scalar (OD units along unit k)."""
    k = unit(k)
    mask = foreground(img_bgr) if mask is None else np.asarray(mask, bool)
    out = img_bgr.copy()
    if not mask.any():
        return out
    d = np.broadcast_to(np.asarray(dose_field, np.float64), mask.shape)[mask]
    out[mask] = _stain_pixels(img_bgr[mask][:, ::-1], d, k, white)[:, ::-1]
    return out


def _median_lab(rgb_u8: np.ndarray) -> np.ndarray:
    return np.median(lab_u8(rgb_u8), axis=0)


def pad_delta_e(original_bgr: np.ndarray, stained_bgr: np.ndarray, pad: np.ndarray,
                how: str = "median_lab") -> float:
    """Pad Delta-E00 between two aligned images.
    median_lab (default): Delta-E00 of the component-wise median CIELAB, the same statistic as
      the colorimetry dose (treated vs control pad medians).
    pixel_median: median over pad pixels of the per-pixel Delta-E00."""
    a = original_bgr[pad][:, ::-1]
    b = stained_bgr[pad][:, ::-1]
    if how == "median_lab":
        return float(delta_e00(_median_lab(a), _median_lab(b)))
    if how == "pixel_median":
        la = lab_u8(a)
        lb = lab_u8(b)
        return float(np.median(delta_e00(la, lb)))
    raise ValueError(how)


@dataclass
class SynthResult:
    img: np.ndarray            # stained BGR uint8
    dose_field: np.ndarray     # (H, W) OD dose actually applied
    de00: float                # achieved pad Delta-E00 vs the original (full pad, final image)
    scale: float               # median pad dose (OD units along k)
    target: float
    reached: bool              # |de00 - target| <= tol_report
    n_iter: int


def stain_to_target(img_bgr: np.ndarray, mask: np.ndarray | None, k, target_de00: float, rng,
                    furrow_pool: bool = True, *, tol: float = 0.05, tol_report: float = 0.3,
                    max_iter: int = 40, max_scale: float = 6.0, max_px: int | None = None,
                    how: str = "median_lab", pool_strength: float = 0.35,
                    base_amplitude=(0.05, 0.2), white=WHITE) -> SynthResult:
    """Stain a crop so its pad Delta-E00 against the original equals `target_de00`.

    The dose template (smooth base x furrow pooling, median 1 on the pad) is drawn once from
    `rng`; its scale is bracketed by doubling and then bisected on the quantised uint8 result
    until |Delta-E00 - target| <= tol. `max_px` subsamples pad pixels during the search (speed,
    for on-the-fly augmentation); the reported de00 is always recomputed on the full pad."""
    k = unit(k)
    rng = _as_np_rng(rng)
    mask = foreground(img_bgr) if mask is None else np.asarray(mask, bool)
    pad = pad_region(mask)
    template = dose_template(img_bgr, mask, rng, furrow_pool, pool_strength, base_amplitude, pad=pad)
    if target_de00 <= 0 or not pad.any():
        return SynthResult(img_bgr.copy(), np.zeros(mask.shape), 0.0, 0.0, float(target_de00),
                           target_de00 <= 0, 0)

    ys, xs = np.nonzero(pad)
    if max_px is not None and len(ys) > max_px:
        sel = rng.choice(len(ys), max_px, replace=False)
        ys, xs = ys[sel], xs[sel]
    rgb0 = img_bgr[ys, xs][:, ::-1]
    od0 = srgb_to_od(rgb0, white)
    t_pad = template[ys, xs]
    lab0 = _median_lab(rgb0)
    if how == "pixel_median":
        lab0_px = lab_u8(rgb0)

    def de(scale: float) -> float:
        rgb = _stain_od(od0, scale * t_pad, k, white)
        if how == "median_lab":
            return float(delta_e00(lab0, _median_lab(rgb)))
        return float(np.median(delta_e00(lab0_px, lab_u8(rgb))))

    n_iter = 0
    lo, hi = 0.0, 0.25
    e_hi = de(hi)
    n_iter += 1
    while e_hi < target_de00 and hi < max_scale:
        lo, hi = hi, min(hi * 2, max_scale)
        e_hi = de(hi)
        n_iter += 1
    best, best_err = hi, abs(e_hi - target_de00)
    if e_hi >= target_de00:
        for _ in range(max_iter):
            mid = (lo + hi) / 2
            e = de(mid)
            n_iter += 1
            if abs(e - target_de00) < best_err:
                best, best_err = mid, abs(e - target_de00)
            if best_err <= tol:
                break
            if e < target_de00:
                lo = mid
            else:
                hi = mid
    field = best * template
    out = apply_stain(img_bgr, mask, k, field, white)
    achieved = pad_delta_e(img_bgr, out, pad, how)
    return SynthResult(out, field, achieved, float(best), float(target_de00),
                       abs(achieved - target_de00) <= tol_report, n_iter)


# ---------------------------------------------------------------- synthetic fingertip

def synthetic_crop(rng=0, width: int = 252, height: int = 378, tone: float = 0.0,
                   exposure: float = 0.0, ridge_period: float = 7.0, ridge_od: float = 0.06,
                   noise: float = 1.5, skin_rgb=None) -> tuple[np.ndarray, np.ndarray]:
    """A COLFISPOOF-like synthetic fingertip (BGR uint8 on black) and its mask, for tests and demos.

    Skin OD = OD(card S2 skin patch) + tone * MELANIN_OD + exposure * (1,1,1)/sqrt3, plus a
    concentric ridge pattern (+/- ridge_od, valleys darker), a DIP flexion crease, cylinder
    shading toward the edges, smooth haemoglobin blotches and sensor noise (sRGB counts)."""
    rng = _as_np_rng(rng)
    h, w = height, width
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    cx, a = w / 2.0, 0.46 * w
    top = 4.0
    cy_cap = top + a
    in_cap = (xx - cx) ** 2 + (yy - cy_cap) ** 2 <= a * a
    taper = a * (1 - 0.04 * np.clip((yy - cy_cap) / h, 0, 1))
    mask = np.where(yy < cy_cap, in_cap, np.abs(xx - cx) <= taper)
    skin = np.array(skin_rgb if skin_rgb is not None else dict((n, c) for n, c, _ in card.PATCHES)["S2"],
                    np.float64) / 255.0
    base = srgb_to_od(skin) + tone * MELANIN_OD + exposure * SHADING
    # achromatic OD (added equally to R, G, B): ridges, DIP crease, cylinder shading
    core = (cx + rng.uniform(-8, 8), 0.45 * h + rng.uniform(-10, 10))
    r = np.sqrt((xx - core[0]) ** 2 + (1.25 * (yy - core[1])) ** 2)
    phase = 2 * np.pi * r / ridge_period + 0.8 * np.sin(np.arctan2(yy - core[1], xx - core[0]) * 2)
    crease_y = 0.9 * h + rng.uniform(-6, 6)
    achrom = (ridge_od * np.cos(phase)                                   # loop pattern, valleys darker
              + 0.18 * np.exp(-0.5 * ((yy - crease_y) / 2.5) ** 2)       # DIP flexion crease
              + 0.25 * np.clip(np.abs(xx - cx) / a, 0, 1) ** 4)          # cylinder shading at the edges
    blot = 0.03 * cv2.resize(rng.standard_normal((6, 4)), (w, h), interpolation=cv2.INTER_CUBIC)
    od = base + achrom[..., None] + blot[..., None] * HEMOGLOBIN_OD     # smooth haemoglobin blotches
    rgb = od_to_srgb(od) * 255.0 + rng.normal(0, noise, (h, w, 3))
    img = np.clip(np.round(rgb), 0, 255).astype(np.uint8)[..., ::-1].copy()
    img[~mask] = 0
    img[mask] = np.maximum(img[mask], MIN_FG + 10)  # keep the finger clearly above the background threshold
    return img, mask


__all__ = [
    "furrow_pooling_map", "smooth_base_dose", "dose_template", "apply_stain", "pad_delta_e",
    "SynthResult", "stain_to_target", "synthetic_crop",
]
