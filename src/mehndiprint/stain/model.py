"""Beer-Lambert henna stain model in optical-density (OD) space (plan section F).

Conventions used throughout `mehndiprint.stain`:
  * Pixel arrays are sRGB in RGB channel order, either uint8 (0-255) or float in [0, 1].
  * Images are OpenCV BGR uint8 crops (COLFISPOOF style: upright fingertip on black).
  * OD is computed per channel on linearised sRGB:
        OD_c = -log10(max(I_c, eps) / I_white_c)
    with I_white = 1 (a colour-corrected or well-exposed white) unless given.
  * Every 3-vector (k_henna, melanin, decoders, reference OD) is in RGB order.

Stain model: OD_stained = OD_skin + d * k, with k a unit absorbance direction and
d >= 0 the local dose (OD units along k). Henna (lawsone bound to keratin) absorbs
strongly in blue and green and little in red, so k_B > k_G > k_R >= 0.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from mehndiprint.colorimetry import card
from mehndiprint.colorimetry.measure import (
    delta_e00, ita_degrees, linear_to_srgb, srgb01_to_lab, srgb_to_linear,
)

EPS = 1e-4                     # floor on linear intensity: OD <= 4
WHITE = np.ones(3)             # linear-RGB white reference
SHADING = np.ones(3) / math.sqrt(3.0)  # an exposure / shading change adds OD along (1, 1, 1)
FOREGROUND_THRESH = 8          # max-channel value above which a crop pixel is finger, not background


# ---------------------------------------------------------------- small helpers

def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    if n == 0 or not np.isfinite(n):
        raise ValueError(f"cannot normalise {v}")
    return v / n


def as_rgb01(px) -> np.ndarray:
    """sRGB pixels (..., 3) as float in [0, 1]. uint8 input is divided by 255."""
    a = np.asarray(px)
    if a.shape[-1] != 3:
        raise ValueError(f"expected (..., 3) RGB pixels, got shape {a.shape}")
    if a.dtype == np.uint8:
        return a.astype(np.float64) / 255.0
    a = a.astype(np.float64)
    if a.size and np.nanmax(a) > 1.0 + 1e-6:
        raise ValueError("float pixels must be sRGB in [0, 1]; pass uint8 for 0-255 values")
    return a


def bgr_to_rgb01(img_bgr: np.ndarray) -> np.ndarray:
    return img_bgr[..., ::-1].astype(np.float64) / 255.0


def rgb01_to_bgr_u8(rgb01: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(rgb01)[..., ::-1] * 255.0), 0, 255).astype(np.uint8)


def _as_np_rng(rng) -> np.random.Generator:
    """Accept a numpy Generator, an int seed, None, or a `random.Random` (as used by pad_a)."""
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is None or isinstance(rng, (int, np.integer)):
        return np.random.default_rng(rng)
    if hasattr(rng, "getrandbits"):  # random.Random: draw a child seed, deterministic in its state
        return np.random.default_rng(rng.getrandbits(64))
    raise TypeError(f"unsupported rng {type(rng)}")


# ---------------------------------------------------------------- optical density

_OD_LUT = -np.log10(np.maximum(srgb_to_linear(np.arange(256) / 255.0), EPS))  # uint8 -> OD (white 1)
# linear intensities at the midpoints between consecutive 8-bit sRGB codes: quantising in the
# linear domain with searchsorted == round(linear_to_srgb(lin) * 255), without the power function
_LIN_MIDPOINTS = srgb_to_linear((np.arange(255) + 0.5) / 255.0)


def srgb_to_od(rgb, white=WHITE, eps: float = EPS) -> np.ndarray:
    """sRGB (..., 3) -> OD (..., 3) on linearised sRGB."""
    a = np.asarray(rgb)
    if a.dtype == np.uint8 and eps == EPS:  # fast path: lookup table
        if a.shape[-1] != 3:
            raise ValueError(f"expected (..., 3) RGB pixels, got shape {a.shape}")
        return _OD_LUT[a] + np.log10(np.asarray(white, np.float64))
    lin = srgb_to_linear(as_rgb01(a))
    return -np.log10(np.maximum(lin, eps) / np.asarray(white, np.float64))


def od_to_srgb(od, white=WHITE) -> np.ndarray:
    """OD (..., 3) -> sRGB float in [0, 1] (clipped)."""
    lin = np.asarray(white, np.float64) * np.power(10.0, -np.asarray(od, np.float64))
    return linear_to_srgb(lin)


def od_to_u8(od, white=WHITE) -> np.ndarray:
    """OD (..., 3) -> 8-bit sRGB codes (same channel order), equal to round(od_to_srgb(od) * 255)."""
    lin = np.asarray(white, np.float64) * np.exp(-_LN10 * np.asarray(od, np.float64))
    return np.searchsorted(_LIN_MIDPOINTS, lin, side="right").astype(np.uint8)


_LN10 = math.log(10.0)
_LIN_LUT = srgb_to_linear(np.arange(256) / 255.0)


def _xyz_constants():
    from skimage.color.colorconv import xyz_from_rgb, xyz_tristimulus_values
    return xyz_from_rgb.T / xyz_tristimulus_values(illuminant="D65", observer="2")[None, :]


_RGB2XYZN = _xyz_constants()


def lab_u8(rgb_u8: np.ndarray) -> np.ndarray:
    """CIELAB (D65, 2 deg) of uint8 sRGB pixels (..., 3): the same numbers as
    `measure.srgb01_to_lab(rgb_u8 / 255)` (skimage rgb2lab), ~5x faster via a lookup table."""
    xyz = _LIN_LUT[np.asarray(rgb_u8, np.uint8)] @ _RGB2XYZN
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]),
                     200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def img_to_od(img_bgr: np.ndarray, white=WHITE) -> np.ndarray:
    """BGR uint8 image -> (H, W, 3) OD in RGB order."""
    return srgb_to_od(img_bgr[..., ::-1], white)


def od_to_img(od: np.ndarray, white=WHITE) -> np.ndarray:
    """(H, W, 3) RGB-order OD -> BGR uint8 image."""
    return od_to_u8(od, white)[..., ::-1].copy()


# ---------------------------------------------------------------- crop masks

def foreground(img_bgr: np.ndarray, thresh: int = FOREGROUND_THRESH) -> np.ndarray:
    """Finger pixels of a COLFISPOOF-style crop: any channel above `thresh` (black background = 0).
    For a 200x100 ROI (no background) this is all True."""
    return np.asarray(img_bgr).max(axis=-1) > thresh


def pad_region(mask: np.ndarray, centre_frac_y: float = 0.45, radius_frac_w: float = 0.36,
               erode_frac: float = 0.05, min_px: int = 200) -> np.ndarray:
    """Distal-pad pixels used for Delta-E00 / dose summaries.

    Approximates `colorimetry.measure.pad_disc_mask` in crop coordinates: an upright crop spans
    tip..DIP, so the pad disc sits at ~45 % of the finger height, radius ~0.36 x finger width.
    The finger mask is eroded first so blended edge pixels are excluded. Falls back to the eroded
    (or raw) mask when the disc holds fewer than `min_px` pixels."""
    mask = np.asarray(mask, bool)
    rows = np.flatnonzero(mask.any(1))
    cols = np.flatnonzero(mask.any(0))
    if len(rows) == 0:
        return mask.copy()
    fw = cols[-1] - cols[0] + 1
    fh = rows[-1] - rows[0] + 1
    r_er = max(1, int(round(erode_frac * fw)))
    er = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_er + 1,) * 2))
    er = er.astype(bool)
    if er.sum() < min_px:
        er = mask
    ys, xs = np.nonzero(er)
    cx = xs.mean()
    cy = rows[0] + centre_frac_y * fh
    r = radius_frac_w * fw
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    pad = er & disc
    return pad if pad.sum() >= min_px else er


def pad_pixels(img_bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """(N, 3) uint8 RGB pixels of the pad region."""
    m = foreground(img_bgr) if mask is None else np.asarray(mask, bool)
    return img_bgr[pad_region(m)][:, ::-1]


def median_od(img_bgr: np.ndarray, mask: np.ndarray | None = None, white=WHITE) -> np.ndarray:
    """Median pad OD (RGB order) of a crop: a reference_od for `estimate_dose` / `remove_stain`."""
    return np.median(srgb_to_od(pad_pixels(img_bgr, mask), white), axis=0)


def pad_median_lab(img_bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Component-wise median CIELAB of the pad (same statistic as `measure.pad_lab`)."""
    return np.median(lab_u8(pad_pixels(img_bgr, mask)), axis=0)


# ---------------------------------------------------------------- priors

def k_henna_from_card(skin: str = "S2", henna: Sequence[str] = ("H2", "H3")) -> np.ndarray:
    """Physics prior for k_henna from the colour card's nominal patches.

    1. OD of the nominal sRGB of the skin patch (S2, light-medium skin) and of the henna patches
       (H2 fresh orange stain, H3 mature red-brown stain), white = 1.
    2. Delta_j = OD(H_j) - OD(S2): the absorbance a henna layer would add to that skin.
    3. k = first right-singular vector of the stacked Delta_j (uncentred PCA, i.e. the single
       direction that best explains both differences, weighted by their magnitude), sign so that
       sum(k) > 0.
    4. Non-negativity: an added absorber cannot have negative OD, so negative components are
       clipped to 0 and k is renormalised (no clipping is needed for S2/H2/H3).
    Result ~ (0.080, 0.481, 0.873): strongest in B, then G, weak in R, as expected for lawsone.
    """
    nominal = {name: np.array(rgb, np.float64) / 255.0 for name, rgb, _ in card.PATCHES}
    s = srgb_to_od(nominal[skin])
    D = np.array([srgb_to_od(nominal[h]) - s for h in henna])
    _, _, vt = np.linalg.svd(D, full_matrices=False)
    k = vt[0] * np.sign(vt[0].sum())
    return unit(np.clip(k, 0.0, None))


DEFAULT_K_HENNA = k_henna_from_card()

# Literature priors for natural pigments in camera-RGB OD space (approximate; refit on data).
# Melanin: absorption ~ lambda^-3.46 (Jacques 2013), evaluated at band centres R 600 / G 540 / B 460 nm.
MELANIN_OD = unit([(600 / 460) ** -3.46, (540 / 460) ** -3.46, 1.0])
# Haemoglobin: 70 % oxy / 30 % deoxy molar extinction (Prahl tabulation) at the same band centres.
HEMOGLOBIN_OD = unit([0.7 * 3200 + 0.3 * 14677, 0.7 * 53236 + 0.3 * 46592, 0.7 * 33209 + 0.3 * 16156])


def make_decoder(k, nuisance: Sequence = ()) -> np.ndarray:
    """Dose read-out vector w with w . k = 1 that is blind to the nuisance directions.

    This is the henna row of the Ruifrok-Johnston inverse stain matrix: w is k orthogonalised
    against span(nuisance) (e.g. melanin, haemoglobin), rescaled so a pure henna OD d*k reads d.
    With no nuisance it is k itself. In three channels k is close to melanin, so the gain
    1 / |w_perp| can be large (noise amplification); check `decoder_gain`."""
    k = unit(k)
    if len(nuisance) == 0:
        return k.copy()
    N = np.array([unit(n) for n in nuisance]).T  # (3, m)
    Q, _ = np.linalg.qr(N)
    w = k - Q @ (Q.T @ k)
    if np.linalg.norm(w) < 1e-6:
        raise ValueError("k lies in the span of the nuisance directions; henna is not separable")
    return w / float(w @ k)


def decoder_gain(decoder) -> float:
    """Noise amplification of a decoder relative to plain projection on unit k (1 = none)."""
    return float(np.linalg.norm(decoder))


# ---------------------------------------------------------------- fitting k_henna

@dataclass
class HennaFit:
    k: np.ndarray                    # unit absorbance direction (RGB OD) -- use for synthesis/removal
    decoder: np.ndarray              # dose read-out w (w . k = 1), blind to `nuisance`
    k_median: np.ndarray             # unit median OD difference over pairs
    k_pixel: np.ndarray | None       # robust PCA of pixel deviations minus control texture
    k_pairs: np.ndarray | None       # centred robust PCA over pair differences (dose gradient)
    pair_delta_od: np.ndarray        # (n_pairs, 3) median treated OD - median control OD
    pair_dose: np.ndarray            # (n_pairs,) pair_delta_od . decoder
    nuisance: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        def arr(v):
            return None if v is None else [round(float(x), 6) for x in np.ravel(v)]
        return {
            "k_henna": arr(self.k), "decoder": arr(self.decoder), "k_median": arr(self.k_median),
            "k_pixel": arr(self.k_pixel), "k_pairs": arr(self.k_pairs),
            "nuisance": [arr(n) for n in self.nuisance],
            "pair_dose": arr(self.pair_dose), "diagnostics": self.diagnostics,
        }


def _pairs(px) -> list[np.ndarray]:
    if isinstance(px, np.ndarray) and px.ndim == 2:
        return [px]
    return [np.asarray(p).reshape(-1, 3) for p in px]


def _trim(X: np.ndarray, q: float) -> np.ndarray:
    """Drop the rows with the largest norm (glints, shadows, mis-segmented pixels)."""
    if len(X) < 20 or q <= 0:
        return X
    n = np.linalg.norm(X, axis=1)
    return X[n <= np.quantile(n, 1 - q)]


def _top_axis(M: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals, vecs = np.linalg.eigh((M + M.T) / 2)
    v = vecs[:, -1]
    return (v if v @ ref >= 0 else -v), vals[::-1]


def fit_henna_vector(treated_px, control_px, *, melanin=None, hemoglobin=None, white=WHITE,
                     trim: float = 0.02, nonneg: bool = True, min_pairs_gradient: int = 5,
                     min_eig_ratio: float = 4.0) -> HennaFit:
    """Robust estimate of the unit henna absorbance direction from paired pad pixels.

    treated_px / control_px: one (N, 3) sRGB array each, or equal-length sequences with one entry
    per pair (same subject, finger position and session; control = mirror finger or the same
    finger at D0). RGB order, uint8 or float [0, 1].

    Three estimates, sign-aligned and averaged on the sphere:
      k_median  median over pairs of (median OD treated - median OD control). Unbiased under
                zero-mean exposure / pigment asymmetry between hands.
      k_pixel   Macenko-style robust PCA at pixel level: per pair, deviations X = OD_t - ref and
                C = OD_c - ref (ref = control median OD), norm-trimmed (`trim`); the top
                eigenvector of mean(X X^T) - mean(C C^T). The control term removes ridge shading
                and natural pigment texture, leaving E[d^2] k k^T.
      k_pairs   only with >= `min_pairs_gradient` pairs: robust centred PCA of the pair
                differences (the fade / between-person dose gradient). Robust to a constant
                pigment offset between hands. Used only if its eigenvalue ratio >= min_eig_ratio.
    `nonneg` clips negative components (an added absorber has OD >= 0) and renormalises.

    melanin / hemoglobin (3-vectors, e.g. MELANIN_OD, HEMOGLOBIN_OD): the returned `decoder`
    is k orthogonalised against them (Ruifrok-Johnston deconvolution row), so natural pigment
    differences read as zero henna dose. `k` itself stays the physical direction."""
    T, C = _pairs(treated_px), _pairs(control_px)
    if len(T) != len(C) or not T:
        raise ValueError("treated_px and control_px must hold the same, non-zero number of pairs")
    deltas, Xs, Cs = [], [], []
    for t, c in zip(T, C):
        od_t, od_c = srgb_to_od(t, white), srgb_to_od(c, white)
        ref = np.median(od_c, axis=0)
        deltas.append(np.median(od_t, axis=0) - ref)
        Xs.append(_trim(od_t - ref, trim))
        Cs.append(_trim(od_c - ref, trim))
    D = np.array(deltas)
    med = np.median(D, axis=0)
    if np.linalg.norm(med) < 1e-6:
        raise ValueError("no OD difference between treated and control pixels")
    k_median = unit(med)
    if k_median.sum() < 0:
        raise ValueError("treated pixels are lighter than controls: wrong pairing or hands swapped?")

    estimates = [k_median]
    diag: dict = {"n_pairs": len(T), "n_px_treated": int(sum(len(t) for t in T)),
                  "n_px_control": int(sum(len(c) for c in C))}

    # pixel-level robust PCA (needs texture within pairs)
    k_pixel = None
    if all(len(x) >= 10 for x in Xs):
        Mx = sum(x.T @ x for x in Xs) / sum(len(x) for x in Xs)
        Mc = sum(c.T @ c for c in Cs) / sum(len(c) for c in Cs)
        k_pixel, ev = _top_axis(Mx - Mc, k_median)
        diag["pixel_eigvals"] = [round(float(e), 6) for e in ev]
        if ev[0] > 0:
            estimates.append(k_pixel)
        else:
            k_pixel = None
    elif len(T) >= 3:  # one sample per side (e.g. colorimetry medians): uncentred PCA over pairs
        k_pixel, ev = _top_axis(D.T @ D / len(D), k_median)
        estimates.append(k_pixel)

    # dose-gradient PCA over pairs
    k_pairs = None
    if len(D) >= min_pairs_gradient:
        Dc = D - np.median(D, axis=0)
        r = np.linalg.norm(Dc, axis=1)
        keep = r <= np.quantile(r, 0.9) if len(D) >= 10 else np.ones(len(D), bool)
        Dk = Dc[keep]
        k_pairs, ev = _top_axis(Dk.T @ Dk / len(Dk), k_median)
        ratio = float(ev[0] / max(ev[1], 1e-12))
        diag["pairs_eig_ratio"] = round(ratio, 3)
        if ratio >= min_eig_ratio:
            estimates.append(k_pairs)
        else:
            k_pairs = None

    k = unit(np.sum(estimates, axis=0))
    if nonneg:
        if (k < 0).any():
            diag["clipped_negative"] = [round(float(x), 6) for x in k]
        k = unit(np.clip(k, 0.0, None))
    diag["cos"] = {
        name: round(float(v @ k), 6)
        for name, v in (("median", k_median), ("pixel", k_pixel), ("pairs", k_pairs)) if v is not None
    }
    diag["cos_default_prior"] = round(float(k @ DEFAULT_K_HENNA), 6)
    diag["cos_melanin_prior"] = round(float(k @ MELANIN_OD), 6)

    nuisance = [unit(v) for v in (melanin, hemoglobin) if v is not None]
    w = make_decoder(k, nuisance)
    diag["decoder_gain"] = round(decoder_gain(w), 4)
    return HennaFit(k=k, decoder=w, k_median=k_median, k_pixel=k_pixel, k_pairs=k_pairs,
                    pair_delta_od=D, pair_dose=D @ w, nuisance=nuisance, diagnostics=diag)


# ---------------------------------------------------------------- dose

@dataclass
class DoseEstimate:
    dose_map: np.ndarray       # (H, W) float32, NaN outside the mask
    median: float
    mean: float
    p10: float
    p90: float
    n_px: int

    def summary(self) -> dict:
        return {"dose_median": self.median, "dose_mean": self.mean, "dose_p10": self.p10,
                "dose_p90": self.p90, "n_px": self.n_px}


def estimate_dose(img_bgr: np.ndarray, mask: np.ndarray | None, k, reference_od=None, *,
                  decoder=None, white=WHITE, summary_region: str = "pad") -> DoseEstimate:
    """Per-pixel henna dose d = (OD - reference_od) . w, with w = unit k (or `decoder`).

    reference_od: OD (RGB) of the same person's unstained skin, e.g. `median_od(control_crop)` of
    the mirror finger or of the D0 capture. Without it the dose is the absolute projection on w,
    which includes natural pigment and is only useful for relative comparisons.
    The summary statistics are over the pad region (`summary_region="pad"`) or the full mask."""
    m = foreground(img_bgr) if mask is None else np.asarray(mask, bool)
    w = unit(k) if decoder is None else np.asarray(decoder, np.float64)
    ref = np.zeros(3) if reference_od is None else np.asarray(reference_od, np.float64)
    od = img_to_od(img_bgr, white)
    d = np.full(m.shape, np.nan, np.float32)
    d[m] = (od[m] - ref) @ w
    region = pad_region(m) if summary_region == "pad" else m
    v = d[region]
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return DoseEstimate(d, np.nan, np.nan, np.nan, np.nan, 0)
    return DoseEstimate(d, float(np.median(v)), float(v.mean()), float(np.percentile(v, 10)),
                        float(np.percentile(v, 90)), int(len(v)))


# ---------------------------------------------------------------- fade

@dataclass
class FadeFit:
    d1: float          # fitted dose at day 1
    lam: float         # fade rate per day
    half_life: float   # ln 2 / lam (days); inf if the dose does not fade
    rmse: float
    n: int

    def predict(self, days) -> np.ndarray:
        return self.d1 * np.exp(-self.lam * (np.asarray(days, np.float64) - 1.0))

    def to_dict(self) -> dict:
        return {"d1": self.d1, "lambda": self.lam, "half_life_days": self.half_life,
                "rmse": self.rmse, "n": self.n}


def fit_fade(days, doses, min_day: float = 1.0) -> FadeFit:
    """Least-squares fit of d(t) = d1 * exp(-lambda (t - 1)); returns the half-life ln2 / lambda.

    Days before `min_day` (D0 is pre-application) and non-finite doses are ignored. The dose can
    be Delta-E00 or OD units. Henna darkens for ~1-2 days after paste removal before it fades,
    so set min_day=2 or 3 if D1 sits below the peak.
    Solver: log-linear initialisation, then bounded Levenberg-Marquardt on the additive-error
    least-squares objective (numpy only; scipy.optimize costs seconds to import)."""
    t = np.asarray(days, np.float64)
    d = np.asarray(doses, np.float64)
    keep = np.isfinite(t) & np.isfinite(d) & (t >= min_day)
    t, d = t[keep], d[keep]
    if len(t) < 2 or len(np.unique(t)) < 2:
        raise ValueError("need doses on at least two distinct days >= min_day")
    pos = d > 0
    if pos.sum() >= 2 and len(np.unique(t[pos])) >= 2:
        slope, icpt = np.polyfit(t[pos] - 1.0, np.log(d[pos]), 1)
        p0 = [float(np.exp(icpt)), float(-slope)]
    else:
        p0 = [float(max(d.max(), 1e-3)), 0.1]
    lo, hi = np.array([0.0, -1.0]), np.array([np.inf, 5.0])
    p = np.clip(np.array(p0, np.float64), lo, hi)
    s = t - 1.0

    def resid(q):
        return q[0] * np.exp(-q[1] * s) - d

    mu, cost = 1e-3, float(np.sum(resid(p) ** 2))
    for _ in range(200):
        e = np.exp(-p[1] * s)
        J = np.c_[e, -s * p[0] * e]
        r = resid(p)
        A, g = J.T @ J, J.T @ r
        step = np.linalg.solve(A + mu * np.diag(np.diag(A) + 1e-12), -g)
        q = np.clip(p + step, lo, hi)
        c = float(np.sum(resid(q) ** 2))
        if c < cost:
            p, mu = q, mu * 0.3
            done = cost - c < 1e-14 * max(cost, 1e-300)
            cost = c
            if done or np.abs(step).max() < 1e-12:
                break
        else:
            mu *= 10
            if mu > 1e12:
                break
    d1, lam = float(p[0]), float(p[1])
    rmse = float(np.sqrt(cost / len(t)))
    hl = float(math.log(2) / lam) if lam > 1e-12 else math.inf
    return FadeFit(float(d1), float(lam), hl, rmse, int(len(t)))


def fit_fade_by(df, by: str = "subject", day_col: str = "day", dose_col: str = "dose",
                min_day: float = 1.0):
    """Per-group (e.g. per subject, or subject x finger) fade fits as a DataFrame."""
    import pandas as pd

    rows = []
    for key, g in df.groupby(by):
        try:
            r = fit_fade(g[day_col], g[dose_col], min_day).to_dict()
        except (ValueError, RuntimeError) as e:
            r = {"error": str(e)}
        rows.append({**(dict(zip(by, key)) if isinstance(by, (list, tuple)) else {by: key}), **r})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- persistence

def save_model(path, k, **extra) -> Path:
    """Write a stain-model JSON: k_henna plus any extra blocks (decoder, remover, fade, ...)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def clean(v):
        if isinstance(v, np.ndarray):
            return [float(x) for x in v.ravel()]
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, dict):
            return {kk: clean(vv) for kk, vv in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v

    doc = {"version": 1, "k_henna": [float(x) for x in unit(k)], "channel_order": "RGB",
           "space": "OD = -log10(max(I_lin, eps) / I_white) on linearised sRGB",
           "eps": EPS, "white": [1.0, 1.0, 1.0], **{kk: clean(vv) for kk, vv in extra.items()}}
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return path


def load_model(path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    doc["k_henna"] = unit(doc["k_henna"])
    return doc


def load_k(path=None) -> np.ndarray:
    """k_henna from a model JSON, or DEFAULT_K_HENNA when `path` is None."""
    return DEFAULT_K_HENNA.copy() if path is None else load_model(path)["k_henna"]


__all__ = [
    "EPS", "WHITE", "SHADING", "DEFAULT_K_HENNA", "MELANIN_OD", "HEMOGLOBIN_OD",
    "srgb_to_od", "od_to_srgb", "od_to_u8", "lab_u8", "img_to_od", "od_to_img", "foreground", "pad_region", "pad_pixels",
    "median_od", "pad_median_lab", "k_henna_from_card", "make_decoder", "decoder_gain",
    "HennaFit", "fit_henna_vector", "DoseEstimate", "estimate_dose", "FadeFit", "fit_fade",
    "fit_fade_by", "save_model", "load_model", "load_k", "delta_e00", "ita_degrees",
]
