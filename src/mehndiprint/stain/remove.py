"""M2 test-time stain removal and the M5 condition (stain) detector (plan sections F and I).

Removal: d = max(smooth((OD - reference) . w), 0), OD' = OD - d * k, back to sRGB.
  * w = unit k (plain projection) or a decoder blind to nuisance pigments (model.make_decoder)
  * reference: the person's unstained OD if known (D0 enrolment / mirror finger), else a
    population baseline fitted on unstained training crops (`StainRemover.fit`). With neither,
    the baseline is 0 and the whole positive projection on k is removed: a stain-INVARIANT
    projection that bleaches skin along k, to be applied to train and test alike.
  * the dose is smoothed (sigma ~4 px, above the ~7 px ridge period at COLFISPOOF scale) so the
    ridge texture is not flattened; only the positive part is removed (never adds stain).

Condition detector: logistic regression on (Delta a*, Delta b*) of the pad median CIELAB against
an unstained reference, returning P(stained).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mehndiprint.stain.model import (
    WHITE, _as_np_rng, foreground, img_to_od, make_decoder, median_od, od_to_u8, pad_median_lab,
    pad_region, unit,
)
from mehndiprint.stain.synth import _masked_blur, stain_to_target

DEFAULT_SMOOTH = 4.0


# ---------------------------------------------------------------- M2 removal

def removal_dose(img_bgr: np.ndarray, k, mask=None, *, reference_od=None, baseline: float | None = None,
                 decoder=None, smooth_sigma: float = DEFAULT_SMOOTH, white=WHITE) -> np.ndarray:
    """(H, W) dose that `remove_stain` subtracts (0 outside the mask)."""
    k = unit(k)
    w = k if decoder is None else np.asarray(decoder, np.float64)
    mask = foreground(img_bgr) if mask is None else np.asarray(mask, bool)
    od = img_to_od(img_bgr, white)
    if reference_od is not None:
        base = float(np.asarray(reference_od, np.float64) @ w)
    else:
        base = 0.0 if baseline is None else float(baseline)
    p = od @ w - base
    p = _masked_blur(p, mask, smooth_sigma) if smooth_sigma > 0 else p
    return np.where(mask, np.maximum(p, 0.0), 0.0)


def remove_stain(img_bgr: np.ndarray, k, mask=None, *, reference_od=None, baseline: float | None = None,
                 decoder=None, smooth_sigma: float = DEFAULT_SMOOTH, white=WHITE) -> np.ndarray:
    """M2: subtract the positive part of the (smoothed) projection of OD onto k_henna.

    reference_od: unstained OD of the same person (RGB, e.g. `model.median_od(d0_crop)`).
    baseline: scalar population baseline of OD . w (from `StainRemover.fit`), used when no
    reference is given. Pixels outside `mask` (default: non-black) are copied unchanged."""
    k = unit(k)
    mask = foreground(img_bgr) if mask is None else np.asarray(mask, bool)
    d = removal_dose(img_bgr, k, mask, reference_od=reference_od, baseline=baseline, decoder=decoder,
                     smooth_sigma=smooth_sigma, white=white)
    out = img_bgr.copy()
    if mask.any():
        od = img_to_od(img_bgr, white)[mask]
        out[mask] = od_to_u8(od - d[mask][:, None] * k[None, :], white)[:, ::-1]
    return out


@dataclass
class StainRemover:
    """Fitted M2 transform; calling it gives the `f(img_bgr) -> img_bgr` augmentation shape."""
    k: np.ndarray
    decoder: np.ndarray
    baseline: float
    smooth_sigma: float = DEFAULT_SMOOTH
    info: dict = field(default_factory=dict)

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        return remove_stain(img_bgr, self.k, baseline=self.baseline, decoder=self.decoder,
                            smooth_sigma=self.smooth_sigma)

    def dose(self, img_bgr: np.ndarray, mask=None) -> float:
        """Median removed dose over the pad (OD units)."""
        m = foreground(img_bgr) if mask is None else np.asarray(mask, bool)
        d = removal_dose(img_bgr, self.k, m, baseline=self.baseline, decoder=self.decoder,
                         smooth_sigma=self.smooth_sigma)
        pad = pad_region(m)
        return float(np.median(d[pad])) if pad.any() else 0.0

    @classmethod
    def fit(cls, unstained_imgs, k, masks=None, *, decoder: str = "k", quantile: float = 0.5,
            shrink: float = 0.2, smooth_sigma: float = DEFAULT_SMOOTH, nuisance=()) -> "StainRemover":
        """Population baseline from unstained bona fide crops (training folds only).

        decoder: "k" (plain projection, default), "gls" (w ~ Sigma^-1 k, Sigma = shrunk covariance
        of the per-crop median pad OD, i.e. down-weights the directions in which unstained skin
        tone and exposure vary), or "orth" (k orthogonalised against `nuisance` vectors).
        baseline = `quantile` of the per-crop median pad OD . w (raise it, e.g. 0.8, to leave
        most unstained crops untouched at the cost of under-removing light stains)."""
        k = unit(k)
        imgs = list(unstained_imgs)
        masks = [None] * len(imgs) if masks is None else list(masks)
        O = np.array([median_od(im, m) for im, m in zip(imgs, masks)])
        if decoder == "k":
            w = k.copy()
        elif decoder == "gls":
            S = np.cov(O.T) if len(O) > 3 else np.eye(3) * 1e-2
            S = (1 - shrink) * S + shrink * np.trace(S) / 3 * np.eye(3)
            wi = np.linalg.solve(S, k)
            w = wi / float(wi @ k)
        elif decoder == "orth":
            w = make_decoder(k, nuisance)
        else:
            raise ValueError(decoder)
        proj = O @ w
        info = {"n_fit": len(O), "decoder_kind": decoder, "quantile": quantile,
                "proj_sd": float(np.std(proj)), "median_od": np.median(O, axis=0).tolist()}
        return cls(k, w, float(np.quantile(proj, quantile)), smooth_sigma, info)

    @classmethod
    def from_reference(cls, k, reference_od, decoder=None, smooth_sigma: float = DEFAULT_SMOOTH):
        k = unit(k)
        w = k.copy() if decoder is None else np.asarray(decoder, np.float64)
        return cls(k, w, float(np.asarray(reference_od) @ w), smooth_sigma, {"kind": "reference"})

    def to_dict(self) -> dict:
        return {"k_henna": self.k.tolist(), "decoder": np.asarray(self.decoder).tolist(),
                "baseline": self.baseline, "smooth_sigma": self.smooth_sigma, "info": self.info}

    @classmethod
    def from_dict(cls, d: dict) -> "StainRemover":
        return cls(unit(d["k_henna"]), np.asarray(d["decoder"], np.float64), float(d["baseline"]),
                   float(d.get("smooth_sigma", DEFAULT_SMOOTH)), d.get("info", {}))


# ---------------------------------------------------------------- M5 condition detector

def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 50):
    """L2-penalised logistic regression by Newton-Raphson (intercept not penalised).
    Returns (coef, intercept, mu, sd) for standardised features."""
    X = np.asarray(X, np.float64)
    y = np.asarray(y, np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    beta = np.zeros(Z.shape[1])
    P = np.diag(np.r_[0.0, np.full(Z.shape[1] - 1, l2)]) * len(X)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ beta, -30, 30)))
        g = Z.T @ (p - y) + P @ beta
        H = Z.T @ (Z * (p * (1 - p))[:, None]) + P + 1e-9 * np.eye(len(beta))
        step = np.linalg.solve(H, g)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta[1:], float(beta[0]), mu, sd


@dataclass
class ConditionDetector:
    """P(stained) from the pad's (Delta a*, Delta b*) against an unstained reference Lab."""
    reference_lab: np.ndarray        # population (or subject) unstained pad median Lab
    coef: np.ndarray
    intercept: float
    mu: np.ndarray
    sd: np.ndarray
    use_l: bool = False              # also use Delta L* as a feature

    def features(self, img_bgr: np.ndarray, mask=None, reference_lab=None) -> np.ndarray:
        ref = self.reference_lab if reference_lab is None else np.asarray(reference_lab)
        return lab_features(pad_median_lab(img_bgr, mask), ref, self.use_l)

    def predict_proba(self, X) -> np.ndarray:
        Z = (np.atleast_2d(np.asarray(X, np.float64)) - self.mu) / self.sd
        return 1 / (1 + np.exp(-np.clip(Z @ self.coef + self.intercept, -30, 30)))

    def p_stained(self, img_bgr: np.ndarray, mask=None, reference_lab=None) -> float:
        return float(self.predict_proba(self.features(img_bgr, mask, reference_lab))[0])

    @classmethod
    def fit(cls, X, y, reference_lab, l2: float = 1e-2, use_l: bool = False) -> "ConditionDetector":
        coef, b, mu, sd = fit_logistic(X, y, l2)
        return cls(np.asarray(reference_lab, np.float64), coef, b, mu, sd, use_l)

    @classmethod
    def fit_synthetic(cls, unstained_imgs, k, dose_sampler, rng, masks=None, n_aug: int = 1,
                      l2: float = 1e-2, use_l: bool = False, furrow_pool: bool = True) -> "ConditionDetector":
        """Train on unstained crops (y=0) and their synthetic stained copies (y=1, target Delta-E00
        from `dose_sampler(rng)`). reference_lab = median pad Lab of the unstained crops."""
        rng = _as_np_rng(rng)
        imgs = list(unstained_imgs)
        masks = [None] * len(imgs) if masks is None else list(masks)
        labs0 = [pad_median_lab(im, m) for im, m in zip(imgs, masks)]
        ref = np.median(np.array(labs0), axis=0)
        X, y = [], []
        for im, m, lab in zip(imgs, masks, labs0):
            X.append(lab_features(lab, ref, use_l))
            y.append(0)
            for _ in range(n_aug):
                st = stain_to_target(im, m, k, float(dose_sampler(rng)), rng, furrow_pool, tol=0.2, max_px=4000)
                X.append(lab_features(pad_median_lab(st.img, m), ref, use_l))
                y.append(1)
        return cls.fit(np.array(X), np.array(y), ref, l2, use_l)

    def to_dict(self) -> dict:
        return {"reference_lab": self.reference_lab.tolist(), "coef": self.coef.tolist(),
                "intercept": self.intercept, "mu": self.mu.tolist(), "sd": self.sd.tolist(),
                "use_l": self.use_l}

    @classmethod
    def from_dict(cls, d: dict) -> "ConditionDetector":
        return cls(np.asarray(d["reference_lab"]), np.asarray(d["coef"]), float(d["intercept"]),
                   np.asarray(d["mu"]), np.asarray(d["sd"]), bool(d.get("use_l", False)))


def lab_features(lab, reference_lab, use_l: bool = False) -> np.ndarray:
    d = np.asarray(lab, np.float64) - np.asarray(reference_lab, np.float64)
    return np.array([d[0], d[1], d[2]]) if use_l else np.array([d[1], d[2]])


__all__ = ["removal_dose", "remove_stain", "StainRemover", "fit_logistic", "ConditionDetector",
           "lab_features"]
