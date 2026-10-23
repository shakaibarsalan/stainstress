"""PAD mitigations M1-M5 as chainable `f(img_bgr) -> img_bgr` callables (plan section I).

  M0  none
  M1  stain_augment: synthetic henna on bona fide training crops (p = 0.5, Delta-E00 sampled
      from the empirical D1-D14 distribution)
  M2  remove.StainRemover (already an f(img) -> img) at test time
  M3  M1 + M2
  M4  grayscale: 3-channel luminance-only input, train and test
  M5  condition_aware_threshold: a stain detector switches to a threshold calibrated on
      synthetic stained bona fide scores

`ImageTable` calls `augment(img)` without the label, so M1 must only be applied to bona fide
rows. Two ways to do that:
  * `LabelledImageTable(df, augment=g)` below, where g(img, label) -> img, built with
    `bona_fide_only(stain_augment(...))` and `labelled(...)`;
  * or keep separate tables for the two classes.
All callables accept the 200x100 ROI that ImageTable feeds them (no black background) as well as
full crops (black background left untouched).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import cv2
import numpy as np

from mehndiprint.pad.metrics import bpcer, threshold_at_apcer
from mehndiprint.stain.model import DEFAULT_K_HENNA, _as_np_rng, unit
from mehndiprint.stain.synth import stain_to_target

ImgFn = Callable[[np.ndarray], np.ndarray]
LabelledFn = Callable[[np.ndarray, int], np.ndarray]

# ---------------------------------------------------------------- composition

def compose(*fs) -> ImgFn:
    """compose(f1, f2, f3)(img) == f3(f2(f1(img))). None entries are skipped."""
    fs = [f for f in fs if f is not None]

    def f(img):
        for g in fs:
            img = g(img)
        return img
    return f


def bona_fide_only(f: ImgFn, bona_label: int = 1) -> LabelledFn:
    """Wrap an image augmentation so it only touches bona fide samples: g(img, label)."""
    def g(img, label):
        return f(img) if int(label) == bona_label else img
    return g


def labelled(*fs) -> LabelledFn:
    """Chain label-aware g(img, label) and plain f(img) callables into one g(img, label).
    Plain callables (one positional argument) are applied to every sample."""
    import inspect

    def arity(fn):
        try:
            return len([p for p in inspect.signature(fn).parameters.values()
                        if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
        except (TypeError, ValueError):
            return 1
    steps = [(fn, arity(fn) >= 2) for fn in fs if fn is not None]

    def g(img, label):
        for fn, takes_label in steps:
            img = fn(img, label) if takes_label else fn(img)
        return img
    return g


def _labelled_table_cls():
    from mehndiprint.pad.data import ImageTable, to_tensor_array, read_roi

    class LabelledImageTable(ImageTable):
        """ImageTable whose augment is called as augment(img, label) (label 1 = bona fide)."""

        def __getitem__(self, i):
            r = self.df.iloc[i]
            img = read_roi(r["path"], self.roi)
            if self.augment is not None:
                img = self.augment(img, int(r["label"]))
            return to_tensor_array(img), np.float32(r["label"]), i

    return LabelledImageTable


LabelledImageTable = _labelled_table_cls()


# ---------------------------------------------------------------- dose samplers (Delta-E00)

def empirical_dose_sampler(values: Sequence[float], jitter: float = 0.0, lo: float = 0.5,
                           hi: float = 30.0) -> Callable:
    """Resample observed Delta-E00 doses (e.g. D1-D14 mirror Delta-E00 of stainable fingers),
    with optional multiplicative jitter (log-normal sd `jitter`). Returns sampler(rng) -> float."""
    v = np.asarray([x for x in values if np.isfinite(x) and x > 0], np.float64)
    if len(v) == 0:
        raise ValueError("no positive finite doses to sample from")

    def sample(rng) -> float:
        r = _as_np_rng(rng)
        x = float(v[r.integers(len(v))])
        if jitter > 0:
            x *= float(np.exp(r.normal(0, jitter)))
        return float(np.clip(x, lo, hi))
    return sample


def uniform_dose_sampler(lo: float = 2.0, hi: float = 16.0) -> Callable:
    """Placeholder M1 sampler over the StainStress range until cohort doses exist."""
    def sample(rng) -> float:
        return float(_as_np_rng(rng).uniform(lo, hi))
    return sample


def dose_sampler_from_pairs(colorimetry_pairs_csv, min_day: int = 1, fingers=None) -> Callable:
    """Empirical sampler from a pilot `colorimetry_pairs.csv` (column de00, day, finger)."""
    import pandas as pd
    from mehndiprint.schema import STAINABLE_FINGERS

    p = pd.read_csv(colorimetry_pairs_csv)
    p = p[(p.day >= min_day) & p.finger.isin(fingers or STAINABLE_FINGERS)]
    return empirical_dose_sampler(p["de00"].to_numpy())


# ---------------------------------------------------------------- M1, M4

def stain_augment(rng, k=None, dose_sampler=None, p: float = 0.5, furrow_pool: bool = True,
                  max_px: int = 4000, tol: float = 0.15) -> ImgFn:
    """M1: with probability p, stain the image to a target Delta-E00 drawn from dose_sampler.

    rng: random.Random (as pad_a's geometric_augment), numpy Generator or int seed.
    Returns f(img_bgr) -> img_bgr; shape and dtype are preserved. Apply to bona fide only
    (see `bona_fide_only` / `LabelledImageTable`)."""
    k = unit(DEFAULT_K_HENNA if k is None else k)
    dose_sampler = dose_sampler or uniform_dose_sampler()
    use_py = hasattr(rng, "getrandbits") and not isinstance(rng, np.random.Generator)
    np_rng = None if use_py else _as_np_rng(rng)

    def f(img):
        g = _as_np_rng(rng) if use_py else np_rng
        if g.random() >= p:
            return img
        target = float(dose_sampler(g))
        return stain_to_target(img, None, k, target, g, furrow_pool, tol=tol, max_px=max_px).img
    return f


def grayscale() -> ImgFn:
    """M4: luminance-only input, replicated to 3 channels (BGR uint8 in, BGR uint8 out)."""
    def f(img):
        return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return f


# ---------------------------------------------------------------- M5

@dataclass
class ConditionAwareThreshold:
    t_unstained: float          # base threshold (APCER = `apcer` on attacks)
    t_stained: float            # used when P(stained) >= p_switch
    p_switch: float
    target_bpcer: float         # BPCER aimed for on synthetic stained bona fide
    info: dict

    def thresholds(self, p_stained) -> np.ndarray:
        p = np.asarray(p_stained, np.float64)
        return np.where(p >= self.p_switch, self.t_stained, self.t_unstained)

    def accept(self, scores, p_stained) -> np.ndarray:
        """True = accepted as bona fide (score >= per-sample threshold)."""
        return np.asarray(scores, np.float64) >= self.thresholds(p_stained)

    def to_dict(self) -> dict:
        return {"t_unstained": self.t_unstained, "t_stained": self.t_stained, "p_switch": self.p_switch,
                "target_bpcer": self.target_bpcer, **self.info}


def condition_aware_threshold(attack_scores, synth_stained_bona_scores, *, bona_unstained_scores=None,
                              apcer: float = 0.05, target_bpcer: float | None = None,
                              max_apcer: float = 0.10, attack_p_stained=None,
                              p_switch: float = 0.5) -> ConditionAwareThreshold:
    """M5 thresholds. Scores: higher = more bona fide.

    t_unstained = threshold at APCER `apcer` on the attack scores (the frozen base threshold).
    t_stained   = most permissive threshold whose BPCER on synthetic stained bona fide scores is
                  <= target_bpcer (default: the BPCER of unstained bona fide at t_unstained, i.e.
                  equalise BPCER across conditions; 0.05 when unstained scores are not given),
                  never stricter than t_unstained, and floored at the threshold giving
                  APCER = `max_apcer` on the attacks the detector flags as stained
                  (`attack_p_stained >= p_switch`; all attacks if not given). The floor bounds
                  the attack risk of the switch (e.g. brown / orange silicone PAIs)."""
    att = np.asarray(attack_scores, np.float64)
    syn = np.sort(np.asarray(synth_stained_bona_scores, np.float64))
    if len(syn) == 0:
        raise ValueError("no synthetic stained bona fide scores")
    t0 = threshold_at_apcer(att, apcer)
    if target_bpcer is None:
        target_bpcer = bpcer(bona_unstained_scores, t0) if bona_unstained_scores is not None else 0.05
    j = int(np.floor(target_bpcer * len(syn) + 1e-9))
    t_raw = float(syn[j]) if j < len(syn) else np.inf
    if attack_p_stained is not None:
        flagged = att[np.asarray(attack_p_stained, np.float64) >= p_switch]
    else:
        flagged = att
    t_floor = threshold_at_apcer(flagged if len(flagged) else att, max_apcer)
    t1 = max(min(t_raw, t0), t_floor)
    info = {
        "apcer_target": apcer, "max_apcer_flagged": max_apcer, "t_stained_raw": t_raw, "t_floor": t_floor,
        "bpcer_synth_at_t_unstained": bpcer(syn, t0), "bpcer_synth_at_t_stained": bpcer(syn, t1),
        "apcer_all_at_t_stained": float(np.mean(att >= t1)),
        "apcer_flagged_at_t_stained": float(np.mean(flagged >= t1)) if len(flagged) else float("nan"),
        "n_flagged_attacks": int(len(flagged)) if attack_p_stained is not None else None,
    }
    if attack_p_stained is not None:
        thr = np.where(np.asarray(attack_p_stained) >= p_switch, t1, t0)
        info["apcer_effective"] = float(np.mean(att >= thr))
    return ConditionAwareThreshold(float(t0), float(t1), float(p_switch), float(target_bpcer), info)


__all__ = [
    "compose", "bona_fide_only", "labelled", "LabelledImageTable", "empirical_dose_sampler",
    "uniform_dose_sampler", "dose_sampler_from_pairs", "stain_augment", "grayscale",
    "ConditionAwareThreshold", "condition_aware_threshold",
]
