"""ISO/IEC 30107-3 style PAD metrics.

Scores: higher = more bona fide. Accept as bona fide iff score >= t.
  APCER(t) = share of attack presentations accepted   = mean(attack >= t)
  BPCER(t) = share of bona fide presentations rejected = mean(bona < t)
BPCER20 is the BPCER at the threshold where APCER = 5 % (1/20).
"""

import numpy as np


def threshold_at_apcer(attack_scores, apcer: float = 0.05) -> float:
    """Most permissive threshold whose APCER on `attack_scores` is <= apcer."""
    s = np.sort(np.asarray(attack_scores, dtype=float))
    n = len(s)
    if n == 0:
        raise ValueError("no attack scores")
    k = int(np.floor(apcer * n + 1e-9))  # attacks we may accept
    if k >= n:
        return -np.inf
    # Everything strictly above the (k+1)-th largest score is accepted: at most k samples.
    return float(np.nextafter(s[n - k - 1], np.inf))


def apcer(attack_scores, t: float) -> float:
    return float(np.mean(np.asarray(attack_scores, dtype=float) >= t))


def bpcer(bona_scores, t: float) -> float:
    return float(np.mean(np.asarray(bona_scores, dtype=float) < t))


def bpcer_at_apcer(bona_scores, attack_scores, target_apcer: float = 0.05) -> float:
    return bpcer(bona_scores, threshold_at_apcer(attack_scores, target_apcer))


def apcer_by_species(attack_scores, species, t: float) -> dict:
    a = np.asarray(attack_scores, dtype=float)
    sp = np.asarray(species)
    return {str(k): float(np.mean(a[sp == k] >= t)) for k in np.unique(sp)}


def threshold_at_max_species_apcer(attack_scores, species, apcer_target: float = 0.05) -> float:
    """Threshold where the WORST species still has APCER <= target (ISO 'max over PAIS')."""
    a = np.asarray(attack_scores, dtype=float)
    sp = np.asarray(species)
    return max(threshold_at_apcer(a[sp == k], apcer_target) for k in np.unique(sp))


def detection_eer(bona_scores, attack_scores) -> tuple[float, float]:
    """D-EER and its threshold (the point where APCER and BPCER cross)."""
    b = np.asarray(bona_scores, dtype=float)
    a = np.asarray(attack_scores, dtype=float)
    cand = np.unique(np.concatenate([a, b, [np.inf]]))
    ap = np.array([np.mean(a >= t) for t in cand])
    bp = np.array([np.mean(b < t) for t in cand])
    i = int(np.argmin(np.abs(ap - bp)))
    return float((ap[i] + bp[i]) / 2), float(cand[i])


def summarize(bona_scores, attack_scores, apcer_targets=(0.01, 0.05, 0.10)) -> dict:
    out = {"n_bona": int(len(bona_scores)), "n_attack": int(len(attack_scores))}
    for a in apcer_targets:
        t = threshold_at_apcer(attack_scores, a)
        out[f"thr@apcer{a:g}"] = t
        out[f"bpcer@apcer{a:g}"] = bpcer(bona_scores, t)
    out["d_eer"], out["thr@deer"] = detection_eer(bona_scores, attack_scores)
    return out
