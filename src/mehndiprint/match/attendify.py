"""Attendify (the researcher's deployed product) as a black-box quality gate and matcher.

Attendify has no fingerprint PAD (its liveness is face-only), so it enters the study
as a deployed contactless pipeline: FFT ridge-peak / blur quality gate plus Gabor
ridge enhancement and AKAZE + similarity-RANSAC 1:1 matching. Thresholds are the
production defaults from its config. Conflict of interest is disclosed.
"""

import sys
from dataclasses import dataclass

import numpy as np

from mehndiprint.paths import ATTENDIFY_AI_SERVICE

BLUR_MIN = 25.0
RIDGE_PEAK_MIN = 1.35
MIN_INLIERS = 12
MIN_INLIER_RATIO = 0.02


def _import():
    path = str(ATTENDIFY_AI_SERVICE)
    if path not in sys.path:
        sys.path.insert(0, path)
    from app.fingerprint import enhancement
    from app.fingerprint.service import FingerprintService
    return enhancement, FingerprintService


@dataclass
class AttendifyMatcher:
    def __post_init__(self):
        self.enh, Service = _import()
        self.service = Service()
        self.service.initialize()

    def quality(self, img_bgr: np.ndarray) -> dict:
        q = self.enh.assess_quality(self.enh.to_gray(img_bgr), blur_min=BLUR_MIN, ridge_peak_min=RIDGE_PEAK_MIN)
        return {"passed": bool(q.passed), **{f"q_{k}": v for k, v in (q.scores or {}).items()}}

    def template(self, img_bgr: np.ndarray) -> np.ndarray:
        return self.service.make_template(img_bgr)

    def match(self, probe_tpl: np.ndarray, ref_tpl: np.ndarray) -> dict:
        return self.service.match_templates(probe_tpl, ref_tpl, MIN_INLIERS, MIN_INLIER_RATIO)
