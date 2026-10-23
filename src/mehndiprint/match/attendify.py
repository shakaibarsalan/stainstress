"""Attendify (the researcher's deployed product) as a black-box quality gate and matcher.

Attendify has no fingerprint PAD (its liveness is face-only), so it enters the study
as a deployed contactless pipeline: an FFT ridge-peak / blur quality gate, Gabor
ridge enhancement, and AKAZE + similarity-RANSAC 1:1 matching. The thresholds are
the production defaults from `app/core/config.py`. The conflict of interest is
disclosed in the paper.

How the production code is run (and why)
----------------------------------------
Attendify's `app/fingerprint/service.py` imports SQLAlchemy at module level for its
persistence methods, and SQLAlchemy is not a dependency of this project. Rather than
re-implementing the matcher (a copy can drift from the deployed code), we execute
production's own source files unmodified:

* `enhancement.py` and `service.py` are read from Attendify's folder and executed
  from source with `compile`/`exec`, so nothing (not even `__pycache__`) is written
  into the Attendify tree. Their SHA-256 hashes are recorded in `provenance`.
* While `service.py` is executed, `sys.modules` temporarily holds an inert
  `sqlalchemy` stub (only when the real package is missing) plus the
  `app.fingerprint.enhancement` alias that `service.py` imports. All temporary
  entries are removed straight after, so no other code ever sees the stub. The stub
  only backs `text()` / `Session`, which are used by DB methods we never call.
* `FingerprintService.match_templates`, `make_template` and `check_quality` are
  the production functions themselves. Two things are injected instead of calling
  `initialize()`:
    1. the AKAZE detector: production calls `cv2.AKAZE_create()`, which OpenCV 5
       moved to `cv2.xfeatures2d.AKAZE_create()`. We build the same default-parameter
       detector from whichever location exists.
    2. a feature cache around it: `match_templates` recomputes AKAZE on both
       templates for every comparison. `detectAndCompute` is deterministic, so a
       memo keyed by the template's bytes returns identical keypoints/descriptors
       and makes max-fusion over many references affordable. The test-suite checks
       that cached and uncached results are identical.

Production pins OpenCV 4.10 / NumPy 1.26 (Attendify's requirements.txt), while this
project resolves OpenCV 5.x. Parity check (2026-10-22, synthetic ridge crops): this
wrapper under OpenCV 5.0 / NumPy 2.5 and Attendify's service imported normally under
OpenCV 4.10.0.84 / NumPy 1.26.4 / SQLAlchemy 2.0.35 gave identical inliers, ratios,
good_matches and quality scores on every pair. Record `provenance` with every table.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import types
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from mehndiprint.paths import ATTENDIFY_AI_SERVICE

# Production defaults (Attendify app/core/config.py).
BLUR_MIN = 25.0             # fingerprint_blur_min
RIDGE_PEAK_MIN = 1.35       # fingerprint_ridge_peak_min
MIN_INLIERS = 12            # fingerprint_match_min_inliers
MIN_INLIER_RATIO = 0.02     # fingerprint_match_min_inlier_ratio
MAX_TEMPLATES = 5           # fingerprint_max_templates (production keeps the newest 5 per finger)

_FP_FILES = ("enhancement.py", "service.py")


class AttendifyUnavailable(RuntimeError):
    """Attendify's source is missing or cannot be executed in this environment."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _exec_source(name: str, path: Path) -> types.ModuleType:
    """Execute a source file as module `name` without writing bytecode next to it."""
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    mod.__package__ = name.rpartition(".")[0]
    sys.modules[name] = mod  # dataclasses and typing look the module up while it executes
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), mod.__dict__)
    return mod


def _sqlalchemy_stub() -> dict[str, types.ModuleType]:
    def text(*_a, **_k):
        raise AttendifyUnavailable("Attendify DB methods are unavailable: sqlalchemy is stubbed")

    sa = types.ModuleType("sqlalchemy")
    sa.text = text
    orm = types.ModuleType("sqlalchemy.orm")
    orm.Session = type("Session", (), {})
    sa.orm = orm
    return {"sqlalchemy": sa, "sqlalchemy.orm": orm}


@lru_cache(maxsize=None)
def load_production(root: str = str(ATTENDIFY_AI_SERVICE)) -> types.SimpleNamespace:
    """Execute Attendify's enhancement.py and service.py verbatim (see module docstring)."""
    fp_dir = Path(root) / "app" / "fingerprint"
    paths = {f: fp_dir / f for f in _FP_FILES}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise AttendifyUnavailable(f"Attendify source not found: {missing} (set ATTENDIFY_AI_SERVICE)")

    temp: dict[str, types.ModuleType] = {}
    if importlib.util.find_spec("sqlalchemy") is None:
        temp.update(_sqlalchemy_stub())
    for pkg in ("app", "app.fingerprint"):
        ns = types.ModuleType(pkg)
        ns.__path__ = []  # bare namespace: resolves nothing on disk
        temp[pkg] = ns
    added = ["app.fingerprint.enhancement", "app.fingerprint.service", *temp]
    saved = {k: sys.modules[k] for k in added if k in sys.modules}
    try:
        sys.modules.update(temp)
        enh = _exec_source("app.fingerprint.enhancement", paths["enhancement.py"])
        svc = _exec_source("app.fingerprint.service", paths["service.py"])
    except AttendifyUnavailable:
        raise
    except Exception as e:  # pragma: no cover - environment specific
        raise AttendifyUnavailable(f"could not execute Attendify fingerprint code: {e!r}") from e
    finally:
        for k in added:
            sys.modules.pop(k, None)
        sys.modules.update(saved)

    return types.SimpleNamespace(
        enhancement=enh, service=svc,
        sha256={f: _sha256(p) for f, p in paths.items()},
        sqlalchemy_stubbed="sqlalchemy" in temp,
    )


def available(root: str = str(ATTENDIFY_AI_SERVICE)) -> tuple[bool, str]:
    try:
        load_production(root)
        _akaze()
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, str(e)


def _akaze():
    """Production's detector, `cv2.AKAZE_create()` with default parameters.
    OpenCV >= 5 moved AKAZE to the xfeatures2d module; the defaults are unchanged."""
    if hasattr(cv2, "AKAZE_create"):
        return cv2.AKAZE_create()
    xf = getattr(cv2, "xfeatures2d", None)
    if xf is not None and hasattr(xf, "AKAZE_create"):
        return xf.AKAZE_create()
    raise AttendifyUnavailable(f"OpenCV {cv2.__version__} has no AKAZE implementation")


class CachedDetector:
    """Wraps an AKAZE detector; memoises `detectAndCompute(image, None)` by image bytes.

    AKAZE is deterministic, so the memo returns exactly what production would compute.
    Bounded LRU so a cohort-scale run does not exhaust memory."""

    def __init__(self, detector, maxsize: int = 512):
        self.detector = detector
        self.maxsize = maxsize
        self._cache: OrderedDict = OrderedDict()
        self.hits = self.misses = 0

    @staticmethod
    def _key(image: np.ndarray):
        a = np.ascontiguousarray(image)
        return a.shape, a.dtype.str, hashlib.blake2b(a.data, digest_size=16).digest()

    def detectAndCompute(self, image, mask, *args, **kwargs):  # noqa: N802 (OpenCV name)
        if mask is not None or args or kwargs or self.maxsize <= 0:
            return self.detector.detectAndCompute(image, mask, *args, **kwargs)
        key = self._key(image)
        hit = self._cache.get(key)
        if hit is not None:
            self.hits += 1
            self._cache.move_to_end(key)
            return hit
        self.misses += 1
        out = self.detector.detectAndCompute(image, None)
        self._cache[key] = out
        if len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)
        return out


class AttendifyMatcher:
    """Attendify's production quality gate, template and 1:1 matcher.

    The comparison score is the RANSAC inlier count. Production decides `match` with
    inliers >= 12 and inlier_ratio >= 0.02; `compare_many` reproduces
    `FingerprintService.verify_finger`: verified if ANY enrolled template matches. The
    research score is the maximum inlier count over all templates (production stops at
    the first matching template and keeps at most 5 templates per finger; neither
    changes the decision, both are documented)."""

    name = "attendify"

    def __init__(self, root: str | Path = ATTENDIFY_AI_SERVICE, cache_size: int = 512,
                 min_inliers: int = MIN_INLIERS, min_inlier_ratio: float = MIN_INLIER_RATIO):
        prod = load_production(str(root))
        self.enh = prod.enhancement
        self.service = prod.service.FingerprintService()
        self.service._detector = CachedDetector(_akaze(), cache_size)  # stands in for initialize()
        self.service._initialized = True
        self.min_inliers, self.min_inlier_ratio = min_inliers, min_inlier_ratio
        self.settings = types.SimpleNamespace(fingerprint_blur_min=BLUR_MIN,
                                              fingerprint_ridge_peak_min=RIDGE_PEAK_MIN)
        self.provenance = {
            "attendify_root": str(root), **{f"sha256_{k}": v for k, v in prod.sha256.items()},
            "sqlalchemy_stubbed": prod.sqlalchemy_stubbed, "opencv": cv2.__version__, "numpy": np.__version__,
            "blur_min": BLUR_MIN, "ridge_peak_min": RIDGE_PEAK_MIN,
            "min_inliers": min_inliers, "min_inlier_ratio": min_inlier_ratio,
        }

    # -- quality -------------------------------------------------------------------
    def quality(self, img_bgr: np.ndarray) -> dict:
        """Production gate (`FingerprintService.check_quality`) at production thresholds."""
        q = self.service.check_quality(img_bgr, self.settings)
        return {"passed": bool(q.passed), "hints": ";".join(h["code"] for h in q.hints),
                **{f"q_{k}": v for k, v in (q.scores or {}).items()}}

    # -- templates and matching ----------------------------------------------------
    def template(self, img_bgr: np.ndarray, px_per_mm: float | None = None) -> np.ndarray:
        """Production template: 400x400 binarised Gabor ridge map. `px_per_mm` is ignored
        because production has no scale normalisation (it resizes every input to 400x400)."""
        return self.service.make_template(img_bgr)

    def match(self, probe: np.ndarray, ref: np.ndarray) -> dict:
        """Production `match_templates`; adds `score` (= inliers) and `decision` (= match)."""
        r = self.service.match_templates(probe, ref, self.min_inliers, self.min_inlier_ratio)
        return {**r, "score": float(r["inliers"]), "decision": bool(r["match"])}

    compare = match

    def compare_many(self, probe: np.ndarray, refs: list[np.ndarray]) -> dict:
        """Max-fusion over an enrolment set, with production's any-template decision."""
        results = [self.match(probe, r) for r in refs]
        best = int(np.argmax([r["inliers"] for r in results]))
        out = dict(results[best])
        out.update(best_index=best, decision=any(r["match"] for r in results), n_refs=len(refs))
        return out
