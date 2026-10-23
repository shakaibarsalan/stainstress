"""E4 comparison protocol: genuine and impostor comparisons as one long score table.

Genuine. Each (subject, hand, finger, phone) is enrolled on its usable D0 (unstained)
crops; all D0 repeats (both torch settings) are references and the comparison score
is the maximum over them (max-fusion). Every later-day crop of the same finger on the
same phone is a probe, labelled with the crop's `treated` flag (treated = stainable
finger on the henna hand; everything else is control). With `include_d0=True` each
D0 crop is also probed against the *other* D0 references of its finger
(leave-one-out), which gives the pre-stain baseline needed for the difference-in-
differences. A D0 probe therefore fuses over k-1 references and a later probe over k;
the small bias is identical in both arms and cancels in the DiD.

Impostor. Cross-subject comparisons at the same finger position (hand + finger) and
phone: each probe crop (default: D0 only, i.e. unstained) against another subject's
D0 enrolment set, with the same max-fusion rule so genuine and impostor scores are
on the same scale. A single-subject pilot has no impostors: the table is empty and
`attrs["flag"]` says so.

Output columns: SCORE_COLUMNS, then EXTRA_COLUMNS where the matcher provides them.
Crops with ok == 0 or no file are not compared; they are failures to acquire and are
analysed from the crops manifest (metrics.fta_mcnemar).
"""

from __future__ import annotations

import sys
import time
from collections import OrderedDict
from collections.abc import Callable

import cv2
import numpy as np
import pandas as pd

SCORE_COLUMNS = ["probe_id", "ref_id", "subject", "finger", "hand", "treated", "day", "phone", "torch",
                 "matcher", "score", "genuine"]
EXTRA_COLUMNS = ["decision", "n_refs", "ref_subject", "session", "repeat",
                 "inlier_ratio", "good_matches", "reason"]
MANIFEST_COLUMNS = ["image_id", "subject", "day", "hand", "finger", "treated", "phone", "torch", "ok", "path"]
FINGER_KEY = ["subject", "hand", "finger", "phone"]
FLAG_SINGLE_SUBJECT = "single_subject: impostor comparisons unavailable"


def load_image(path: str) -> np.ndarray:
    """cv2.imread that also works with non-ASCII Windows paths."""
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def usable(crops: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in MANIFEST_COLUMNS if c not in crops.columns]
    if missing:
        raise ValueError(f"crops manifest is missing columns: {missing}")
    path = crops["path"].fillna("").astype(str)
    return crops[(crops["ok"] == 1) & (path != "")].copy()


def _enrolment(u: pd.DataFrame, enrol_day: int) -> dict[tuple, list[str]]:
    d0 = u[u["day"] == enrol_day].sort_values(["torch", "repeat", "image_id"] if "repeat" in u else ["image_id"])
    return {k: g["image_id"].tolist() for k, g in d0.groupby(FINGER_KEY, sort=True)}


def _probe_meta(r) -> dict:
    return {"probe_id": r.image_id, "subject": r.subject, "finger": r.finger, "hand": r.hand,
            "treated": int(r.treated), "day": int(r.day), "phone": r.phone, "torch": r.torch,
            "session": getattr(r, "session", f"D{int(r.day)}"), "repeat": getattr(r, "repeat", np.nan)}


def genuine_pairs(crops: pd.DataFrame, include_d0: bool = True, enrol_day: int = 0) -> pd.DataFrame:
    """One row per genuine probe with its reference ids (`ref_ids`, a tuple)."""
    u = usable(crops)
    enrol = _enrolment(u, enrol_day)
    rows, not_enrolled = [], []
    for r in u.sort_values(FINGER_KEY + ["day", "image_id"]).itertuples(index=False):
        if r.day < enrol_day:
            continue
        refs = enrol.get((r.subject, r.hand, r.finger, r.phone), [])
        if r.day == enrol_day:
            if not include_d0:
                continue
            refs = [x for x in refs if x != r.image_id]
        if not refs:
            not_enrolled.append(r.image_id)
            continue
        rows.append({**_probe_meta(r), "ref_ids": tuple(refs), "ref_subject": r.subject, "genuine": 1})
    df = pd.DataFrame(rows)
    df.attrs["not_enrolled"] = not_enrolled
    return df


def impostor_pairs(crops: pd.DataFrame, probe_days: tuple[int, ...] = (0,), enrol_day: int = 0,
                   max_pairs: int | None = None, seed: int = 0) -> pd.DataFrame:
    """Cross-subject, same finger position and phone; refs = the other subject's enrolment set."""
    u = usable(crops)
    if u["subject"].nunique() < 2:
        df = pd.DataFrame(columns=["probe_id", "ref_ids", "ref_subject", "genuine"])
        df.attrs["flag"] = FLAG_SINGLE_SUBJECT
        return df
    enrol = _enrolment(u, enrol_day)
    by_position: dict[tuple, list[tuple[str, list[str]]]] = {}
    for (s, h, f, p), ids in enrol.items():
        by_position.setdefault((h, f, p), []).append((s, ids))
    rows = []
    probes = u[u["day"].isin(probe_days)].sort_values(["hand", "finger", "phone", "subject", "image_id"])
    for r in probes.itertuples(index=False):
        for s2, ids in by_position.get((r.hand, r.finger, r.phone), []):
            if s2 != r.subject:
                rows.append({**_probe_meta(r), "ref_ids": tuple(ids), "ref_subject": s2, "genuine": 0})
    df = pd.DataFrame(rows)
    if max_pairs is not None and len(df) > max_pairs:
        df = df.sample(n=max_pairs, random_state=seed).sort_values(["hand", "finger", "phone", "ref_subject"])
    df.attrs["n_candidate_pairs"] = len(rows)
    return df.reset_index(drop=True)


class _LRU(OrderedDict):
    def __init__(self, maxsize: int):
        super().__init__()
        self.maxsize = maxsize

    def get_or(self, key, make):
        if key in self:
            self.move_to_end(key)
            return self[key]
        v = self[key] = make()
        if len(self) > self.maxsize:
            self.popitem(last=False)
        return v


def score_pairs(pairs: pd.DataFrame, matcher, crops: pd.DataFrame,
                loader: Callable[[str], np.ndarray] = load_image, cache_size: int = 2048,
                progress: bool = False) -> pd.DataFrame:
    """Run `matcher.compare_many(probe_template, ref_templates)` for every pair row.

    `matcher` needs `.name`, `.template(img, px_per_mm=None)` and `.compare_many(probe, refs)`
    returning at least {"score", "best_index"}. A `px_per_mm` column in `crops`, when
    present, is passed to `template` (SourceAFIS uses it; Attendify ignores it)."""
    cols = SCORE_COLUMNS + EXTRA_COLUMNS
    if len(pairs) == 0:
        return pd.DataFrame(columns=cols)
    info = crops.set_index("image_id")
    has_ppmm = "px_per_mm" in info.columns
    cache = _LRU(cache_size)

    def tpl(image_id):
        def make():
            ppmm = info.at[image_id, "px_per_mm"] if has_ppmm else None
            ppmm = float(ppmm) if ppmm is not None and pd.notna(ppmm) else None
            return matcher.template(loader(info.at[image_id, "path"]), px_per_mm=ppmm)
        return cache.get_or(image_id, make)

    rows, t0 = [], time.time()
    for i, p in enumerate(pairs.itertuples(index=False)):
        refs = list(p.ref_ids)
        res = matcher.compare_many(tpl(p.probe_id), [tpl(x) for x in refs])
        row = {c: getattr(p, c) for c in pairs.columns if c in cols}
        row.update(ref_id=refs[int(res.get("best_index", 0))], matcher=matcher.name, score=float(res["score"]),
                   decision=res.get("decision"), n_refs=len(refs),
                   **{k: res[k] for k in ("inlier_ratio", "good_matches", "reason") if k in res})
        rows.append(row)
        if progress and (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(pairs)} comparisons, {time.time() - t0:.0f}s", file=sys.stderr)
    out = pd.DataFrame(rows)
    return out[[c for c in cols if c in out.columns]]


def run_genuine(crops: pd.DataFrame, matcher, include_d0: bool = True, **kw) -> pd.DataFrame:
    pairs = genuine_pairs(crops, include_d0=include_d0)
    out = score_pairs(pairs, matcher, crops, **kw)
    out.attrs["not_enrolled"] = pairs.attrs.get("not_enrolled", [])
    return out


def run_impostor(crops: pd.DataFrame, matcher, probe_days=(0,), max_pairs=None, seed=0, **kw) -> pd.DataFrame:
    pairs = impostor_pairs(crops, probe_days=probe_days, max_pairs=max_pairs, seed=seed)
    out = score_pairs(pairs, matcher, crops, **kw)
    out.attrs.update(pairs.attrs)
    return out


def quality_table(crops: pd.DataFrame, matcher=None, loader: Callable[[str], np.ndarray] = load_image) -> pd.DataFrame:
    """Attendify's production quality gate on every crop that has a file."""
    if matcher is None:
        from mehndiprint.match.attendify import AttendifyMatcher
        matcher = AttendifyMatcher()
    path = crops["path"].fillna("").astype(str)
    rows = []
    for r in crops[path != ""].itertuples(index=False):
        rows.append({"image_id": r.image_id, **matcher.quality(loader(r.path))})
    return pd.DataFrame(rows)


def make_matcher(name: str, **kw):
    if name == "attendify":
        from mehndiprint.match.attendify import AttendifyMatcher
        return AttendifyMatcher(**kw)
    if name == "sourceafis":
        from mehndiprint.match.sourceafis import SourceAFISMatcher
        return SourceAFISMatcher(**kw)
    raise ValueError(f"unknown matcher {name!r} (attendify | sourceafis)")
