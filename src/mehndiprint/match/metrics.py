"""E4 / H4 matching statistics on the long score table from `protocol`.

Convention: a higher score means more similar; a comparison is accepted when
score >= threshold. `treated` = stainable finger on the henna hand; the control arm is
the same fingers on the other hand (thumbs are dropped with `stainable_only=True`).

  threshold_at_fmr / fnmr_at_fmr / eer     error rates (thresholds from impostor scores)
  did_model                               genuine-score DiD (treated x post), MixedLM by subject
  tost_fnmr                               FNMR difference, +/-2 pp, subject-level bootstrap
  tost_score_shift                        genuine-score DiD, +/-0.3 SD, paired t TOST + bootstrap CI
  fta_mcnemar                             failure to acquire, treated vs mirror control
  pilot_by_day / summarize                single-subject pilot tables and the full summary
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from mehndiprint.schema import STAINABLE_FINGERS


def _arr(x) -> np.ndarray:
    a = np.asarray(x, float)
    return a[~np.isnan(a)]


def _stainable(df: pd.DataFrame, stainable_only: bool = True) -> pd.DataFrame:
    return df[df["finger"].isin(STAINABLE_FINGERS)].copy() if stainable_only else df.copy()


# ---------------------------------------------------------------- error rates
def threshold_at_fmr(impostor, fmr: float = 1e-3) -> dict:
    """Smallest threshold t with FMR(t) = P(impostor >= t) <= fmr."""
    imp = np.sort(_arr(impostor))
    n = len(imp)
    if n == 0:
        raise ValueError("no impostor scores")
    k = int(np.floor(fmr * n + 1e-9))  # false matches allowed
    thr = -np.inf if k >= n else float(np.nextafter(imp[n - k - 1], np.inf))
    return {"threshold": thr, "fmr_target": fmr, "fmr_achieved": float(np.mean(imp >= thr)),
            "n_impostor": n, "rule_of_three_ok": bool(n >= 3 / fmr)}


def fnmr_at_threshold(genuine, threshold: float) -> float:
    g = _arr(genuine)
    return float(np.mean(g < threshold)) if len(g) else np.nan


def fnmr_at_fmr(genuine, impostor, fmr: float = 1e-3) -> dict:
    t = threshold_at_fmr(impostor, fmr)
    return {**t, "fnmr": fnmr_at_threshold(genuine, t["threshold"]), "n_genuine": int(len(_arr(genuine)))}


def eer(genuine, impostor) -> dict:
    """Equal error rate, linearly interpolated where FNMR(t) crosses FMR(t)."""
    g, i = np.sort(_arr(genuine)), np.sort(_arr(impostor))
    if not len(g) or not len(i):
        return {"eer": np.nan, "threshold": np.nan}
    t = np.r_[np.unique(np.r_[g, i]), np.inf]
    fmr = 1 - np.searchsorted(i, t, "left") / len(i)
    fnmr = np.searchsorted(g, t, "left") / len(g)
    d = fnmr - fmr
    j = int(np.argmax(d >= 0))
    if j == 0:
        return {"eer": float((fmr[0] + fnmr[0]) / 2), "threshold": float(t[0])}
    w = -d[j - 1] / (d[j] - d[j - 1])
    return {"eer": float(fmr[j - 1] + w * (fmr[j] - fmr[j - 1])), "threshold": float(t[j])}


# ---------------------------------------------------------------- genuine-score DiD
def did_model(genuine: pd.DataFrame, by_day: bool = False, transform: str | None = None,
              stainable_only: bool = True, re_formula: str = "~treated") -> dict:
    """y ~ treated * post (or treated * C(day)) + phone/torch/finger, random effects by subject.

    Needs D0 leave-one-out genuine rows (protocol include_d0=True) for the pre period.
    With one subject a MixedLM is not identifiable, so OLS with HC3 errors is fitted and
    flagged (repeated crops of one finger are not independent: descriptive only)."""
    import statsmodels.formula.api as smf

    d = _stainable(genuine, stainable_only)
    d["y"] = np.log1p(d["score"]) if transform == "log1p" else d["score"]
    d["post"] = (d["day"] > 0).astype(int)
    d["treated"] = d["treated"].astype(int)
    covars = "".join(f" + C({c})" for c in ("phone", "torch", "finger") if d[c].nunique() > 1)
    formula = f"y ~ treated * {'C(day)' if by_day else 'post'}{covars}"
    n_sub = d["subject"].nunique()
    out = {"formula": formula, "n": int(len(d)), "n_subjects": int(n_sub), "transform": transform}
    if d["post"].nunique() < 2 or d["treated"].nunique() < 2:
        return {**out, "flag": "need both arms and both D0 and post rows", "did": {}}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        if n_sub >= 2:
            try:
                res = smf.mixedlm(formula, d, groups=d["subject"], re_formula=re_formula).fit(method="lbfgs", reml=True)
                out["method"] = f"mixedlm re={re_formula}"
            except Exception:  # noqa: BLE001 - singular random slope: fall back
                res = smf.mixedlm(formula, d, groups=d["subject"]).fit(method="lbfgs", reml=True)
                out["method"] = "mixedlm re=1"
        else:
            res = smf.ols(formula, d).fit(cov_type="HC3")
            out["method"] = "ols_hc3"
            out["flag"] = "single subject: OLS on non-independent crops, descriptive only"
    ci = res.conf_int()
    out["did"] = {k: {"estimate": float(res.params[k]), "se": float(res.bse[k]), "p": float(res.pvalues[k]),
                      "ci_lo": float(ci.loc[k, 0]), "ci_hi": float(ci.loc[k, 1])}
                  for k in res.params.index if k.startswith("treated:")}
    out["warnings"] = sorted({str(x.message)[:200] for x in w})
    out["result"] = res
    return out


def per_subject_score_contrast(genuine: pd.DataFrame, day: int | None = 1, stainable_only: bool = True) -> pd.DataFrame:
    """Per subject: (post - D0) treated minus (post - D0) control mean genuine score.
    `day=None` pools all post days. Without D0 rows the contrast is post treated - control."""
    d = _stainable(genuine, stainable_only)
    post = d[d["day"] > 0] if day is None else d[d["day"] == day]
    pre = d[d["day"] == 0]
    m_post = post.groupby(["subject", "treated"])["score"].mean().unstack()
    out = pd.DataFrame({"post_treated": m_post.get(1), "post_control": m_post.get(0)})
    if len(pre):
        m_pre = pre.groupby(["subject", "treated"])["score"].mean().unstack()
        out["pre_treated"], out["pre_control"] = m_pre.get(1), m_pre.get(0)
        out["contrast"] = (out.post_treated - out.pre_treated) - (out.post_control - out.pre_control)
    else:
        out["contrast"] = out.post_treated - out.post_control
    return out.reset_index()


def _boot_means(v: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)


def tost_score_shift(genuine: pd.DataFrame, margin_sd: float = 0.3, day: int | None = 1, sd: str = "d0",
                     alpha: float = 0.05, n_boot: int = 10000, seed: int = 0, stainable_only: bool = True) -> dict:
    """TOST on the per-subject DiD contrast with bounds +/- margin_sd * SD.
    sd='d0': SD of all D0 genuine scores (fixed before treatment); sd='dz': SD of the
    per-subject contrasts (Lakens' dz bounds)."""
    c = per_subject_score_contrast(genuine, day, stainable_only)
    v = _arr(c["contrast"])
    n = len(v)
    d0 = _arr(_stainable(genuine, stainable_only).query("day == 0")["score"])
    out = {"n_subjects": n, "day": day, "margin_sd": margin_sd, "sd_basis": sd, "alpha": alpha,
           "did_baseline": bool(len(d0))}
    if n < 2:
        return {**out, "flag": "fewer than 2 subjects: TOST not computable", "estimate": float(v.mean()) if n else np.nan}
    unit = float(np.std(d0, ddof=1)) if sd == "d0" and len(d0) > 1 else float(np.std(v, ddof=1))
    if sd == "d0" and len(d0) <= 1:
        out["flag"] = "no D0 genuine scores: SD unit falls back to dz"
    margin = margin_sd * unit
    mean, se = float(v.mean()), float(np.std(v, ddof=1) / np.sqrt(n))
    if se == 0:
        p_lo = p_hi = 0.0 if abs(mean) < margin else 1.0
    else:
        p_lo = float(stats.t.sf((mean + margin) / se, n - 1))   # H0: shift <= -margin
        p_hi = float(stats.t.cdf((mean - margin) / se, n - 1))  # H0: shift >= +margin
    b = _boot_means(v, n_boot, seed)
    lo, hi = np.quantile(b, [alpha, 1 - alpha])
    return {**out, "estimate": mean, "estimate_sd_units": mean / unit if unit else np.nan, "sd_unit": unit,
            "margin": margin, "p_lower": p_lo, "p_upper": p_hi, "p_tost": max(p_lo, p_hi),
            "boot_ci_lo": float(lo), "boot_ci_hi": float(hi), "equivalent": bool(max(p_lo, p_hi) < alpha)}


# ---------------------------------------------------------------- FNMR TOST
def per_subject_fnmr(genuine: pd.DataFrame, threshold: float, day: int | None = 1,
                     stainable_only: bool = True) -> pd.DataFrame:
    d = _stainable(genuine, stainable_only)
    d = d[d["day"] > 0] if day is None else d[d["day"] == day]
    d["reject"] = (d["score"] < threshold).astype(float)
    g = d.groupby(["subject", "treated"])["reject"].agg(["mean", "size"]).unstack("treated")
    out = pd.DataFrame({"fnmr_treated": g[("mean", 1)] if ("mean", 1) in g else np.nan,
                        "fnmr_control": g[("mean", 0)] if ("mean", 0) in g else np.nan,
                        "n_treated": g[("size", 1)] if ("size", 1) in g else 0,
                        "n_control": g[("size", 0)] if ("size", 0) in g else 0}, index=g.index)
    out["delta"] = out.fnmr_treated - out.fnmr_control
    return out.reset_index()


def tost_fnmr(genuine: pd.DataFrame, threshold: float, day: int | None = 1, margin: float = 0.02,
              alpha: float = 0.05, n_boot: int = 10000, seed: int = 0, did: bool = False,
              stainable_only: bool = True) -> dict:
    """Delta-FNMR = FNMR(treated) - FNMR(control) at `day`, mean over subjects; equivalence
    if the subject-bootstrap (1 - 2 alpha) CI lies inside +/- margin. `did=True` subtracts
    each subject's D0 (leave-one-out) Delta-FNMR. Bootstrap p: share of resamples beyond a bound."""
    ps = per_subject_fnmr(genuine, threshold, day, stainable_only)
    if did:
        base = per_subject_fnmr(genuine, threshold, 0, stainable_only).set_index("subject")["delta"]
        ps["delta"] = ps["delta"] - ps["subject"].map(base)
    v = _arr(ps["delta"])
    out = {"threshold": threshold, "day": day, "margin": margin, "alpha": alpha, "did": did, "n_subjects": len(v),
           "estimate": float(v.mean()) if len(v) else np.nan,
           "fnmr_treated": float(ps.fnmr_treated.mean()), "fnmr_control": float(ps.fnmr_control.mean())}
    if len(v) < 2:
        return {**out, "flag": "fewer than 2 subjects: TOST not computable"}
    b = _boot_means(v, n_boot, seed)
    lo, hi = np.quantile(b, [alpha, 1 - alpha])
    p_lo, p_hi = float(np.mean(b <= -margin)), float(np.mean(b >= margin))
    return {**out, "ci_lo": float(lo), "ci_hi": float(hi), "p_lower": p_lo, "p_upper": p_hi,
            "p_tost": max(p_lo, p_hi), "equivalent": bool(lo > -margin and hi < margin)}


# ---------------------------------------------------------------- failure to acquire
def fta_table(crops: pd.DataFrame, quality: pd.DataFrame | None = None) -> pd.DataFrame:
    """fta = 1 if segmentation QC failed / no crop, or (when given) the quality gate failed."""
    t = crops.copy()
    t["fta"] = ((t["ok"] != 1) | (t["path"].fillna("").astype(str) == "")).astype(int)
    if quality is not None and len(quality):
        q = quality.set_index("image_id")["passed"].astype(bool)
        failed_gate = t["image_id"].map(q).eq(False)
        t["fta"] = (t["fta"].astype(bool) | failed_gate).astype(int)
    return t


def fta_mcnemar(crops: pd.DataFrame, quality: pd.DataFrame | None = None, days=None,
                n_boot: int = 10000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Paired FTA: each treated crop vs the mirror finger on the control hand captured in the
    same (subject, day, phone, torch, repeat). Several subjects: clustered McNemar
    (Durkalski et al. 2003) + subject bootstrap CI. One subject: exact McNemar, flagged."""
    t = _stainable(fta_table(crops, quality))
    t = t[t["day"] > 0] if days is None else t[t["day"].isin(list(days))]
    th = t[t.treated == 1].groupby("subject")["hand"].first()
    keys = ["subject", "day", "phone", "torch", "repeat", "finger"]
    tr = t[t.treated == 1][keys + ["fta"]]
    co = t[(t.treated == 0) & (t["hand"] != t["subject"].map(th))][keys + ["fta"]]
    m = tr.merge(co, on=keys, suffixes=("_t", "_c"))
    out = {"days": "post" if days is None else list(days), "n_pairs": int(len(m)),
           "n_unpaired": int(len(tr) + len(co) - 2 * len(m)), "n_subjects": int(m["subject"].nunique())}
    if not len(m):
        return {**out, "flag": "no treated/control pairs"}
    m["b"] = ((m.fta_t == 1) & (m.fta_c == 0)).astype(int)
    m["c"] = ((m.fta_t == 0) & (m.fta_c == 1)).astype(int)
    s = m.groupby("subject").agg(n=("b", "size"), b=("b", "sum"), c=("c", "sum"))
    b, c, n = int(s.b.sum()), int(s.c.sum()), int(s.n.sum())
    out.update(fta_treated=float(m.fta_t.mean()), fta_control=float(m.fta_c.mean()), b=b, c=c, delta=(b - c) / n)
    rng = np.random.default_rng(seed)
    if len(s) >= 2:
        dd = (s.b - s.c).to_numpy(float)
        chi2 = float(dd.sum() ** 2 / (dd ** 2).sum()) if (dd ** 2).sum() > 0 else 0.0
        idx = rng.integers(0, len(s), (n_boot, len(s)))
        boot = (s.b.to_numpy()[idx].sum(1) - s.c.to_numpy()[idx].sum(1)) / s.n.to_numpy()[idx].sum(1)
        out.update(method="clustered McNemar (Durkalski 2003) + subject bootstrap", chi2=chi2,
                   p=float(stats.chi2.sf(chi2, 1)))
    else:
        out.update(method="exact McNemar", p=float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0,
                   flag="single subject: pairs are not independent, descriptive only")
        idx = rng.integers(0, len(m), (n_boot, len(m)))
        boot = m.b.to_numpy()[idx].mean(1) - m.c.to_numpy()[idx].mean(1)
    out["ci_lo"], out["ci_hi"] = (float(x) for x in np.quantile(boot, [alpha / 2, 1 - alpha / 2]))
    return out


# ---------------------------------------------------------------- pilot and summary
def pilot_by_day(genuine: pd.DataFrame, threshold: float | None = None, stainable_only: bool = True) -> pd.DataFrame:
    """Per day: treated vs control genuine scores (descriptive; crops are not independent)
    and the share of probes passing the decision (production `decision`, else score >= threshold)."""
    d = _stainable(genuine, stainable_only)
    if "decision" in d and d["decision"].notna().any():
        d["pass"] = d["decision"].map(lambda x: str(x).lower() in ("true", "1", "1.0")).astype(float)
    elif threshold is not None:
        d["pass"] = (d["score"] >= threshold).astype(float)
    else:
        d["pass"] = np.nan
    rows = []
    for day, g in d.groupby("day"):
        t, c = g[g.treated == 1], g[g.treated == 0]
        r = {"day": int(day), "n_treated": len(t), "n_control": len(c),
             "mean_treated": t.score.mean(), "mean_control": c.score.mean(),
             "median_treated": t.score.median(), "median_control": c.score.median(),
             "sd_treated": t.score.std(), "sd_control": c.score.std(),
             "pass_treated": t["pass"].mean(), "pass_control": c["pass"].mean()}
        r["diff_mean"] = r["mean_treated"] - r["mean_control"]
        r["pass_diff"] = r["pass_treated"] - r["pass_control"]
        if len(t) and len(c):
            u = stats.mannwhitneyu(t.score, c.score, alternative="two-sided")
            r["rank_biserial"] = 2 * u.statistic / (len(t) * len(c)) - 1
            r["p_mannwhitney"] = float(u.pvalue)
        rows.append(r)
    out = pd.DataFrame(rows)
    if len(out) and (out.day == 0).any():
        out["did_mean_vs_d0"] = out["diff_mean"] - out.loc[out.day == 0, "diff_mean"].iloc[0]
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if k != "result"}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, pd.DataFrame):
        return _jsonable(x.to_dict(orient="records"))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def summarize(genuine: pd.DataFrame, impostor: pd.DataFrame | None = None, crops: pd.DataFrame | None = None,
              quality: pd.DataFrame | None = None, fmr: float = 1e-3, day: int = 1,
              n_boot: int = 10000, seed: int = 0) -> dict:
    """Everything E4 reports, degrading gracefully for the single-subject pilot (JSON-ready)."""
    out = {"matcher": sorted(genuine["matcher"].unique().tolist()) if len(genuine) else [],
           "n_genuine": int(len(genuine)), "n_subjects": int(genuine["subject"].nunique()),
           "days": sorted(int(x) for x in genuine["day"].unique()), "primary_day": day}
    thr = None
    if impostor is None or not len(impostor):
        out["impostor_flag"] = "no impostor comparisons (single-subject pilot?): FNMR@FMR, EER and FNMR TOST skipped"
    else:
        imp0 = impostor[impostor["day"] == 0] if (impostor["day"] == 0).any() else impostor
        t = threshold_at_fmr(imp0["score"], fmr)
        thr = t["threshold"]
        out["threshold"] = t
        rates = []
        for (dy, tr), g in _stainable(genuine).groupby(["day", "treated"]):
            rates.append({"day": int(dy), "treated": int(tr), "n": len(g),
                          "fnmr": fnmr_at_threshold(g.score, thr), **eer(g.score, imp0.score)})
        out["fnmr_eer_by_day_arm"] = rates
        out["eer_d0"] = eer(genuine.loc[genuine.day == 0, "score"], imp0["score"])
        out["tost_fnmr"] = tost_fnmr(genuine, thr, day=day, n_boot=n_boot, seed=seed)
    out["pilot_by_day"] = pilot_by_day(genuine, threshold=thr)
    out["did_model"] = did_model(genuine)
    out["did_model_by_day"] = did_model(genuine, by_day=True)
    out["tost_score_shift"] = tost_score_shift(genuine, day=day, n_boot=n_boot, seed=seed)
    if crops is not None:
        out["fta_post"] = fta_mcnemar(crops, quality, days=None, n_boot=n_boot, seed=seed)
        out["fta_d0"] = fta_mcnemar(crops, quality, days=[0], n_boot=n_boot, seed=seed)
    return _jsonable(out)
