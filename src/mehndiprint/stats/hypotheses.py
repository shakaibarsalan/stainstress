"""Secondary hypotheses H2-H7 (prereg 5.4), on the long score tables of `schema.py`.

Every function takes tables already restricted to the right rows (one system, variant and
seed unless stated) and returns plain dicts / DataFrames with the estimate, its interval
and the pre-registered decision. Subjects are the resampling unit of every bootstrap.

  H2(a) dose_response            MixedLM score ~ dose (+ spline shape), one-sided p
  H2(b) fade                     half-lives of excess BPCER and of Delta-E00, ratio R with CI
  H3    per_subject_deltas, h3   colour-attack systems vs the rest, paired subject bootstrap
  H4    h4a_fnmr_tost            Delta-FNMR at FMR 1e-3, TOST via 90 % CI (Ridgeformer)
        h4b_genuine_dz           day-1 genuine-score dz with CI, plus dz TOST (SourceAFIS)
        fta_paired               per-subject treated-minus-control FTA, bootstrap + Wilcoxon
  H5    colour_matched_species, mitigation_reduction, apcer_noninferiority,
        control_bpcer_noninferiority, h5_decision
  H6    stainstress_validation   Spearman rho per system, Kendall tau over system rankings
  H7    h7_placebo               thumb Delta-BPCER20 equivalence, +/-5 pp; score-level TOST (secondary)
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import optimize, stats

from mehndiprint.pad.metrics import threshold_at_apcer
from mehndiprint.schema import STAINABLE_FINGERS
from mehndiprint.stats.analysis import (
    cluster_bootstrap_ci, per_subject_delta_bpcer, select_configuration, treated_hand_by_subject,
)

POST_DAYS = (1, 3, 7, 14)
CONFIRMATORY = {"A": "PAD-A", "B": "PAD-B", "C": "PAD-C", "D": "PAD-D", "E": "PAD-E-qwen25vl"}


def _with_arm(df: pd.DataFrame) -> pd.DataFrame:
    """arm = 1 on the allocated hand (all fingers), 0 on the other hand."""
    d = df.copy()
    th = treated_hand_by_subject(df)
    d = d[d.subject.isin(th.index)]
    d["arm"] = (d.hand.values == th.reindex(d.subject).values).astype(int)
    return d


def _boot_index(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, (n_boot, n))


# ---------------------------------------------------------------- H2
def dose_response(bona: pd.DataFrame, spline: bool = False) -> dict:
    """H2(a): MixedLM score ~ dose + C(day) + C(torch) + C(phone) + C(finger), random intercept
    per subject, on stainable fingers of both hands, all days; rows with no dose are dropped
    (prereg 5.8). Supported iff the dose coefficient is < 0 with one-sided p < 0.05.
    spline=True replaces `dose` by cr(dose, df=3) to describe the shape (no test)."""
    import statsmodels.formula.api as smf

    d = bona[bona.finger.isin(STAINABLE_FINGERS) & bona.dose.notna()].copy()
    term = "cr(dose, df=3)" if spline else "dose"
    res = smf.mixedlm(f"score ~ {term} + C(day) + C(torch) + C(phone) + C(finger)", d,
                      groups=d["subject"]).fit(method="lbfgs", reml=True)
    out = {"n": int(len(d)), "n_subjects": int(d.subject.nunique()), "converged": bool(res.converged),
           "result": res}
    if spline:
        return out
    b, se = float(res.params["dose"]), float(res.bse["dose"])
    p_one = float(stats.norm.cdf(b / se))  # H1: coefficient < 0
    lo, hi = res.conf_int().loc["dose"]
    return {**out, "coef": b, "se": se, "ci_lo": float(lo), "ci_hi": float(hi), "p_one_sided": p_one,
            "supported": bool(b < 0 and p_one < 0.05)}


def _half_life(t: np.ndarray, y: np.ndarray) -> float:
    """Fit y = y1 * 2^(-(t - 1) / h) by nonlinear least squares; NaN when the fit fails."""
    ok = ~np.isnan(y)
    t, y = t[ok], y[ok]
    if len(t) < 2 or y[0] <= 0:
        return np.nan
    try:
        (y1, h), _ = optimize.curve_fit(lambda tt, a, hh: a * 2.0 ** (-(tt - 1) / hh), t, y,
                                        p0=(y[0], 3.0), bounds=([0, 1e-3], [np.inf, 1e4]), maxfev=10000)
    except (RuntimeError, ValueError):
        return np.nan
    return float(h)


def _fade_matrices(bona: pd.DataFrame, threshold: float, days) -> tuple[pd.DataFrame, pd.DataFrame]:
    delta = pd.concat({t: per_subject_delta_bpcer(bona, threshold, t).set_index("subject")["delta"]
                       for t in days}, axis=1)
    treated = bona[(bona.treated == 1) & bona.day.isin(days)]
    dose = treated.groupby(["subject", "day"])["dose"].mean().unstack("day").reindex(columns=list(days))
    subjects = delta.index.union(dose.index)
    return delta.reindex(subjects), dose.reindex(subjects)


def fade(bona: pd.DataFrame, threshold: float, days=POST_DAYS, n_boot: int = 10000, seed: int = 0) -> dict:
    """H2(b): half-life of the mean excess BPCER (h_eff) and of the subject-mean Delta-E00 (h_stain),
    R = h_eff / h_stain with a 95 % subject-bootstrap CI (whole subjects, all days).
    Supported iff 0.5 <= R <= 2 (point estimate). Run only for systems meeting H1."""
    t = np.asarray(days, float)
    delta, dose = _fade_matrices(bona, threshold, days)
    D, E = delta.to_numpy(float), dose.to_numpy(float)
    h_eff, h_stain = _half_life(t, np.nanmean(D, 0)), _half_life(t, np.nanmean(E, 0))
    r = h_eff / h_stain if np.isfinite(h_eff) and np.isfinite(h_stain) else np.nan
    boot = []
    for idx in _boot_index(len(D), n_boot, seed):
        with np.errstate(all="ignore"):
            he, hs = _half_life(t, np.nanmean(D[idx], 0)), _half_life(t, np.nanmean(E[idx], 0))
        boot.append(he / hs)
    boot = np.asarray(boot, float)
    ok = np.isfinite(boot)
    lo, hi = (np.quantile(boot[ok], [0.025, 0.975]) if ok.any() else (np.nan, np.nan))
    return {"h_eff": h_eff, "h_stain": h_stain, "R": r, "ci_lo": float(lo), "ci_hi": float(hi),
            "n_boot_failed": int((~ok).sum()), "converged": bool(np.isfinite(r)),
            "mean_delta_by_day": dict(zip(days, np.nanmean(D, 0).tolist())),
            "mean_de00_by_day": dict(zip(days, np.nanmean(E, 0).tolist())),
            "supported": bool(np.isfinite(r) and 0.5 <= r <= 2)}


# ---------------------------------------------------------------- H3
def per_subject_deltas(bona: pd.DataFrame, attacks: pd.DataFrame, apcer: float = 0.05, day: int = 1,
                       fingers=STAINABLE_FINGERS, variant=None, seed=None,
                       partition: str | None = "valid") -> pd.DataFrame:
    """Wide table: one row per subject, one column of Delta-BPCER per system (thresholds as in H1)."""
    bona, attacks = select_configuration(bona, attacks, variant, seed, partition)
    cols = {}
    for system, b in bona.groupby("system"):
        thr = threshold_at_apcer(attacks.loc[attacks.system == system, "score"], apcer)
        cols[system] = per_subject_delta_bpcer(b, thr, day, fingers).set_index("subject")["delta"]
    return pd.DataFrame(cols)


def h3(deltas: pd.DataFrame, primary: pd.DataFrame, systems: dict = CONFIRMATORY, n_boot: int = 10000,
       seed: int = 0, margin: float = 0.05) -> dict:
    """H3 from the day-1 per-subject deltas (`per_subject_deltas`) and the H1 table (`primary_endpoint`).
    (a) colour = argmax(mean Delta_A, mean Delta_B); every paired 95 % CI of Delta_colour - Delta_j,
        j in {C, D, E}, is > 0.
    (b) PAD-C or PAD-E has delta_bpcer >= 0.05 with ci_lo > 0.  (c) PAD-D does."""
    colour = max((systems["A"], systems["B"]), key=lambda s: deltas[s].mean())
    contrasts = {}
    for j in ("C", "D", "E"):
        diff = (deltas[colour] - deltas[systems[j]]).dropna()
        mean, lo, hi = cluster_bootstrap_ci(diff, n_boot, seed=seed)
        contrasts[systems[j]] = {"mean": mean, "ci_lo": lo, "ci_hi": hi, "n_subjects": int(len(diff))}
    p = primary.set_index("system")

    def meets(s):
        return bool(s in p.index and p.at[s, "delta_bpcer"] >= margin and p.at[s, "ci_lo"] > 0)

    return {"colour_system": colour, "contrasts": contrasts,
            "a": all(c["ci_lo"] > 0 for c in contrasts.values()),
            "b": meets(systems["C"]) or meets(systems["E"]), "c": meets(systems["D"])}


# ---------------------------------------------------------------- H4
def unstained_impostors(impostor: pd.DataFrame, treated_hand: pd.Series) -> pd.DataFrame:
    """Impostor comparisons whose probe is unstained at capture: all D0 probes plus control-hand probes."""
    control = impostor.hand.values != treated_hand.reindex(impostor.subject).values
    return impostor[(impostor.day == 0) | control]


def h4a_fnmr_tost(genuine: pd.DataFrame, impostor: pd.DataFrame, fmr: float = 1e-3, day: int = 1,
                  margin: float = 0.02, n_boot: int = 10000, seed: int = 0) -> dict:
    """H4(a): tau = most permissive threshold with FMR <= `fmr` on unstained impostor scores;
    per-subject Delta-FNMR(day) = per_subject_delta_bpcer(genuine, tau, day); equivalence iff
    the 90 % cluster-bootstrap CI lies inside (-margin, +margin). Tables: `match.protocol` format."""
    th = treated_hand_by_subject(genuine)
    imp = unstained_impostors(impostor, th)
    tau = threshold_at_apcer(imp["score"], fmr)
    ps = per_subject_delta_bpcer(genuine, tau, day)
    mean, lo, hi = cluster_bootstrap_ci(ps["delta"], n_boot, alpha=0.10, seed=seed)
    n_imp = int(len(imp))
    return {"threshold": tau, "n_impostor": n_imp, "rule_of_three_ok": bool(n_imp >= 3 / fmr),
            "n_subjects": int(ps["delta"].notna().sum()), "fnmr_treated": float(ps["treated"].mean()),
            "fnmr_control": float(ps["control"].mean()), "delta_fnmr": mean, "ci90_lo": lo, "ci90_hi": hi,
            "equivalent": bool(lo > -margin and hi < margin)}


def per_subject_genuine_diff(genuine: pd.DataFrame, day: int = 1) -> pd.Series:
    """Per subject: day mean genuine score on treated stainable fingers minus control stainable fingers."""
    d = _with_arm(genuine[genuine.finger.isin(STAINABLE_FINGERS)])
    d = d[d.day == day]
    m = d.groupby(["subject", "arm"])["score"].mean().unstack("arm")
    return (m.get(1) - m.get(0)).dropna()


def _dz(v: np.ndarray) -> float:
    sd = np.std(v, ddof=1)
    return float(np.mean(v) / sd) if sd > 0 else np.nan


def h4b_genuine_dz(genuine: pd.DataFrame, day: int = 1, threshold_dz: float = -0.3, tost_margin: float = 0.3,
                   n_boot: int = 10000, seed: int = 0) -> dict:
    """H4(b): dz = mean / SD of the per-subject treated-minus-control day-1 genuine-score differences,
    95 % subject-bootstrap CI. Supported iff dz <= -0.3 and the CI excludes 0. Also reports a dz
    TOST with +/-0.3 bounds via the 90 % CI."""
    v = per_subject_genuine_diff(genuine, day).to_numpy(float)
    dz = _dz(v)
    boot = np.array([_dz(v[i]) for i in _boot_index(len(v), n_boot, seed)])
    boot = boot[np.isfinite(boot)]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    lo90, hi90 = np.quantile(boot, [0.05, 0.95])
    return {"n_subjects": int(len(v)), "mean_diff": float(np.mean(v)), "dz": dz, "ci_lo": float(lo),
            "ci_hi": float(hi), "supported": bool(dz <= threshold_dz and (hi < 0 or lo > 0)),
            "tost_ci90_lo": float(lo90), "tost_ci90_hi": float(hi90),
            "tost_equivalent": bool(lo90 > -tost_margin and hi90 < tost_margin)}


def fta_paired(crops: pd.DataFrame, day: int = 1, quality: pd.DataFrame | None = None, n_boot: int = 10000,
               seed: int = 0) -> dict:
    """Per-subject treated-minus-control FTA rate at `day` (stainable fingers), cluster-bootstrap 95 % CI
    and a two-sided Wilcoxon signed-rank test (prereg 5.4, the cluster-aware substitute for McNemar).
    FTA per crop is `match.metrics.fta_table` (segmentation/QC failure, or a failed quality gate)."""
    from mehndiprint.match.metrics import fta_table

    t = _with_arm(fta_table(crops, quality))
    t = t[(t.day == day) & t.finger.isin(STAINABLE_FINGERS)]
    m = t.groupby(["subject", "arm"])["fta"].mean().unstack("arm")
    v = (m.get(1) - m.get(0)).dropna().to_numpy(float)
    mean, lo, hi = cluster_bootstrap_ci(v, n_boot, seed=seed)
    p = 1.0 if np.allclose(v, 0) else float(stats.wilcoxon(v, alternative="two-sided", zero_method="zsplit").pvalue)
    return {"n_subjects": int(len(v)), "delta_fta": mean, "ci_lo": lo, "ci_hi": hi, "p_wilcoxon": p}


# ---------------------------------------------------------------- H5
COLOUR_MATCH = re.compile(r"brown|orange|darkred|yellow|dirty")


def colour_matched_species(attacks: pd.DataFrame) -> list[str]:
    """COLFISPOOF `colored_silicone` species whose name contains brown, orange, darkred, yellow or
    dirty (17 of the 18; only ds_red is left out). Needs columns pai and loo_group."""
    cs = attacks.loc[attacks.loo_group == "colored_silicone", "pai"].unique()
    return sorted(s for s in cs if COLOUR_MATCH.search(s))


def mitigation_reduction(delta_m0: pd.DataFrame, delta_mx: pd.DataFrame, n_boot: int = 10000,
                         seed: int = 0) -> dict:
    """R = 1 - Delta_Mx / Delta_M0 at day 1, computed per seed and averaged over seeds.
    Inputs: columns subject, seed, delta (each subject in exactly one test fold). The 95 % CI
    resamples subjects and recomputes every seed on each resample."""
    m0 = delta_m0.pivot_table(index="subject", columns="seed", values="delta")
    mx = delta_mx.pivot_table(index="subject", columns="seed", values="delta")
    subjects = m0.index.union(mx.index)
    seeds = sorted(set(m0.columns) & set(mx.columns))
    A, B = m0.reindex(index=subjects, columns=seeds).to_numpy(float), mx.reindex(index=subjects,
                                                                                columns=seeds).to_numpy(float)

    def r(a, b):
        with np.errstate(all="ignore"):
            return float(np.mean(1 - np.nanmean(b, 0) / np.nanmean(a, 0)))

    boot = np.array([r(A[i], B[i]) for i in _boot_index(len(subjects), n_boot, seed)])
    boot = boot[np.isfinite(boot)]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"R": r(A, B), "ci_lo": float(lo), "ci_hi": float(hi), "seeds": seeds,
            "delta_m0": float(np.nanmean(A)), "delta_mx": float(np.nanmean(B))}


def apcer_noninferiority(att_m0: pd.DataFrame, att_mx: pd.DataFrame, thr_m0: float, thr_mx: float,
                         species=None, margin: float = 0.02, n_boot: int = 10000, seed: int = 0) -> dict:
    """APCER(Mx) - APCER(M0) on the same attack images (default: the colour-matched species of
    the `test` partition must be pre-selected by the caller). One-sided 95 % upper bound from an
    image bootstrap stratified by species; non-inferior iff upper <= margin."""
    m = att_m0[["image_id", "pai", "score"]].merge(att_mx[["image_id", "score"]], on="image_id",
                                                     suffixes=("_0", "_x"))
    if species is not None:
        m = m[m.pai.isin(species)]
    diff = (m.score_x >= thr_mx).to_numpy(float) - (m.score_0 >= thr_m0).to_numpy(float)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(m.pai.to_numpy() == s) for s in np.unique(m.pai)]
    boot = np.zeros(n_boot)
    for g in groups:
        boot += diff[g][rng.integers(0, len(g), (n_boot, len(g)))].sum(1)
    boot /= len(diff)
    upper = float(np.quantile(boot, 0.95))
    return {"n_images": int(len(diff)), "n_species": len(groups), "apcer_m0": float((m.score_0 >= thr_m0).mean()),
            "apcer_mx": float((m.score_x >= thr_mx).mean()), "delta": float(diff.mean()), "upper95": upper,
            "non_inferior": bool(upper <= margin)}


def control_bpcer_noninferiority(bona_m0: pd.DataFrame, bona_mx: pd.DataFrame, thr_m0: float, thr_mx: float,
                                 day: int = 1, margin: float = 0.01, n_boot: int = 10000, seed: int = 0) -> dict:
    """Control-finger BPCER(Mx) - BPCER(M0) per subject; one-sided 95 % upper bound (subject bootstrap)."""
    c0 = per_subject_delta_bpcer(bona_m0, thr_m0, day).set_index("subject")["control"]
    cx = per_subject_delta_bpcer(bona_mx, thr_mx, day).set_index("subject")["control"]
    v = (cx - c0).dropna().to_numpy(float)
    boot = v[_boot_index(len(v), n_boot, seed)].mean(1)
    upper = float(np.quantile(boot, 0.95))
    return {"n_subjects": int(len(v)), "delta": float(v.mean()), "upper95": upper, "non_inferior": bool(upper <= margin)}


def h5_decision(reduction: dict, apcer_ni: dict, bpcer_ni: dict, min_reduction: float = 0.5) -> bool:
    """H5 holds for a system iff R >= 0.5 and both non-inferiority margins hold."""
    return bool(reduction["R"] >= min_reduction and apcer_ni["non_inferior"] and bpcer_ni["non_inferior"])


# ---------------------------------------------------------------- H6
def stainstress_validation(table: pd.DataFrame, n_boot: int = 10000, seed: int = 0) -> dict:
    """H6. `table`: one row per (subject, system) with pred_bpcer (StainStress, treated fingers),
    real_bpcer (real day-1 treated fingers) and control_bpcer (real day-1 control fingers).
    Spearman rho per system with a 95 % subject-bootstrap CI; Kendall tau between the systems'
    rankings by mean predicted Delta and mean real Delta. Supported iff median rho >= 0.5 and tau >= 0.6."""
    per_system = {}
    rng = np.random.default_rng(seed)
    for system, g in table.groupby("system"):
        g = g.dropna(subset=["pred_bpcer", "real_bpcer"])
        x, y = g.pred_bpcer.to_numpy(float), g.real_bpcer.to_numpy(float)
        rho = float(stats.spearmanr(x, y).statistic)
        boot = []
        for idx in rng.integers(0, len(x), (n_boot, len(x))):
            with np.errstate(all="ignore"):
                boot.append(stats.spearmanr(x[idx], y[idx]).statistic)
        boot = np.asarray(boot, float)
        boot = boot[np.isfinite(boot)]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        per_system[system] = {"rho": rho, "ci_lo": float(lo), "ci_hi": float(hi), "n_subjects": int(len(x))}
    t = table.assign(pred_delta=table.pred_bpcer - table.control_bpcer,
                     real_delta=table.real_bpcer - table.control_bpcer)
    means = t.groupby("system")[["pred_delta", "real_delta"]].mean()
    tau = float(stats.kendalltau(means.pred_delta, means.real_delta).statistic)
    median_rho = float(np.median([v["rho"] for v in per_system.values()]))
    return {"per_system": per_system, "median_rho": median_rho, "kendall_tau": tau,
            "system_means": means.reset_index().to_dict(orient="records"),
            "supported": bool(median_rho >= 0.5 and tau >= 0.6)}


# ---------------------------------------------------------------- H7
def h7_placebo(bona: pd.DataFrame, attacks: pd.DataFrame, h1_systems, apcer: float = 0.05, day: int = 1,
               margin: float = 0.05, n_boot: int = 10000, variant=None, seed=None,
               partition: str | None = "valid", score_margin_sd: float = 0.3) -> dict:
    """H7: thumb Delta-BPCER20 (allocated-hand thumb minus other thumb) at the H1 thresholds.
    Equivalence per system iff the 90 % cluster-bootstrap CI lies within +/-margin (5 pp).
    Supported iff it holds for every system meeting H1; with no such system the result is
    descriptive (None).
    Secondary (score level, reported for every system): per-subject mean thumb-score difference
    on `day`, 90 % t-interval inside +/- score_margin_sd x SD of the other-hand D0 thumb scores."""
    from scipy import stats as st

    deltas = per_subject_deltas(bona, attacks, apcer, day, ("thumb",), variant, seed, partition)
    b, _ = select_configuration(bona, attacks, variant, seed, partition)
    with_arm = _with_arm(b)  # the allocated hand comes from the treated stainable rows; thumbs are never treated
    thumbs = with_arm[with_arm.finger == "thumb"]
    per_system = {}
    for system in deltas.columns:
        mean, lo, hi = cluster_bootstrap_ci(deltas[system], n_boot, alpha=0.10)
        t = thumbs[thumbs.system == system]
        m = t[t.day == day].groupby(["subject", "arm"])["score"].mean().unstack("arm")
        v = (m.get(1) - m.get(0)).dropna().to_numpy(float)
        unit = float(t.loc[(t.day == 0) & (t.arm == 0), "score"].std(ddof=1))
        n = len(v)
        if n >= 2 and np.isfinite(unit) and unit > 0:
            half = st.t.ppf(0.95, n - 1) * v.std(ddof=1) / np.sqrt(n)
            s_lo, s_hi = v.mean() - half, v.mean() + half
            score_eq = bool(s_lo > -score_margin_sd * unit and s_hi < score_margin_sd * unit)
        else:
            s_lo = s_hi = np.nan
            score_eq = None
        per_system[system] = {"delta": mean, "ci90_lo": lo, "ci90_hi": hi,
                              "n_subjects": int(deltas[system].notna().sum()),
                              "equivalent": bool(lo > -margin and hi < margin),
                              "score_diff": float(v.mean()) if n else np.nan, "score_ci90_lo": float(s_lo),
                              "score_ci90_hi": float(s_hi), "score_margin": score_margin_sd * unit,
                              "score_equivalent": score_eq}
    h1_systems = list(h1_systems)
    supported = all(per_system[s]["equivalent"] for s in h1_systems) if h1_systems else None
    return {"per_system": per_system, "supported": supported, "margin": margin}
