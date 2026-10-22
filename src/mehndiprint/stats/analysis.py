"""Cohort analysis (pre-registered endpoints).

Primary: day-1 Delta-BPCER20 = BPCER20(treated stainable fingers) - BPCER20(mirror control
fingers), per subject, averaged over subjects; subject-level cluster bootstrap CI;
one-sided Wilcoxon signed-rank; Holm across PAD families.
Secondary: difference-in-differences mixed model on the bona fide score.
"""

import numpy as np
import pandas as pd
from scipy import stats

from mehndiprint.pad.metrics import threshold_at_apcer
from mehndiprint.schema import STAINABLE_FINGERS


def per_subject_delta_bpcer(bona: pd.DataFrame, threshold: float, day: int = 1) -> pd.DataFrame:
    """Per subject: BPCER of treated stainable fingers minus BPCER of the mirror (control-hand) fingers."""
    d = bona[(bona.day == day) & bona.finger.isin(STAINABLE_FINGERS)].copy()
    d["rejected"] = d["score"] < threshold
    treated_hand = (bona[bona.treated == 1].groupby("subject")["hand"].first())
    d = d[d.subject.isin(treated_hand.index)]
    d["arm"] = np.where(d.hand.values == treated_hand.reindex(d.subject).values, "treated", "control")
    g = d.groupby(["subject", "arm"])["rejected"].mean().unstack("arm")
    g["delta"] = g["treated"] - g["control"]
    return g.reset_index()


def cluster_bootstrap_ci(values, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> tuple:
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def wilcoxon_greater(values) -> float:
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if np.allclose(v, 0):
        return 1.0
    return float(stats.wilcoxon(v, alternative="greater", zero_method="zsplit").pvalue)


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def primary_endpoint(bona: pd.DataFrame, attacks: pd.DataFrame, apcer: float = 0.05, day: int = 1,
                     n_boot: int = 10000) -> pd.DataFrame:
    """One row per PAD system (pooled over variants/seeds as given)."""
    rows, pv = [], {}
    for system, b in bona.groupby("system"):
        thr = threshold_at_apcer(attacks.loc[attacks.system == system, "score"], apcer)
        ps = per_subject_delta_bpcer(b, thr, day)
        mean, lo, hi = cluster_bootstrap_ci(ps["delta"], n_boot)
        pv[system] = wilcoxon_greater(ps["delta"])
        rows.append({"system": system, "threshold": thr, "n_subjects": len(ps),
                     "bpcer_treated": ps["treated"].mean(), "bpcer_control": ps["control"].mean(),
                     "delta_bpcer": mean, "ci_lo": lo, "ci_hi": hi, "p_wilcoxon": pv[system]})
    out = pd.DataFrame(rows)
    out["p_holm"] = out["system"].map(holm(pv))
    return out


def did_mixed_model(bona: pd.DataFrame):
    """score ~ treated*post + day + torch + phone + finger, random intercept + treated slope per subject."""
    import statsmodels.formula.api as smf

    d = bona[bona.finger.isin(STAINABLE_FINGERS)].copy()
    treated_hand = d[d.treated == 1].groupby("subject")["hand"].first()
    d["arm"] = (d.hand.values == treated_hand.reindex(d.subject).values).astype(int)
    d["post"] = (d.day > 0).astype(int)
    model = smf.mixedlm("score ~ arm * post + C(day) + C(torch) + C(phone) + C(finger)", d,
                        groups=d["subject"], re_formula="~arm")
    return model.fit(method="lbfgs", reml=True)
