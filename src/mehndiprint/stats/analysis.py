"""Cohort analysis (pre-registered endpoints).

Primary: day-1 Delta-BPCER20 = BPCER20(treated stainable fingers) - BPCER20(mirror control
fingers), per subject, averaged over subjects; subject-level cluster bootstrap CI;
one-sided Wilcoxon signed-rank; Holm across PAD families.
Secondary: difference-in-differences mixed model on the bona fide score.
"""

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from mehndiprint.pad.metrics import threshold_at_apcer
from mehndiprint.schema import STAINABLE_FINGERS

# Systems whose score is a probability in [0, 1]; the DiD model logit-transforms them (research plan, G(a)).
# PAD-D (minus a kNN distance) and PAD-E-siglip2 (a logit difference) are unbounded and stay untransformed.
BOUNDED_SYSTEMS = ("PAD-A", "PAD-B", "PAD-C", "PAD-E-qwen25vl")
LOGIT_EPS = 1e-4  # scores are clipped to [eps, 1 - eps] before the logit
# Labels written by other tools -> the preregistered label (kaggle/padE_qwen_vl.ipynb writes "PAD-E-qwen").
SYSTEM_ALIASES = {"PAD-E-qwen": "PAD-E-qwen25vl"}


def canonical_systems(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of `df` with `system` labels mapped through SYSTEM_ALIASES."""
    if "system" not in df.columns or not df["system"].isin(list(SYSTEM_ALIASES)).any():
        return df
    return df.assign(system=df["system"].replace(SYSTEM_ALIASES))


def treated_hand_by_subject(bona: pd.DataFrame) -> pd.Series:
    """The allocated hand per subject, read from rows with treated == 1."""
    return bona[bona.treated == 1].groupby("subject")["hand"].first()


def per_subject_delta_bpcer(bona: pd.DataFrame, threshold: float, day: int = 1,
                            fingers=STAINABLE_FINGERS) -> pd.DataFrame:
    """Per subject: BPCER of `fingers` on the allocated hand minus BPCER of the same fingers on the
    other hand. Default: the four stainable fingers (H1); fingers=("thumb",) gives the H7 placebo."""
    d = bona[(bona.day == day) & bona.finger.isin(fingers)].copy()
    d["rejected"] = d["score"] < threshold
    treated_hand = treated_hand_by_subject(bona)
    d = d[d.subject.isin(treated_hand.index)]
    d["arm"] = np.where(d.hand.values == treated_hand.reindex(d.subject).values, "treated", "control")
    g = d.groupby(["subject", "arm"])["rejected"].mean().unstack("arm")
    for arm in ("treated", "control"):
        if arm not in g:
            g[arm] = np.nan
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


def select_configuration(bona: pd.DataFrame, attacks: pd.DataFrame, variant=None, seed=None,
                         partition: str | None = "valid") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restrict both tables to one (variant, seed) and the attacks to `partition`.

    Raises if any system is left with more than one (variant, seed) configuration, so that
    seeds or variants are never pooled silently. System labels are mapped through SYSTEM_ALIASES."""
    bona, attacks = canonical_systems(bona), canonical_systems(attacks)
    if variant is not None:
        bona, attacks = bona[bona.variant == variant], attacks[attacks.variant == variant]
    if seed is not None:
        bona, attacks = bona[bona.seed == seed], attacks[attacks.seed == seed]
    if partition is not None:
        attacks = attacks[attacks.partition == partition]
    for name, t in (("bona fide", bona), ("attack", attacks)):
        n_cfg = t.groupby("system")[["variant", "seed"]].apply(lambda g: len(g.drop_duplicates()))
        if (n_cfg > 1).any():
            raise ValueError(f"{name} table has several (variant, seed) configurations for "
                             f"{n_cfg[n_cfg > 1].index.tolist()}: pass variant= and seed=")
    return bona, attacks


def check_frozen_thresholds(computed: dict, frozen: pd.DataFrame, apcer: float, variant=None, seed=None):
    """Halt unless every recomputed threshold equals the frozen value exactly (prereg 5.2)."""
    f = frozen[np.isclose(frozen.apcer_target, apcer, rtol=0, atol=1e-12)]
    if variant is not None:
        f = f[f.variant == variant]
    if seed is not None:
        f = f[f.seed == seed]
    f = f.set_index("system")["threshold"]
    for system, thr in computed.items():
        if system not in f.index:
            raise ValueError(f"no frozen threshold for {system} at APCER {apcer}")
        if float(f[system]) != float(thr):
            raise ValueError(f"threshold for {system} at APCER {apcer} is {thr!r}, frozen value is "
                             f"{float(f[system])!r}: analysis halted")


def primary_endpoint(bona: pd.DataFrame, attacks: pd.DataFrame, apcer: float = 0.05, day: int = 1,
                     n_boot: int = 10000, variant=None, seed=None, partition: str | None = "valid",
                     frozen_thresholds: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per PAD system, for a single (variant, seed) configuration.

    Attacks are filtered to `partition` (validation) before the threshold is set. With
    `frozen_thresholds` (columns system, variant, seed, apcer_target, threshold) the
    recomputed thresholds must equal the frozen ones exactly or a ValueError is raised."""
    bona, attacks = select_configuration(bona, attacks, variant, seed, partition)
    thresholds = {s: threshold_at_apcer(attacks.loc[attacks.system == s, "score"], apcer)
                  for s in sorted(bona.system.unique())}
    if frozen_thresholds is not None:
        check_frozen_thresholds(thresholds, frozen_thresholds, apcer, variant, seed)
    rows, pv = [], {}
    for system, b in bona.groupby("system"):
        thr = thresholds[system]
        ps = per_subject_delta_bpcer(b, thr, day)
        mean, lo, hi = cluster_bootstrap_ci(ps["delta"], n_boot)
        pv[system] = wilcoxon_greater(ps["delta"])
        rows.append({"system": system, "threshold": thr, "n_subjects": len(ps),
                     "n_delta": int(ps["delta"].notna().sum()),
                     "bpcer_treated": ps["treated"].mean(), "bpcer_control": ps["control"].mean(),
                     "delta_bpcer": mean, "ci_lo": lo, "ci_hi": hi, "p_wilcoxon": pv[system]})
    out = pd.DataFrame(rows)
    out["p_holm"] = out["system"].map(holm(pv))
    return out


def h1_decision(primary: pd.DataFrame, alpha: float = 0.05, min_systems: int = 3,
                relevance_margin: float = 0.10) -> dict:
    """Prereg 5.3: a system meets H1 iff p_holm < alpha and ci_lo > 0 (excess BPCER20 above 0);
    H1 is supported iff at least `min_systems` systems meet it. Separately reported (secondary,
    practical relevance): the systems whose point estimate is also >= `relevance_margin` (10 pp)."""
    meets = (primary.p_holm < alpha) & (primary.ci_lo > 0)
    systems = primary.loc[meets, "system"].tolist()
    relevant = primary.loc[meets & (primary.delta_bpcer >= relevance_margin), "system"].tolist()
    return {"supported": len(systems) >= min_systems, "systems_meeting": systems, "n_meeting": len(systems),
            "systems_meeting_relevance": relevant, "relevance_margin": relevance_margin}


def _logit(x, eps: float = LOGIT_EPS):
    x = np.clip(np.asarray(x, float), eps, 1 - eps)
    return np.log(x / (1 - x))


def did_mixed_model(bona: pd.DataFrame, logit: bool | None = None, full: bool = True,
                    methods=("lbfgs", "powell")):
    """Difference-in-differences on the bona fide score of one (system, variant, seed).

    full=True (research plan, G(a)):
      y ~ arm * post + C(day) + C(torch) + C(phone) + C(finger) + C(hand)
          + (1 + arm | subject) + (1 | subject:finger)
    The `post` main effect is the sum of the C(day) dummies, so it is left out of the fitted
    formula (`arm + arm:post`); the `arm:post` estimate is unchanged. Keeping it makes the
    fixed-effect matrix singular, and some BLAS builds then raise LinAlgError.
    full=False: the reduced model without C(hand) and the subject:finger component.
    y = logit(score) when `logit` is True; None means True for BOUNDED_SYSTEMS.
    Fitted by REML in statsmodels MixedLM with L-BFGS; if that does not converge, the fit is
    repeated from scratch with the next optimizer in `methods` (Powell). The optimizer used is
    `res.optimizer`; the warnings of every attempt are in `res.convergence_warnings` (verbatim)."""
    import statsmodels.formula.api as smf

    d = canonical_systems(bona[bona.finger.isin(STAINABLE_FINGERS)]).copy()
    if logit is None:
        systems = d["system"].unique() if "system" in d else []
        if len(systems) != 1:
            raise ValueError("pass one system at a time, or set logit explicitly")
        logit = systems[0] in BOUNDED_SYSTEMS
    treated_hand = treated_hand_by_subject(d)
    d["arm"] = (d.hand.values == treated_hand.reindex(d.subject).values).astype(int)
    d["post"] = (d.day > 0).astype(int)
    d["y"] = _logit(d["score"]) if logit else d["score"]
    formula = "y ~ arm + arm:post + C(day) + C(torch) + C(phone) + C(finger)"
    kw = {}
    if full:
        formula += " + C(hand)"
        kw["vc_formula"] = {"finger": "0 + C(finger)"}
    model = smf.mixedlm(formula, d, groups=d["subject"], re_formula="~arm", **kw)
    log = []
    for method in methods:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = model.fit(method=method, reml=True)
        log += [f"{method}: {x.message}" for x in w]
        if res.converged:
            break
    for msg in log:  # still show them to the caller
        warnings.warn(msg, stacklevel=2)
    res.convergence_warnings = log
    res.optimizer = method
    res.logit = bool(logit)
    res.formula = formula + (" + (1 | subject:finger)" if full else "")
    return res
