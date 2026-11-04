"""Monte-Carlo power of the H1 rule for smaller and lighter designs (fewer subjects, fewer phones).

    uv run python scripts/power_small_n.py timecell                       # cost of one cell, total estimate
    uv run python scripts/power_small_n.py validate                       # reproduces power_results.csv rows
    uv run python scripts/power_small_n.py grid --reps 1000 --n-boot 2000 --workers 4
    uv run python scripts/power_small_n.py extras --reps 1000 --n-boot 2000 --workers 4
    uv run python scripts/power_small_n.py report > tables.md

Results go to docs/decisions/power_small_n.csv, one row per cell, appended as each cell finishes.
A re-run skips the cells already in the CSV, so an interrupted run resumes where it stopped.

Data model: scripts/power_h1_h7.py, unchanged (simulate_bpcer, solve_beta), with the values of
docs/decisions/open_decisions.md: control BPCER20 p0 = 5 %, logit-normal subject offset SD 0.8
shared by both hands, persistent (subject, hand, finger) offset SD 0.5, 4 stainable fingers, henna
shift beta_i ~ N(beta, sd_effect) on the treated logit with beta solved for the stated mean excess.
Crops per finger at D1 = phones x 2 torch states x 3 repeats: 18, 12 or 6 for 3, 2 or 1 phones.

Analysis: the registered H1 rule (prereg 5.3, deviation 9). Per system: the one-sided Wilcoxon
p-value, Holm over m = 5 (analysis.holm) and the 95 % percentile cluster bootstrap
(analysis.cluster_bootstrap_ci). A system meets H1 iff p_holm < 0.05 and ci_lo > 0; H1 overall
iff >= 3 of the 5 systems meet it. "delta >= 10 pp" is reported only as practical relevance.
The Wilcoxon p-value comes from `wilcoxon_p`, a vectorised copy of analysis.wilcoxon_greater
that returns bit-identical values under the pinned SciPy (checked against the registered
function before every grid run, `selfcheck`). It is needed for speed: with tied deltas and
n <= 13, SciPy 1.18 runs an exact 2^n sign-flip permutation test (about 0.1 s per call at n = 12).

Between-system dependence (the five systems score the same subjects):
  independent  each system's data are drawn independently (power_h1_h7.simulate_bpcer), as in
               power_h1_h7.py.
  correlated   simulate_bpcer_correlated: the per-subject logit baseline u and henna effect b
               share a subject-level component across systems,
                   u_is = sd_subject * (sqrt(rho) * zu_i + sqrt(1 - rho) * eu_is)
                   b_is = beta + sd_effect * (sqrt(rho) * zb_i + sqrt(1 - rho) * eb_is)
               with zu, zb, eu, eb iid N(0, 1) and rho = 0.5. Each system keeps exactly the
               marginal model of simulate_bpcer; corr(u_is, u_is') = corr(b_is, b_is') = rho.
               Finger offsets (rho_finger = 0) and crop-level binomial noise stay independent.
               The `extras` sensitivity run uses rho = 0.8 and rho_finger = 0.5.
"""

import argparse
import csv
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one BLAS thread per worker process

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize, special  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from mehndiprint.stats.analysis import cluster_bootstrap_ci, holm, wilcoxon_greater  # noqa: E402
from mehndiprint.stats.hypotheses import _half_life  # noqa: E402  (H2(b) fit, used by `fade`)
from power_h1_h7 import h7_power, simulate_bpcer, solve_beta  # noqa: E402

P0, SD_SUBJECT, SD_FINGER, N_FINGERS, N_SYSTEMS = 0.05, 0.8, 0.5, 4, 5
ALPHA, MIN_SYSTEMS, RELEVANCE, TARGET = 0.05, 3, 0.10, 0.80
NS = (10, 12, 15, 20, 25, 30, 40)
EXCESSES = (0.0, 0.10, 0.15, 0.20, 0.30)
CROPS = (18, 12, 6)  # 3, 2, 1 phones x 2 torch states x 3 repeats
SD_EFFECTS = (1.0, 2.0)
MODELS = {"independent": (0.0, 0.0), "correlated": (0.5, 0.0), "correlated-strong": (0.8, 0.5)}
MODEL_ID = {"independent": 0, "correlated": 1, "correlated-strong": 2}
BASE_SEED = 20261104
OUT = ROOT / "docs" / "decisions" / "power_small_n.csv"

FIELDS = [
    "analysis", "model", "rho", "rho_finger", "n", "true_excess", "crops_per_finger", "phones", "sd_effect",
    "p0", "sd_subject", "sd_finger", "reps", "n_boot", "seed", "beta_logit",
    # H1
    "power_per_system", "mcse_per_system", "power_system1", "power_h1_overall", "mcse_h1_overall",
    "p_any_system", "p_k0", "p_k1", "p_k2", "p_k3", "p_k4", "p_k5",
    "power_relevance_per_system", "power_relevance_system1", "rate_p_holm_lt_alpha", "rate_ci_lo_gt_0",
    "mean_observed_delta", "sd_per_subject_delta", "corr_delta_between_systems",
    # H2(b) fade precision
    "design", "days", "crops_by_day", "dose_sd_by_day", "h_stain", "power_h2b", "mcse_h2b", "p_fit_failed",
    "r_median", "r_q10", "r_q90", "h_eff_median", "h_eff_q10", "h_eff_q90",
    # H7 placebo
    "margin", "power_h7", "mcse_h7",
    "seconds",
]
KEY = ("analysis", "model", "rho", "rho_finger", "n", "true_excess", "crops_per_finger", "sd_effect", "p0", "reps",
       "n_boot", "design", "h_stain", "margin")


# ----------------------------------------------------------------------------- Wilcoxon (fast copy)

_FLIPS = {m: ((np.arange(2 ** m)[:, None] >> np.arange(m)) & 1).astype(float) for m in range(14)}


def wilcoxon_p(values) -> float:
    """analysis.wilcoxon_greater, vectorised; bit-identical under SciPy 1.18 (see `selfcheck`).

    scipy.stats.wilcoxon(v, alternative="greater", zero_method="zsplit") with method="auto":
      * ties or zeros, n <= 13: exact permutation test over all 2^n sign flips, p = #(null >= obs)/2^n.
        Ranks of |v| do not change under sign flips and zeros stay 0, so the null is the sum of the
        non-zero ranks times independent 0/1 signs (plus the constant zsplit half of the zero ranks);
        it is enumerated here with one matrix product;
      * ties or zeros, 14 <= n <= 50: normal approximation, tie-corrected SE, no continuity correction;
      * no ties and no zeros, or n > 50: delegated to the registered function itself."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if np.allclose(v, 0):
        return 1.0
    n = len(v)
    a = np.abs(v)
    zero = v == 0
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    if n > 50 or not ((counts > 1).any() or zero.any()):
        return wilcoxon_greater(v)
    cum = np.cumsum(counts)
    r = (cum - (counts - 1) / 2.0)[inv]  # average ranks of |v| (exact half-integers, as SciPy's _rankdata)
    r_zero_2 = r[zero].sum() / 2
    r_plus = r[v > 0].sum() + r_zero_2
    if n <= 13:
        rn = r[~zero]
        null = _FLIPS[len(rn)] @ rn + r_zero_2
        gamma = abs(np.finfo(float).eps * 100 * r_plus)  # SciPy's tolerance for equal statistics
        return float(np.count_nonzero(null >= r_plus - gamma) / 2.0 ** len(rn))
    count = float(n)
    mn = count * (count + 1.) * 0.25
    se = count * (count + 1.) * (2. * count + 1.)
    se = np.sqrt((se - float(np.sum(counts.astype(float) ** 3 - counts)) / 2) / 24)
    return float(special.ndtr(-(r_plus - mn) / se))


def selfcheck(n_cases: int = 160, seed: int = 7) -> int:
    """Compare wilcoxon_p with the registered wilcoxon_greater on simulated deltas of every design
    in the grid (and n = 11, 13, 14). Raises on any difference; returns the number of cases."""
    rng = np.random.default_rng(seed)
    betas = {(e, s): solve_beta(e, P0, SD_SUBJECT, SD_FINGER, s) for e in EXCESSES for s in SD_EFFECTS}
    cases = []
    while len(cases) < n_cases:
        n = int(rng.choice((10, 11, 12, 13, 14, 15, 20, 25, 30, 40)))
        crops, sd_effect = int(rng.choice(CROPS)), float(rng.choice(SD_EFFECTS))
        excess = float(rng.choice(EXCESSES))
        t, c = simulate_bpcer(rng, n, crops, N_FINGERS, P0, betas[(excess, sd_effect)], SD_SUBJECT, SD_FINGER,
                              sd_effect)
        cases.append(t - c)
    cases += [np.zeros(12), np.r_[np.zeros(11), 0.1], np.full(15, 0.05), rng.normal(0.3, 1, 12), rng.normal(0, 1, 30)]
    for d in cases:
        a, b = wilcoxon_greater(d), wilcoxon_p(d)
        if a != b:
            raise AssertionError(f"wilcoxon_p differs from wilcoxon_greater: {a!r} vs {b!r} for {d.tolist()}")
    return len(cases)


# ----------------------------------------------------------------------------- data models

def simulate_bpcer_correlated(rng, n, crops_per_finger, n_fingers, p0, beta, sd_subject, sd_finger, sd_effect,
                              n_systems=N_SYSTEMS, rho=0.5, rho_finger=0.0):
    """Per-subject observed BPCER on the treated and control arm for all systems: arrays (n_systems, n).

    Per system this is power_h1_h7.simulate_bpcer; across systems the subject components are shared:
        u_is = sd_subject * (sqrt(rho) * zu_i + sqrt(1 - rho) * eu_is)          logit baseline
        b_is = beta + sd_effect * (sqrt(rho) * zb_i + sqrt(1 - rho) * eb_is)     henna effect
        v_ishf = sd_finger * (sqrt(rho_finger) * zf_ihf + sqrt(1 - rho_finger) * ef_ishf)   finger offset
    with all z and e iid N(0, 1). Crop-level binomial noise is independent across systems.
    With beta == 0 there is no henna effect at all (b = 0), as in simulate_bpcer."""
    lp0 = special.logit(p0)
    a, c = np.sqrt(rho), np.sqrt(1 - rho)
    af, cf = np.sqrt(rho_finger), np.sqrt(1 - rho_finger)
    zu, zb = rng.standard_normal(n), rng.standard_normal(n)
    zf = rng.standard_normal((2, n, n_fingers))  # shared finger component, treated and control hand
    treated, control = np.empty((n_systems, n)), np.empty((n_systems, n))
    for s in range(n_systems):
        u = sd_subject * (a * zu + c * rng.standard_normal(n))
        b = beta + sd_effect * (a * zb + c * rng.standard_normal(n)) if beta else np.zeros(n)
        for j, (arm_beta, out) in enumerate(((b, treated), (np.zeros(n), control))):
            v = sd_finger * (af * zf[j] + cf * rng.standard_normal((n, n_fingers)))
            k = rng.binomial(crops_per_finger, special.expit(lp0 + u[:, None] + v + arm_beta[:, None]))
            out[s] = k.sum(1) / (crops_per_finger * n_fingers)
    return treated, control


def _seed(spec):
    """Seed spec "a/b/c" -> list of ints for default_rng (an int string -> that int)."""
    return [int(x) for x in str(spec).split("/")] if "/" in str(spec) else int(spec)


# ----------------------------------------------------------------------------- H1 cell

def run_h1(task: dict) -> dict:
    """Power of the H1 rule for one cell (one model, n, excess, crops, sd_effect)."""
    t0 = time.perf_counter()
    n, crops, sd_effect, reps, n_boot = task["n"], task["crops_per_finger"], task["sd_effect"], task["reps"], task["n_boot"]
    beta = solve_beta(task["true_excess"], P0, SD_SUBJECT, SD_FINGER, sd_effect)
    rng = np.random.default_rng(_seed(task["seed"]))
    k_count = np.zeros(N_SYSTEMS + 1, int)
    meets_sum, relev_sum = np.zeros(N_SYSTEMS), np.zeros(N_SYSTEMS)
    sig_sum, cipos_sum, share, means_all, sds_all, corrs = 0, 0, [], [], [], []
    for _ in range(reps):
        res, deltas = [], []
        if task["model"] == "independent":
            # the per-system loop of power_h1_h7.h1_power (same calls, same order)
            for _s in range(N_SYSTEMS):
                t, c = simulate_bpcer(rng, n, crops, N_FINGERS, P0, beta, SD_SUBJECT, SD_FINGER, sd_effect)
                d = t - c
                mean, lo, _ = cluster_bootstrap_ci(d, n_boot, seed=int(rng.integers(1 << 31)))
                res.append((mean, lo, wilcoxon_p(d)))
                deltas.append(d)
        else:
            tr, co = simulate_bpcer_correlated(rng, n, crops, N_FINGERS, P0, beta, SD_SUBJECT, SD_FINGER, sd_effect,
                                               rho=task["rho"], rho_finger=task["rho_finger"])
            for s in range(N_SYSTEMS):
                d = tr[s] - co[s]
                mean, lo, _ = cluster_bootstrap_ci(d, n_boot, seed=int(rng.integers(1 << 31)))
                res.append((mean, lo, wilcoxon_p(d)))
                deltas.append(d)
        ph = holm({s: p for s, (_, _, p) in enumerate(res)})
        sig = np.array([ph[s] < ALPHA for s in range(N_SYSTEMS)])
        cipos = np.array([lo > 0 for _, lo, _ in res])
        meets = sig & cipos
        means = np.array([m for m, _, _ in res])
        k_count[meets.sum()] += 1
        meets_sum += meets
        relev_sum += meets & (means >= RELEVANCE)
        sig_sum += sig.sum()
        cipos_sum += cipos.sum()
        share.append(meets.mean())
        means_all.append(means.mean())
        dm = np.vstack(deltas)
        sds_all.append(dm.std(1, ddof=1).mean())
        with np.errstate(all="ignore"):
            tri = np.corrcoef(dm)[np.triu_indices(N_SYSTEMS, 1)]  # NaN where a system's deltas are constant
        corrs.append(tri[np.isfinite(tri)].mean() if np.isfinite(tri).any() else np.nan)
    p_h1 = k_count[MIN_SYSTEMS:].sum() / reps
    out = {**task, "beta_logit": beta,
           "power_per_system": meets_sum.sum() / (N_SYSTEMS * reps),
           "mcse_per_system": float(np.std(share, ddof=1) / np.sqrt(reps)),
           "power_system1": meets_sum[0] / reps,
           "power_h1_overall": p_h1, "mcse_h1_overall": float(np.sqrt(p_h1 * (1 - p_h1) / reps)),
           "p_any_system": k_count[1:].sum() / reps,
           **{f"p_k{k}": k_count[k] / reps for k in range(N_SYSTEMS + 1)},
           "power_relevance_per_system": relev_sum.sum() / (N_SYSTEMS * reps),
           "power_relevance_system1": relev_sum[0] / reps,
           "rate_p_holm_lt_alpha": sig_sum / (N_SYSTEMS * reps), "rate_ci_lo_gt_0": cipos_sum / (N_SYSTEMS * reps),
           "mean_observed_delta": float(np.mean(means_all)), "sd_per_subject_delta": float(np.mean(sds_all)),
           "corr_delta_between_systems": float(np.nanmean(corrs)) if np.isfinite(corrs).any() else np.nan,
           "seconds": round(time.perf_counter() - t0, 2)}
    return out


# ----------------------------------------------------------------------------- H2(b) fade precision

FADE_DESIGNS = {
    # name: post days, crops per finger per day (phones x 2 torch x 3 repeats), dose-measurement SD per day
    "registered (D3 self-captured)": ((1, 3, 7, 14), (18, 6, 18, 18), (1.0, 2.0, 1.0, 1.0)),
    "3 sessions D0/D1/D7": ((1, 7), (18, 18), (1.0, 1.0)),
    "3 sessions, D7 self-captured": ((1, 7), (18, 6), (1.0, 2.0)),
    "D1 supervised, D3/D7/D14 self-captured": ((1, 3, 7, 14), (18, 6, 6, 6), (1.0, 2.0, 2.0, 2.0)),
}
DE1, DOSE_CV = 12.0, 0.3  # mean D1 mirror Delta-E00 (stats/simulate.py default) and its between-subject CV


def _fade_scale(target, beta1, sd_effect, m=200000, seed=12345):
    """Factor c on each subject's D1 logit effect b_i so that the mean excess equals `target`
    (same Monte-Carlo sample as solve_beta, so c = 1 gives the D1 excess exactly)."""
    rng = np.random.default_rng(seed)
    z = special.logit(P0) + rng.normal(0, SD_SUBJECT, m) + rng.normal(0, SD_FINGER, m)
    b = beta1 + rng.normal(0, sd_effect, m)
    return optimize.brentq(lambda c: np.mean(special.expit(z + c * b) - special.expit(z)) - target, 0.0, 1.0 + 1e-9)


def run_fade(task: dict) -> dict:
    """H2(b) as decided in prereg 5.4 (point estimate 0.5 <= R <= 2, fits by hypotheses._half_life), on a
    world where the true R is exactly 1: the mean excess BPCER and the mean Delta-E00 both halve every
    h_stain days. Subject baseline, D1 effect and finger offsets persist across days."""
    t0 = time.perf_counter()
    days, crops_by_day, dose_sd = FADE_DESIGNS[task["design"]]
    n, reps, h, sd_effect, excess1 = task["n"], task["reps"], task["h_stain"], task["sd_effect"], task["true_excess"]
    beta1 = solve_beta(excess1, P0, SD_SUBJECT, SD_FINGER, sd_effect)
    scale = [1.0 if t == 1 else _fade_scale(excess1 * 2.0 ** (-(t - 1) / h), beta1, sd_effect) for t in days]
    rng = np.random.default_rng(_seed(task["seed"]))
    tt = np.asarray(days, float)
    r_hat, h_eff = [], []
    for _ in range(reps):
        u = rng.normal(0, SD_SUBJECT, n)
        b = rng.normal(beta1, sd_effect, n)
        v = rng.normal(0, SD_FINGER, (2, n, N_FINGERS))
        s_dose = np.exp(rng.normal(0, DOSE_CV, n))
        mean_delta, mean_dose = [], []
        for t, crops, sd_m, c in zip(days, crops_by_day, dose_sd, scale):
            arms = []
            for j, shift in enumerate((c * b, np.zeros(n))):
                p = special.expit(special.logit(P0) + u[:, None] + v[j] + shift[:, None])
                arms.append(rng.binomial(crops, p).sum(1) / (crops * N_FINGERS))
            mean_delta.append(np.mean(arms[0] - arms[1]))
            mean_dose.append(np.mean(DE1 * s_dose * 2.0 ** (-(t - 1) / h) + rng.normal(0, sd_m, n)))
        with np.errstate(all="ignore"):
            he, hs = _half_life(tt, np.asarray(mean_delta)), _half_life(tt, np.asarray(mean_dose))
        h_eff.append(he)
        r_hat.append(he / hs if np.isfinite(he) and np.isfinite(hs) else np.nan)
    r_hat, h_eff = np.asarray(r_hat), np.asarray(h_eff)
    ok = np.isfinite(r_hat)
    supported = ok & (r_hat >= 0.5) & (r_hat <= 2.0)
    p = supported.mean()
    q = (lambda x, k: float(np.nanquantile(x, k)) if np.isfinite(x).any() else np.nan)
    return {**task, "beta_logit": beta1, "days": "/".join(map(str, days)),
            "crops_by_day": "/".join(map(str, crops_by_day)), "dose_sd_by_day": "/".join(map(str, dose_sd)),
            "power_h2b": p, "mcse_h2b": float(np.sqrt(p * (1 - p) / reps)), "p_fit_failed": float((~ok).mean()),
            "r_median": q(r_hat, 0.5), "r_q10": q(r_hat, 0.1), "r_q90": q(r_hat, 0.9),
            "h_eff_median": q(h_eff, 0.5), "h_eff_q10": q(h_eff, 0.1), "h_eff_q90": q(h_eff, 0.9),
            "seconds": round(time.perf_counter() - t0, 2)}


def run_h7(task: dict) -> dict:
    """power_h1_h7.h7_power, unchanged: equivalence within +/- margin with no thumb effect."""
    t0 = time.perf_counter()
    p = h7_power(task["reps"], task["n"], task["p0"], SD_SUBJECT, SD_FINGER, task["crops_per_finger"],
                 task["margin"], task["n_boot"], _seed(task["seed"]))
    return {**task, "power_h7": p, "mcse_h7": float(np.sqrt(p * (1 - p) / task["reps"])),
            "seconds": round(time.perf_counter() - t0, 2)}


def run_task(task: dict) -> dict:
    return {"H1": run_h1, "H2b": run_fade, "H7": run_h7}[task["analysis"]](task)


# ----------------------------------------------------------------------------- task lists

def _base(analysis, n, reps, n_boot, **kw):
    return {"analysis": analysis, "model": "", "rho": "", "rho_finger": "", "n": n, "true_excess": "",
            "crops_per_finger": "", "phones": "", "sd_effect": "", "p0": P0, "sd_subject": SD_SUBJECT,
            "sd_finger": SD_FINGER, "reps": reps, "n_boot": n_boot, "design": "", "h_stain": "", "margin": "", **kw}


def h1_task(model, n, excess, crops, sd_effect, reps, n_boot, seed=None):
    rho, rho_f = MODELS[model]
    seed = seed if seed is not None else f"{BASE_SEED}/{n}/{crops}/{round(sd_effect * 10)}/{MODEL_ID[model]}"
    # the seed does not depend on the excess: common random numbers across effect sizes
    return _base("H1", n, reps, n_boot, model=model, rho=rho, rho_finger=rho_f, true_excess=excess,
                 crops_per_finger=crops, phones=crops // 6, sd_effect=sd_effect, seed=seed)


def grid_tasks(reps, n_boot):
    tasks = []
    for sd_effect in (2.0, 1.0):
        for excess in (0.20, 0.15, 0.10, 0.30, 0.0):
            for crops in CROPS:
                for n in sorted(NS, reverse=True):
                    for model in ("independent", "correlated"):
                        tasks.append(h1_task(model, n, excess, crops, sd_effect, reps, n_boot))
    return tasks


def extra_tasks(reps, n_boot, fade_reps):
    tasks = []
    for excess in (0.20, 0.15):  # sensitivity: stronger between-system dependence
        for crops in (18, 6):
            for n in (40, 30, 25, 20, 15):
                tasks.append(h1_task("correlated-strong", n, excess, crops, 2.0, reps, n_boot))
    for crops in (18, 6):  # the same under the null: correlated finger offsets correlate the deltas even then
        for n in (40, 20, 15, 10):
            tasks.append(h1_task("correlated-strong", n, 0.0, crops, 2.0, reps, n_boot))
    for design in FADE_DESIGNS:  # H2(b) fade (two curve fits per replicate, about 60 ms): fewer replicates
        for h in (2.0, 4.0, 7.0):
            for n in (40, 30, 20, 15):
                tasks.append(_base("H2b", n, fade_reps, 0, true_excess=0.20, sd_effect=2.0, design=design, h_stain=h,
                                   seed=f"{BASE_SEED}/{n}/20/{round(h)}/9"))
    for p0 in (0.05, 0.02):
        for crops in CROPS:
            for n in (40, 30, 25, 20, 15, 10):
                t = _base("H7", n, reps, n_boot, crops_per_finger=crops, phones=crops // 6, margin=0.05,
                          seed=f"{BASE_SEED}/{n}/{crops}/{round(p0 * 100)}/8")
                t["p0"] = p0
                tasks.append(t)
    return tasks


# ----------------------------------------------------------------------------- runner

def _key(row) -> tuple:
    def norm(x):
        if x in ("", None) or (isinstance(x, float) and np.isnan(x)):
            return ""
        try:
            return repr(float(x))
        except (TypeError, ValueError):
            return str(x)
    return tuple(norm(row.get(k, "")) for k in KEY)


def _done_keys(path: Path) -> set:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with open(path, newline="") as f:
        return {_key(r) for r in csv.DictReader(f)}


def _lower_priority():
    if os.name == "nt":  # below-normal priority, so the laptop stays usable
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)


def run_tasks(tasks, out: Path, workers: int):
    done = _done_keys(out)
    todo = [t for t in tasks if _key(t) not in done]
    print(f"{len(tasks)} cells, {len(tasks) - len(todo)} already in {out}, {len(todo)} to run on {workers} workers",
          flush=True)
    if not todo:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists() or out.stat().st_size == 0
    t0 = time.perf_counter()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
            f.flush()
        with mp.get_context("spawn").Pool(workers, initializer=_lower_priority) as pool:
            for i, row in enumerate(pool.imap_unordered(run_task, todo, chunksize=1), 1):
                w.writerow(row)
                f.flush()
                os.fsync(f.fileno())
                label = {k: row[k] for k in ("analysis", "model", "n", "true_excess", "crops_per_finger", "sd_effect",
                                             "design", "h_stain", "p0") if row.get(k, "") != ""}
                stat = {k: round(float(row[k]), 3) for k in ("power_per_system", "power_h1_overall", "power_h2b",
                                                             "power_h7") if row.get(k, "") != ""}
                print(f"[{i}/{len(todo)} {time.perf_counter() - t0:7.0f} s] {label} {stat} ({row['seconds']} s)",
                      flush=True)


# ----------------------------------------------------------------------------- report (markdown tables)

def _fmt(x, d=2):
    return "" if pd.isna(x) else f"{x:.{d}f}"


def min_n(sub: pd.DataFrame, col: str, se_col: str | None = None, target: float = TARGET):
    """Smallest grid n from which every larger grid n reaches `target`, the linearly interpolated n,
    and a flag when the neighbouring estimates are within 2 Monte-Carlo SE of the target."""
    s = sub.sort_values("n")
    ns, p = s["n"].to_numpy(), s[col].to_numpy(float)
    se = s[se_col].to_numpy(float) if se_col else np.zeros(len(ns))
    idx = next((i for i in range(len(ns)) if (p[i:] >= target).all()), None)
    if idx is None:
        return f">{ns[-1]}", np.nan, False
    if idx == 0:
        return f"<={ns[0]}", np.nan, bool(p[0] - target < 2 * se[0])
    x0, x1, y0, y1 = ns[idx - 1], ns[idx], p[idx - 1], p[idx]
    interp = x0 + (target - y0) * (x1 - x0) / (y1 - y0) if y1 > y0 else float(x1)
    borderline = bool(p[idx] - target < 2 * se[idx] or target - p[idx - 1] < 2 * se[idx - 1])
    return str(int(x1)), interp, borderline


def _min_n_cell(sub, col, se_col):
    g, interp, flag = min_n(sub, col, se_col)
    txt = g if np.isnan(interp) else f"{g} (~{interp:.0f})"
    return txt + (" *" if flag else "")


def report(path: Path) -> str:
    df = pd.read_csv(path)
    h1 = df[(df.analysis == "H1") & df.model.isin(["independent", "correlated"])].copy()
    lines = []
    add = lines.append

    add("### Minimum n for 80 % power of H1 overall (>= 3 of 5 systems meet the rule)\n")
    add("Grid n (linear interpolation between grid points in brackets). `>40`: not reached on the grid. "
        "`*`: an estimate next to the boundary is within 2 Monte-Carlo SE of 0.80, so the answer may move "
        "by one grid step.\n")
    for sd in SD_EFFECTS:
        add(f"**sd_effect = {sd:g}** (SD of the per-subject Delta about "
            f"{h1[(h1.sd_effect == sd) & (h1.true_excess == 0.20) & (h1.crops_per_finger == 18) & (h1.n == 40)].sd_per_subject_delta.mean():.2f}"
            f" at 20 pp, 3 phones)\n")
        add("| True excess | 3 phones, independent | 3 phones, correlated | 2 phones, independent | 2 phones, correlated "
            "| 1 phone, independent | 1 phone, correlated |")
        add("|---|---|---|---|---|---|---|")
        for ex in (0.10, 0.15, 0.20, 0.30):
            cells = []
            for crops in CROPS:
                for model in ("independent", "correlated"):
                    sub = h1[(h1.sd_effect == sd) & (h1.true_excess == ex) & (h1.crops_per_finger == crops)
                             & (h1.model == model)]
                    cells.append(_min_n_cell(sub, "power_h1_overall", "mcse_h1_overall") if len(sub) else "")
            add(f"| {ex * 100:.0f} pp | " + " | ".join(cells) + " |")
        add("")

    add("### Minimum n for 80 % power per system (one system meets p_holm < 0.05 and ci_lo > 0)\n")
    add("| sd_effect | True excess | 3 phones | 2 phones | 1 phone |")
    add("|---|---|---|---|---|")
    for sd in SD_EFFECTS:
        for ex in (0.10, 0.15, 0.20, 0.30):
            cells = []
            for crops in CROPS:
                sub = h1[(h1.sd_effect == sd) & (h1.true_excess == ex) & (h1.crops_per_finger == crops)
                         & (h1.model == "independent")]
                cells.append(_min_n_cell(sub, "power_per_system", "mcse_per_system") if len(sub) else "")
            add(f"| {sd:g} | {ex * 100:.0f} pp | " + " | ".join(cells) + " |")
    add("")

    add("### SD of the per-subject Delta (to match a belief about the SD to an sd_effect row)\n")
    add("Mean over replicates and n, independent model; 3 / 2 / 1 phones. Prereg §3.4 assumes about 0.20.\n")
    add("| True excess | sd_effect = 1 | sd_effect = 2 |")
    add("|---|---|---|")
    for ex in EXCESSES:
        cells = []
        for sd in SD_EFFECTS:
            v = [h1[(h1.model == "independent") & (h1.sd_effect == sd) & (h1.true_excess == ex)
                    & (h1.crops_per_finger == c)].sd_per_subject_delta.mean() for c in CROPS]
            cells.append(" / ".join(_fmt(x) for x in v))
        add(f"| {ex * 100:.0f} pp | " + " | ".join(cells) + " |")
    add("")

    add("### Power tables\n")
    add("Each cell: per-system power / H1 overall (independent systems) / H1 overall (correlated systems, "
        "rho = 0.5). Per-system power is the share of system-replicates meeting p_holm < 0.05 and ci_lo > 0 "
        "(independent model).\n")
    for sd in SD_EFFECTS:
        for crops in CROPS:
            add(f"**sd_effect = {sd:g}, {crops // 6} phone{'s' if crops > 6 else ''} ({crops} crops per finger, "
                f"{crops * N_FINGERS} per hand at D1)**\n")
            add("| n | 10 pp | 15 pp | 20 pp | 30 pp |")
            add("|---|---|---|---|---|")
            for n in NS:
                cells = []
                for ex in (0.10, 0.15, 0.20, 0.30):
                    sel = h1[(h1.sd_effect == sd) & (h1.crops_per_finger == crops) & (h1.n == n) & (h1.true_excess == ex)]
                    ind, cor = sel[sel.model == "independent"], sel[sel.model == "correlated"]
                    if len(ind) and len(cor):
                        cells.append(f"{ind.power_per_system.iloc[0]:.2f} / {ind.power_h1_overall.iloc[0]:.2f} / "
                                     f"{cor.power_h1_overall.iloc[0]:.2f}")
                    else:
                        cells.append("")
                add(f"| {n} | " + " | ".join(cells) + " |")
            add("")

    add("### Type I error (true excess 0: no henna effect in any subject)\n")
    null = h1[h1.true_excess == 0.0]
    add("Pooled over crops per finger (18/12/6) and the two sd_effect runs (identical under the null), "
        "so each row is 6 cells of replicates. Per system: share of system-replicates meeting the rule. "
        "Any: at least one of 5 systems meets it (familywise error). H1: at least 3 of 5.\n")
    add("| n | replicates | per system, indep. | any of 5, indep. | H1 overall, indep. | per system, corr. "
        "| any of 5, corr. | H1 overall, corr. |")
    add("|---|---|---|---|---|---|---|---|")
    for n in NS:
        row = [str(n)]
        reps = 0
        vals = []
        for model in ("independent", "correlated"):
            s = null[(null.n == n) & (null.model == model)]
            w = s.reps.to_numpy(float)
            reps = int(w.sum())
            for col in ("power_per_system", "p_any_system", "power_h1_overall"):
                vals.append(_fmt(np.sum(s[col] * w) / w.sum(), 4) if len(s) else "")
        add("| " + " | ".join(row + [str(reps)] + vals) + " |")
    strong = df[(df.analysis == "H1") & (df.model == "correlated-strong") & (df.true_excess == 0.0)]
    for model, s in (("independent", null[null.model == "independent"]), ("correlated", null[null.model == "correlated"]),
                     ("correlated-strong (rho 0.8, finger rho 0.5; n 10-40, 1 and 3 phones)", strong)):
        if len(s):
            add(f"\nAll cells pooled, {model}: {int(s.reps.sum())} replicates; per system "
                f"{np.average(s.power_per_system, weights=s.reps):.4f}, "
                f"any of 5 {np.average(s.p_any_system, weights=s.reps):.4f}, "
                f"H1 overall {np.average(s.power_h1_overall, weights=s.reps):.4f}; "
                f"largest single-cell 'any of 5' {s.p_any_system.max():.3f}; "
                f"realised between-system correlation of Delta {round(s.corr_delta_between_systems.median(), 2) + 0.0:.2f}.")
    add("")

    add("### Monte-Carlo standard error\n")
    near = h1[(h1.power_h1_overall >= 0.7) & (h1.power_h1_overall <= 0.9)]
    add(f"- H1 overall: binomial SE sqrt(p(1-p)/reps); largest {h1.mcse_h1_overall.max():.3f} (at p = 0.5), "
        f"{near.mcse_h1_overall.mean():.3f} on average for cells with power 0.70-0.90.")
    add(f"- Per-system power (average over the 5 systems): SD of the per-replicate share of systems meeting "
        f"the rule / sqrt(reps); largest {h1.mcse_per_system.max():.3f}.")
    both = h1.pivot_table(index=["n", "true_excess", "crops_per_finger", "sd_effect"], columns="model",
                          values="power_per_system")
    if {"independent", "correlated"} <= set(both.columns):
        diff = (both["independent"] - both["correlated"]).abs()
        add(f"- Per-system power, independent vs correlated model (same marginal model; Holm couples the "
            f"systems): largest absolute difference {diff.max():.3f}, mean {diff.mean():.3f}.")
    cor = h1[(h1.model == "correlated") & (h1.true_excess > 0)]
    if len(cor):
        add(f"- Realised between-system correlation of the per-subject Delta in the correlated model: "
            f"median {cor.corr_delta_between_systems.median():.2f} "
            f"(range {cor.corr_delta_between_systems.min():.2f}-{cor.corr_delta_between_systems.max():.2f}); "
            f"independent model: median {h1[(h1.model == 'independent') & (h1.true_excess > 0)].corr_delta_between_systems.median():.2f}.")
    add("")

    sens = df[(df.analysis == "H1") & (df.model == "correlated-strong")]
    if len(sens):
        add("### Sensitivity: stronger between-system dependence (sd_effect = 2)\n")
        add("H1 overall power. correlated-strong: rho = 0.8 on subject baseline and effect, and 0.5 on finger offsets.\n")
        add("| Phones | True excess | n | independent | correlated (0.5) | correlated-strong | "
            "realised corr. of Delta (strong) |")
        add("|---|---|---|---|---|---|---|")
        for crops in (18, 6):
            for ex in (0.15, 0.20):
                for n in (15, 20, 25, 30, 40):
                    st = sens[(sens.crops_per_finger == crops) & (sens.true_excess == ex) & (sens.n == n)]
                    sel = h1[(h1.crops_per_finger == crops) & (h1.true_excess == ex) & (h1.n == n) & (h1.sd_effect == 2.0)]
                    if not len(st):
                        continue
                    ind = sel[sel.model == "independent"].power_h1_overall
                    co = sel[sel.model == "correlated"].power_h1_overall
                    add(f"| {crops // 6} | {ex * 100:.0f} pp | {n} | {_fmt(ind.iloc[0] if len(ind) else np.nan)} | "
                        f"{_fmt(co.iloc[0] if len(co) else np.nan)} | {_fmt(st.power_h1_overall.iloc[0])} | "
                        f"{_fmt(st.corr_delta_between_systems.iloc[0])} |")
        add("")

    fade = df[df.analysis == "H2b"]
    if len(fade):
        add("### H2(b) fade: probability that 0.5 <= R <= 2 when the true R is 1 (sd_effect = 2)\n")
        add("Cell: P(supported) [10th-90th percentile of the estimated R]; fit failures count as not supported.\n")
        for h in sorted(fade.h_stain.unique()):
            add(f"**Stain half-life {h:g} days**\n")
            add("| Design | D1 excess | n = 15 | n = 20 | n = 30 | n = 40 |")
            add("|---|---|---|---|---|---|")
            for design in FADE_DESIGNS:
                for ex in sorted(fade.true_excess.unique(), reverse=True):
                    cells = []
                    for n in (15, 20, 30, 40):
                        s = fade[(fade.design == design) & (fade.h_stain == h) & (fade.true_excess == ex) & (fade.n == n)]
                        cells.append(f"{s.power_h2b.iloc[0]:.2f} [{_fmt(s.r_q10.iloc[0])}-{_fmt(s.r_q90.iloc[0])}]"
                                     if len(s) else "")
                    add(f"| {design} | {ex * 100:.0f} pp | " + " | ".join(cells) + " |")
            add("")

    h7 = df[df.analysis == "H7"]
    if len(h7):
        add("### H7 placebo: probability of showing equivalence within +/-5 pp when there is no thumb effect\n")
        add("power_h1_h7.h7_power unchanged (sd_finger 0.5). Thumb crops per hand at D1 = phones x 2 torch x 3 repeats.\n")
        add("| Thumb BPCER20 | Phones (thumb crops) | n = 10 | n = 15 | n = 20 | n = 25 | n = 30 | n = 40 |")
        add("|---|---|---|---|---|---|---|---|")
        for p0 in (0.02, 0.05):
            for crops in CROPS:
                cells = []
                for n in (10, 15, 20, 25, 30, 40):
                    s = h7[(h7.p0 == p0) & (h7.crops_per_finger == crops) & (h7.n == n)]
                    cells.append(_fmt(s.power_h7.iloc[0]) if len(s) else "")
                add(f"| {p0 * 100:.0f} % | {crops // 6} ({crops}) | " + " | ".join(cells) + " |")
        add("")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["grid", "extras", "report", "timecell", "validate", "selfcheck"])
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--fade-reps", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    if a.command in ("grid", "extras", "selfcheck"):
        t0 = time.perf_counter()
        k = selfcheck()
        print(f"selfcheck: wilcoxon_p == wilcoxon_greater on {k} cases ({time.perf_counter() - t0:.0f} s)", flush=True)
    if a.command == "grid":
        run_tasks(grid_tasks(a.reps, a.n_boot), a.out, a.workers)
    elif a.command == "extras":
        run_tasks(extra_tasks(a.reps, a.n_boot, a.fade_reps), a.out, a.workers)
    elif a.command == "report":
        print(report(a.out))
    elif a.command == "timecell":
        reps = 40
        cost = {}
        for model in ("independent", "correlated"):
            for n in (12, 20, 40):
                for crops in (18, 6):
                    t = h1_task(model, n, 0.15, crops, 2.0, reps, a.n_boot)
                    r = run_h1(t)
                    cost[(model, n, crops)] = r["seconds"] / reps
                    print(f"{model:12s} n={n:2d} crops={crops:2d}: {1000 * cost[(model, n, crops)]:.1f} ms per replicate "
                          f"(n_boot {a.n_boot})", flush=True)
        per_rep = np.mean(list(cost.values()))
        cells = len(grid_tasks(1, 1))
        total = per_rep * a.reps * cells
        print(f"mean {1000 * per_rep:.1f} ms per replicate; {cells} cells x {a.reps} reps = {total / 60:.0f} CPU-min, "
              f"about {total / 60 / a.workers:.0f} min on {a.workers} workers", flush=True)
    elif a.command == "validate":
        # power_h1_h7.h1_power's cells (seed 1, 1,000 reps, 2,000 resamples) through this script's independent model
        ref = pd.read_csv(ROOT / "docs" / "decisions" / "power_results.csv")
        for excess in (0.10, 0.15):
            r = run_h1(h1_task("independent", 40, excess, 18, 2.0, 1000, 2000, seed="1"))
            old = ref[(ref.analysis == "H1") & (ref.n == 40) & (ref.true_excess == excess) & (ref.sd_effect == 2.0)].iloc[0]
            print(f"excess {excess}: system 1 meets rule {r['power_system1']:.3f} (power_results.csv "
                  f"{old.power_one_system_without_10pp_rule:.3f}); with the 10 pp point condition "
                  f"{r['power_relevance_system1']:.3f} ({old.power_one_system:.3f}); {r['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
