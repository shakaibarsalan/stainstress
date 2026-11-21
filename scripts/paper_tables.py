"""Write every number of the workshop paper (paper-ws/) from the score CSVs.

    uv run python scripts/paper_tables.py

Outputs paper-ws/tables/{real.tex, stress.tex, calib.tex, mitig.tex} and paper-ws/tables/numbers.json.
Bona fide crops: the four stainable fingers only (thumbs excluded everywhere). Treated = left hand.
Threshold of each system: APCER 5 % on the 1,440 COLFISPOOF validation attacks.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from mehndiprint.pad import metrics
from mehndiprint.paths import SELFPILOT_DIR

ROOT = Path(SELFPILOT_DIR)
PAPER = Path(__file__).resolve().parents[1] / "paper-ws" / "tables"
Z = 1.959964
SYS = {"PAD-D": "PAD-D (DINOv2 one-class)", "PAD-E-siglip2": "PAD-E-SigLIP (zero-shot)",
       "PAD-E-qwen": "PAD-E-Qwen (zero-shot)"}
DAYS = [0, 1, 3, 5, 7]


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return c - h, c + h


def newcombe(k1, n1, k2, n2):
    """95 % CI of p1 - p2 (Newcombe hybrid score, method 10)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return (d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def fingers(df):
    return df[df.finger != "thumb"]


def thr_of(att_csv):
    att = pd.read_csv(att_csv)
    if "partition" in att.columns:
        att = att[att.partition == "valid"]
    return metrics.threshold_at_apcer(att["score"], 0.05)


def real_rows(bf, thr, system, trained_on_d0):
    rows = []
    bf = fingers(bf[bf.get("stress_level", pd.Series(np.nan, index=bf.index)).isna()]) if "stress_level" in bf else fingers(bf)
    for day in DAYS:
        t = bf[(bf.day == day) & (bf.hand == "L")]
        c = bf[(bf.day == day) & (bf.hand == "R")]
        if t.empty or c.empty:
            continue
        kt, kc = int((t.score < thr).sum()), int((c.score < thr).sum())
        lo, hi = newcombe(kt, len(t), kc, len(c))
        sd = math.sqrt((t.score.var() + c.score.var()) / 2)
        rows.append({"system": system, "day": day, "k_t": kt, "n_t": len(t), "k_c": kc, "n_c": len(c),
                     "bpcer_t": kt / len(t), "bpcer_c": kc / len(c), "excess": kt / len(t) - kc / len(c),
                     "excess_lo": lo, "excess_hi": hi, "smd": (t.score.mean() - c.score.mean()) / sd if sd > 0 else np.nan,
                     "train_day": trained_on_d0 and day == 0})
    return rows


def stress_curve(csv, thr, system, variant):
    sc = pd.read_csv(csv)
    sc = fingers(sc[sc.src_split == "test"])
    out = []
    for lvl, g in sc.groupby("stress_level"):
        k = int((g.score < thr).sum())
        out.append({"system": system, "variant": variant, "level": int(lvl), "n": len(g), "k": k, "bpcer": k / len(g)})
    return out


def pct(x, nd=0):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{nd}f}"


def main():
    PAPER.mkdir(parents=True, exist_ok=True)
    num = {}
    thr = {s: thr_of(ROOT / "scores" / s / "attack_scores.csv") for s in SYS}

    # ---------------- real henna
    real = []
    for s in SYS:
        bf = pd.read_csv(ROOT / "scores" / s / "bonafide_scores.csv")
        d0 = ROOT / "scores" / s / "d0_baseline_check.csv"  # SigLIP D0 crops were scored separately
        if d0.exists() and not (bf.day == 0).any():
            bf = pd.concat([pd.read_csv(d0).assign(day=0), bf], ignore_index=True)
        real +=real_rows(bf, thr[s], s, s == "PAD-D")
    # PAD-A M0: per seed and arch, from the mitigation runs
    mit_dir = ROOT / "scores" / "PAD-A-mitigations"
    mit_real = []
    for arch in ["mobilenetv3_small_100", "resnet50"]:
        for mit in ["M0", "M1", "M2", "M3", "M4"]:
            for seed in range(3):
                d = mit_dir / f"PAD-A-{arch}-{mit}-s{seed}"
                if not (d / "bonafide_scores.csv").exists():
                    continue
                bf = pd.read_csv(d / "bonafide_scores.csv")
                t = thr_of(d / "attack_scores.csv")
                bf = bf[bf.split != "stress"] if "split" in bf else bf
                for r in real_rows(bf, t, f"PAD-A-{arch}", True):
                    r.update(mit=mit, seed=seed)
                    mit_real.append(r)
    real = pd.DataFrame(real)
    mit_real = pd.DataFrame(mit_real)
    real.to_csv(PAPER / "real.csv", index=False)
    mit_real.to_csv(PAPER / "real_padA_mitigations.csv", index=False)

    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"System & Day & Treated & Control & Excess BPCER (95\% CI) & SMD \\", r"\midrule"]
    for s in SYS:
        for i, (_, r) in enumerate(real[real.system == s].iterrows()):
            note = r"$^\dagger$" if r.train_day else ""
            lines.append(f"{SYS[s] if i == 0 else ''} & D{r.day}{note} & {r.k_t}/{r.n_t} & {r.k_c}/{r.n_c} & "
                         f"{pct(r.excess, 1)} [{pct(r.excess_lo, 1)}, {pct(r.excess_hi, 1)}] & {r.smd:+.2f} \\\\")
            num[f"real_{s}_D{r.day}"] = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else v) for k, v in r.items()}
        lines.append(r"\midrule")
    m0 = mit_real[mit_real.mit == "M0"].groupby(["system", "day"])[["bpcer_t", "bpcer_c", "excess"]].mean()
    for (s, day), r in m0.iterrows():
        num[f"real_{s}-M0_D{day}"] = r.to_dict()
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (PAPER / "real.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---------------- StainStress curves
    curves = []
    variants = {"orig": "stain/stress_scores", "nofurrow": "stain/stress_scores_nofurrow",
                "cal": "stain/stress_scores_cal", "cal_nofurrow": "stain/stress_scores_cal_nofurrow"}
    for v, d in variants.items():
        for s in SYS:
            p = ROOT / d / f"{s}.csv"
            if p.exists():
                curves += stress_curve(p, thr[s], s, v)
    curves = pd.DataFrame(curves)
    # level 0 rows exist only in orig for qwen; copy level-0 of the same variant (each run re-scores the sources)
    curves.to_csv(PAPER / "stress.csv", index=False)
    piv = curves.pivot_table(index=["variant", "system"], columns="level", values="bpcer")
    levels = sorted(curves.level.unique())
    lines = [r"\begin{tabular}{ll" + "r" * len(levels) + "}", r"\toprule",
             r"Stain & System & " + " & ".join(f"{l}" for l in levels) + r" \\", r"\midrule"]
    vname = {"orig": r"fitted $\mathbf{k}$, pooling", "nofurrow": r"fitted $\mathbf{k}$, no pooling",
             "cal": r"real-D1 $\mathbf{k}$, pooling", "cal_nofurrow": r"real-D1 $\mathbf{k}$, no pooling"}
    for v in variants:
        for s in SYS:
            if (v, s) in piv.index:
                lines.append(f"{vname[v]} & {s.replace('PAD-E-siglip2', 'PAD-E-SigLIP').replace('PAD-E-qwen', 'PAD-E-Qwen')} & "
                             + " & ".join(pct(piv.loc[(v, s)].get(l, np.nan)) for l in levels) + r" \\")
        if lines[-1] != r"\midrule":
            lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (PAPER / "stress.tex").write_text("\n".join(lines), encoding="utf-8")
    num["stress"] = {f"{v}|{s}|{l}": float(b) for (v, s), row in piv.iterrows() for l, b in row.items() if not math.isnan(b)}
    num["stress_n"] = int(curves.n.max())
    (PAPER / "stress_n.tex").write_text(r"\newcommand{\stressN}{" + str(num["stress_n"]) + "}", encoding="utf-8")

    # ---------------- calibration (from calibrate_stain.py outputs)
    cal_dir = ROOT / "stain" / "calibration"
    day_tab = pd.read_csv(cal_dir / "real_dose_by_day.csv", index_col=0)
    num["real_crop_dose"] = day_tab.to_dict(orient="index")
    for tag in ["", "nofurrow", "cal", "cal_nofurrow"]:
        p = (cal_dir / tag if tag else cal_dir) / "synthetic_shift_by_level.csv"
        if p.exists():
            num[f"synth_shift_{tag or 'orig'}"] = pd.read_csv(p, index_col=0).to_dict(orient="index")

    lines = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Stain & $\Delta L^*$ & $\Delta a^*$ & $\Delta b^*$ & pad IQR of $b^*$ \\", r"\midrule"]
    r1 = day_tab.loc[1]
    lines.append(f"real henna, D1 (\dEoo{{}} {r1.de00_did:.1f}) & {r1.dL:+.1f} & {r1.da:+.1f} & {r1.db:+.1f} & {r1.b_iqr:.1f} \\\\")
    lines.append(r"\midrule")
    for tag in ["", "nofurrow", "cal", "cal_nofurrow"]:
        key = f"synth_shift_{tag or 'orig'}"
        if key in num:
            t = pd.DataFrame(num[key]).T
            lv = t.index.astype(float).values
            vals = {c: float(np.interp(float(r1.de00_did), lv, t[c].astype(float).values)) for c in ["dL", "da", "db", "b_iqr"]}
            lines.append(f"{vname[tag or 'orig']} (same \dEoo{{}}) & {vals['dL']:+.1f} & {vals['da']:+.1f} & {vals['db']:+.1f} & {vals['b_iqr']:.1f} \\\\")
            num[f"appear_{tag or 'orig'}"] = vals
    lines.append(r"\midrule")
    b0 = pd.read_csv(cal_dir / "real_treated_did.csv").query("day == 1").b_iqr_d0.median()
    lines.append(f"real D0 crops, treated fingers (unstained) & 0 & 0 & 0 & {b0:.1f} \\\\")
    num["b_iqr_d0"] = float(b0)
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "appear.tex").write_text("\n".join(lines), encoding="utf-8")

    # predicted vs real excess at the real D1 crop dose, per variant
    dose1 = float(day_tab.loc[1, "de00_did"])
    rows = []
    for (v, s), row in piv.iterrows():
        lv = np.array(sorted(row.dropna().index), float)
        b = row.dropna().reindex(lv).values
        pred = float(np.interp(dose1, lv, b) - b[0]) if lv[0] == 0 else float("nan")
        # paired bootstrap over source crops (2,000 resamples) for the predicted excess
        sc = pd.read_csv(ROOT / variants[v] / f"{s}.csv")
        sc = fingers(sc[sc.src_split == "test"])
        wide = sc.pivot_table(index="src_crop_id", columns="stress_level", values="score")
        rej = (wide < thr[s]).astype(float)
        cols = np.array(sorted(rej.columns), float)
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(2000):
            m = rej.iloc[rng.integers(0, len(rej), len(rej))].mean().reindex(cols).values
            boots.append(np.interp(dose1, cols, m) - m[0])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rr = real[(real.system == s) & (real.day == 1)].iloc[0]
        rows.append({"variant": v, "system": s, "dose": dose1, "pred_excess": pred, "pred_lo": float(lo), "pred_hi": float(hi),
                     "real_excess": float(rr.excess), "real_lo": float(rr.excess_lo), "real_hi": float(rr.excess_hi)})
    calib = pd.DataFrame(rows)
    calib.to_csv(PAPER / "calib.csv", index=False)
    num["calib"] = calib.to_dict(orient="records")
    lines = [r"\begin{tabular}{llrr}", r"\toprule", r"Stain & System & Predicted excess (95\% CI) & Real excess (95\% CI) \\", r"\midrule"]
    for v in variants:
        for _, r in calib[calib.variant == v].iterrows():
            lines.append(f"{vname[v]} & {r.system.replace('PAD-E-siglip2', 'PAD-E-SigLIP').replace('PAD-E-qwen', 'PAD-E-Qwen')} & {pct(r.pred_excess, 1)} [{pct(r.pred_lo, 1)}, {pct(r.pred_hi, 1)}] & "
                         f"{pct(r.real_excess, 1)} [{pct(r.real_lo, 1)}, {pct(r.real_hi, 1)}] \\\\")
        if lines[-1] != r"\midrule":
            lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (PAPER / "calib.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---------------- mitigations
    summ = pd.read_csv(mit_dir / "padA_summary.csv")
    # StainStress BPCER recomputed on the same 96 test-only finger sources as Table 2 (the Kaggle summary
    # used all 200 sources, including PAD-A's D0 training crops and thumbs)
    crops_all = pd.read_csv(ROOT / "crops_manifest.csv")
    split_of = dict(zip(crops_all.image_id, crops_all.split))
    srows = []
    for d in sorted(mit_dir.glob("PAD-A-*-M*-s*")):
        arch, mit, seed = d.name[len("PAD-A-"):].rsplit("-", 2)
        bf = pd.read_csv(d / "bonafide_scores.csv")
        t = thr_of(d / "attack_scores.csv")
        st = bf[bf.stress_level.notna()].copy()
        st = st[(st.src_crop_id.map(split_of) == "test") & (st.finger != "thumb")]
        for lvl in (8, 12, 16):
            g_ = st[st.stress_level == lvl]
            srows.append({"arch": arch, "mit": mit, "seed": seed, "level": lvl, "n": len(g_),
                          "bpcer": float((g_.score < t).mean())})
    srows = pd.DataFrame(srows)
    num["padA_stress_n"] = int(srows.n.max())
    sp = srows.pivot_table(index=["arch", "mit"], columns="level", values="bpcer", aggfunc="mean")
    g = summ.groupby(["arch", "mit"])[["apcer_test"]].mean()
    for lvl in (8, 12, 16):
        g[f"bpcer_stress{lvl}"] = sp[lvl]
    d1 = mit_real[mit_real.day == 1].groupby(["system", "mit"])[["bpcer_t", "bpcer_c", "excess"]].mean()
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r" & & & \multicolumn{3}{c}{StainStress BPCER} & \multicolumn{2}{c}{Real D1 BPCER} \\",
             r"Backbone & Mitigation & APCER & 8 & 12 & 16 & treated & control \\", r"\midrule"]
    mname = {"M0": "M0 none", "M1": "M1 stain augmentation", "M2": "M2 stain removal", "M3": "M3 = M1 + M2", "M4": "M4 grayscale"}
    aname = {"mobilenetv3_small_100": "MobileNetV3-S", "resnet50": "ResNet-50"}
    for arch in aname:
        for mit in mname:
            r = g.loc[(arch, mit)]
            rr = d1.loc[(f"PAD-A-{arch}", mit)]
            lines.append(f"{aname[arch] if mit == 'M0' else ''} & {mname[mit]} & {pct(r.apcer_test, 1)} & {pct(r.bpcer_stress8, 1)} & "
                         f"{pct(r.bpcer_stress12, 1)} & {pct(r.bpcer_stress16, 1)} & {pct(rr.bpcer_t, 1)} & {pct(rr.bpcer_c, 1)} \\\\")
            num[f"mit_{arch}_{mit}"] = {**{k: float(v) for k, v in r.items()}, **{"d1_" + k: float(v) for k, v in rr.items()}}
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (PAPER / "mitig.tex").write_text("\n".join(lines), encoding="utf-8")

    json.dump(num, open(PAPER / "numbers.json", "w"), indent=1, default=float)
    print((PAPER / "real.tex").read_text())
    print((PAPER / "stress.tex").read_text())
    print((PAPER / "calib.tex").read_text())
    print((PAPER / "mitig.tex").read_text())


if __name__ == "__main__":
    main()
