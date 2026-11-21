"""Figure 1 of paper-ws: excess BPCER vs crop-space dE00, synthetic variants (lines) and real henna (points).

    uv run --with matplotlib python scripts/paper_figure.py
Reads paper-ws/tables/{stress.csv, real.csv} and selfpilot/stain/calibration/real_dose_by_day.csv.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mehndiprint.paths import SELFPILOT_DIR

T = Path(__file__).resolve().parents[1] / "paper-ws" / "tables"
FIG = T.parent / "figs"
STYLE = {"orig": ("fitted k, pooling", "#c0392b", "-"), "nofurrow": ("fitted k, no pooling", "#c0392b", "--"),
         "cal": ("real-D1 k, pooling", "#2c7fb8", "-"), "cal_nofurrow": ("real-D1 k, no pooling", "#2c7fb8", "--")}
SYSTEMS = [("PAD-D", "PAD-D (one-class)"), ("PAD-E-qwen", "PAD-E-Qwen"), ("PAD-E-siglip2", "PAD-E-SigLIP")]


def main():
    FIG.mkdir(exist_ok=True)
    st = pd.read_csv(T / "stress.csv")
    real = pd.read_csv(T / "real.csv")
    dose = pd.read_csv(Path(SELFPILOT_DIR) / "stain/calibration/real_dose_by_day.csv", index_col=0)["de00_did"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
    for ax, (s, title) in zip(axes, SYSTEMS):
        for v, (lab, col, ls) in STYLE.items():
            g = st[(st.system == s) & (st.variant == v)].sort_values("level")
            if g.empty or 0 not in set(g.level):
                continue
            base = g[g.level == 0].bpcer.iloc[0]
            ax.plot(g.level, 100 * (g.bpcer - base), ls, color=col, lw=1.6, label=lab, marker="o", ms=3)
        r = real[(real.system == s) & (real.day > 0) & (real.day != 5)]
        x = [dose[d] for d in r.day]
        ax.errorbar(x, 100 * r.excess, yerr=[100 * (r.excess - r.excess_lo), 100 * (r.excess_hi - r.excess)],
                    fmt="s", color="k", ms=5, capsize=2, lw=1, label="real henna (D1, D3, D7)")
        for xi, yi, d in zip(x, 100 * r.excess, r.day):
            ax.annotate(f"D{d}", (xi, yi), textcoords="offset points", xytext=(5, 3), fontsize=7)
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r"crop-space $\Delta E_{00}$", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("excess BPCER (pp)", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "dose_response.pdf")
    fig.savefig(FIG / "dose_response.png", dpi=150)
    print(FIG / "dose_response.pdf")


if __name__ == "__main__":
    main()
