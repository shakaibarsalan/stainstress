"""Stage G0 go / no-go for the investigator self-pilot (one subject, internal only).

Pre-specified rules (research plan, 2026-10-22). At day 1, per PAD system:
  shift_sd  = (mean control score - mean treated score) / SD(control scores)
  d_bpcer   = BPCER20(treated) - BPCER20(control)  (threshold at APCER 5 % on COLFISPOOF valid)
GO if all of
  (1) effect : >= 2 systems with shift_sd >= 1.0, or d_bpcer >= 10 pp,
               or BPCER20 ratio >= 3 when control BPCER20 > 5 %
  (2) dose   : median Delta-E00 >= 5 at D1 and >= 2 at D7
  (3) room   : control BPCER20 < 30 % for >= 2 systems
  (4) pipeline: >= 95 % of stained crops segment
Otherwise, in this order:
REDO_STAIN: median Delta-E00 at D1 < 5 (the stain did not take).
NO-GO: no system reaches shift_sd >= 0.3 or d_bpcer >= 3 pp.
INTERMEDIATE: every other case, e.g. a weak effect, or a strong effect with a failed dose,
  room or pipeline check. Before D7 photos exist the D7 dose is 0, so a report run after D1
  alone can never say GO; rerun `g0 --day 1` after D7 for the decision.
"""

import numpy as np
import pandas as pd

from mehndiprint.pad.metrics import bpcer, threshold_at_apcer
from mehndiprint.schema import STAINABLE_FINGERS


def system_effects(bona: pd.DataFrame, attacks: pd.DataFrame, day: int = 1, apcer: float = 0.05) -> pd.DataFrame:
    rows = []
    for system, b in bona.groupby("system"):
        thr = threshold_at_apcer(attacks.loc[attacks.system == system, "score"], apcer)
        d = b[(b.day == day) & b.finger.isin(STAINABLE_FINGERS)]
        t, c = d[d.treated == 1]["score"], d[d.treated == 0]["score"]
        if len(t) == 0 or len(c) < 2:
            continue
        sd = float(c.std(ddof=1)) or np.nan
        bt, bc = bpcer(t, thr), bpcer(c, thr)
        rows.append({
            "system": system, "day": day, "threshold": thr, "n_treated": len(t), "n_control": len(c),
            "mean_treated": float(t.mean()), "mean_control": float(c.mean()),
            "shift_sd": float((c.mean() - t.mean()) / sd) if sd == sd else np.nan,
            "bpcer20_treated": bt, "bpcer20_control": bc, "d_bpcer": bt - bc,
            "ratio": bt / bc if bc > 0 else np.inf if bt > 0 else 1.0,
        })
    return pd.DataFrame(rows)


def decide(effects: pd.DataFrame, de00_d1: float, de00_d7: float, seg_success_stained: float) -> dict:
    e = effects
    strong = (e.shift_sd >= 1.0) | (e.d_bpcer >= 0.10) | ((e.bpcer20_control > 0.05) & (e.ratio >= 3))
    weak = (e.shift_sd >= 0.3) | (e.d_bpcer >= 0.03)
    checks = {
        "effect": int(strong.sum()) >= 2,
        "dose": de00_d1 >= 5 and de00_d7 >= 2,
        "room": int((e.bpcer20_control < 0.30).sum()) >= 2,
        "pipeline": seg_success_stained >= 0.95,
    }
    if all(checks.values()):
        verdict = "GO"
    elif de00_d1 < 5:
        verdict = "REDO_STAIN"  # the stain itself failed: repeat with a 4 h dwell before deciding
    elif not weak.any():
        verdict = "NO-GO"
    else:
        verdict = "INTERMEDIATE"
    return {"verdict": verdict, "checks": checks, "n_strong": int(strong.sum()), "n_weak": int(weak.sum()),
            "de00_d1": de00_d1, "de00_d7": de00_d7, "seg_success_stained": seg_success_stained}


def report_markdown(effects: pd.DataFrame, decision: dict) -> str:
    lines = [f"# Stage G0 decision: **{decision['verdict']}**", ""]
    for k, v in decision["checks"].items():
        lines.append(f"- {k}: {'PASS' if v else 'FAIL'}")
    lines += ["", f"Delta-E00 D1 = {decision['de00_d1']:.1f}, D7 = {decision['de00_d7']:.1f}; "
              f"stained-crop segmentation success = {decision['seg_success_stained']:.0%}", "",
              effects.round(3).to_markdown(index=False)]
    return "\n".join(lines)
