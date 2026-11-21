"""Score StainStress images with PAD-D and PAD-E-siglip2 and report BPCER at APCER 5 % per stress level.

    uv run python scripts/score_stress.py [--systems PAD-D,PAD-E-siglip2]

Uses the attack scores already in <selfpilot>/scores/<system>/attack_scores.csv for the threshold, so the
1,440 COLFISPOOF attacks are not re-scored. PAD-D is refitted on the same D0 train crops with the same seed
as `mehndiprint score-padd`, so its scores are on the same scale. Level 0 = the original unstained crops.
D0 crops are PAD-D's training set, so the summary also reports the test-split sources only
(control-hand crops of D1-D7).
"""
import argparse
from pathlib import Path

import pandas as pd

from mehndiprint.pad import metrics
from mehndiprint.paths import SELFPILOT_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(SELFPILOT_DIR))
    ap.add_argument("--systems", default="PAD-D,PAD-E-siglip2")
    ap.add_argument("--stress-dir", default="stain/stress", help="relative to --root")
    ap.add_argument("--out-dir", default="stain/stress_scores", help="relative to --root")
    a = ap.parse_args()
    root = Path(a.root)
    stress = pd.read_csv(root / a.stress_dir / "stress_manifest.csv")
    # src_image_id there is the source PHOTO; the source crop is image_id without the _ssNN suffix
    stress["src_crop_id"] = stress["image_id"].str.replace(r"_ss\d+$", "", regex=True)
    crops = pd.read_csv(root / "crops_manifest.csv")
    crops = crops[crops.ok == 1].assign(label=1)
    src = crops[crops.image_id.isin(stress.src_crop_id)].copy()
    src["stress_level"] = 0
    src["src_crop_id"] = src["image_id"]
    split_of = dict(zip(crops.image_id, crops.split))
    table = pd.concat([src, stress], ignore_index=True).assign(label=1)
    table["src_split"] = table["src_crop_id"].map(split_of)
    out_dir = root / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for system in a.systems.split(","):
        if system == "PAD-D":
            from mehndiprint.pad import pad_d
            sc = pad_d.DinoPatchScorer(pad_d.DEFAULT_MODEL, seed=0).fit(pad_d.ImageTable(crops[crops.split == "train"]))
            scores = sc.score(pad_d.ImageTable(table))
        else:
            from mehndiprint.pad import pad_e
            from mehndiprint.pad.data import ImageTable
            scores = pad_e.SiglipZeroShot().score_paths(table["path"].tolist())
        t = table.assign(score=scores, system=system)
        t.to_csv(out_dir / f"{system}.csv", index=False)
        att = pd.read_csv(root / "scores" / system / "attack_scores.csv")
        thr = metrics.threshold_at_apcer(att["score"], 0.05)
        for subset, df in (("all", t), ("test_src", t[t.src_split == "test"])):
            for lvl, g in df.groupby("stress_level"):
                rows.append({"system": system, "subset": subset, "level_dE00": lvl, "n": len(g),
                             "mean_score": g.score.mean(), "bpcer_apcer5": metrics.bpcer(g.score, thr)})
        print(system, "done")
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "summary.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
