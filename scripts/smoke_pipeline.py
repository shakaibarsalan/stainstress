"""End-to-end smoke test of the PAD chain on SYNTHETIC fingers (no real biometrics).

Builds a fake self-pilot root with drawn fingertips (day 0 unstained; day 1 with an
orange-brown cap on the left hand), then runs PAD-A (1 short epoch on a COLFISPOOF
subset), PAD-D, SigLIP2 zero-shot and the G0 report. Only checks that every stage
runs and writes the expected tables; the numbers mean nothing.

    uv run python scripts/smoke_pipeline.py [--root mp_smoke] [--skip-siglip]
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mehndiprint import cli
from mehndiprint.segment import crop_fingertip

SKIN = (120, 150, 200)
HENNA = (40, 80, 160)


def synthetic_crop(rng, stained: bool) -> np.ndarray:
    img = np.zeros((900, 700, 3), np.uint8)
    tip, dip = np.array([350.0, 220.0]), np.array([350.0, 470.0])
    skin = tuple(int(c + rng.integers(-15, 15)) for c in SKIN)
    cv2.line(img, (350, 900), (350, 190), skin, 210)
    cv2.circle(img, (350, 190), 105, skin, -1)
    if stained:
        cv2.line(img, (350, 420), (350, 190), HENNA, 210)
        cv2.circle(img, (350, 190), 105, HENNA, -1)
    # ridge-like texture
    yy, xx = np.mgrid[:900, :700]
    ridges = (8 * np.sin((xx + 0.3 * yy) / 3.0 + rng.uniform(0, 6))).astype(np.int16)
    img = np.clip(img.astype(np.int16) + ridges[..., None] * (img > 0), 0, 255).astype(np.uint8)
    c = crop_fingertip(img, tip, dip)
    assert c.ok, c.qc
    return c.crop


def build_root(root: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    (root / "crops").mkdir(parents=True, exist_ok=True)
    for day in (0, 1, 7):
        for hand in ("L", "R"):
            for finger in ("index", "middle", "ring", "little"):
                for rep in range(3):
                    treated = int(hand == "L")
                    img = synthetic_crop(rng, stained=bool(treated and day > 0))
                    cid = f"SP01_D{day}_P1_{hand}_slap4_off_r{rep}_{finger}"
                    path = root / "crops" / f"{cid}.png"
                    cv2.imwrite(str(path), img)
                    rows.append({"image_id": cid, "src_image_id": cid, "subject": "SP01", "session": f"D{day}",
                                 "day": day, "hand": hand, "finger": finger, "treated": treated, "phone": "P1",
                                 "torch": "off", "repeat": rep, "ok": 1, "fail_reason": "", "path": str(path),
                                 "split": "train" if day == 0 else "test"})
    pd.DataFrame(rows).to_csv(root / "crops_manifest.csv", index=False)
    pairs = [{"src_image_id": f"c{d}", "day": d, "phone": "P1", "finger": f, "de00": de, "row_id": f"c{d}_{f}"}
             for d, de in ((0, 1.0), (1, 14.0), (7, 6.0)) for f in ("index", "middle", "ring", "little")]
    pd.DataFrame(pairs).to_csv(root / "colorimetry_pairs.csv", index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="mp_smoke")
    p.add_argument("--skip-siglip", action="store_true")
    a = p.parse_args()
    root = Path(a.root)
    build_root(root)
    print("== PAD-A (1 epoch, 150 attacks per split)", flush=True)
    cli.main(["train-pada", "--bonafide", str(root / "crops_manifest.csv"), "--out", str(root / "scores" / "PAD-A"),
              "--epochs", "1", "--limit-attacks", "150", "--batch-size", "32"])
    # keep the smoke run short: score PAD-D / SigLIP on a valid-attack subset
    import mehndiprint.pad.data as data
    full = data.load_colfispoof

    def subset(*args, **kw):
        df = full(*args, **kw)
        return df.groupby("split", group_keys=False).apply(lambda g: g.sample(min(len(g), 150), random_state=0))

    cli_mod = sys.modules["mehndiprint.cli"]
    data.load_colfispoof = subset
    print("== PAD-D", flush=True)
    cli_mod.main(["score-padd", "--root", str(root)])
    if not a.skip_siglip:
        print("== PAD-E SigLIP2", flush=True)
        cli_mod.main(["score-siglip", "--root", str(root)])
    print("== G0", flush=True)
    cli_mod.main(["g0", "--root", str(root)])


if __name__ == "__main__":
    main()
