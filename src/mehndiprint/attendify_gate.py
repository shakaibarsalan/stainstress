"""Replica of Attendify's deployed client-side fingerprint capture coach.

Source: attendify/apps/web/src/components/fingerprint/FingerprintCaptureModal.tsx
(the researcher's own product; conflict of interest disclosed). In production the
coach runs on video frames while the fingertip covers the rear camera with the torch
on; it only auto-captures in state "good". Here it runs on the 'lens' stills, so
it is a close proxy rather than the exact frame stream.

  guide box (fractions of the frame) -> 80 x 96 downsample ->
  redness = mean R / (avg(mean G, mean B) + 1), luma = 0.299 R + 0.587 G + 0.114 B,
  sharp = variance of the 4-neighbour Laplacian of luma, detail = std of luma
  state order: no_finger > dark > bright > blurry > low_detail > good

Henna (lawsone) absorbs blue-green, so it raises redness but lowers luma: it can push
a stained fingertip either way. Both are logged.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

GUIDE = (0.14, 0.12, 0.72, 0.76)   # GX, GY, GW, GH
SAMPLE_W, SAMPLE_H = 80, 96
Q = {"no_finger_luma": 45, "dark_luma": 70, "bright_luma": 250, "sharp_min": 55, "detail_min": 14,
     "redness_min": 1.12}
LENS_FINGERS = ("index", "middle", "ring", "little")  # repeat 1..4 of a 'lens' block


def coach(img_bgr: np.ndarray, guide=GUIDE) -> dict:
    h, w = img_bgr.shape[:2]
    gx, gy, gw, gh = guide
    box = img_bgr[int(gy * h):int((gy + gh) * h), int(gx * w):int((gx + gw) * w)]
    s = cv2.resize(box, (SAMPLE_W, SAMPLE_H), interpolation=cv2.INTER_AREA).astype(np.float64)
    b, g, r = s[..., 0], s[..., 1], s[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mean_luma = float(lum.mean())
    redness = float(r.mean() / ((g.mean() + b.mean()) / 2 + 1))
    detail = float(np.sqrt(max(0.0, (lum ** 2).mean() - mean_luma ** 2)))
    c = lum[1:-1, 1:-1]
    lap = 4 * c - lum[1:-1, :-2] - lum[1:-1, 2:] - lum[:-2, 1:-1] - lum[2:, 1:-1]
    sharp = float(max(0.0, (lap ** 2).mean() - lap.mean() ** 2))

    finger = redness >= Q["redness_min"] and mean_luma >= Q["no_finger_luma"]
    if not finger:
        state = "no_finger"
    elif mean_luma < Q["dark_luma"]:
        state = "dark"
    elif mean_luma > Q["bright_luma"]:
        state = "bright"
    elif sharp < Q["sharp_min"]:
        state = "blurry"
    elif detail < Q["detail_min"]:
        state = "low_detail"
    else:
        state = "good"
    return {"redness": redness, "luma": mean_luma, "sharp": sharp, "detail": detail,
            "state": state, "passed": int(state == "good")}


def gate_session(manifest: Path, treated_hand: str = "L") -> pd.DataFrame:
    from mehndiprint.pilot import _read_manifest

    m = _read_manifest(manifest)
    m = m[m.shot == "lens"]
    rows = []
    for r in m.itertuples():
        if r.repeat > len(LENS_FINGERS):
            continue  # extra photos in a lens block cannot be mapped to a finger
        finger = LENS_FINGERS[r.repeat - 1]
        res = coach(cv2.imread(r.path, cv2.IMREAD_COLOR))
        rows.append({"image_id": r.image_id, "subject": r.subject, "day": r.day, "phone": r.phone,
                     "hand": r.hand, "finger": finger, "treated": int(r.hand == treated_hand), **res})
    return pd.DataFrame(rows)


def summarize(gate: pd.DataFrame) -> pd.DataFrame:
    g = gate.assign(arm=np.where(gate.treated == 1, "treated", "control"))
    return (g.groupby(["day", "arm"])
            .agg(n=("passed", "size"), pass_rate=("passed", "mean"), redness=("redness", "mean"),
                 luma=("luma", "mean"))
            .reset_index())
