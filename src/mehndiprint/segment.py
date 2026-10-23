"""Fingertip crops in the COLFISPOOF domain.

COLFISPOOF attack images are upright, tightly cropped distal phalanges on a black
background (median 252 x 378 px). Bona fide crops are produced the same way so a
PAD model cannot separate the two classes by framing alone:

  hand landmarks -> rotate so DIP->TIP points up -> row-wise finger segmentation
  inside a corridor around the finger axis -> crop tip..DIP -> black background
  -> resize to width 252

`roi_200x100` reimplements the fixed centre-of-mass ROI from the COLFISPOOF
utils (Kolberg et al., WACV 2023), which excludes all background.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

COLFISPOOF_WIDTH = 252
ROI_H, ROI_W = 200, 100


@dataclass
class FingerCrop:
    finger: str
    ok: bool
    crop: np.ndarray | None = None      # BGR, black background
    mask: np.ndarray | None = None      # bool, same size as crop
    qc: dict = field(default_factory=dict)


def rotate_upright(img: np.ndarray, tip: np.ndarray, dip: np.ndarray,
                   above: float = 0.9, below: float = 0.9, half_width: float = 0.95):
    """Affine-warp a window so the finger axis is vertical with the tip up.
    Window: from `above`*L above the tip to `below`*L below the DIP, +/- half_width*L."""
    v = tip - dip
    L = float(np.linalg.norm(v))
    theta = np.degrees(np.arctan2(v[0], -v[1]))
    W = int(round(2 * half_width * L))
    H = int(round((above + 1 + below) * L))
    centre = (dip + tip) / 2
    M = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), theta, 1.0)
    # after rotation the axis midpoint stays at `centre`; move it to the window position
    mid_y = above * L + 0.5 * L
    M[0, 2] += W / 2 - centre[0]
    M[1, 2] += mid_y - centre[1]
    out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    tip_y, dip_y = above * L, above * L + L
    return out, L, tip_y, dip_y, M


def _segment_distance(px: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from points px (N, 2) to segment a-b."""
    ab = b - a
    t = np.clip(((px - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
    return np.linalg.norm(px - (a + t[:, None] * ab), axis=1)


def own_territory(shape, M: np.ndarray, own: tuple, neighbours: list[tuple], L: float) -> np.ndarray:
    """Pixels of the window closer to this finger's axis than to any neighbouring finger's axis.
    Splits fingers that touch, where no background gap exists between them."""
    h, w = shape[:2]
    ys, xs = np.mgrid[:h, :w]
    px = np.c_[xs.ravel(), ys.ravel()].astype(np.float64)

    def axis(tip, dip):
        tip, dip = np.asarray(tip, float), np.asarray(dip, float)
        v = (tip - dip) / max(np.linalg.norm(tip - dip), 1e-9)
        pts = np.array([dip - 1.5 * L * v, tip + 0.3 * L * v])  # down the middle phalanx, past the tip
        return cv2.transform(pts[None], M)[0]

    a, b = axis(*own)
    d_own = _segment_distance(px, a, b)
    keep = np.ones(len(px), bool)
    for tip, dip in neighbours:
        na, nb = axis(tip, dip)
        keep &= d_own <= _segment_distance(px, na, nb)
    return keep.reshape(h, w)


def foreground_mask(win_bgr: np.ndarray) -> np.ndarray:
    """Skin (stained or not) vs the black cloth background: Otsu on CIELAB L*."""
    lab = cv2.cvtColor(win_bgr, cv2.COLOR_BGR2LAB)
    L = cv2.GaussianBlur(lab[..., 0], (5, 5), 0)
    t, _ = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (L > max(t, 35)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m.astype(bool)


def isolate_finger(mask: np.ndarray, axis_x: int, corridor: int) -> np.ndarray:
    """Per row, keep only the contiguous foreground run that covers (or is nearest to)
    the finger axis, within the corridor. Splits neighbouring fingers at any gap."""
    h, w = mask.shape
    out = np.zeros_like(mask)
    lo, hi = max(0, axis_x - corridor), min(w, axis_x + corridor)
    for y in range(h):
        row = mask[y, lo:hi]
        if not row.any():
            continue
        xs = np.flatnonzero(row)
        breaks = np.flatnonzero(np.diff(xs) > 1)
        starts = np.r_[xs[0], xs[breaks + 1]]
        ends = np.r_[xs[breaks], xs[-1]]
        c = axis_x - lo
        dist = np.where((starts <= c) & (ends >= c), 0, np.minimum(abs(starts - c), abs(ends - c)))
        j = int(np.argmin(dist))
        if dist[j] <= corridor // 3:
            out[y, lo + starts[j]:lo + ends[j] + 1] = True
    return out


def crop_fingertip(img_bgr: np.ndarray, tip: np.ndarray, dip: np.ndarray, finger: str = "",
                   out_width: int = COLFISPOOF_WIDTH, below_dip: float = 0.12,
                   neighbours: list[tuple] | None = None) -> FingerCrop:
    """`neighbours`: (tip, dip) of the other fingers in the same photo, used to split touching fingers."""
    win, L, tip_y, dip_y, M = rotate_upright(img_bgr, np.asarray(tip, float), np.asarray(dip, float))
    if L < 40:
        return FingerCrop(finger, False, qc={"reason": "finger_too_small", "L_px": L})
    fg = foreground_mask(win)
    if neighbours:
        fg &= own_territory(win.shape, M, (tip, dip), neighbours, L)
    finger_mask = isolate_finger(fg, win.shape[1] // 2, int(0.6 * L))
    bottom = int(min(win.shape[0], dip_y + below_dip * L))
    finger_mask[bottom:] = False
    rows = np.flatnonzero(finger_mask.any(1))
    cols = np.flatnonzero(finger_mask.any(0))
    if len(rows) < 0.6 * L or len(cols) < 0.3 * L:
        return FingerCrop(finger, False, qc={"reason": "segmentation_failed", "L_px": L})
    # keep only the component connected to the pad centre
    n, lab = cv2.connectedComponents(finger_mask.astype(np.uint8))
    py, px = int((tip_y + dip_y) / 2), win.shape[1] // 2
    target = lab[py, px] if lab[py, px] else (np.bincount(lab.ravel())[1:].argmax() + 1 if n > 1 else 0)
    finger_mask = lab == target
    rows = np.flatnonzero(finger_mask.any(1))
    cols = np.flatnonzero(finger_mask.any(0))
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    crop = win[y0:y1, x0:x1].copy()
    m = finger_mask[y0:y1, x0:x1]
    crop[~m] = 0
    scale = out_width / crop.shape[1]
    crop = cv2.resize(crop, (out_width, max(1, int(round(crop.shape[0] * scale)))), interpolation=cv2.INTER_AREA)
    m = cv2.resize(m.astype(np.uint8), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    roi = roi_200x100(crop)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    qc = {
        "L_px": round(L, 1), "native_width_px": int(x1 - x0), "aspect_hw": round(crop.shape[0] / crop.shape[1], 3),
        "fill": round(float(m.mean()), 3), "blur_lapvar": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
        "roi_black_frac": round(float((gray < 5).mean()), 3), "scale": round(scale, 3),
    }
    ok = 1.0 <= qc["aspect_hw"] <= 2.4 and qc["fill"] > 0.55 and qc["roi_black_frac"] < 0.05
    if not ok:
        qc["reason"] = "qc_failed"
    return FingerCrop(finger, ok, crop, m, qc)


def roi_200x100(img_bgr: np.ndarray) -> np.ndarray:
    """Fixed 200x100 ROI centred on the centre of mass of the non-black mask."""
    img = img_bgr
    if img.shape[1] > img.shape[0]:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if img.shape[0] < ROI_H or img.shape[1] < ROI_W:  # pad tiny crops
        py, px = max(0, ROI_H - img.shape[0]), max(0, ROI_W - img.shape[1])
        img = cv2.copyMakeBorder(img, py // 2, py - py // 2, px // 2, px - px // 2, cv2.BORDER_CONSTANT, value=0)
    mask = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > 1
    ys, xs = np.nonzero(mask)
    cy, cx = (int(round(ys.mean())), int(round(xs.mean()))) if len(ys) else (img.shape[0] // 2, img.shape[1] // 2)
    cy = int(np.clip(cy, ROI_H // 2, img.shape[0] - ROI_H // 2))
    cx = int(np.clip(cx, ROI_W // 2, img.shape[1] - ROI_W // 2))
    return img[cy - ROI_H // 2:cy + ROI_H // 2, cx - ROI_W // 2:cx + ROI_W // 2]


def crops_from_photo(img_bgr: np.ndarray, hand, shot: str) -> list[FingerCrop]:
    fingers = ("index", "middle", "ring", "little") if shot == "slap4" else ("thumb",)
    all_fingers = ("thumb", "index", "middle", "ring", "little")
    out = []
    for f in fingers:
        tip, dip = hand.tip_dip(f)
        others = [hand.tip_dip(o) for o in all_fingers if o != f]
        out.append(crop_fingertip(img_bgr, tip, dip, finger=f, neighbours=others))
    return out
