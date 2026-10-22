"""Card detection, colour correction and fingertip CIELAB / ITA / Delta-E00.

Pipeline for one colorimetry photo:
  1. detect the 4 ArUco markers -> homography image -> card millimetres
  2. sample the 20 patches, fit a correction in linear RGB
  3. find hands (MediaPipe), take a disc on each distal finger pad,
     drop card-background, shadow and specular pixels, take the median CIELAB
  4. Delta-E00 between each finger and its mirror finger on the other hand
"""

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

from mehndiprint.colorimetry import card

ITA_EPS = 1e-6
SATURATED = 0.985  # sRGB value above which a patch channel is treated as clipped


# ---------------------------------------------------------------- colour maths

def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def ita_degrees(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Individual Typology Angle, arctan((L* - 50) / b*) in degrees."""
    return np.degrees(np.arctan2(np.asarray(L) - 50.0, np.maximum(np.asarray(b), ITA_EPS)))


def delta_e00(lab1, lab2) -> np.ndarray:
    return deltaE_ciede2000(np.asarray(lab1, float), np.asarray(lab2, float))


def srgb01_to_lab(rgb01: np.ndarray) -> np.ndarray:
    return rgb2lab(np.clip(rgb01, 0, 1))


# ---------------------------------------------------------------- card geometry

@dataclass
class CardFit:
    H: np.ndarray            # image px -> card mm
    n_markers: int
    px_per_mm: float         # at the card plane
    reproj_err_mm: float

    def to_mm(self, pts_px: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_px, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)


def detect_card(img_bgr: np.ndarray, max_side: int = 2400) -> CardFit | None:
    h, w = img_bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    gray = cv2.cvtColor(cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(card.MARKER_DICT),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return None
    src, dst, sides = [], [], []
    for c, i in zip(corners, ids.ravel()):
        if int(i) not in card.MARKERS:
            continue
        c = c.reshape(4, 2) / s
        src.append(c)
        dst.append(card.marker_corners_mm(int(i)))
        sides.append(np.mean(np.linalg.norm(np.roll(c, -1, 0) - c, axis=1)))
    if len(src) < 2:  # 8 points minimum for a stable homography
        return None
    src, dst = np.concatenate(src), np.concatenate(dst)
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        return None
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = float(np.mean(np.linalg.norm(proj - dst, axis=1)))
    return CardFit(H, len(sides), float(np.mean(sides) / card.MARKER_SIZE), err)


def warp_card(img_bgr: np.ndarray, fit: CardFit, px_per_mm: float = 8.0) -> np.ndarray:
    S = np.diag([px_per_mm, px_per_mm, 1.0])
    size = (int(round(card.PAGE_W * px_per_mm)), int(round(card.PAGE_H * px_per_mm)))
    return cv2.warpPerspective(img_bgr, S @ fit.H, size, flags=cv2.INTER_AREA)


def sample_patches(warped_bgr: np.ndarray, px_per_mm: float = 8.0, inner: float = 0.6) -> np.ndarray:
    """Median sRGB (0-1) of each patch, in card.PATCHES order."""
    rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    pad = (1 - inner) / 2 * card.PATCH_SIZE
    out = []
    for p in card.patch_layout():
        x0 = int((p.x + pad) * px_per_mm)
        y0 = int((p.y + pad) * px_per_mm)
        x1 = int((p.x + card.PATCH_SIZE - pad) * px_per_mm)
        y1 = int((p.y + card.PATCH_SIZE - pad) * px_per_mm)
        out.append(np.median(rgb[y0:y1, x0:x1].reshape(-1, 3), axis=0))
    return np.array(out)


def zone_rgb(warped_bgr: np.ndarray, px_per_mm: float = 8.0) -> np.ndarray:
    """Median sRGB of a finger-free strip at the top of the zone (background reference)."""
    x0, y0, x1, _ = card.ZONE
    rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    strip = rgb[int((y0 + 9) * px_per_mm):int((y0 + 13) * px_per_mm),
                int((x0 + 30) * px_per_mm):int((x1 - 30) * px_per_mm)]
    return np.median(strip.reshape(-1, 3), axis=0)


# ---------------------------------------------------------------- colour correction

@dataclass
class Correction:
    method: str
    A: np.ndarray  # (3, 4): linear_out = A @ [r, g, b, 1]
    residual_de00: float  # mean Delta-E00 of corrected patches vs nominal

    def apply_linear(self, lin: np.ndarray) -> np.ndarray:
        flat = lin.reshape(-1, 3)
        out = np.c_[flat, np.ones(len(flat))] @ self.A.T
        return np.clip(out, 0, 1).reshape(lin.shape)

    def apply_srgb(self, rgb01: np.ndarray) -> np.ndarray:
        return linear_to_srgb(self.apply_linear(srgb_to_linear(rgb01)))


def nominal_srgb() -> np.ndarray:
    return np.array([p.rgb for p in card.patch_layout()], dtype=np.float64) / 255.0


def fit_correction(measured_srgb: np.ndarray, method: str = "neutral_affine") -> Correction:
    """neutral_affine: per-channel gain + offset from the 6 neutral patches (default).
    full_affine: 3x4 affine on all 20 patches (more flexible, can overfit)."""
    meas = srgb_to_linear(measured_srgb)
    nom = srgb_to_linear(nominal_srgb())
    # a clipped channel carries no information about the true colour
    usable = np.asarray(measured_srgb).max(1) < SATURATED
    neutral = np.array([p.neutral for p in card.patch_layout()]) & usable
    if neutral.sum() < 3:
        raise ValueError("fewer than 3 unsaturated neutral patches: photo is overexposed")
    A = np.zeros((3, 4))
    if method == "neutral_affine":
        for c in range(3):
            X = np.c_[meas[neutral, c], np.ones(neutral.sum())]
            A[c, [c, 3]] = np.linalg.lstsq(X, nom[neutral, c], rcond=None)[0]
    elif method == "full_affine":
        X = np.c_[meas[usable], np.ones(usable.sum())]
        A = np.linalg.lstsq(X, nom[usable], rcond=None)[0].T
    else:
        raise ValueError(method)
    corr = Correction(method, A, 0.0)
    fixed = linear_to_srgb(corr.apply_linear(meas[usable]))
    corr.residual_de00 = float(np.mean(delta_e00(srgb01_to_lab(fixed), srgb01_to_lab(nominal_srgb()[usable]))))
    return corr


# ---------------------------------------------------------------- fingertip pads

def pad_disc_mask(shape, tip: np.ndarray, dip: np.ndarray, centre_frac: float = 0.55,
                  radius_frac: float = 0.28) -> np.ndarray:
    """Disc on the distal pad: centre between DIP and TIP, radius relative to |TIP-DIP|."""
    v = tip - dip
    c = dip + centre_frac * v
    r = max(2, int(radius_frac * np.linalg.norm(v)))
    m = np.zeros(shape[:2], np.uint8)
    cv2.circle(m, (int(c[0]), int(c[1])), r, 1, -1)
    return m.astype(bool)


def pad_lab(px: np.ndarray, background_lab: np.ndarray,
            bg_de00: float = 8.0, min_px: int = 50) -> tuple[np.ndarray, int]:
    """Median CIELAB of pad pixels (N, 3) after removing background, shadow and specular pixels."""
    px = np.asarray(px, np.float64).reshape(-1, 3)
    if len(px) == 0:
        return np.full(3, np.nan), 0
    keep = delta_e00(px, np.broadcast_to(background_lab, px.shape)) > bg_de00
    keep &= px[:, 0] > 10  # deep shadow
    chroma = np.hypot(px[:, 1], px[:, 2])
    if keep.sum() > 10:
        l_hi = np.percentile(px[keep, 0], 97)
        keep &= ~((px[:, 0] >= l_hi) & (chroma < 8))  # specular glints: very bright and grey
    if keep.sum() < min_px:
        return np.full(3, np.nan), int(keep.sum())
    return np.median(px[keep], axis=0), int(keep.sum())


def measure_colorimetry(img_bgr: np.ndarray, detector=None, method: str = "neutral_affine") -> dict:
    """Full measurement of one colorimetry photo. Returns a dict with a `fingers` list."""
    fit = detect_card(img_bgr)
    if fit is None:
        return {"ok": False, "reason": "card_not_found", "fingers": []}
    warped = warp_card(img_bgr, fit)
    corr = fit_correction(sample_patches(warped), method)
    bg_lab = srgb01_to_lab(corr.apply_srgb(zone_rgb(warped)[None, None, :]))[0, 0]

    if detector is None:
        from mehndiprint.hands import HandDetector
        detector = HandDetector()
    hands = detector.detect(img_bgr)
    rows = []
    for hand in hands:
        wrist_mm = fit.to_mm(hand.landmarks[[0]])[0]
        side = "L" if wrist_mm[0] < card.MIDLINE_X else "R"
        for finger in ("thumb", "index", "middle", "ring", "little"):
            tip, dip = hand.tip_dip(finger)
            m = pad_disc_mask(img_bgr.shape, tip, dip)
            # correct and convert only the pad pixels: a 12 MP frame would take seconds
            rgb = img_bgr[m][:, ::-1].astype(np.float64) / 255.0
            lab = srgb01_to_lab(corr.apply_srgb(rgb)[None])[0] if len(rgb) else rgb
            med, n = pad_lab(lab, bg_lab)
            rows.append({"hand": side, "finger": finger, "L": med[0], "a": med[1], "b": med[2],
                         "ita": float(ita_degrees(med[0], med[2])), "n_px": n})
    return {
        "ok": True, "n_markers": fit.n_markers, "px_per_mm": fit.px_per_mm,
        "ppi_card_plane": fit.px_per_mm * 25.4, "reproj_err_mm": fit.reproj_err_mm,
        "correction": corr.method, "correction_residual_de00": corr.residual_de00,
        "n_hands": len(hands), "fingers": rows,
    }


def mirror_delta_e(fingers: list[dict], treated_hand: str = "L") -> list[dict]:
    """Delta-E00 of each treated-hand finger vs the same finger on the control hand."""
    control = "R" if treated_hand == "L" else "L"
    by = {(r["hand"], r["finger"]): r for r in fingers}
    out = []
    for finger in ("thumb", "index", "middle", "ring", "little"):
        t, c = by.get((treated_hand, finger)), by.get((control, finger))
        if t is None or c is None or np.isnan(t["L"]) or np.isnan(c["L"]):
            continue
        out.append({
            "finger": finger,
            "de00": float(delta_e00([t["L"], t["a"], t["b"]], [c["L"], c["a"], c["b"]])),
            "d_ita": t["ita"] - c["ita"], "d_a": t["a"] - c["a"], "d_b": t["b"] - c["b"],
        })
    return out
