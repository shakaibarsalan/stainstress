"""Matcher input from a colour fingertip crop: grey, CLAHE, ridges dark, ~500 ppi.

Crops from `segment.crop_fingertip` are upright fingertips on a black background,
resized to a width of 252 px. Minutiae matchers such as SourceAFIS expect a contact-
like image: dark ridges on a light background at a known resolution (500 ppi).

Scale. The crop's px-per-mm is taken from, in order of preference,
  1. an explicit `px_per_mm` (e.g. the colour card's ppi in the photo plane times the
     crop's resize factor, see `px_per_mm_from_ppi`), or
  2. the fingertip-width fallback: the finger's width in the crop (90th percentile of
     the per-row foreground width) is assumed to be FINGERTIP_WIDTH_MM = 16 mm.
The 16 mm figure is a documented assumption for the distal phalanx of adult index /
middle / ring fingers (roughly 14-18 mm; thumbs are wider and little fingers narrower,
so per-finger scale errors of about +/-15 % are expected with the fallback). For a
252-px-wide crop the fallback gives 15.75 px/mm (400 ppi), i.e. an upscale of 1.25.

Polarity. Under a phone flash, contactless ridges usually reflect more light than
valleys, i.e. ridges are bright; `invert=True` (the default, as in the study plan's
"ridge-inverted crops") makes them dark. The background is filled with white so the
result looks like a contact impression on paper.
"""

from __future__ import annotations

import cv2
import numpy as np

FINGERTIP_WIDTH_MM = 16.0
TARGET_PPI = 500.0
MM_PER_INCH = 25.4
_CHANNELS = {"blue": 0, "green": 1, "red": 2}


def to_gray(img: np.ndarray, channel: str = "gray") -> np.ndarray:
    """BGR -> one 8-bit channel. `channel` is 'gray' (luminance) or 'blue'/'green'/'red'."""
    if img.ndim == 2:
        return img
    if channel == "gray":
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.ascontiguousarray(img[..., _CHANNELS[channel]])


def foreground(img: np.ndarray, thresh: int = 4) -> np.ndarray:
    """Finger vs the black background of a crop (bool)."""
    g = img.max(axis=2) if img.ndim == 3 else img
    m = (g > thresh).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return m.astype(bool)


def estimate_px_per_mm(img: np.ndarray, fingertip_width_mm: float = FINGERTIP_WIDTH_MM) -> float:
    """Fallback scale: finger width in px (90th percentile row width) / assumed width in mm."""
    widths = foreground(img).sum(axis=1)
    widths = widths[widths > 0]
    width_px = float(np.percentile(widths, 90)) if len(widths) else float(img.shape[1])
    return width_px / fingertip_width_mm


def px_per_mm_from_ppi(ppi: float, crop_scale: float = 1.0) -> float:
    """Photo-plane ppi (e.g. from the colour card) times the crop's resize factor."""
    return ppi / MM_PER_INCH * crop_scale


def scale_factor(img: np.ndarray, px_per_mm: float | None = None, target_ppi: float = TARGET_PPI,
                 fingertip_width_mm: float = FINGERTIP_WIDTH_MM, max_scale: float = 4.0) -> tuple[float, float, str]:
    """(resize factor, px_per_mm used, source of px_per_mm)."""
    if px_per_mm is not None and np.isfinite(px_per_mm) and px_per_mm > 0:
        src = "given"
    else:
        px_per_mm, src = estimate_px_per_mm(img, fingertip_width_mm), "fingertip_width_fallback"
    s = float(np.clip(target_ppi / MM_PER_INCH / px_per_mm, 1 / max_scale, max_scale))
    return s, float(px_per_mm), src


def preprocess(img: np.ndarray, px_per_mm: float | None = None, *, target_ppi: float = TARGET_PPI,
               invert: bool = True, channel: str = "gray", clahe_clip: float = 2.0, tile_mm: float = 4.0,
               background: int | None = 255, fingertip_width_mm: float = FINGERTIP_WIDTH_MM,
               return_meta: bool = False):
    """Colour crop -> grey uint8 matcher input at ~`target_ppi`.

    grey (luminance by default) -> resize to target ppi -> CLAHE (tiles of about
    `tile_mm` mm, computed on the finger only) -> optional inversion -> background fill.
    """
    fg = foreground(img)
    g = to_gray(img, channel)
    s, ppmm, src = scale_factor(img, px_per_mm, target_ppi, fingertip_width_mm)
    size = (max(1, round(g.shape[1] * s)), max(1, round(g.shape[0] * s)))
    g = cv2.resize(g, size, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    fg = cv2.resize(fg.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)

    # CLAHE statistics should come from skin, not the black surround: fill it with the finger's mean first.
    if fg.any():
        g = g.copy()
        g[~fg] = int(np.mean(g[fg]))
    tile_px = tile_mm * target_ppi / MM_PER_INCH
    grid = (max(1, round(size[0] / tile_px)), max(1, round(size[1] / tile_px)))
    g = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=grid).apply(g)
    if invert:
        g = 255 - g
    if background is not None:
        g[~fg] = background
    if return_meta:
        return g, {"scale": s, "px_per_mm": ppmm, "px_per_mm_source": src, "ppi_out": ppmm * s * MM_PER_INCH,
                   "fg_frac": float(fg.mean())}
    return g
