"""Printable colour reference card (A4 landscape) and its geometry.

All coordinates are in millimetres from the top-left corner of the page.
The card is used once per session: both hands lie palm-up on it, fingertips in
the grey zone (left hand on the left half), and one photo is taken from above.

Printed colours are NOT calibrated (no spectrophotometer). Every session uses
copies from the same print batch, so the correction maps each photo to the same
card reference; within-frame treated-vs-control Delta-E00 is the primary dose
and is largely insensitive to the correction anyway.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PAGE_W, PAGE_H = 297.0, 210.0
MARKER_DICT = cv2.aruco.DICT_4X4_50
MARKER_SIZE = 20.0
# marker id -> top-left corner (mm)
MARKERS = {0: (10.0, 10.0), 1: (267.0, 10.0), 2: (267.0, 180.0), 3: (10.0, 180.0)}

PATCH_SIZE, PATCH_GAP = 16.0, 3.0
PATCH_X0, PATCH_Y0 = 55.0, 12.0
PATCHES_PER_ROW = 10

# name, nominal sRGB (0-255), is_neutral
PATCHES = [
    ("N1", (243, 243, 242), True), ("N2", (200, 200, 200), True), ("N3", (160, 160, 160), True),
    ("N4", (122, 122, 121), True), ("N5", (85, 85, 85), True), ("N6", (52, 52, 52), True),
    ("S1", (233, 203, 167), False), ("S2", (194, 150, 130), False), ("S3", (160, 114, 86), False),
    ("S4", (115, 82, 68), False),
    ("S5", (75, 55, 45), False),
    ("H1", (230, 140, 70), False), ("H2", (204, 102, 51), False), ("H3", (160, 72, 36), False),
    ("H4", (110, 50, 30), False),
    ("R", (175, 54, 60), False), ("G", (70, 148, 73), False), ("B", (56, 61, 150), False),
    ("Y", (231, 199, 31), False), ("C", (8, 133, 161), False),
]

ZONE = (35.0, 60.0, 262.0, 200.0)  # x0, y0, x1, y1 of the fingertip zone
ZONE_RGB = (150, 150, 150)
MIDLINE_X = PAGE_W / 2
SCALE_BAR = (98.5, 53.0, 100.0)  # x0, y, length


@dataclass(frozen=True)
class Patch:
    name: str
    rgb: tuple
    neutral: bool
    x: float
    y: float


def patch_layout() -> list[Patch]:
    out = []
    for i, (name, rgb, neutral) in enumerate(PATCHES):
        r, c = divmod(i, PATCHES_PER_ROW)
        x = PATCH_X0 + c * (PATCH_SIZE + PATCH_GAP)
        y = PATCH_Y0 + r * (PATCH_SIZE + PATCH_GAP)
        out.append(Patch(name, rgb, neutral, x, y))
    return out


def marker_corners_mm(marker_id: int) -> np.ndarray:
    """Corners in ArUco order: top-left, top-right, bottom-right, bottom-left."""
    x, y = MARKERS[marker_id]
    s = MARKER_SIZE
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], dtype=np.float32)


def marker_image(marker_id: int, px: int = 400) -> np.ndarray:
    d = cv2.aruco.getPredefinedDictionary(MARKER_DICT)
    return cv2.aruco.generateImageMarker(d, marker_id, px)


def render_raster(px_per_mm: float = 8.0) -> np.ndarray:
    """Card as an RGB uint8 image (used for previews and tests)."""
    w, h = int(round(PAGE_W * px_per_mm)), int(round(PAGE_H * px_per_mm))
    img = np.full((h, w, 3), 255, np.uint8)

    def box(x0, y0, x1, y1):
        return (int(round(x0 * px_per_mm)), int(round(y0 * px_per_mm)),
                int(round(x1 * px_per_mm)), int(round(y1 * px_per_mm)))

    zx0, zy0, zx1, zy1 = box(*ZONE)
    img[zy0:zy1, zx0:zx1] = ZONE_RGB
    for p in patch_layout():
        x0, y0, x1, y1 = box(p.x, p.y, p.x + PATCH_SIZE, p.y + PATCH_SIZE)
        img[y0:y1, x0:x1] = p.rgb
    for mid in MARKERS:
        x0, y0, x1, y1 = box(*MARKERS[mid], MARKERS[mid][0] + MARKER_SIZE, MARKERS[mid][1] + MARKER_SIZE)
        m = cv2.resize(marker_image(mid), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        img[y0:y1, x0:x1] = m[..., None]
    bx, by, bl = SCALE_BAR
    x0, y0, x1, y1 = box(bx, by - 0.4, bx + bl, by + 0.4)
    img[y0:y1, x0:x1] = 0
    return img


def write_pdf(path: Path) -> None:
    """Vector-exact A4 PDF. Print at 100 % / 'actual size' on matte paper."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE_W)
    ax.set_ylim(PAGE_H, 0)
    ax.axis("off")

    def rgb01(c):
        return tuple(v / 255 for v in c)

    zx0, zy0, zx1, zy1 = ZONE
    ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, color=rgb01(ZONE_RGB), lw=0))
    ax.plot([MIDLINE_X, MIDLINE_X], [zy0, zy0 + 8], color="0.35", lw=0.6)
    ax.text(zx0 + 4, zy0 + 6, "LEFT hand", fontsize=7, color="0.3", va="center")
    ax.text(zx1 - 4, zy0 + 6, "RIGHT hand", fontsize=7, color="0.3", va="center", ha="right")
    for p in patch_layout():
        ax.add_patch(Rectangle((p.x, p.y), PATCH_SIZE, PATCH_SIZE, color=rgb01(p.rgb), lw=0))
    for mid, (x, y) in MARKERS.items():
        ax.imshow(marker_image(mid), cmap="gray", vmin=0, vmax=255, interpolation="nearest",
                  extent=(x, x + MARKER_SIZE, y + MARKER_SIZE, y))
    bx, by, bl = SCALE_BAR
    ax.plot([bx, bx + bl], [by, by], color="k", lw=1.2)
    for t in np.arange(0, bl + 1, 10):
        ax.plot([bx + t, bx + t], [by - 1.2, by + 1.2], color="k", lw=0.6)
    ax.text(bx + bl + 2, by, "100 mm: measure this; it must be exactly 100 mm", fontsize=6, va="center")
    ax.text(PAGE_W / 2, 206,
            "MehndiPrint colour card v1. Print at 100 % (actual size) on matte paper. No glossy lamination. "
            "Keep in an envelope away from light.",
            fontsize=6, ha="center", va="center", color="0.25")
    ax.set_xlim(0, PAGE_W)
    ax.set_ylim(PAGE_H, 0)
    fig.savefig(path, format="pdf")
    plt.close(fig)
