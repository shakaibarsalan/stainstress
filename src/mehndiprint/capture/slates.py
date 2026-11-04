"""QR 'clapperboard' slates.

Before each block of photos the researcher photographs a slate with the same
phone. Ingestion reads the QR code and labels every following photo with that
block's condition until the next slate. Retakes are harmless: every photo after
a slate belongs to that block, and the repeat number is counted automatically.
The exception is a LENS block, where photo order is the finger label: to retake
it, photograph VOID, then the same LENS slate, then all 4 photos again (the
cancelled attempt is dropped and the redo is numbered from 1).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

PREFIX = "MP1"


@dataclass(frozen=True)
class Slate:
    shot: str          # slap4 | thumb | lens | color | void
    hand: str = ""     # L | R ("" for color/void)
    torch: str = ""    # off | on

    def payload(self) -> str:
        parts = [PREFIX, f"shot={self.shot}"]
        if self.hand:
            parts.append(f"hand={self.hand}")
        if self.torch:
            parts.append(f"torch={self.torch}")
        return ";".join(parts)

    def label(self) -> str:
        if self.shot in ("color", "void"):
            return {"color": "COLOUR CARD | both hands",
                    "void": "VOID | skip next photos | redo = same slate"}[self.shot]
        hand = {"L": "LEFT", "R": "RIGHT"}[self.hand]
        what = {"slap4": "4 FINGERS", "thumb": "THUMB", "lens": "LENS: index>little"}[self.shot]
        return f"{hand} {what} | FLASH {self.torch.upper()}"

    @staticmethod
    def parse(text: str) -> "Slate | None":
        if not text or not text.startswith(PREFIX + ";"):
            return None
        kv = dict(p.split("=", 1) for p in text.split(";")[1:] if "=" in p)
        if kv.get("shot") not in ("slap4", "thumb", "lens", "color", "void"):
            return None
        return Slate(kv["shot"], kv.get("hand", ""), kv.get("torch", ""))


def all_slates() -> list[Slate]:
    out = []
    for hand in ("L", "R"):
        for torch in ("off", "on"):
            out.append(Slate("slap4", hand, torch))
            out.append(Slate("thumb", hand, torch))
        out.append(Slate("lens", hand, "on"))  # Attendify-style: fingertip covers the rear camera
    return out + [Slate("color"), Slate("void")]


def qr_matrix(text: str) -> np.ndarray:
    import segno
    q = segno.make(text, error="m", micro=False)
    return np.array(q.matrix, dtype=np.uint8)


def qr_image(text: str, module_px: int = 12, border: int = 4) -> np.ndarray:
    """White-on-black-modules QR as a uint8 grayscale image (for tests/previews)."""
    m = qr_matrix(text)
    m = np.pad(m, border)
    img = np.where(m > 0, 0, 255).astype(np.uint8)
    return np.kron(img, np.ones((module_px, module_px), np.uint8))


def write_pdf(path: Path) -> None:
    """A4 portrait sheet with all slates (2 columns x 6 rows). Cut along the lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    slates = all_slates()
    fig = plt.figure(figsize=(210 / 25.4, 297 / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 210)
    ax.set_ylim(297, 0)
    ax.axis("off")
    cw, ch = 95, 45
    for i, s in enumerate(slates):
        r, c = divmod(i, 2)
        x0, y0 = 10 + c * cw, 10 + r * ch
        ax.plot([x0, x0 + cw, x0 + cw, x0, x0], [y0, y0, y0 + ch, y0 + ch, y0], color="0.6", lw=0.4, ls="--")
        qr = qr_image(s.payload(), module_px=1, border=2)
        side = 36
        ax.imshow(qr, cmap="gray", vmin=0, vmax=255, interpolation="nearest",
                  extent=(x0 + 4, x0 + 4 + side, y0 + 4.5 + side, y0 + 4.5))
        words = s.label().split(" | ")
        for k, w in enumerate(words):
            ax.text(x0 + 44, y0 + 16 + k * 9, w, fontsize=10 if len(w) > 16 else 11, fontweight="bold",
                    va="center")
    ax.text(105, 290, "MehndiPrint capture slates v1: photograph the slate, THEN the block of photos.",
            fontsize=7, ha="center", color="0.3")
    ax.set_xlim(0, 210)
    ax.set_ylim(297, 0)
    fig.savefig(path, format="pdf")
    plt.close(fig)
