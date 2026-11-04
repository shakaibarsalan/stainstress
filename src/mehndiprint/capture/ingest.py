"""Turn a folder of raw phone photos into labelled, metadata-free images.

raw/<D?>/<phone>/*.jpg  ->  clean/<D?>/<phone>/<hand>_<shot>_<torch>_r<k>.jpg + manifest.csv

* Photos are ordered by EXIF capture time (file name as tie-breaker).
* A photo containing a MehndiPrint QR slate switches the current block.
* VOID: photos after a VOID slate are ignored until the next slate. If that next slate is the
  block that was active when VOID was shown, the cancelled attempt is dropped and the redo is
  numbered from 1 again. This is how a LENS block (photo order = finger) is retaken.
* Pixels are rotated upright (EXIF orientation) and re-encoded as JPEG q95 with
  NO metadata: GPS, serial numbers and timestamps never leave this step. Only the
  phone model and the capture time are copied into the manifest.
"""

import csv
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from mehndiprint.capture.slates import Slate

IMAGE_EXT = {".jpg", ".jpeg", ".png"}
EXIF_DATETIME_ORIGINAL = 36867
EXIF_IFD = 0x8769
EXIF_MODEL = 272
EXIF_MAKE = 271


@dataclass
class Row:
    image_id: str
    subject: str
    day: int
    phone: str
    phone_model: str
    hand: str
    shot: str
    torch: str
    repeat: int
    captured_at: str
    src_name: str
    width: int
    height: int
    path: str


def read_exif(path: Path) -> tuple[datetime | None, str]:
    with Image.open(path) as im:
        ex = im.getexif()
        model = " ".join(str(ex.get(k, "")).strip() for k in (EXIF_MAKE, EXIF_MODEL)).strip()
        dt = ex.get_ifd(EXIF_IFD).get(EXIF_DATETIME_ORIGINAL) or ex.get(306)
    try:
        return (datetime.strptime(str(dt), "%Y:%m:%d %H:%M:%S") if dt else None), model
    except ValueError:
        return None, model


def find_slate(img: np.ndarray, max_side: int = 1400) -> Slate | None:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    # The classic detector misses some small version-1 codes that the ArUco-based one finds.
    for det in (cv2.QRCodeDetector(), cv2.QRCodeDetectorAruco()):
        for candidate in (small, img) if s < 1 else (img,):
            try:
                text, _, _ = det.detectAndDecode(candidate)
            except cv2.error:
                continue
            slate = Slate.parse(text)
            if slate is not None:
                return slate
    return None


def load_upright(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def ingest_folder(raw_dir: Path, out_dir: Path, subject: str, day: int, phone: str) -> list[Row]:
    files = [p for p in Path(raw_dir).iterdir() if p.suffix.lower() in IMAGE_EXT]
    stamped = []
    for p in files:
        dt, model = read_exif(p)
        stamped.append((dt or datetime.fromtimestamp(p.stat().st_mtime), p.name, p, model))
    stamped.sort(key=lambda t: (t[0], t[1]))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    current: Slate | None = None
    counts: dict[tuple, int] = {}
    rows: list[Row] = []
    attempt: list[Row] = []                    # rows taken since the current block's slate
    voided: tuple[tuple, list[Row]] | None = None  # block cancelled by the last VOID, and its rows
    for dt, name, path, model in stamped:
        img = load_upright(path)
        slate = find_slate(img)
        if slate is not None:
            if slate.shot == "void":
                if current is not None and current.shot != "void":
                    voided = (_block_key(current), attempt)
            else:
                if voided is not None and _block_key(slate) == voided[0]:
                    drop = {id(r) for r in voided[1]}
                    rows = [r for r in rows if id(r) not in drop]
                    for r in voided[1]:
                        Path(r.path).unlink(missing_ok=True)
                    counts[voided[0]] -= len(voided[1])
                voided = None
            current, attempt = slate, []
            continue
        if current is None or current.shot == "void":
            continue
        key = _block_key(current)
        counts[key] = counts.get(key, 0) + 1
        k = counts[key]
        stem = f"{current.hand or 'both'}_{current.shot}_{current.torch or 'na'}_r{k}"
        dst = out_dir / f"{stem}.jpg"
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])  # cv2 writes no EXIF
        row = Row(
            image_id=f"{subject}_D{day}_{phone}_{stem}", subject=subject, day=day, phone=phone,
            phone_model=model, hand=current.hand, shot=current.shot, torch=current.torch, repeat=k,
            captured_at=dt.isoformat(timespec="seconds"), src_name=name,
            width=img.shape[1], height=img.shape[0], path=str(dst),
        )
        rows.append(row)
        attempt.append(row)
    for (hand, shot, _), n in counts.items():
        if shot == "lens" and n > 4:
            warnings.warn(f"{phone}: the {hand} LENS block has {n} photos; only photos 1-4 map to "
                          "fingers. To retake a lens block, photograph VOID, then the same LENS slate, "
                          "then all 4 photos again.", stacklevel=2)
    write_manifest(rows, out_dir / "manifest.csv")
    return rows


def _block_key(s: Slate) -> tuple:
    return (s.hand, s.shot, s.torch)


def write_manifest(rows: list[Row], path: Path) -> None:
    fields = list(Row.__dataclass_fields__)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))
