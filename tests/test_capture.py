from datetime import datetime, timedelta

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from mehndiprint.capture import ingest, slates


def _save_jpeg(path, arr_rgb, when: datetime, gps=True):
    im = Image.fromarray(arr_rgb)
    ex = Image.Exif()
    ex[271], ex[272] = "TestMake", "TestPhone 1"
    ex.get_ifd(0x8769)[36867] = when.strftime("%Y:%m:%d %H:%M:%S")
    if gps:
        ex.get_ifd(0x8825)[2] = (31.0, 30.0, 0.0)  # GPSLatitude
    im.save(path, exif=ex, quality=92)


def _slate_photo(s: slates.Slate) -> np.ndarray:
    qr = slates.qr_image(s.payload(), module_px=10)
    canvas = np.full((1200, 1600), 230, np.uint8)
    y, x = 200, 400
    canvas[y:y + qr.shape[0], x:x + qr.shape[1]] = qr
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)


def test_slate_roundtrip():
    for s in slates.all_slates():
        assert slates.Slate.parse(s.payload()) == s
        text, _, _ = cv2.QRCodeDetector().detectAndDecode(cv2.cvtColor(_slate_photo(s), cv2.COLOR_RGB2BGR))
        assert slates.Slate.parse(text) == s
    assert slates.Slate.parse("hello") is None


def test_ingest_labels_blocks_and_strips_metadata(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "clean"
    raw.mkdir()
    t0 = datetime(2026, 10, 24, 9, 0, 0)
    rng = np.random.default_rng(0)
    seq = [slates.Slate("slap4", "L", "off"), "p", "p", "p",
           slates.Slate("void"), "p",
           slates.Slate("thumb", "R", "on"), "p",
           slates.Slate("color"), "p"]
    for i, item in enumerate(seq):
        if isinstance(item, slates.Slate):
            arr = _slate_photo(item)
        else:  # a smooth stand-in for a hand photo (QR search on pure noise is pathologically slow)
            arr = np.full((600, 800, 3), rng.integers(20, 200, 3), np.uint8)
        _save_jpeg(raw / f"IMG_{100 - i:04d}.jpg", arr, t0 + timedelta(seconds=10 * i))  # names in reverse order

    rows = ingest.ingest_folder(raw, out, "SP01", 0, "P1")
    labels = [(r.hand, r.shot, r.torch, r.repeat) for r in rows]
    assert labels == [("L", "slap4", "off", 1), ("L", "slap4", "off", 2), ("L", "slap4", "off", 3),
                      ("R", "thumb", "on", 1), ("", "color", "", 1)]
    assert rows[0].phone_model == "TestMake TestPhone 1"
    man = pd.read_csv(out / "manifest.csv")
    assert len(man) == 5
    for r in rows:
        with Image.open(r.path) as im:
            ex = im.getexif()
            assert len(ex) == 0 and not ex.get_ifd(0x8825)


def _ingest_seq(tmp_path, seq):
    raw, out = tmp_path / "raw", tmp_path / "clean"
    raw.mkdir()
    t0 = datetime(2026, 11, 7, 9, 0, 0)
    rng = np.random.default_rng(1)
    for i, item in enumerate(seq):
        arr = _slate_photo(item) if isinstance(item, slates.Slate) else \
            np.full((600, 800, 3), rng.integers(20, 200, 3), np.uint8)
        _save_jpeg(raw / f"IMG_{i:04d}.jpg", arr, t0 + timedelta(seconds=10 * i))
    return ingest.ingest_folder(raw, out, "SP01", 0, "P1"), out


def test_void_then_same_lens_slate_redoes_the_block(tmp_path):
    lens = slates.Slate("lens", "L", "on")
    seq = [lens, "p", "p", "p",            # third photo went wrong
           slates.Slate("void"),
           lens, "p", "p", "p", "p"]       # redo: index, middle, ring, little
    rows, out = _ingest_seq(tmp_path, seq)
    assert [(r.shot, r.repeat) for r in rows] == [("lens", k) for k in (1, 2, 3, 4)]
    assert [r.src_name for r in rows] == [f"IMG_{i:04d}.jpg" for i in (6, 7, 8, 9)]
    assert sorted(p.name for p in out.glob("*.jpg")) == [f"L_lens_on_r{k}.jpg" for k in (1, 2, 3, 4)]
    assert len(pd.read_csv(out / "manifest.csv")) == 4


def test_void_then_same_finger_slate_replaces_only_that_attempt(tmp_path):
    s4 = slates.Slate("slap4", "R", "off")
    seq = [slates.Slate("thumb", "R", "off"), "p", "p", "p",
           s4, "p", "p",                   # second photo blurred
           slates.Slate("void"), "p",      # a stray photo after VOID is ignored too
           s4, "p", "p", "p"]
    rows, _ = _ingest_seq(tmp_path, seq)
    assert [(r.shot, r.repeat) for r in rows] == [("thumb", 1), ("thumb", 2), ("thumb", 3),
                                                  ("slap4", 1), ("slap4", 2), ("slap4", 3)]
    assert [r.src_name for r in rows][3:] == [f"IMG_{i:04d}.jpg" for i in (10, 11, 12)]


def test_lens_block_with_extra_photos_warns(tmp_path):
    with pytest.warns(UserWarning, match="LENS block has 5 photos"):
        rows, _ = _ingest_seq(tmp_path, [slates.Slate("lens", "R", "on")] + ["p"] * 5)
    assert [r.repeat for r in rows] == [1, 2, 3, 4, 5]
