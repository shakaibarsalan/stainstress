import io
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from mehndiprint.match import quality

# Header and rows exactly as nfiq2 v2.3 writes them (src/tool/nfiq2_ui_log.cpp printCSVHeader/printScore/printError)
CSV = ('"Filename",FingerCode,QualityScore,"OptionalError",Quantized,Resampled\n'
       '"/t/0000000.png",0,47,NA,0,0\n'
       '"/t/0000001.png",0,NA,"Error: image too small",0,0\n')


def test_parse_nfiq2_csv():
    df = quality.parse_nfiq2_csv(io.StringIO(CSV))
    assert df["file"].tolist() == ["/t/0000000.png", "/t/0000001.png"]
    assert df.loc[0, "nfiq2"] == 47 and np.isnan(df.loc[1, "nfiq2"])
    assert "too small" in df.loc[1, "nfiq2_error"]


def test_png_carries_500_ppi(tmp_path):
    f = tmp_path / "x.png"
    quality.write_png_500ppi(np.full((300, 250), 200, np.uint8), f)
    dpi = Image.open(f).info["dpi"]
    assert round(dpi[0]) == 500 and round(dpi[1]) == 500


NFIQ2_EXAMPLES = os.environ.get("NFIQ2_EXAMPLES")  # NFIQ2 source tree's examples/ folder (SFinGe images)
needs_nfiq2 = pytest.mark.skipif(not quality.available()[0], reason="nfiq2 executable not installed")
needs_examples = pytest.mark.skipif(not NFIQ2_EXAMPLES, reason="set NFIQ2_EXAMPLES to NFIQ2's examples/ folder")


@needs_nfiq2
@needs_examples
def test_run_nfiq2_matches_nist_reference_scores():
    """examples/output/SFinGe_Test0X_output.txt in the NFIQ2 repository lists the expected UnifiedQualityScore."""
    imgs = sorted(Path(NFIQ2_EXAMPLES, "images").glob("SFinGe_Test0*.pgm"))
    expected = [int(re.search(r"UnifiedQualityScore: (\d+)", Path(NFIQ2_EXAMPLES, "output",
                f"{p.stem}_output.txt").read_text()).group(1)) for p in imgs]
    df = quality.run_nfiq2(imgs)
    assert len(imgs) == 5 and df.nfiq2.astype(int).tolist() == expected


@needs_nfiq2
def test_nfiq2_table_end_to_end(tmp_path):
    """A crop-like image (bright ridges on black, as in a contactless crop) through preprocess + nfiq2."""
    import cv2
    if NFIQ2_EXAMPLES:
        g = cv2.imread(str(Path(NFIQ2_EXAMPLES, "images", "SFinGe_Test01.pgm")), cv2.IMREAD_GRAYSCALE)
        img = cv2.cvtColor(255 - g, cv2.COLOR_GRAY2BGR)  # contactless polarity; background becomes black
        ppmm = 500 / 25.4
    else:  # plumbing only: concentric rings have no minutiae, so NFIQ2 may return NA with a message
        img, ppmm = _synthetic_crop(), None
    p = tmp_path / "c.png"
    cv2.imwrite(str(p), img)
    crops = pd.DataFrame({"image_id": ["a", "b", "c"], "path": [str(p), str(p), ""], "px_per_mm": [ppmm] * 3})
    df = quality.nfiq2_table(crops)
    assert df.image_id.tolist() == ["a", "b"]
    assert (df.nfiq2_resampled == 0).all()  # the PNG already says 500 ppi
    assert (df.nfiq2.between(0, 100) | (df.nfiq2.isna() & (df.nfiq2_error.str.len() > 2))).all()
    if NFIQ2_EXAMPLES:
        assert df.nfiq2.notna().all() and df.nfiq2.iloc[0] == df.nfiq2.iloc[1]


def _synthetic_crop(h=378, w=252):
    """A ridge-like fingertip on black, the size of a COLFISPOOF-style crop."""
    y, x = np.mgrid[0:h, 0:w]
    ridges = (127 + 80 * np.sin(2 * np.pi * np.hypot(x - w / 2, y - h * 0.6) / 7)).astype(np.uint8)
    mask = ((x - w / 2) / (w * 0.42)) ** 2 + ((y - h / 2) / (h * 0.47)) ** 2 < 1
    img = np.zeros((h, w, 3), np.uint8)
    img[mask] = ridges[mask][:, None]
    return img


