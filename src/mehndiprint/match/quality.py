"""Sample quality: NIST NFIQ 2 on matcher-style crops (plan section H, prereg 4.2 item 5).

NFIQ 2 (github.com/usnistgov/NFIQ2, public domain) scores 500 ppi plain-impression
contact fingerprints on 0-100. It is contact-trained, so on contactless crops it is a
reference measure only (state this in the paper). The `nfiq2` command-line tool is run
as a subprocess; set NFIQ2_EXE if it is not on PATH, and NFIQ2_MODEL to the model
information file (`nist_plain_tir-ink.txt`, passed as `-m`) when the tool cannot find
its default one (e.g. a build that was not installed). Facts used here, from the v2.3
source and man page (NFIQ2/NFIQ2Algorithm/doc/nfiq2_tool.1.md, src/tool/nfiq2_ui_log.cpp):

* Input must be 8-bit grey at 500 ppi. Each crop goes through `preprocess.preprocess`
  (ridges dark, white background, about 500 ppi) and is written as a PNG whose pHYs
  chunk says 500 ppi, so the tool neither asks nor resamples. `-F` is passed anyway so
  that it never waits for keyboard input.
* After NFIQ 2 crops the white margins the image must be 196 < width < 800 and
  196 < height < 1000 px. A 252 x 378 px COLFISPOOF-style crop at the 16 mm fallback
  scale becomes about 315 x 472 px.
* With a batch file (`-f`) the output is always CSV with the header
  "Filename",FingerCode,QualityScore,"OptionalError",Quantized,Resampled ;
  a failed image has QualityScore NA and a message in OptionalError.

UFQA (Joshi et al., IJCB 2024; github.com/ajoshi944/Fingerphoto-Quality) is NOT
implemented: the repository (commit 0e9c5ec, 15 Aug 2025) ships training code only,
its test script loads a checkpoint from the authors' own disk, and no trained weights
are published in the repository. UFQA needs either weights from the authors
(available by request; licence: research and education only) or our own training run.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from mehndiprint.match.preprocess import TARGET_PPI, preprocess
from mehndiprint.match.protocol import load_image

NFIQ2_EXE = os.environ.get("NFIQ2_EXE", "nfiq2")
NFIQ2_MODEL = os.environ.get("NFIQ2_MODEL")  # optional: path to nist_plain_tir-ink.txt
NFIQ2_COLUMNS = {"Filename": "file", "FingerCode": "finger_code", "QualityScore": "nfiq2",
                 "OptionalError": "nfiq2_error", "Quantized": "nfiq2_quantized", "Resampled": "nfiq2_resampled"}


class NFIQ2Unavailable(RuntimeError):
    """The nfiq2 executable cannot be found or run."""


def nfiq2_exe(exe: str | None = None) -> str:
    path = shutil.which(exe or NFIQ2_EXE)
    if path is None:
        raise NFIQ2Unavailable(f"nfiq2 executable not found ({exe or NFIQ2_EXE!r}); install NFIQ 2 "
                               "from github.com/usnistgov/NFIQ2/releases or set NFIQ2_EXE")
    return path


def available(exe: str | None = None) -> tuple[bool, str]:
    try:
        nfiq2_exe(exe)
        return True, ""
    except NFIQ2Unavailable as e:
        return False, str(e)


def write_png_500ppi(gray: np.ndarray, path: Path, ppi: float = TARGET_PPI) -> None:
    """8-bit grey PNG with its resolution (pHYs) set, so nfiq2 reads it as `ppi`."""
    from PIL import Image

    if gray.dtype != np.uint8 or gray.ndim != 2:
        raise ValueError("expected a 2-D uint8 image")
    Image.fromarray(gray, mode="L").save(path, dpi=(ppi, ppi))


def parse_nfiq2_csv(path_or_buffer) -> pd.DataFrame:
    """nfiq2 CSV -> file, finger_code, nfiq2 (float, NaN on error), nfiq2_error, quantized, resampled."""
    df = pd.read_csv(path_or_buffer, usecols=list(NFIQ2_COLUMNS), dtype=str, keep_default_na=False)
    df = df.rename(columns=NFIQ2_COLUMNS)
    df["nfiq2"] = pd.to_numeric(df["nfiq2"].replace("NA", np.nan), errors="coerce")
    for c in ("nfiq2_quantized", "nfiq2_resampled"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["finger_code"] = pd.to_numeric(df["finger_code"], errors="coerce")
    return df


def run_nfiq2(paths: list[Path], exe: str | None = None, workdir: Path | None = None,
              timeout: float | None = None, model: str | None = None) -> pd.DataFrame:
    """Score image files with `nfiq2 -F -f <batch> -o <csv>`; one row per input path, in order."""
    exe = nfiq2_exe(exe)
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        batch, out = Path(tmp) / "batch.txt", Path(tmp) / "nfiq2.csv"
        batch.write_text("\n".join(str(p) for p in paths) + "\n", encoding="utf-8")
        model = model or NFIQ2_MODEL
        cmd = [exe, "-F", "-f", str(batch), "-o", str(out)] + (["-m", str(model)] if model else [])
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, stdin=subprocess.DEVNULL)
        if r.returncode != 0 or not out.exists():
            raise NFIQ2Unavailable(f"nfiq2 failed (exit {r.returncode}): {r.stderr.strip() or r.stdout.strip()}")
        df = parse_nfiq2_csv(out)
    by_file = df.set_index("file")
    missing = [str(p) for p in paths if str(p) not in by_file.index]
    if missing:
        raise RuntimeError(f"nfiq2 returned no row for {len(missing)} file(s), e.g. {missing[:3]}")
    return by_file.loc[[str(p) for p in paths]].reset_index()


def nfiq2_table(crops: pd.DataFrame, exe: str | None = None, workdir: Path | None = None,
                loader=load_image, model: str | None = None, **preprocess_kw) -> pd.DataFrame:
    """NFIQ 2 for every crop with a file: image_id, nfiq2, nfiq2_error, quantized/resampled flags,
    and the preprocessing scale (px_per_mm, its source, ppi_out). A `px_per_mm` column in
    `crops` is used for the scale when present, as for SourceAFIS."""
    exe = nfiq2_exe(exe)
    path = crops["path"].fillna("").astype(str)
    todo = crops[path != ""]
    has_ppmm = "px_per_mm" in todo.columns
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        files, meta = [], []
        for r in todo.itertuples(index=False):
            ppmm = getattr(r, "px_per_mm") if has_ppmm else None
            ppmm = float(ppmm) if ppmm is not None and pd.notna(ppmm) else None
            g, m = preprocess(loader(r.path), ppmm, return_meta=True, **preprocess_kw)
            f = Path(tmp) / f"{len(files):07d}.png"  # image ids may hold characters unsafe in file names
            write_png_500ppi(g, f)
            files.append(f)
            meta.append({"image_id": r.image_id, "px_per_mm": m["px_per_mm"],
                         "px_per_mm_source": m["px_per_mm_source"], "ppi_out": m["ppi_out"],
                         "width": g.shape[1], "height": g.shape[0]})
        if not files:
            return pd.DataFrame(columns=["image_id", "nfiq2", "nfiq2_error"])
        scores = run_nfiq2(files, exe, workdir, model=model)
    out = pd.concat([pd.DataFrame(meta), scores.drop(columns=["file", "finger_code"])], axis=1)
    return out
