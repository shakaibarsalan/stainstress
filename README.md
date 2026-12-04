# StainStress

Code, the fitted stain model, and per-crop scores for the paper:

**Is Henna Mistaken for a Spoof? Calibrating a Synthetic Stress Test for Contactless Fingerprint PAD against a Self-Experiment**
Muhammad Shakaib Arsalan, Tayaba Anjum.
arXiv ID added here after announcement.

Henna (mehndi) on the fingertips is common in South Asia, where smartphone contactless fingerprint capture is being developed for identity services. This repository holds the analysis code, the optical-density stain model fitted on paired stained and control fingertips, and the per-crop detector scores behind every table and the figure in the paper. It is enough to re-derive the reported numbers without the raw biometric images.

## What is in here

* `src/mehndiprint/` : the Python package (stain model, PAD metrics, calibration, scoring, capture-pipeline code).
* `scripts/` : the scripts that turn the scores into the paper tables and figure.
* `data/scores/` : per-crop scores for every detector (PAD-D one-class DINOv2, PAD-E zero-shot SigLIP and Qwen, and the PAD-A supervised mitigation runs M0 to M4 across two backbones and three seeds), plus the COLFISPOOF validation attack scores used to set each threshold.
* `data/stain/` : the fitted stain model (`k_henna_SP01.json`), the StainStress synthetic score sets for the four stain variants, and the colour calibration tables.
* `data/paper_tables/` : the final table values used in the paper (`numbers.json` and one CSV per table). Treat these as the reference output.
* `data/colorimetry*.csv` : the colour measurements.
* `tests/` : unit tests for the package.

## What is not released

The biometric images are not in this repository and are not published anywhere. Specifically:

* no fingertip photos, contact sheets, or cropped fingerprints,
* no trained model weights,
* no `crops_manifest.csv` (the local map from crop filenames to day, hand, finger, and split), and
* the private `mehndiprint-data/` folder that holds all of the above.

The crop identifiers that remain in the score CSVs (for example `SP01_D1_P1_L_slap4_off_r1_index`) are labels only, with no image behind them.

## Reproducing the numbers

The scripts read their inputs from `$MEHNDIPRINT_DATA/selfpilot`, so point that at the released `data/` folder once:

```bash
# install the package (Python 3.12 or newer; uv fetches it for you)
uv sync            # or, inside a Python 3.12+ environment: pip install -e .

# make the released data visible where the scripts look for it
ln -s data selfpilot
export MEHNDIPRINT_DATA="$PWD"

# regenerate the tables and the figure
uv run python scripts/paper_tables.py
uv run --with matplotlib python scripts/paper_figure.py
```

On Windows, instead of the symlink, either copy `data` to a folder named `selfpilot` inside some directory and set `MEHNDIPRINT_DATA` to that directory, or create the link with `mklink /D selfpilot data`.

What reproduces and what does not:

* The real-henna table, the StainStress curves, the colour calibration table, and Figure 1 all regenerate from the released scores.
* The mitigation table (M0 to M4) also needs `crops_manifest.csv` to recompute the test-only split, and that file is derived from the private crops and is not released. `scripts/paper_tables.py` writes the other tables first and then stops at that step. The final mitigation values are in `data/paper_tables/real_padA_mitigations.csv` and `data/paper_tables/numbers.json`.
* Scripts that start from raw images (the capture pipeline and `scripts/smoke_pipeline.py`) cannot run here, because the images are not released.

Regenerated tables are written to `paper-ws/tables/`. Compare them against `data/paper_tables/`.

## Licence

* Code (`src/`, `scripts/`, `tests/`) is under the MIT licence. See `LICENSE`.
* Data (`data/`, the fitted stain model, and all scores and CSVs) is under Creative Commons Attribution 4.0 International (CC BY 4.0). See `LICENSE-DATA`.

The sample-quality module cites NFIQ 2 (public domain) as a reference measure and does not bundle any third-party weights or restricted code.

## Citation

```bibtex
@misc{arsalan_stainstress,
  title  = {Is Henna Mistaken for a Spoof? Calibrating a Synthetic Stress Test for Contactless Fingerprint PAD against a Self-Experiment},
  author = {Arsalan, Muhammad Shakaib and Anjum, Tayaba},
  year   = {2026},
  note   = {arXiv ID added after announcement}
}
```

## Contact

Muhammad Shakaib Arsalan, shakaibarsalan6553@gmail.com
