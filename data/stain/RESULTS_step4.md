# Step 4: synthetic vs real henna calibration (21 Nov 2026)

Script: `mehndiprint/scripts/calibrate_stain.py` (outputs in `stain/calibration/<tag>/`).
Paper tables: `mehndiprint/scripts/paper_tables.py` writes `paper-ws/tables/*`.

## Same scale
Real treated crops are measured like StainStress: pad-median Lab vs the same finger/torch at D0, minus the control-hand change (DiD).
Real crop-space dE00: D1 12.0, D3 5.9, D5 4.7, D7 4.0 (D5/D7 near the noise floor).
So the real D1 stain sits at StainStress level ~12. The scale is NOT the problem.

## Effect at the same dose (D1 excess BPCER, pp)
| stain variant | PAD-D | Qwen | SigLIP |
|---|---|---|---|
| real henna | 12.5 [-6.4, 32.0] | 4.2 [-10.1, 20.2] | 8.3 [-6.7, 25.8] |
| fitted k, furrow pooling (original StainStress) | 53.1 | 18.7 | 7.3 |
| fitted k, no pooling | **11.5** | **10.4** | 1.0 |
| real-D1 k, pooling | 52.1 | 41.7 | 16.7 |
| real-D1 k, no pooling | 2.1 | 18.7 | 2.1 |

PAD-D score shift: real -0.77 SD, fitted k no pooling -0.59 SD.

## Why
- Real D1 henna: dL -2.7, da +8.6, db +19.0. Patchiness (pad IQR of b*) 1.2 -> 3.4.
- Synthetic with pooling: patchiness 4.8-6.1 (too patchy). Without pooling: 2.5-3.0 (close to real).
- Changing the colour direction does not change the PAD-D prediction; switching pooling off does.
- Conclusion: the texture (furrow pooling) of the synthetic stain caused the ~4x over-prediction.
  Without pooling, StainStress predicts the real PAD-D effect closely.

## Files
- k_henna_SP01_cal.json: real-D1 direction (-0.10, 0.39, 0.91).
- stress_nofurrow/, stress_cal/, stress_cal_nofurrow/ + stress_scores_* (PAD-D, SigLIP local; Qwen from Kaggle).
