# StainStress and mitigation results (21 Nov 2026)

## Step 1: stain model
`stain fit` was fitted on SP01 crops, D1-D7, using treated (L) vs control (R) pairs: 96 pairs.
- The direction agrees with the literature henna prior: cos = 0.999.
- The model includes a remover block (M2) and a detector.
- File: `stain/k_henna_SP01.json`.

## Step 2: StainStress
200 unstained SP01 crops were stained synthetically at dE00 levels 2, 4, 6, 8, 12 and 16, giving 1,200 images.
BPCER at APCER 5 % (threshold from COLFISPOOF baseline/valid), on test-split sources only (n = 140):

| dE00 | PAD-D | PAD-E-qwen | PAD-E-siglip2 |
|---|---|---|---|
| 0 | 5.0 | 11.4 | 5.0 |
| 2 | 9.3 | 5.7 | 6.4 |
| 4 | 17.1 | 9.3 | 9.3 |
| 6 | 22.9 | 14.3 | 9.3 |
| 8 | 37.1 | 17.9 | 7.1 |
| 12 | 55.0 | 27.1 | 6.4 |
| 16 | 60.7 | 43.6 | 7.9 |

- PAD-D and Qwen show a clear dose-response. SigLIP is essentially henna-invariant.
- Caveat: on real D1 henna (mirror dE00 about 10) PAD-D BPCER was 17 % (4/24). The synthetic model predicts about 45 % at that dose. Either the synthetic stain is harsher than real henna, or the two dE scales differ. This is Step 4 (calibration).
- Raw scores: `stain/stress_scores/`.

## Step 3: PAD-A mitigations
Kaggle `mehndiprint-pada-mitigations` v1: 43.6 min, 30 runs, each mean over 3 seeds.
Metrics are BPCER at APCER 5 % (valid threshold). Synthetic levels 12 and 16 come from StainStress.
`real tr1` is the real henna crops (D1-D7); `real tr0` is the real control crops.

| arch | mit | APCER test | real tr0 | real tr1 | synth 8 | synth 12 | synth 16 |
|---|---|---|---|---|---|---|---|
| MobileNetV3-S | M0 none | 5.4 | 13.6 | 4.9 | 9.0 | 39.7 | 70.0 |
| | M1 stain aug | 4.8 | 9.1 | 3.5 | 0.0 | 0.0 | 0.3 |
| | M2 removal | 4.7 | 11.4 | 6.9 | 7.7 | 21.0 | 51.5 |
| | M3 aug + removal | 5.1 | 6.7 | 5.6 | 1.5 | 4.0 | 9.2 |
| | M4 grayscale | 5.3 | 13.6 | 7.3 | 11.7 | 23.5 | 50.3 |
| ResNet50 | M0 none | 5.0 | 6.9 | 4.5 | 21.3 | 58.7 | 79.2 |
| | M1 | 4.9 | 6.7 | 4.9 | 0.5 | 0.2 | 0.3 |
| | M2 | 5.3 | 4.8 | 4.5 | 10.2 | 36.8 | 60.3 |
| | M3 | 5.2 | 8.3 | 4.2 | 1.2 | 1.5 | 1.5 |
| | M4 | 5.4 | 10.2 | 4.9 | 10.7 | 39.3 | 81.0 |

Reading:
- M1 (stain augmentation in training) removes the synthetic effect almost completely: 70-79 % falls to under 1 %. APCER stays at 5 %, so attack detection is not weakened.
- This is partly circular: M1 augments with the same stain physics used for the test images. Real henna is the honest test, and there n = 24 crops per cell and real-henna BPCER is low for every variant (3.5-7.3 %), so it cannot separate the mitigations.
- M2 (removal) helps only partly. M4 (grayscale) does not help: the henna signal is in luminance/texture as well, not only in hue.
- A real-henna test needs more stained data: self rounds 2-3 now, participants after RESC.
