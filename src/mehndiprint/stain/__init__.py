"""Henna stain model, synthetic staining (StainStress), stain removal and PAD mitigations.

  model.py        Beer-Lambert OD model: k_henna fit, dose estimate, fade fit, DEFAULT_K_HENNA
  synth.py        dose field (smooth base x furrow pooling), apply_stain, stain_to_target
  remove.py       M2 test-time stain removal, M5 condition detector
  mitigations.py  M1 stain augmentation, M4 grayscale, M5 condition-aware threshold, compose
  stress.py       StainStress runner over a crops manifest
  cli.py          python -m mehndiprint.stain.cli fit|stress|remove
"""

from mehndiprint.stain.model import (  # noqa: F401
    DEFAULT_K_HENNA, HEMOGLOBIN_OD, MELANIN_OD, estimate_dose, fit_fade, fit_henna_vector, load_k,
)
