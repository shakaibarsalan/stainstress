"""Filesystem locations. Biometric data never lives inside the repo.

Override the data root with the MEHNDIPRINT_DATA environment variable
(e.g. /kaggle/input/... on Kaggle).
"""

import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("MEHNDIPRINT_DATA", "mehndiprint-data"))

# COLFISPOOF ground-truth paths start with "COLFISPOOF/", so the images resolve
# against EXTERNAL; the partition CSVs sit inside the COLFISPOOF folder.
EXTERNAL = DATA_ROOT / "external"
COLFISPOOF_DIR = EXTERNAL / "COLFISPOOF"

MODELS_DIR = DATA_ROOT / "models"
SELFPILOT_DIR = DATA_ROOT / "selfpilot"

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
HAND_LANDMARKER_PATH = MODELS_DIR / "hand_landmarker.task"

# Attendify's AI service (the researcher's deployed product), used as a black-box
# quality gate and matcher. Conflict of interest is disclosed in the paper.
ATTENDIFY_AI_SERVICE = Path(
    os.environ.get("ATTENDIFY_AI_SERVICE", "attendify-ai-service")
)
