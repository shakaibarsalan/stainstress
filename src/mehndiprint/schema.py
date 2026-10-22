"""Long-format score tables shared by every experiment.

Convention for every PAD system: a HIGHER score means MORE bona fide (live).
A sample is accepted as bona fide when score >= threshold.
"""

import pandas as pd

# One row per (bona fide image, system, variant, seed).
BONAFIDE_COLUMNS = [
    "image_id", "subject", "session", "day", "hand", "finger", "treated",
    "phone", "torch", "repeat", "dose", "system", "variant", "seed", "score",
]

# One row per (attack image, system, variant, seed); used to set thresholds.
ATTACK_COLUMNS = [
    "image_id", "pai", "loo_group", "partition", "system", "variant", "seed", "score",
]

HANDS = ("L", "R")
FINGERS = ("thumb", "index", "middle", "ring", "little")
STAINABLE_FINGERS = ("index", "middle", "ring", "little")  # thumbs stay unstained (placebo)
DAYS = (0, 1, 3, 7, 14)


def validate(df: pd.DataFrame, columns: list[str], name: str = "table") -> pd.DataFrame:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")
    if df["score"].isna().any():
        raise ValueError(f"{name} has NaN scores")
    return df


def validate_bonafide(df: pd.DataFrame) -> pd.DataFrame:
    validate(df, BONAFIDE_COLUMNS, "bona fide scores")
    bad_hand = set(df["hand"]) - set(HANDS)
    bad_finger = set(df["finger"]) - set(FINGERS)
    if bad_hand or bad_finger:
        raise ValueError(f"unknown hand {bad_hand} or finger {bad_finger}")
    return df


def validate_attack(df: pd.DataFrame) -> pd.DataFrame:
    return validate(df, ATTACK_COLUMNS, "attack scores")
