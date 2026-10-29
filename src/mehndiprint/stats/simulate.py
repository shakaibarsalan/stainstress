"""Simulated score tables with a known henna effect, for testing the analysis code.

Bona fide score = subject + finger + phone + torch effects + noise
                  - effect * dose(day) on treated, stainable fingers after day 0.
Dose fades exponentially (half-life `half_life` days) from `de_d1` Delta-E00 at day 1.
Optional extra structure (all off by default): a per-subject random treated-hand slope
(`arm_sd`), a subject:finger effect (`finger_sd`) and a per-subject multiplicative dose
factor (log-normal, `dose_cv`), which makes the stain dose differ between subjects.
"""

import numpy as np
import pandas as pd

from mehndiprint.schema import DAYS, STAINABLE_FINGERS


def simulate_cohort(n_subjects: int = 40, effect: float = 0.15, de_d1: float = 12.0, half_life: float = 4.0,
                    repeats: int = 3, phones=("P1", "P2", "P3"), seed: int = 0, system: str = "SIM",
                    arm_sd: float = 0.0, finger_sd: float = 0.0, dose_cv: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    finger_fx = {"thumb": 0.0, "index": 0.02, "middle": 0.0, "ring": -0.01, "little": -0.03}
    for s in range(n_subjects):
        subj = f"S{s:03d}"
        treated_hand = "L" if rng.random() < 0.5 else "R"
        s_fx = rng.normal(0, 0.05)
        arm_fx = rng.normal(0, arm_sd) if arm_sd else 0.0
        sf_fx = {(h, f): rng.normal(0, finger_sd) if finger_sd else 0.0
                 for h in ("L", "R") for f in ("thumb",) + STAINABLE_FINGERS}
        s_dose = float(np.exp(rng.normal(0, dose_cv))) if dose_cv else 1.0
        for day in DAYS:
            dose = 0.0 if day == 0 else s_dose * de_d1 * 0.5 ** ((day - 1) / half_life)
            for hand in ("L", "R"):
                for finger in ("thumb",) + STAINABLE_FINGERS:
                    treated = hand == treated_hand and finger in STAINABLE_FINGERS
                    for phone in phones:
                        for torch in ("off", "on"):
                            for r in range(repeats):
                                mu = 0.80 + s_fx + finger_fx[finger] + (0.02 if torch == "on" else 0)
                                mu += sf_fx[(hand, finger)] + arm_fx * (hand == treated_hand)
                                mu -= effect * (dose / de_d1) * treated
                                rows.append({
                                    "image_id": f"{subj}_D{day}_{phone}_{hand}_{finger}_{torch}_r{r}",
                                    "subject": subj, "session": f"D{day}", "day": day, "hand": hand,
                                    "finger": finger, "treated": int(treated), "phone": phone, "torch": torch,
                                    "repeat": r, "dose": dose if treated else 0.0, "system": system,
                                    "variant": "sim", "seed": seed, "score": mu + rng.normal(0, 0.08),
                                })
    return pd.DataFrame(rows)


def simulate_attacks(n: int = 2000, seed: int = 0, system: str = "SIM") -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    return pd.DataFrame({
        "image_id": [f"A{i}" for i in range(n)], "pai": rng.choice(["ds_brown", "playdoh", "printout"], n),
        "loo_group": "sim", "partition": "valid", "system": system, "variant": "sim", "seed": seed,
        "score": rng.normal(0.45, 0.12, n),
    })
