"""PAD-D: one-class detector on frozen DINOv2 patch features (PatchCore-style).

Only bona fide images are used to build the memory bank, so this family never
sees an attack during training. Image anomaly = max over patches of the distance
to the nearest bank patch; bona fide score = -anomaly (higher = more live).
"""

import numpy as np
import pandas as pd

from mehndiprint.pad.data import ImageTable

DEFAULT_MODEL = "facebook/dinov2-small"


class DinoPatchScorer:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None, bank_size: int = 20000,
                 seed: int = 0):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.bank_size = bank_size
        self.rng = np.random.default_rng(seed)
        self.bank = None

    def patch_features(self, table: ImageTable, batch_size: int = 32) -> list[np.ndarray]:
        torch = self.torch
        feats = []
        with torch.no_grad():
            for i in range(0, len(table), batch_size):
                x = torch.from_numpy(np.stack([table[j][0] for j in range(i, min(i + batch_size, len(table)))]))
                h = self.model(pixel_values=x.to(self.device)).last_hidden_state[:, 1:]  # drop CLS
                h = torch.nn.functional.normalize(h, dim=-1)
                feats.extend(h.cpu().numpy())
        return feats

    def fit(self, bona_table: ImageTable):
        bank = np.concatenate(self.patch_features(bona_table))
        if len(bank) > self.bank_size:  # random subsample (a greedy coreset is a later upgrade)
            bank = bank[self.rng.choice(len(bank), self.bank_size, replace=False)]
        self.bank = self.torch.from_numpy(bank).to(self.device)
        return self

    def score(self, table: ImageTable, batch_size: int = 32) -> np.ndarray:
        torch = self.torch
        out = []
        for f in self.patch_features(table, batch_size):
            d = torch.cdist(torch.from_numpy(f).to(self.device), self.bank)  # (patches, bank)
            out.append(-float(d.min(dim=1).values.max()))
        return np.array(out)


def run(bona_train: pd.DataFrame, bona_eval: pd.DataFrame, attacks: pd.DataFrame, seed: int = 0,
        variant: str = "v0", model_name: str = DEFAULT_MODEL) -> tuple[pd.DataFrame, pd.DataFrame]:
    sc = DinoPatchScorer(model_name, seed=seed).fit(ImageTable(bona_train))
    a = attacks.copy()
    a["score"] = sc.score(ImageTable(attacks))
    b = bona_eval.copy()
    b["score"] = sc.score(ImageTable(bona_eval))
    for df in (a, b):
        df["system"], df["variant"], df["seed"] = "PAD-D", variant, seed
    return a, b
