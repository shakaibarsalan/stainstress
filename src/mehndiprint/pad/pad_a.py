"""PAD-A: supervised CNN (timm, ImageNet init) trained on COLFISPOOF attacks vs bona fide.

Variant M0 (no mitigation): geometric augmentation only. No hue / saturation
jitter, because colour invariance is itself a mitigation (M1/M4) we test later.

Runs on CPU for the self-pilot (MobileNetV3-S, ~7k images) and on Kaggle GPU
for the main study. Writes model.pt, attack_scores.csv and bonafide_scores.csv.
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mehndiprint.pad.data import ImageTable, load_bonafide_manifest, load_colfispoof


def geometric_augment(rng: random.Random):
    def f(img):
        if rng.random() < 0.5:
            img = cv2.flip(img, 1)
        h, w = img.shape[:2]
        ang = rng.uniform(-8, 8)
        sc = rng.uniform(0.92, 1.08)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        if rng.random() < 0.3:
            img = cv2.GaussianBlur(img, (3, 3), 0)
        return img
    return f


def set_seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(table, batch_size, sampler=None, shuffle=False, workers=0):
    import torch
    from torch.utils.data import DataLoader

    def collate(b):
        x = torch.from_numpy(np.stack([t[0] for t in b]))
        y = torch.from_numpy(np.array([t[1] for t in b]))
        idx = [t[2] for t in b]
        return x, y, idx

    return DataLoader(table, batch_size=batch_size, sampler=sampler, shuffle=shuffle and sampler is None,
                      num_workers=workers, collate_fn=collate)


@np.errstate(all="ignore")
def score(model, table, device, batch_size=64, workers=0) -> np.ndarray:
    import torch
    model.eval()
    out = np.zeros(len(table), np.float64)
    with torch.no_grad():
        for x, _, idx in make_loader(table, batch_size, workers=workers):
            p = torch.sigmoid(model(x.to(device)).squeeze(1)).cpu().numpy()
            out[idx] = p
    return out


def train(args) -> Path:
    import torch
    import timm
    from torch.utils.data import WeightedRandomSampler

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    att = load_colfispoof(args.protocol)
    bona = load_bonafide_manifest(Path(args.bonafide))
    if "ok" in bona.columns:
        bona = bona[bona.ok == 1].reset_index(drop=True)
    if args.limit_attacks:
        att = att.groupby("split", group_keys=False).apply(
            lambda g: g.sample(min(len(g), args.limit_attacks), random_state=args.seed))
    if "split" not in bona.columns:
        raise ValueError("bona fide manifest needs a 'split' column (train / valid / test)")

    tr = pd.concat([att[att.split == "train"], bona[bona.split == "train"]], ignore_index=True)
    rng = random.Random(args.seed)
    train_table = ImageTable(tr, augment=geometric_augment(rng))
    # balanced classes: each class gets half the sampling mass
    w = np.where(tr["label"].to_numpy() == 1, 0.5 / max(1, tr.label.sum()), 0.5 / max(1, (1 - tr.label).sum()))
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(tr), replacement=True)

    model = timm.create_model(args.arch, pretrained=True, num_classes=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(tr) / args.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    lossf = torch.nn.BCEWithLogitsLoss()

    log = []
    for ep in range(args.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y, _ in make_loader(train_table, args.batch_size, sampler=sampler, workers=args.workers):
            x, y = x.to(device), y.to(device)
            loss = lossf(model(x).squeeze(1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(y)
            n += len(y)
        log.append({"epoch": ep, "train_loss": tot / n})
        print(json.dumps(log[-1]), flush=True)

    torch.save(model.state_dict(), out / "model.pt")
    variant = args.variant
    rows = []
    eval_att = att[att.split.isin(["valid", "test"])]
    s = score(model, ImageTable(eval_att), device, workers=args.workers)
    pd.DataFrame({
        "image_id": eval_att.image_id.values, "pai": eval_att.pai.values, "loo_group": eval_att.loo_group.values,
        "partition": eval_att.split.values, "system": "PAD-A", "variant": variant, "seed": args.seed, "score": s,
    }).to_csv(out / "attack_scores.csv", index=False)
    s = score(model, ImageTable(bona), device, workers=args.workers)
    bona_out = bona.copy()
    bona_out["system"], bona_out["variant"], bona_out["seed"], bona_out["score"] = "PAD-A", variant, args.seed, s
    bona_out.to_csv(out / "bonafide_scores.csv", index=False)
    (out / "train_log.json").write_text(json.dumps({"args": vars(args), "log": log}, indent=1))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bonafide", required=True, help="crops manifest CSV with a split column")
    p.add_argument("--out", required=True)
    p.add_argument("--protocol", default="baseline")
    p.add_argument("--arch", default="mobilenetv3_small_100")
    p.add_argument("--variant", default="v0-M0")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--limit-attacks", type=int, default=0, help="per split, for smoke tests")
    train(p.parse_args(argv))


if __name__ == "__main__":
    main()
