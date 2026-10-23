"""PAD-A: supervised CNN (timm, ImageNet init) trained on COLFISPOOF attacks vs bona fide.

Variant M0 (no mitigation): geometric augmentation only. No hue / saturation
jitter, because colour invariance is itself a mitigation we test:
  M1 stain augmentation of bona fide training crops, M2 test-time stain removal,
  M3 = M1 + M2, M4 grayscale input (see mehndiprint.stain). M5 (condition-aware
  threshold) is calibrated offline from the score tables.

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
    if "dose" not in bona.columns:  # colorimetry_pairs.csv sits next to the crops manifest
        from mehndiprint.pilot import attach_dose
        bona = attach_dose(bona, Path(args.bonafide).parent)
    if args.limit_attacks:  # (groupby.apply drops the key column in pandas 3)
        att = att.sample(frac=1.0, random_state=args.seed)
        att = att[att.groupby("split").cumcount() < args.limit_attacks]
    if "split" not in bona.columns:
        raise ValueError("bona fide manifest needs a 'split' column (train / valid / test)")

    tr = pd.concat([att[att.split == "train"], bona[bona.split == "train"]], ignore_index=True)
    rng = random.Random(args.seed)
    geo = geometric_augment(rng)
    stain_doc = None
    if args.stain_model:
        from mehndiprint.stain.model import load_model
        stain_doc = load_model(args.stain_model)
    test_tf = None
    if args.mitigation in ("M1", "M3"):
        from mehndiprint.stain import mitigations as mit
        k = stain_doc["k_henna"] if stain_doc else None
        sampler = mit.dose_sampler_from_pairs(args.dose_from) if args.dose_from else mit.uniform_dose_sampler(2, 16)
        m1 = mit.bona_fide_only(mit.stain_augment(rng, k, sampler, p=args.stain_p))
        train_table = mit.LabelledImageTable(tr, augment=mit.labelled(m1, geo))
    elif args.mitigation == "M4":
        from mehndiprint.stain import mitigations as mit
        train_table = ImageTable(tr, augment=mit.compose(mit.grayscale(), geo))
        test_tf = mit.grayscale()
    else:
        train_table = ImageTable(tr, augment=geo)
    if args.mitigation in ("M2", "M3"):
        from mehndiprint.stain.remove import StainRemover
        if not stain_doc or "remover" not in stain_doc:
            raise SystemExit("M2/M3 need --stain-model with a remover block (stain fit --unstained ...)")
        test_tf = StainRemover.from_dict(stain_doc["remover"])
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
            tot += loss.item() * len(y)
            n += len(y)
        log.append({"epoch": ep, "train_loss": tot / n})
        print(json.dumps(log[-1]), flush=True)

    torch.save(model.state_dict(), out / "model.pt")
    variant = args.variant
    rows = []
    eval_att = att[att.split.isin(["valid", "test"])]
    s = score(model, ImageTable(eval_att, augment=test_tf), device, workers=args.workers)
    pd.DataFrame({
        "image_id": eval_att.image_id.values, "pai": eval_att.pai.values, "loo_group": eval_att.loo_group.values,
        "partition": eval_att.split.values, "system": args.system, "variant": variant, "seed": args.seed, "score": s,
        "protocol": args.protocol,
    }).to_csv(out / "attack_scores.csv", index=False)
    s = score(model, ImageTable(bona, augment=test_tf), device, workers=args.workers)
    bona_out = bona.copy()
    bona_out["system"], bona_out["variant"], bona_out["seed"], bona_out["score"] = args.system, variant, args.seed, s
    bona_out["protocol"] = args.protocol
    bona_out.to_csv(out / "bonafide_scores.csv", index=False)
    (out / "train_log.json").write_text(json.dumps({"args": vars(args), "log": log}, indent=1))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bonafide", required=True, help="crops manifest CSV with a split column")
    p.add_argument("--out", required=True)
    p.add_argument("--protocol", default="baseline")
    p.add_argument("--arch", default="mobilenetv3_small_100")
    p.add_argument("--system", default="PAD-A", help="label in the score tables; use one label per architecture")
    p.add_argument("--variant", default="v0-M0")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--limit-attacks", type=int, default=0, help="per split, for smoke tests")
    p.add_argument("--mitigation", default="M0", choices=["M0", "M1", "M2", "M3", "M4"])
    p.add_argument("--stain-model", help="JSON from `mehndiprint stain fit` (M2/M3 need its remover block)")
    p.add_argument("--stain-p", type=float, default=0.5, help="M1: probability of staining a bona fide crop")
    p.add_argument("--dose-from", help="M1: colorimetry_pairs.csv of training-fold subjects for the dose distribution")
    train(p.parse_args(argv))


if __name__ == "__main__":
    main()
