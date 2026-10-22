"""Command line entry point: `uv run mehndiprint <command> ...`

  make-card   / make-slates        printable PDFs for the capture session
  ingest                           raw phone photos -> labelled, metadata-free images
  crop                             fingertip crops for one ingested session
  colorimetry                      card-corrected CIELAB / ITA / Delta-E00 for one session
  score-padd / score-siglip        one-class DINOv2 and zero-shot SigLIP2 scores
  train-pada                       supervised PAD-A (see pad_a.py for options)
  g0                               self-pilot go / no-go report
"""

import argparse
import json
from pathlib import Path

from mehndiprint.paths import SELFPILOT_DIR


def cmd_make_card(a):
    from mehndiprint.colorimetry import card
    import cv2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    card.write_pdf(out / "colour_card_A4.pdf")
    cv2.imwrite(str(out / "colour_card_preview.png"), cv2.cvtColor(card.render_raster(4), cv2.COLOR_RGB2BGR))
    print(out / "colour_card_A4.pdf")


def cmd_make_slates(a):
    from mehndiprint.capture import slates
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    slates.write_pdf(out / "slates_A4.pdf")
    print(out / "slates_A4.pdf")


def cmd_ingest(a):
    from mehndiprint.capture.ingest import ingest_folder
    raw = Path(a.raw) if a.raw else SELFPILOT_DIR / "raw" / f"D{a.day}" / a.phone
    out = Path(a.out) if a.out else SELFPILOT_DIR / "clean" / f"D{a.day}" / a.phone
    rows = ingest_folder(raw, out, a.subject, a.day, a.phone)
    blocks = {}
    for r in rows:
        k = f"{r.hand or 'both'} {r.shot} flash-{r.torch or 'na'}"
        blocks[k] = blocks.get(k, 0) + 1
    print(json.dumps({"labelled_photos": len(rows), "blocks": blocks, "manifest": str(out / "manifest.csv")}, indent=1))


def _manifest(a):
    return Path(a.manifest) if a.manifest else SELFPILOT_DIR / "clean" / f"D{a.day}" / a.phone / "manifest.csv"


def cmd_crop(a):
    from mehndiprint.pilot import crop_session
    df = crop_session(_manifest(a), a.treated_hand)
    print(df.groupby(["hand", "finger"])["ok"].agg(["sum", "count"]).to_string())
    bad = df[df.ok == 0]
    if len(bad):
        print("failures:", bad["fail_reason"].value_counts().to_dict())


def cmd_colorimetry(a):
    from mehndiprint.pilot import colorimetry_session
    f, p = colorimetry_session(_manifest(a), a.treated_hand)
    print(p.to_string() if len(p) else f"no mirror pairs measured ({len(f)} finger rows)")


def _pilot_tables(root: Path):
    import pandas as pd
    from mehndiprint.pad.data import load_colfispoof
    from mehndiprint.pilot import attach_dose
    crops = pd.read_csv(root / "crops_manifest.csv")
    crops = attach_dose(crops[crops.ok == 1], root)
    att = load_colfispoof("baseline")
    return crops, att


def _save(system: str, att, bona, root: Path):
    d = root / "scores" / system
    d.mkdir(parents=True, exist_ok=True)
    att = att.rename(columns={"split": "partition"})
    att[["image_id", "pai", "loo_group", "partition", "system", "variant", "seed", "score"]].to_csv(
        d / "attack_scores.csv", index=False)
    bona.to_csv(d / "bonafide_scores.csv", index=False)
    print(d)


def cmd_score_padd(a):
    from mehndiprint.pad import pad_d
    root = Path(a.root)
    crops, att = _pilot_tables(root)
    att = att[att.split == "valid"]
    a_df, b_df = pad_d.run(crops[crops.split == "train"], crops[crops.split == "test"], att, variant="v0")
    _save("PAD-D", a_df, b_df, root)


def cmd_score_siglip(a):
    from mehndiprint.pad import pad_e
    root = Path(a.root)
    crops, att = _pilot_tables(root)
    att = att[att.split == "valid"]
    a_df, b_df = pad_e.run(pad_e.SiglipZeroShot(), crops[crops.split == "test"], att, "PAD-E-siglip2")
    _save("PAD-E-siglip2", a_df, b_df, root)


def cmd_g0(a):
    import pandas as pd
    from mehndiprint.pilot import dose_by_day, load_scores
    from mehndiprint.stats import g0
    root = Path(a.root)
    att, bona = load_scores(root)
    att = att[att.partition == "valid"]
    eff = g0.system_effects(bona, att, day=a.day)
    dose = dose_by_day(root).groupby("day")["de00"].median()
    crops = pd.read_csv(root / "crops_manifest.csv")
    stained = crops[(crops.treated == 1) & (crops.day > 0)]
    seg = float(stained.ok.mean()) if len(stained) else 0.0
    dec = g0.decide(eff, float(dose.get(1, 0.0)), float(dose.get(7, 0.0)), seg)
    md = g0.report_markdown(eff, dec)
    (root / "g0_report.md").write_text(md, encoding="utf-8")
    print(md)


def main(argv=None):
    p = argparse.ArgumentParser(prog="mehndiprint", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("make-card")
    s.add_argument("--out", default="print")
    s.set_defaults(f=cmd_make_card)
    s = sub.add_parser("make-slates")
    s.add_argument("--out", default="print")
    s.set_defaults(f=cmd_make_slates)

    s = sub.add_parser("ingest")
    s.add_argument("--day", type=int, required=True)
    s.add_argument("--phone", required=True, help="P1 (own phone) or P2 (borrowed phone)")
    s.add_argument("--subject", default="SP01")
    s.add_argument("--raw")
    s.add_argument("--out")
    s.set_defaults(f=cmd_ingest)

    for name, fn in (("crop", cmd_crop), ("colorimetry", cmd_colorimetry)):
        s = sub.add_parser(name)
        s.add_argument("--day", type=int)
        s.add_argument("--phone")
        s.add_argument("--manifest")
        s.add_argument("--treated-hand", default="L")
        s.set_defaults(f=fn)

    for name, fn in (("score-padd", cmd_score_padd), ("score-siglip", cmd_score_siglip)):
        s = sub.add_parser(name)
        s.add_argument("--root", default=str(SELFPILOT_DIR))
        s.set_defaults(f=fn)

    s = sub.add_parser("train-pada", add_help=False)
    s.set_defaults(f=None)

    s = sub.add_parser("g0")
    s.add_argument("--root", default=str(SELFPILOT_DIR))
    s.add_argument("--day", type=int, default=1)
    s.set_defaults(f=cmd_g0)

    args, rest = p.parse_known_args(argv)
    if args.cmd == "train-pada":
        from mehndiprint.pad import pad_a
        return pad_a.main(rest)
    if rest:
        p.error(f"unrecognized arguments: {rest}")
    args.f(args)


if __name__ == "__main__":
    main()
