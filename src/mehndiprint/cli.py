"""Command line entry point: `uv run mehndiprint <command> ...`

  make-card   / make-slates        printable PDFs for the capture session
  session                          ingest + crop + colorimetry for all phones of one day, then a contact sheet
  contact-sheet                    grid image of one day's fingertip crops for a visual check
  attendify-gate                   pass rate of Attendify's deployed capture coach on 'lens' photos
  ingest                           raw phone photos -> labelled, metadata-free images
  crop                             fingertip crops for one ingested session
  colorimetry                      card-corrected CIELAB / ITA / Delta-E00 for one session
  score-padd / score-siglip        one-class DINOv2 and zero-shot SigLIP2 scores
  train-pada                       supervised PAD-A (see pad_a.py for options, incl. --mitigation M0-M4)
  stain fit|stress|remove          henna stain model, StainStress synthetic test, M2 removal
  import-zip                       unpack a capture-app (PWA) zip into clean/D<day>/<phone>/
  match genuine|impostor|quality|summary   E4 matching: Attendify (deployed) or SourceAFIS (--extra match)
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


def cmd_session(a):
    """ingest + crop + colorimetry + Attendify gate for every phone folder of one day."""
    import pandas as pd
    from mehndiprint.capture.ingest import ingest_folder
    from mehndiprint.hands import HandDetector
    from mehndiprint.pilot import colorimetry_session, crop_session
    root = Path(a.root)
    raw_day, clean_day = root / "raw" / f"D{a.day}", root / "clean" / f"D{a.day}"
    phones = sorted({p.name for d in (raw_day, clean_day) if d.exists() for p in d.iterdir() if p.is_dir()})
    if not phones:
        raise SystemExit(f"no phone folders in {raw_day} or {clean_day}")
    det = HandDetector(num_hands=2)
    for phone in phones:
        out = clean_day / phone
        if (raw_day / phone).exists():  # QR-slate route: ingest raw photos
            rows = ingest_folder(raw_day / phone, out, a.subject, a.day, phone)
        else:                            # capture-app route: already labelled (import-zip)
            rows = list(range(len(pd.read_csv(out / "manifest.csv"))))
        crops = crop_session(out / "manifest.csv", a.treated_hand, root, det)
        _, pairs = colorimetry_session(out / "manifest.csv", a.treated_hand, root, det)
        gate = _gate(out / "manifest.csv", a.treated_hand, root)
        n_ok = int(crops.ok.sum()) if len(crops) else 0
        print(f"[D{a.day} {phone}] photos={len(rows)} crops ok={n_ok}/{len(crops)} "
              f"colour pairs={len(pairs)}" + (f" median dE00={pairs.de00.median():.1f}" if len(pairs) else "")
              + (f" attendify-gate pass={gate.passed.mean():.0%} of {len(gate)}" if len(gate) else ""))
        if len(crops) and n_ok < len(crops):
            print("   failures:", crops[crops.ok == 0].fail_reason.value_counts().to_dict())
    cmd_contact_sheet(a)


def _gate(manifest: Path, treated_hand: str, root: Path):
    from mehndiprint.attendify_gate import gate_session
    from mehndiprint.pilot import _merge_csv
    gate = gate_session(manifest, treated_hand)
    if len(gate):
        _merge_csv(gate, root / "attendify_gate.csv", "image_id")
    return gate


def cmd_attendify_gate(a):
    """Summary of Attendify's deployed capture-gate pass rate on the 'lens' photos."""
    import pandas as pd
    from mehndiprint.attendify_gate import summarize
    path = Path(a.root) / "attendify_gate.csv"
    if not path.exists():
        raise SystemExit("no lens photos processed yet (run `session` first)")
    print(summarize(pd.read_csv(path)).round(3).to_string(index=False))


def cmd_contact_sheet(a):
    """Grid of the day's crops (rows: hand/finger, columns: photos) for a visual check."""
    import cv2
    import numpy as np
    import pandas as pd
    root = Path(a.root)
    c = pd.read_csv(root / "crops_manifest.csv")
    c = c[(c.day == a.day) & (c.ok == 1)].sort_values(["hand", "finger", "phone", "torch", "repeat"])
    if c.empty:
        print("no crops for this day")
        return
    tiles, H, W = [], 190, 126
    for (hand, finger), g in c.groupby(["hand", "finger"], sort=False):
        row = [cv2.resize(cv2.imread(p), (W, H)) for p in g.path.head(12)]
        row += [np.zeros((H, W, 3), np.uint8)] * (12 - len(row))
        label = np.zeros((H, 90, 3), np.uint8)
        cv2.putText(label, hand, (8, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.putText(label, finger, (4, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(np.hstack([label] + row))
    out = root / f"contact_sheet_D{a.day}.jpg"
    cv2.imwrite(str(out), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(out)


def cmd_import_zip(a):
    """Unpack a PWA export (<subject>_D<day>_<phone>.zip) into clean/D<day>/<phone>/ for `crop` / `session`."""
    import zipfile
    import pandas as pd
    with zipfile.ZipFile(a.zip) as z:
        man = pd.read_csv(z.open("manifest.csv"))
        day, phone = int(man.day.iloc[0]), str(man.phone.iloc[0])
        out = Path(a.root) / "clean" / f"D{day}" / phone
        out.mkdir(parents=True, exist_ok=True)
        for name in z.namelist():
            if "/" in name or "\\" in name or name.startswith(".."):
                raise SystemExit(f"unexpected path in zip: {name}")
            z.extract(name, out)
    print(f"{len(man)} photos -> {out}")
    print(f"next: uv run mehndiprint session --day {day}")


def _pilot_tables(root: Path):
    import pandas as pd
    from mehndiprint.pad.data import load_colfispoof
    from mehndiprint.pilot import attach_dose
    crops = pd.read_csv(root / "crops_manifest.csv")
    crops = attach_dose(crops[crops.ok == 1], root)
    crops["label"] = 1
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

    for name, fn in (("session", cmd_session), ("contact-sheet", cmd_contact_sheet)):
        s = sub.add_parser(name)
        s.add_argument("--day", type=int, required=True)
        s.add_argument("--root", default=str(SELFPILOT_DIR))
        s.add_argument("--subject", default="SP01")
        s.add_argument("--treated-hand", default="L")
        s.set_defaults(f=fn)

    for name, fn in (("score-padd", cmd_score_padd), ("score-siglip", cmd_score_siglip)):
        s = sub.add_parser(name)
        s.add_argument("--root", default=str(SELFPILOT_DIR))
        s.set_defaults(f=fn)

    s = sub.add_parser("attendify-gate")
    s.add_argument("--root", default=str(SELFPILOT_DIR))
    s.set_defaults(f=cmd_attendify_gate)

    s = sub.add_parser("train-pada", add_help=False)
    s.set_defaults(f=None)
    s = sub.add_parser("stain", add_help=False)
    s.set_defaults(f=None)
    s = sub.add_parser("match", add_help=False)
    s.set_defaults(f=None)

    s = sub.add_parser("import-zip")
    s.add_argument("zip")
    s.add_argument("--root", default=str(SELFPILOT_DIR))
    s.set_defaults(f=cmd_import_zip)

    s = sub.add_parser("g0")
    s.add_argument("--root", default=str(SELFPILOT_DIR))
    s.add_argument("--day", type=int, default=1)
    s.set_defaults(f=cmd_g0)

    args, rest = p.parse_known_args(argv)
    if args.cmd == "train-pada":
        from mehndiprint.pad import pad_a
        return pad_a.main(rest)
    if args.cmd == "stain":
        from mehndiprint.stain import cli as stain_cli
        return stain_cli.main(rest)
    if args.cmd == "match":
        from mehndiprint.match import cli as match_cli
        return match_cli.main(rest)
    if rest:
        p.error(f"unrecognized arguments: {rest}")
    args.f(args)


if __name__ == "__main__":
    main()
