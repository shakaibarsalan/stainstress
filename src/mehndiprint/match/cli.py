"""E4 matching CLI: `python -m mehndiprint.match.cli <command> --crops crops_manifest.csv ...`

  genuine    D0-enrolled genuine comparisons (D0 leave-one-out + every later-day probe)
  impostor   cross-subject comparisons, same finger position and phone (none for one subject)
  quality    Attendify's production quality gate per crop (feeds the FTA analysis)
  nfiq2      NIST NFIQ 2 per crop (needs the nfiq2 executable on PATH or NFIQ2_EXE)
  summary    FNMR@FMR, EER, DiD MixedLM, TOST, FTA McNemar, per-day pilot table

Default outputs sit next to the manifest: match/<matcher>/{genuine,impostor,summary}.csv,
match/quality.csv. A .json with provenance (or the full summary) is written beside each CSV.
SourceAFIS needs Java 11+ and JPype: `uv run --with jpype1 python -m mehndiprint.match.cli ...`.
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def _default(a, name: str) -> Path:
    base = Path(a.crops).parent / "match"
    return base / f"{name}.csv" if name == "quality" else base / a.matcher / f"{name}.csv"


def _write(df: pd.DataFrame, out: Path, meta: dict):
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print(out)


def _read(path):
    return pd.read_csv(path) if path and Path(path).exists() else None


def cmd_genuine(a):
    from mehndiprint.match import protocol
    crops = pd.read_csv(a.crops)
    m = protocol.make_matcher(a.matcher)
    df = protocol.run_genuine(crops, m, include_d0=not a.no_d0, progress=True)
    missing = df.attrs.get("not_enrolled", [])
    if missing:
        print(f"{len(missing)} probes skipped: no usable D0 enrolment for that finger/phone")
    _write(df, Path(a.out or _default(a, "genuine")),
           {"provenance": m.provenance, "n": len(df), "not_enrolled": missing, "include_d0": not a.no_d0})


def cmd_impostor(a):
    from mehndiprint.match import protocol
    crops = pd.read_csv(a.crops)
    days = tuple(int(x) for x in a.probe_days.split(","))
    if protocol.usable(crops)["subject"].nunique() < 2:  # no matcher start-up needed
        df, meta = pd.DataFrame(columns=protocol.SCORE_COLUMNS + protocol.EXTRA_COLUMNS), {}
        print(protocol.FLAG_SINGLE_SUBJECT)
    else:
        m = protocol.make_matcher(a.matcher)
        df = protocol.run_impostor(crops, m, probe_days=days, max_pairs=a.max_pairs, seed=a.seed, progress=True)
        meta = {"provenance": m.provenance, "n_candidate_pairs": df.attrs.get("n_candidate_pairs")}
    _write(df, Path(a.out or _default(a, "impostor")),
           {**meta, "n": len(df), "probe_days": days, "flag": df.attrs.get("flag", "") or
            ("" if len(df) else protocol.FLAG_SINGLE_SUBJECT)})


def cmd_quality(a):
    from mehndiprint.match import protocol
    from mehndiprint.match.attendify import AttendifyMatcher
    m = AttendifyMatcher()
    df = protocol.quality_table(pd.read_csv(a.crops), m)
    print(f"passed {int(df['passed'].sum())}/{len(df)}" if len(df) else "no crops")
    _write(df, Path(a.out or _default(a, "quality")), {"provenance": m.provenance, "n": len(df)})


def cmd_nfiq2(a):
    from mehndiprint.match import quality
    df = quality.nfiq2_table(pd.read_csv(a.crops))
    print(f"scored {int(df['nfiq2'].notna().sum())}/{len(df)}" if len(df) else "no crops")
    out = Path(a.out or Path(a.crops).parent / "match" / "nfiq2.csv")
    _write(df, out, {"tool": quality.nfiq2_exe(), "n": len(df)})


def cmd_summary(a):
    from mehndiprint.match import metrics
    crops = pd.read_csv(a.crops)
    gen = _read(a.genuine or _default(a, "genuine"))
    if gen is None:
        raise SystemExit(f"no genuine scores at {a.genuine or _default(a, 'genuine')}: run `genuine` first")
    imp = _read(a.impostor or _default(a, "impostor"))
    qual = _read(a.quality or _default(a, "quality"))
    s = metrics.summarize(gen, imp, crops, qual, fmr=a.fmr, day=a.day, n_boot=a.n_boot)
    out = Path(a.out or _default(a, "summary"))
    out.parent.mkdir(parents=True, exist_ok=True)
    pilot = pd.DataFrame(s["pilot_by_day"])
    pilot.to_csv(out, index=False)
    out.with_suffix(".json").write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(pilot.round(3).to_string(index=False))
    for k in ("impostor_flag", "threshold", "tost_fnmr", "tost_score_shift", "fta_post"):
        if k in s:
            print(f"{k}: {json.dumps(s[k], default=str)}")
    print("did:", json.dumps(s["did_model"].get("did"), default=str), s["did_model"].get("flag", ""))
    print(out, out.with_suffix(".json"))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m mehndiprint.match.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("genuine", cmd_genuine), ("impostor", cmd_impostor),
                     ("quality", cmd_quality), ("nfiq2", cmd_nfiq2), ("summary", cmd_summary)):
        s = sub.add_parser(name)
        s.add_argument("--crops", required=True, help="crops_manifest.csv")
        s.add_argument("--matcher", choices=["attendify", "sourceafis"], default="attendify")
        s.add_argument("--out")
        s.set_defaults(f=fn)
        if name == "genuine":
            s.add_argument("--no-d0", action="store_true", help="skip D0 leave-one-out baseline probes")
        if name == "impostor":
            s.add_argument("--probe-days", default="0", help="comma list; default D0 (unstained)")
            s.add_argument("--max-pairs", type=int)
            s.add_argument("--seed", type=int, default=0)
        if name == "summary":
            s.add_argument("--genuine")
            s.add_argument("--impostor")
            s.add_argument("--quality")
            s.add_argument("--fmr", type=float, default=1e-3)
            s.add_argument("--day", type=int, default=1, help="primary post day for TOST")
            s.add_argument("--n-boot", type=int, default=10000)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
