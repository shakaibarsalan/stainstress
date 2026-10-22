import numpy as np
import pandas as pd

from mehndiprint.schema import validate_attack, validate_bonafide
from mehndiprint.stats import analysis, g0, simulate


def test_simulated_tables_match_schema():
    validate_bonafide(simulate.simulate_cohort(n_subjects=3, repeats=1))
    validate_attack(simulate.simulate_attacks(100))


def test_primary_endpoint_detects_effect_and_not_null():
    att = simulate.simulate_attacks(3000)
    eff = analysis.primary_endpoint(simulate.simulate_cohort(30, effect=0.25, seed=1), att, n_boot=2000)
    null = analysis.primary_endpoint(simulate.simulate_cohort(30, effect=0.0, seed=2), att, n_boot=2000)
    assert eff.loc[0, "ci_lo"] > 0 and eff.loc[0, "p_wilcoxon"] < 0.001
    assert null.loc[0, "ci_lo"] <= 0 <= null.loc[0, "ci_hi"]


def test_holm_is_monotone():
    adj = analysis.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == 0.03 and adj["c"] == 0.06 and adj["b"] == 0.06


def test_did_mixed_model_sign():
    res = analysis.did_mixed_model(simulate.simulate_cohort(12, effect=0.2, repeats=1, phones=("P1",), seed=3))
    assert res.params["arm:post"] < 0
    assert res.pvalues["arm:post"] < 0.01


def _pilot(effect, seed=0):
    """One subject, left hand stained, three systems with sensitivity 1.0, 0.8 and 0."""
    b = simulate.simulate_cohort(1, effect=0.0, phones=("P1", "P2"), seed=seed)
    b["treated"] = ((b.hand == "L") & b.finger.isin(["index", "middle", "ring", "little"])).astype(int)
    tables = []
    for k, fx in enumerate((1.0, 0.8, 0.0)):
        x = b.copy()
        x["system"] = f"S{k}"
        x["score"] = x["score"] - effect * fx * x["treated"] * (x["day"] > 0)
        tables.append(x)
    att = pd.concat([simulate.simulate_attacks(1000, seed=k, system=f"S{k}") for k in range(3)])
    return pd.concat(tables), att


def test_g0_go_and_no_go():
    bona, att = _pilot(effect=0.3)
    eff = g0.system_effects(bona, att, day=1)
    d = g0.decide(eff, de00_d1=12, de00_d7=6, seg_success_stained=0.98)
    assert d["verdict"] == "GO", (d, eff)
    bona0, att0 = _pilot(effect=0.0, seed=5)
    eff0 = g0.system_effects(bona0, att0, day=1)
    assert g0.decide(eff0, 12, 6, 0.98)["verdict"] in ("NO-GO", "INTERMEDIATE")
    assert g0.decide(eff, de00_d1=3, de00_d7=1, seg_success_stained=0.98)["verdict"] == "REDO_STAIN"
    assert "GO" in g0.report_markdown(eff, d)
