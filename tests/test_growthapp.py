"""Validation tests.  Run:  python -m pytest -q tests"""
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from growthapp import analysis, parsing
from growthapp.config import DEFAULT_LAYOUT

DATA = Path(__file__).resolve().parents[1] / "data" / "Group4_OD600_example.xlsx"
LAYOUT = pd.DataFrame(DEFAULT_LAYOUT, columns=["well", "strain"])


def logistic(t, mu, od0=0.02, k=1.6, bg=0.0, lag=1.0):
    """Lag + exponential + saturation curve with known μmax (for testing)."""
    tt = np.clip(t - lag, 0, None)
    return bg + k / (1 + (k / od0 - 1) * np.exp(-mu * tt))


# --------------------------------------------------------------------------- #
# Synthetic data with known answers
# --------------------------------------------------------------------------- #
def _synthetic_long(mu, bg=0.0, noise=0.0, seed=0):
    t = np.arange(0, 20, 5 / 60)
    rng = np.random.default_rng(seed)
    od = logistic(t, mu, bg=bg) + rng.normal(0, noise, t.size)
    return pd.DataFrame({"strain": "X", "well": "A1", "cycle": np.arange(t.size) + 1, "time_s": t * 3600,
                         "time_h": t, "temp_c": 30.0, "od_raw": od.astype(str), "od600": od,
                         "valid": True, "issue": "", "source_cell": "-"})


@pytest.mark.parametrize("mu", [0.25, 0.45, 0.6])
def test_recovers_known_mu_without_background(mu):
    d = analysis.apply_blank(_synthetic_long(mu), 0.0)
    r, _ = analysis.analyse_well(d, analysis.FitSettings())
    # logistic max slope of ln(OD) is slightly < mu; must be within 3 %
    assert r["mu_max"] == pytest.approx(mu, rel=0.03)
    assert r["doubling_time_h"] == pytest.approx(np.log(2) / r["mu_max"])


def test_blank_subtraction_recovers_mu_with_noise():
    d0 = _synthetic_long(0.45, bg=0.127, noise=0.0008)
    raw = analysis.analyse_well(analysis.apply_blank(d0, 0.0), analysis.FitSettings())[0]
    cor = analysis.analyse_well(analysis.apply_blank(d0, 0.127), analysis.FitSettings())[0]
    assert raw["mu_max"] < 0.40                      # offset leads to underestimation
    assert cor["mu_max"] == pytest.approx(0.45, rel=0.05)


def test_flat_curve_is_no_growth():
    d = _synthetic_long(0.0)
    d["od600"] = 0.127
    r, _ = analysis.analyse_well(analysis.apply_blank(d, 0.0), analysis.FitSettings())
    assert r["quality"] == "No growth" and np.isnan(r["mu_max"])


def test_slope_is_not_whole_curve():
    d = analysis.apply_blank(_synthetic_long(0.45), 0.0)
    r, _ = analysis.analyse_well(d, analysis.FitSettings())
    assert r["t_end"] - r["t_start"] == pytest.approx(2.0, abs=0.01)


# --------------------------------------------------------------------------- #
# Real Group 4 file
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def real():
    imp = parsing.import_file(DATA.read_bytes(), DATA.name)
    block = imp.blocks[parsing.pick_od_block(imp.blocks)]
    long = parsing.build_long_table(block, LAYOUT, block.time_unit)
    return imp, block, long


def test_block_detection(real):
    imp, block, long = real
    assert block.name == "OD600" and block.time_unit == "s" and block.n_cycles == 240
    assert len(block.wells) == 24
    assert sorted(long["well"].unique()) == sorted(w for w, _ in DEFAULT_LAYOUT)
    assert long.groupby("well").size().eq(240).all()
    assert long["valid"].all()


def test_well_mapping_matches_original_cells(real):
    """Every OD value equals the value in the cell recorded as its source,
    and the column header of that cell is the well name."""
    _, _, long = real
    wb = openpyxl.load_workbook(DATA, data_only=True)
    ws = wb["Result sheet"]
    hdr = {c.value: c.column_letter for c in ws[50] if c.value}
    expected = dict(DEFAULT_LAYOUT)
    for _, r in long.sample(200, random_state=1).iterrows():
        ref = r["source_cell"].split("!")[1]
        assert ws[ref].value == pytest.approx(r["od600"])
        assert hdr[r["well"]] == "".join(ch for ch in ref if ch.isalpha())
        assert expected[r["well"]] == r["strain"]
    # time conversion seconds -> hours
    assert long["time_h"].max() == pytest.approx(71700.88 / 3600)


def test_mu_matches_independent_polyfit(real):
    """Independent recomputation of each μmax with numpy.polyfit."""
    _, _, long = real
    d = analysis.apply_blank(long, 0.0)
    res, _ = analysis.analyse_all(d, analysis.FitSettings())
    for _, r in res.dropna(subset=["mu_max"]).iterrows():
        w = d[(d["well"] == r["well"]) & d["time_h"].between(r["t_start"], r["t_end"])]
        slope = np.polyfit(w["time_h"], np.log(w["od600"]), 1)[0]
        assert slope == pytest.approx(r["mu_max"], rel=1e-9)
        assert len(w) == r["n_fit"]


def test_b6_blank_and_summaries(real):
    imp, block, long = real
    assert "B6" not in set(long["well"])
    allw = parsing.build_long_table(block, pd.DataFrame({"well": ["B6"], "strain": ["blank"]}), "s")
    assert analysis.blank_from_wells(allw, ["B6"]) == pytest.approx(0.1268, abs=5e-4)
    res, _ = analysis.analyse_all(analysis.apply_blank(long, 0.0), analysis.FitSettings())
    ss = analysis.strain_summary(res).set_index("strain")
    assert ss.loc["YDK901-1", "n_wells_used"] == 1 and np.isnan(ss.loc["YDK901-1", "mu_sd"])
    assert ss.loc["BY4741", "n_wells_used"] == 2 and np.isfinite(ss.loc["BY4741", "mu_sd"])
    assert np.isnan(ss.loc["G4 #2-1", "mu_sd"])


def test_control_percentages(real):
    _, _, long = real
    res, _ = analysis.analyse_all(analysis.apply_blank(long, 0.0), analysis.FitSettings())
    cc = analysis.control_comparison(res).set_index("well")
    by = res[res["strain"] == "BY4741"]["mu_max"].mean()
    a4 = res.set_index("well").loc["A4", "mu_max"]
    assert cc.loc["A4", "Δ% vs BY4741"] == pytest.approx((a4 - by) / by * 100)


# --------------------------------------------------------------------------- #
# Format robustness
# --------------------------------------------------------------------------- #
def test_csv_roundtrip_and_invalid_values(real):
    _, _, long = real
    wide = long.pivot_table(index="cycle", columns="well", values="od600").reset_index()
    wide.insert(1, "Time [s]", long.drop_duplicates("cycle")["time_s"].to_numpy())
    wide = wide.astype(object)
    wide.loc[10, "A4"] = "OVER"
    imp = parsing.import_file(wide.to_csv(index=False, sep=";").encode(), "x.csv")
    block = imp.blocks[0]
    l2 = parsing.build_long_table(block, LAYOUT, block.time_unit)
    bad = l2[~l2["valid"]]
    assert len(bad) == 1 and bad.iloc[0]["well"] == "A4" and "OVER" in bad.iloc[0]["issue"]
    assert len(l2) == len(long)          # nothing dropped


def test_vertical_orientation():
    t = [0, 300, 600, 900, 1200, 1500]
    rows = [["Cycle Nr.", 1, 2, 3, 4, 5, 6], ["Time [s]"] + t, ["Temp. [°C]"] + [30] * 6,
            ["A4", .1, .11, .12, .13, .14, .15], ["B4", .2, .21, .22, .23, .24, .25]]
    csv = "\n".join(",".join(map(str, r)) for r in rows).encode()
    imp = parsing.import_file(csv, "v.csv")
    b = imp.blocks[0]
    assert b.orientation == "vertical" and set(b.wells) == {"A4", "B4"}
    l = parsing.build_long_table(b, LAYOUT, b.time_unit)
    assert l[l["well"] == "B4"]["od600"].tolist() == [.2, .21, .22, .23, .24, .25]


def test_blank_corrected_mu_is_robust_to_blank_error(real):
    """With B6 as blank and the default OD floor (0.05) every μmax changes by
    < 3 % when the blank is shifted by ±0.002 OD (≈ 10× B6's own SD)."""
    imp, block, long = real
    allw = parsing.build_long_table(block, pd.DataFrame({"well": ["B6"], "strain": ["blank"]}), "s")
    bl = analysis.blank_from_wells(allw, ["B6"])
    mus = []
    for b in (bl - 0.002, bl, bl + 0.002):
        s = analysis.FitSettings(blank_mode="wells", blank_value=b, min_od=0.05)
        r, _ = analysis.analyse_all(analysis.apply_blank(long, b), s)
        mus.append(r.set_index("well")["mu_max"])
    for lo_hi in (mus[0], mus[2]):
        assert ((lo_hi - mus[1]).abs() / mus[1]).max() < 0.03
