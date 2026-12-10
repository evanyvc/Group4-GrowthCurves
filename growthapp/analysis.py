"""Growth-rate analysis: blank handling, sliding-window regression on ln(OD600),
μmax selection, quality flags and strain/construct comparisons.

Method (also printed in the app and the report)
-----------------------------------------------
During balanced exponential growth  OD(t) = OD0 · e^(μt), hence

    ln OD(t) = ln OD0 + μ · t

so μ is the slope of ln(OD600) against time (h⁻¹).

1. OD values used for fitting = raw OD600 − blank (blank = 0 by default).
   Only strictly positive, numeric values are log-transformed.
2. A window of fixed duration (default 2 h = 25 points at 5-min spacing) is
   slid over the curve one measurement at a time. For every window an
   ordinary least-squares line ln(OD) = a + μ·t is fitted.
3. A window is *eligible* if
     • R² ≥ R²_min (default 0.98),
     • ln(OD) rises by at least `min_ln_rise` across the window
       (default 0.35 ≈ 1.4-fold, i.e. the window lies in a growth phase and
       is not a flat lag/stationary segment), and
     • its first OD value is ≥ `min_od` (optional floor for noisy low ODs).
4. μmax = the largest slope among eligible windows ("maximum specific growth
   rate"). The window length is fixed, so a short noisy segment cannot win
   simply because it has a high R²; and the window is not chosen by R² alone.
5. Robustness: the slopes of neighbouring windows (shifted by ±¼ window) are
   compared to μmax; a large difference flags a "peaky", noise-driven maximum.
6. Doubling time td = ln(2) / μmax. Standard error and 95 % CI of the slope
   come from the regression (t-distribution, n − 2 d.f.).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy import stats

from .config import CONTROLS, CONSTRUCTS, STRAIN_ORDER, strain_info

LN2 = np.log(2.0)


@dataclass
class FitSettings:
    window_h: float = 2.0         # sliding-window duration (h)
    r2_min: float = 0.98          # minimum R² for an eligible window
    min_ln_rise: float = 0.35     # minimum ln(OD) increase across window
    min_od: float = 0.0           # minimum (blank-corrected) OD at window start
    min_fold_growth: float = 1.5  # below this total fold-change: "no growth"
    blank_mode: str = "none"      # "none" | "constant" | "wells"
    blank_value: float = 0.0      # OD subtracted when blank_mode != "none"
    blank_wells: tuple = ()

    def as_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------- #
# Blank handling
# --------------------------------------------------------------------------- #
def blank_from_wells(raw_long_all: pd.DataFrame, wells, n_first: int | None = None) -> float:
    """Blank value = mean OD600 of the selected blank well(s) over all valid
    time points (or the first n_first points)."""
    d = raw_long_all[raw_long_all["well"].isin(wells) & raw_long_all["valid"]]
    if n_first:
        d = d.groupby("well").head(n_first)
    return float(d["od600"].mean()) if len(d) else np.nan


def apply_blank(long_df: pd.DataFrame, blank: float) -> pd.DataFrame:
    """Add 'od_used' (= OD600 − blank) and 'ln_od' columns.  od600 is untouched."""
    df = long_df.copy()
    df["blank"] = blank
    df["od_used"] = df["od600"] - blank
    usable = df["valid"] & (df["od_used"] > 0)
    df["ln_od"] = np.where(usable, np.log(df["od_used"].where(usable, np.nan)), np.nan)
    df["fit_usable"] = usable
    df.loc[df["valid"] & ~usable, "issue"] = "OD − blank ≤ 0 (not log-transformable)"
    return df


# --------------------------------------------------------------------------- #
# Regression helpers
# --------------------------------------------------------------------------- #
def linear_fit(t: np.ndarray, y: np.ndarray) -> dict:
    """OLS of y on t with slope SE and 95 % CI (scipy.stats.linregress)."""
    n = len(t)
    if n < 3:
        return {"slope": np.nan, "intercept": np.nan, "r2": np.nan, "se": np.nan,
                "ci_low": np.nan, "ci_high": np.nan, "n": n, "resid_sd": np.nan}
    res = stats.linregress(t, y)
    tcrit = stats.t.ppf(0.975, n - 2)
    resid = y - (res.intercept + res.slope * t)
    return {"slope": res.slope, "intercept": res.intercept, "r2": res.rvalue ** 2,
            "se": res.stderr, "ci_low": res.slope - tcrit * res.stderr,
            "ci_high": res.slope + tcrit * res.stderr, "n": n,
            "resid_sd": float(np.sqrt(np.sum(resid ** 2) / (n - 2)))}


def sliding_windows(t: np.ndarray, y: np.ndarray, n_pts: int, max_span_h: float) -> pd.DataFrame:
    """Fit every window of n_pts consecutive usable points.

    Vectorised closed-form OLS using cumulative sums:
        slope = (n·Σty − Σt·Σy) / (n·Σt² − (Σt)²)
    Windows spanning more than max_span_h (because of gaps) are skipped.
    """
    m = len(t)
    if m < n_pts or n_pts < 3:
        return pd.DataFrame(columns=["i0", "i1", "t_start", "t_end", "t_mid", "slope",
                                     "intercept", "r2", "ln_rise"])
    c = lambda a: np.concatenate([[0.0], np.cumsum(a)])
    St, Sy, Stt, Syy, Sty = c(t), c(y), c(t * t), c(y * y), c(t * y)
    i0 = np.arange(0, m - n_pts + 1)
    i1 = i0 + n_pts
    n = float(n_pts)
    st, sy = St[i1] - St[i0], Sy[i1] - Sy[i0]
    stt, syy, sty = Stt[i1] - Stt[i0], Syy[i1] - Syy[i0], Sty[i1] - Sty[i0]
    sxx = stt - st * st / n
    syy_c = syy - sy * sy / n
    sxy = sty - st * sy / n
    slope = sxy / sxx
    intercept = (sy - slope * st) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = np.where(syy_c > 0, (sxy * sxy) / (sxx * syy_c), 0.0)
    out = pd.DataFrame({
        "i0": i0, "i1": i1 - 1, "t_start": t[i0], "t_end": t[i1 - 1],
        "slope": slope, "intercept": intercept, "r2": r2,
        "ln_rise": slope * (t[i1 - 1] - t[i0]),
        "y_start": y[i0],
    })
    out["t_mid"] = (out["t_start"] + out["t_end"]) / 2
    return out[(out["t_end"] - out["t_start"]) <= max_span_h + 1e-9].reset_index(drop=True)


def _robust_sd(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def detect_spikes(t: np.ndarray, od: np.ndarray) -> list[float]:
    """Possible outliers in the raw curve: points deviating from a centred
    5-point rolling median by more than max(6·robust SD of deviations, 0.01 OD).
    Flagged only – never removed."""
    if len(od) < 7:
        return []
    s = pd.Series(od)
    med = s.rolling(5, center=True, min_periods=3).median()
    dev = (s - med).to_numpy()
    thr = max(6 * _robust_sd(dev), 0.01)
    return [float(t[i]) for i in np.where(np.abs(dev) > thr)[0]]


# --------------------------------------------------------------------------- #
# Per-well analysis
# --------------------------------------------------------------------------- #
def analyse_well(wdf: pd.DataFrame, s: FitSettings, manual: tuple | None = None) -> tuple[dict, pd.DataFrame]:
    """Analyse one well. wdf: rows of one well from apply_blank().

    Returns (result dict, sliding-window table).
    manual: optional (t_start_h, t_end_h) to fit a user-chosen interval.
    """
    wdf = wdf.sort_values("time_h")
    flags, notes = [], []
    n_total = len(wdf)
    n_invalid = int((~wdf["valid"]).sum())
    n_unusable = int((wdf["valid"] & ~wdf["fit_usable"]).sum())
    if n_invalid:
        notes.append(f"{n_invalid} missing/invalid measurement(s) (kept in data, not fitted)")
    if n_unusable:
        notes.append(f"{n_unusable} point(s) with OD − blank ≤ 0 not log-transformable")

    use = wdf[wdf["fit_usable"]]
    t = use["time_h"].to_numpy(float)
    y = use["ln_od"].to_numpy(float)
    od = use["od_used"].to_numpy(float)
    raw_valid = wdf[wdf["valid"]]

    base = {"strain": wdf["strain"].iloc[0], "well": wdf["well"].iloc[0],
            "n_points_total": n_total, "blank": float(wdf["blank"].iloc[0])}
    spikes = detect_spikes(raw_valid["time_h"].to_numpy(float), raw_valid["od600"].to_numpy(float))
    if spikes:
        notes.append("possible outlier/spike in raw OD at t = " +
                     ", ".join(f"{x:.2f}" for x in spikes[:6]) + (" …" if len(spikes) > 6 else "") + " h")

    empty = {"mu_max": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan,
             "doubling_time_h": np.nan, "r2": np.nan, "n_fit": 0, "t_start": np.nan,
             "t_end": np.nan, "od_start": np.nan, "od_end": np.nan, "resid_sd": np.nan,
             "method": "manual" if manual else "auto", "neighbour_mu": np.nan}

    if len(t) < 5:
        flags.append("insufficient usable data")
        return {**base, **empty, "quality": "Not determined",
                "fit_flags": "; ".join(flags + notes)}, pd.DataFrame()

    # ---- growth check: total fold change of the raw OD (median of first/last
    #      max 5 points to be robust to single noisy readings) -----------------
    first = np.median(od[:5])
    peak = pd.Series(od).rolling(5, center=True, min_periods=1).median().max()
    fold = peak / first if first > 0 else np.nan
    base["fold_change"] = float(fold)

    dt = float(np.median(np.diff(t)))
    n_pts = max(int(round(s.window_h / dt)) + 1, 5)
    win = sliding_windows(t, y, n_pts, s.window_h * 1.5)
    if len(win):
        win["eligible"] = ((win["r2"] >= s.r2_min) & (win["ln_rise"] >= s.min_ln_rise)
                           & (np.exp(win["y_start"]) >= s.min_od) & (win["slope"] > 0))
    if not np.isfinite(fold) or fold < s.min_fold_growth:
        flags.append(f"no growth detected (OD increased only {fold:.2f}-fold; threshold "
                     f"{s.min_fold_growth}) – μmax not reported")
        return {**base, **empty, "quality": "No growth", "fit_flags": "; ".join(flags + notes)}, win

    # ---- choose interval ----------------------------------------------------
    if manual:
        t0, t1 = manual
        sel = (t >= t0) & (t <= t1)
        i_idx = np.where(sel)[0]
        if len(i_idx) < 5:
            flags.append(f"manual interval contains only {len(i_idx)} usable points (need ≥ 5)")
            return {**base, **empty, "quality": "Not determined", "fit_flags": "; ".join(flags + notes)}, win
        i0, i1 = i_idx[0], i_idx[-1]
        notes.append(f"manual fitting interval {t0:.2f}–{t1:.2f} h")
        neighbour = np.nan
    else:
        elig = win[win["eligible"]] if len(win) else win
        if len(elig) == 0:
            flags.append(f"no window satisfies R² ≥ {s.r2_min} and ln-rise ≥ {s.min_ln_rise}"
                         " – insufficient exponential-phase data")
            return {**base, **empty, "quality": "Not determined", "fit_flags": "; ".join(flags + notes)}, win
        best = elig.loc[elig["slope"].idxmax()]
        i0, i1 = int(best["i0"]), int(best["i1"])
        # robustness: median slope of windows shifted by ±k points
        k = max(n_pts // 4, 1)
        nb = win[(win["i0"] - i0).abs().between(1, k)]
        neighbour = float(nb["slope"].median()) if len(nb) else np.nan

    fit = linear_fit(t[i0:i1 + 1], y[i0:i1 + 1])
    mu = fit["slope"]
    res = {**base, "mu_max": mu, "se": fit["se"], "ci_low": fit["ci_low"], "ci_high": fit["ci_high"],
           "doubling_time_h": LN2 / mu if mu > 0 else np.nan,      # td = ln2 / μ
           "r2": fit["r2"], "n_fit": fit["n"], "t_start": t[i0], "t_end": t[i1],
           "od_start": float(use["od600"].iloc[i0]), "od_end": float(use["od600"].iloc[i1]),
           "resid_sd": fit["resid_sd"], "method": "manual" if manual else "auto",
           "neighbour_mu": neighbour}

    # ---- quality flags --------------------------------------------------------
    if mu <= 0:
        flags.append("non-positive slope in selected interval")
    if fit["r2"] < 0.99:
        flags.append(f"R² = {fit['r2']:.3f} < 0.99 (questionable fit)")
    if fit["resid_sd"] > 0.02:
        flags.append(f"noisy: residual SD {fit['resid_sd']:.3f} ln units > 0.02")
    resid = y[i0:i1 + 1] - (fit["intercept"] + mu * t[i0:i1 + 1])
    rsd = _robust_sd(resid)
    if np.isfinite(rsd) and rsd > 0:
        out_t = t[i0:i1 + 1][np.abs(resid) > max(4 * rsd, 0.01)]
        if len(out_t):
            flags.append("possible outlier(s) inside fit window at t = " +
                         ", ".join(f"{x:.2f}" for x in out_t[:5]) + " h")
    if res["blank"] > 0 and od[i0] < 0.03:
        notes.append(f"fit starts at low blank-corrected OD ({od[i0]:.3f}); "
                     "result is sensitive to the blank value")
    if mu > 0 and mu * (t[i1] - t[i0]) < LN2:
        notes.append("fit interval spans < 1 doubling")
    if not manual:
        if i0 == 0:
            flags.append("fit window starts at the first measurement – exponential phase "
                         "may have begun before recording")
        if i1 == len(t) - 1:
            flags.append("fit window ends at the last measurement")
        if np.isfinite(neighbour) and abs(mu - neighbour) / mu > 0.10:
            flags.append(f"unstable maximum: neighbouring windows give μ ≈ {neighbour:.3f} h⁻¹ "
                         f"(> 10 % different)")
    if manual and fit["n"] < 10:
        flags.append(f"manual interval has only {fit['n']} points")

    if mu <= 0:
        quality = "Not determined"
    elif flags:
        quality = "Check"
    else:
        quality = "Good"
    res["quality"] = quality
    res["fit_flags"] = "; ".join(flags + notes)
    return res, win


def analyse_all(df: pd.DataFrame, s: FitSettings, manual: dict | None = None):
    """Run analyse_well for every well. Returns (results DataFrame, {well: windows})."""
    manual = manual or {}
    rows, wins = [], {}
    for well, wdf in df.groupby("well", sort=False):
        r, w = analyse_well(wdf, s, manual.get(well))
        rows.append(r)
        wins[well] = w
    res = pd.DataFrame(rows)
    return res, wins


# --------------------------------------------------------------------------- #
# Comparisons
# --------------------------------------------------------------------------- #
def _usable(results: pd.DataFrame, excluded: set) -> pd.DataFrame:
    r = results.copy()
    r["used_in_summary"] = r["mu_max"].notna() & ~r["well"].isin(excluded)
    return r


def strain_summary(results: pd.DataFrame, excluded: set = frozenset()) -> pd.DataFrame:
    """One row per strain: n wells measured/used, mean μ, SD (only n ≥ 2)."""
    r = _usable(results, excluded)
    rows = []
    strains = [s for s in STRAIN_ORDER if s in set(r["strain"])] + \
              [s for s in r["strain"].unique() if s not in STRAIN_ORDER]
    for st in strains:
        g = r[r["strain"] == st]
        u = g[g["used_in_summary"]]
        info = strain_info(st)
        mus = u["mu_max"].to_numpy(float)
        n = len(mus)
        not_used = g[~g["used_in_summary"]]
        reasons = []
        for _, x in not_used.iterrows():
            why = "excluded by user" if x["well"] in excluded else x["quality"].lower()
            reasons.append(f"{x['well']} ({why})")
        rows.append({
            "strain": st, "type": info["type"], "promoter": info["promoter"],
            "reporter": info["reporter"], "wells": ", ".join(g["well"]),
            "n_wells_measured": len(g), "n_wells_used": n,
            "mu_mean": float(np.mean(mus)) if n else np.nan,
            # SD only reported when at least two independent wells exist
            "mu_sd": float(np.std(mus, ddof=1)) if n >= 2 else np.nan,
            "td_mean_h": float(np.mean(LN2 / mus)) if n else np.nan,
            "td_sd_h": float(np.std(LN2 / mus, ddof=1)) if n >= 2 else np.nan,
            "mu_min": float(np.min(mus)) if n else np.nan,
            "mu_max_of_wells": float(np.max(mus)) if n else np.nan,
            "not_used": "; ".join(reasons),
        })
    return pd.DataFrame(rows)


def construct_summary(results: pd.DataFrame, excluded: set = frozenset()) -> pd.DataFrame:
    """Groups A–E: clones of the same construct are pooled (n = number of clones)."""
    r = _usable(results, excluded)
    rows = []
    groups = {}
    for st in r["strain"].unique():
        groups.setdefault(strain_info(st)["construct"], []).append(st)
    for cons in sorted(groups):
        g = r[r["strain"].isin(groups[cons]) & r["used_in_summary"]]
        mus = g["mu_max"].to_numpy(float)
        n = len(mus)
        rows.append({"group": cons, "strains": ", ".join(sorted(groups[cons])),
                     "wells_used": ", ".join(g["well"]), "n": n,
                     "replicate_type": ("independent clones" if len(groups[cons]) > 1
                                        else ("control wells" if "control" in cons else "single clone")),
                     "mu_mean": float(np.mean(mus)) if n else np.nan,
                     "mu_sd": float(np.std(mus, ddof=1)) if n >= 2 else np.nan,
                     "td_mean_h": float(np.mean(LN2 / mus)) if n else np.nan})
    return pd.DataFrame(rows)


def control_comparison(results: pd.DataFrame, excluded: set = frozenset()) -> pd.DataFrame:
    """Percentage difference of every construct well vs EACH control separately:
        Δ% = (μ_construct − μ_control) / μ_control × 100
    μ_control = mean of the control's usable wells.  Also reports whether the
    construct value lies inside the range spanned by the control wells."""
    ss = strain_summary(results, excluded).set_index("strain")
    r = _usable(results, excluded)
    rows = []
    for _, x in r[r["strain"].isin(CONSTRUCTS)].iterrows():
        row = {"strain": x["strain"], "well": x["well"], "mu_max": x["mu_max"]}
        for ctrl in CONTROLS:
            if ctrl not in ss.index:
                continue
            c = ss.loc[ctrl]
            mu_c = c["mu_mean"]
            row[f"{ctrl}: μ mean (n)"] = f"{mu_c:.4f} (n={int(c['n_wells_used'])})" if np.isfinite(mu_c) else "n/a"
            row[f"Δ% vs {ctrl}"] = (x["mu_max"] - mu_c) / mu_c * 100 if (np.isfinite(mu_c) and np.isfinite(x["mu_max"])) else np.nan
            if c["n_wells_used"] >= 2 and np.isfinite(x["mu_max"]):
                inside = c["mu_min"] <= x["mu_max"] <= c["mu_max_of_wells"]
                row[f"within {ctrl} well range"] = "yes" if inside else "no"
            else:
                row[f"within {ctrl} well range"] = "n/a (single control well)"
        row["used_in_summary"] = bool(x["used_in_summary"])
        rows.append(row)
    return pd.DataFrame(rows)
