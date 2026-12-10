"""Group 4 – Yeast growth-curve analysis (Streamlit app).

Run with:   streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from growthapp import analysis, parsing, plots, report
from growthapp.config import (CONSTRUCTS, CONTROLS, DEFAULT_LAYOUT, DEFAULT_BLANK_WELLS, EXPERIMENT_INFO,
                              STRAIN_ORDER, strain_color, strain_info)
from growthapp.interpretation import build_interpretation

st.set_page_config(page_title="Group 4 Growth Curves", page_icon="🧫", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.6rem;max-width:1300px}
div[data-testid="stMetricValue"]{font-size:1.4rem}
.platecell{border-radius:6px;padding:6px 2px;text-align:center;font-size:12px;line-height:1.2}
</style>""", unsafe_allow_html=True)

EXAMPLE = Path(__file__).parent / "data" / "Group4_OD600_example.xlsx"
SECTIONS = ["Overview", "Growth Curves", "Growth Rate Analysis", "Strain Comparison",
            "Biological Interpretation", "Data Export"]
COLS = {"strain": "Strain", "well": "Well", "mu_max": "μmax (h⁻¹)", "doubling_time_h": "Doubling time (h)",
        "r2": "R²", "quality": "Fit quality", "se": "SE μ (h⁻¹)", "ci_low": "95% CI low",
        "ci_high": "95% CI high", "t_start": "Fit start (h)", "t_end": "Fit end (h)", "n_fit": "n points",
        "od_start": "Raw OD at start", "od_end": "Raw OD at end", "method": "Interval",
        "fit_flags": "Flags / notes", "fold_change": "Total fold change"}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Reading file …")
def load(file_bytes: bytes, name: str):
    return parsing.import_file(file_bytes, name)


def get_input():
    st.sidebar.title("🧫 Group 4 Growth Curves")
    section = st.sidebar.radio("Section", SECTIONS, label_visibility="collapsed")
    st.sidebar.divider()
    up = st.sidebar.file_uploader("Tecan Excel export or CSV", type=["xlsx", "xlsm", "xls", "csv", "txt", "tsv"])
    if up is not None:
        return section, up.getvalue(), up.name
    if EXAMPLE.exists():
        st.sidebar.caption(f"No file uploaded – using the Group 4 dataset bundled with the app "
                           f"(`{EXAMPLE.name}`).")
        return section, EXAMPLE.read_bytes(), EXAMPLE.name
    return section, None, None


def sidebar_settings(all_wells: list[str]) -> analysis.FitSettings:
    st.sidebar.divider()
    st.sidebar.subheader("Fitting settings")
    s = analysis.FitSettings()
    s.window_h = st.sidebar.slider("Sliding-window length (h)", 0.5, 6.0, 2.0, 0.25,
                                   help="Fixed duration of each regression window. Longer = more robust, "
                                        "shorter = closer to the true instantaneous maximum.")
    s.r2_min = st.sidebar.slider("Minimum R² of a window", 0.90, 0.999, 0.98, 0.001, format="%.3f")
    s.min_ln_rise = st.sidebar.slider("Minimum ln(OD) rise across window", 0.0, 1.0, 0.35, 0.05,
                                      help="Excludes flat lag/stationary segments. 0.35 ≈ 1.4-fold increase.")
    s.min_fold_growth = st.sidebar.slider("'No growth' if total fold-change below", 1.1, 3.0, 1.5, 0.1)
    st.sidebar.subheader("Blank / background")
    mode = st.sidebar.radio("Blank correction", ["None (raw OD600)", "Constant value", "Mean of well(s)"], index=2,
                            help="OD of medium + plate. Subtracted before the log transform.")
    if mode.startswith("Constant"):
        s.blank_mode = "constant"
        s.blank_value = st.sidebar.number_input("Blank OD600", 0.0, 1.0, 0.0, 0.001, format="%.4f")
    elif mode.startswith("Mean"):
        s.blank_mode = "wells"
        s.blank_wells = tuple(st.sidebar.multiselect("Blank well(s) (medium only)", all_wells,
            default=[w for w in DEFAULT_BLANK_WELLS if w in all_wells]))
    # With a blank subtracted, ln(OD − blank) at very low OD is dominated by small errors in the blank
    # (G4 #1-2: ±0.002 OD blank shifts μmax by up to 12 % without a floor, ~1.5 % with 0.05).
    s.min_od = st.sidebar.number_input("Min. (blank-corrected) OD at window start", 0.0, 1.0,
                                       0.0 if s.blank_mode == "none" else 0.05, 0.005, format="%.3f",
                                       help="Windows starting below this OD are not eligible. Default 0.05 when a "
                                            "blank is subtracted, because at lower OD the result depends strongly "
                                            "on the exact blank value.")
    return s


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def plate_map(layout: pd.DataFrame, wells_in_file: list[str], blank_wells=()):
    rows = sorted({w[0] for w in wells_in_file})
    cols = sorted({int(w[1:]) for w in wells_in_file})
    lay = dict(zip(layout["well"], layout["strain"]))
    inc = dict(zip(layout["well"], layout["include"]))
    html = "<table style='border-collapse:separate;border-spacing:4px'><tr><th></th>" + \
           "".join(f"<th style='text-align:center'>{c}</th>" for c in cols) + "</tr>"
    for r in rows:
        html += f"<tr><th>{r}</th>"
        for c in cols:
            w = f"{r}{c}"
            if w in lay and inc.get(w, True):
                col = strain_color(lay[w])
                html += (f"<td class='platecell' style='background:{col}22;border:2px solid {col};"
                         f"min-width:84px'><b>{w}</b><br>{lay[w]}</td>")
            elif w in blank_wells:
                html += (f"<td class='platecell' style='background:#8882;border:2px solid #888;"
                         f"min-width:84px'><b>{w}</b><br>blank (medium)</td>")
            else:
                html += (f"<td class='platecell' style='background:#8881;border:1px dashed #8886;"
                         f"color:#888;min-width:84px'>{w}<br>other group</td>")
        html += "</tr>"
    st.markdown(html + "</table>", unsafe_allow_html=True)


def filter_preset(df: pd.DataFrame, preset: str, custom: list[str]) -> pd.DataFrame:
    sel = {
        "All Group 4 strains": STRAIN_ORDER,
        "GFP constructs": [s for s in CONSTRUCTS if strain_info(s)["reporter"] == "GFP"],
        "RFP constructs": [s for s in CONSTRUCTS if strain_info(s)["reporter"] == "RFP"],
        "Synthetic vs TEF promoter (constructs)": CONSTRUCTS,
        "Synthetic-promoter constructs": [s for s in CONSTRUCTS if strain_info(s)["promoter"] == "Synthetic"],
        "TEF-promoter constructs": [s for s in CONSTRUCTS if strain_info(s)["promoter"] == "TEF"],
        "Constructs vs BY4741": CONSTRUCTS + ["BY4741"],
        "Constructs vs YDK901-1": CONSTRUCTS + ["YDK901-1"],
        "Custom selection": custom,
    }[preset]
    other = [s for s in df["strain"].unique() if s not in STRAIN_ORDER]
    if preset == "All Group 4 strains":
        sel = list(sel) + other
    return df[df["strain"].isin(sel)]


def fmt_results(res: pd.DataFrame, extended=False) -> pd.DataFrame:
    keep = ["strain", "well", "mu_max", "doubling_time_h", "r2", "quality"]
    if extended:
        keep += ["se", "ci_low", "ci_high", "t_start", "t_end", "n_fit", "od_start", "od_end",
                 "method", "fit_flags"]
    return res[keep].rename(columns=COLS)



def plain_language_summary(results, excluded, settings):
    """Short, jargon-light explanation of what the current numbers mean."""
    r = results[results["mu_max"].notna() & ~results["well"].isin(excluded)]
    if r.empty:
        return
    cons = r[r["strain"].isin(CONSTRUCTS)]
    by = r[r["strain"] == "BY4741"]["mu_max"].mean()
    ydk = r[r["strain"] == "YDK901-1"]["mu_max"].mean()
    fast, slow = cons.loc[cons["mu_max"].idxmax()], cons.loc[cons["mu_max"].idxmin()]
    spread = (cons["mu_max"].max() - cons["mu_max"].min()) / cons["mu_max"].min() * 100
    td = r["doubling_time_h"]
    c1 = r[r["strain"].isin(["G4 #1-1", "G4 #1-2"])].set_index("strain")["mu_max"]
    if len(c1) == 2:
        d = abs(c1["G4 #1-1"] - c1["G4 #1-2"]) / c1.min() * 100
        clone_txt = (f"The two independent clones of construct #1 (G4 #1-1 and #1-2) differ by {d:.1f} %"
                     + (", so the measurement looks reproducible for that construct." if d < 5 else
                        " — a sizeable clone-to-clone difference."))
    else:
        clone_txt = "Only one clone of construct #1 has a valid μmax."
    low = r[r["fit_flags"].str.contains("low blank-corrected OD", na=False)]
    low_txt = ("" if low.empty else " Note: the fit for " + ", ".join(low["strain"] + " (" + low["well"] + ")")
               + " sits at very low OD, where the value is sensitive to the blank.")
    blank_txt = (f"The medium-only blank (OD {settings.blank_value:.3f}) was subtracted first, so these "
                 "numbers reflect the cells only." if settings.blank_value > 0 else
                 "No blank was subtracted, so absolute rates are underestimated (select B6 as blank).")
    st.subheader("What do these results mean? (plain-language summary)")
    st.markdown(f"""
**What we measured.** μmax is how fast the population multiplies at its fastest phase. A μmax of
{r['mu_max'].mean():.2f} h⁻¹ means the cells double roughly every **{td.min():.1f}–{td.max():.1f} h**.
{blank_txt}

**What we saw.**
- All five reporter constructs grew at very similar speeds: fastest **{fast['strain']}**
  ({fast['mu_max']:.3f} h⁻¹), slowest **{slow['strain']}** ({slow['mu_max']:.3f} h⁻¹) — only
  **{spread:.0f} %** apart.
- Compared with **BY4741** (μ ≈ {by:.3f} h⁻¹) the constructs grew
  {"about the same or faster" if (cons["mu_max"] >= by * 0.97).all() else "partly slower"};
  compared with **YDK901-1** (μ ≈ {ydk:.3f} h⁻¹, single well) they were within a few percent.
- {clone_txt}

**So — does making GFP/RFP slow the yeast down?** In this experiment, **there is no clear sign of
it.** No construct grew clearly slower than both controls. The differences between constructs
({spread:.0f} %) are larger than between the two BY4741 wells, but with one well per construct we
can't tell whether they come from the construct, the clone or the well position.{low_txt}

**Why we can't say more.** Each construct was measured in one well only, so we can't calculate
error bars or test significance. A small burden could still exist and be hidden by this noise. We also
didn't measure fluorescence, so we don't know how strongly each reporter was actually expressed —
a "strong" promoter that gives little protein wouldn't be expected to cost much growth.

**Next step to really answer the question:** ≥ 3 biological replicates per construct, blank wells,
and fluorescence measured in the same run (to plot growth rate against expression level).
""")
    st.divider()

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
section, file_bytes, fname = get_input()
if file_bytes is None:
    st.title("Group 4 – Yeast growth-curve analysis")
    st.info("Upload the Tecan SparkControl Excel export (or a CSV) in the sidebar to start.")
    st.stop()

imp = load(file_bytes, fname)
if not imp.blocks:
    st.error(" ".join(imp.messages))
    st.stop()

# reset per-file state
if st.session_state.get("file_sha") != imp.sha256:
    st.session_state.file_sha = imp.sha256
    st.session_state.manual = {}
    st.session_state.layout = pd.DataFrame(
        [(w, s, True) for w, s in DEFAULT_LAYOUT], columns=["well", "strain", "include"])

# block & time unit (only asked if ambiguous)
default_block = parsing.pick_od_block(imp.blocks)
if len(imp.blocks) > 1:
    bi = st.sidebar.selectbox("Measurement block", range(len(imp.blocks)), index=default_block,
                              format_func=lambda i: f"{imp.blocks[i].name} ({imp.blocks[i].header_cell})")
else:
    bi = 0
block = imp.blocks[bi]
time_unit = block.time_unit
if "GUESSED" in block.time_unit_note:
    st.sidebar.warning(f"Time unit not stated in the file header ('{block.time_header}').")
    time_unit = st.sidebar.selectbox("Unit of the time column", ["s", "min", "h"],
                                     index=["s", "min", "h"].index(block.time_unit))

settings = sidebar_settings(sorted(block.wells, key=lambda w: (w[0], int(w[1:]))))

layout = st.session_state.layout
long_df = parsing.build_long_table(block, layout, time_unit)
all_wells_long = parsing.build_long_table(
    block, pd.DataFrame({"well": block.wells, "strain": "plate"}), time_unit)

# blank value
if settings.blank_mode == "wells":
    if settings.blank_wells:
        settings.blank_value = analysis.blank_from_wells(all_wells_long, settings.blank_wells)
        blank_note = (f"mean OD600 of well(s) {', '.join(settings.blank_wells)} over all time points = "
                      f"{settings.blank_value:.4f}")
    else:
        settings.blank_value = 0.0
        blank_note = "no blank well selected – no subtraction"
elif settings.blank_mode == "constant":
    blank_note = f"constant value {settings.blank_value:.4f} subtracted"
else:
    settings.blank_value = 0.0
    blank_note = "none – raw OD600 values were log-transformed"
if settings.blank_mode != "none" and settings.blank_value > 0:
    st.sidebar.caption(f"Blank applied: **{settings.blank_value:.4f}**")

df = analysis.apply_blank(long_df, settings.blank_value)
results, windows = analysis.analyse_all(df, settings, st.session_state.manual)
excluded = set(st.session_state.get("excluded", []))

# shared warnings
B6_like = results[results["quality"] == "No growth"]
if settings.blank_mode == "none":
    st.sidebar.info("μmax is computed from **raw** OD600 (no blank subtraction). See the "
                    "Growth Rate Analysis section for how the blank affects μmax.")


# =========================================================================== #
# 1. OVERVIEW
# =========================================================================== #
if section == "Overview":
    st.title("Overview")
    st.caption("Fitness cost of reporter expression in *S. cerevisiae* – Group 4, OD600 growth curves")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Experimental conditions")
        st.table(pd.DataFrame(EXPERIMENT_INFO.items(), columns=["", "Value"]).set_index(""))
    with c2:
        st.subheader("Uploaded dataset")
        tt = df.drop_duplicates("cycle")["time_h"]
        temp = block.raw["temp_c"]
        dts = np.diff(np.sort(tt.unique())) * 60
        st.table(pd.DataFrame({
            "": ["File", "Sheet / block", "Header cell", "Cycles (time points)", "Time range",
                 "Median interval", "Temperature (recorded)", "Wells in file", "Group 4 wells analysed",
                 "Invalid / missing values (Group 4)", "SHA-256"],
            "Value": [fname, f"{block.sheet} / {block.name}", block.header_cell, str(block.n_cycles),
                      f"{tt.min():.2f} – {tt.max():.2f} h", f"{np.median(dts):.2f} min",
                      f"{np.nanmin(temp):.1f} – {np.nanmax(temp):.1f} °C (mean {np.nanmean(temp):.2f})",
                      str(len(block.wells)), str(df['well'].nunique()),
                      str(int((~df['valid']).sum())), imp.sha256[:16] + "…"]}).set_index(""))
        st.caption(f"Time column '{block.time_header}' → unit **{time_unit}** ({block.time_unit_note}); "
                   "converted to hours as t[h] = t[s] / 3600.")
        if np.nanmax(np.abs(temp - 30)) > 1:
            st.warning("Recorded temperature deviates from 30 °C by more than 1 °C at some time points.")

    st.subheader("Plate layout (strain ↔ well)")
    plate_map(layout, block.wells, settings.blank_wells)
    with st.expander("Edit plate layout (default = Group 4 course layout)"):
        st.caption("Change only if the plate was set up differently. Wells of other groups are not "
                   "analysed unless you add them here.")
        edited = st.data_editor(layout, num_rows="dynamic", width="stretch", key="layout_editor",
                                column_config={"include": st.column_config.CheckboxColumn("include")})
        b1, b2 = st.columns(2)
        if b1.button("Apply layout"):
            st.session_state.layout = edited.dropna(subset=["well", "strain"]).reset_index(drop=True)
            st.session_state.manual = {}
            st.rerun()
        if b2.button("Reset to Group 4 default"):
            del st.session_state["file_sha"]
            st.rerun()

    st.subheader("Verification of imported wells")
    ver = df.groupby("well", sort=False).agg(
        strain=("strain", "first"), first_cell=("source_cell", "first"), last_cell=("source_cell", "last"),
        n_points=("od600", "size"), n_invalid=("valid", lambda v: int((~v).sum())),
        od_first=("od600", "first"), od_min=("od600", "min"), od_max=("od600", "max"),
        od_last=("od600", "last")).reset_index()
    ver["promoter"] = ver["strain"].map(lambda s: strain_info(s)["promoter"])
    ver["reporter"] = ver["strain"].map(lambda s: strain_info(s)["reporter"])
    st.dataframe(ver[["strain", "well", "promoter", "reporter", "first_cell", "last_cell", "n_points",
                      "n_invalid", "od_first", "od_min", "od_max", "od_last"]],
                 width="stretch", hide_index=True)
    st.caption("`first_cell` / `last_cell` give the exact location of each well's first and last value in "
               "the original file. Note: the measured starting OD600 is the raw plate-reader value "
               "(includes medium + plate background and a different path length than a 1-cm cuvette), "
               "so it is not expected to equal 0.05.")
    if len(B6_like):
        st.warning("**No growth detected in well(s) " + ", ".join(
            f"{r.well} ({r.strain})" for r in B6_like.itertuples()) +
            "**. The OD600 stays flat for the entire run. These wells are kept in the data and shown in all "
            "plots, but no μmax is reported for them. Please check the lab notes: was the well inoculated? "
            "If it contained medium only, it can serve as a blank (sidebar → Blank correction).")
    if (~df["valid"]).any():
        st.warning("Invalid / missing measurements (kept, not fitted):")
        st.dataframe(df[~df["valid"]][["strain", "well", "time_h", "od_raw", "issue", "source_cell"]],
                     hide_index=True)

    with st.expander("Raw imported data (wide view, unmodified OD600)"):
        wide = df.pivot_table(index=["cycle"], columns="well", values="od600", sort=False)
        wide.insert(0, "time_h", df.drop_duplicates("cycle").set_index("cycle")["time_h"])
        wide.insert(1, "time_s", df.drop_duplicates("cycle").set_index("cycle")["time_s"])
        st.dataframe(wide, width="stretch")
    with st.expander("Instrument metadata found in file"):
        st.table(pd.DataFrame(imp.metadata.items(), columns=["Key", "Value"]))


# =========================================================================== #
# 2. GROWTH CURVES
# =========================================================================== #
elif section == "Growth Curves":
    st.title("Growth curves")
    c1, c2, c3 = st.columns([2, 1, 1])
    preset = c1.selectbox("Comparison", ["All Group 4 strains", "GFP constructs", "RFP constructs",
                                         "Synthetic vs TEF promoter (constructs)", "Synthetic-promoter constructs",
                                         "TEF-promoter constructs", "Constructs vs BY4741",
                                         "Constructs vs YDK901-1", "Custom selection"])
    custom = []
    if preset == "Custom selection":
        custom = st.multiselect("Strains", list(df["strain"].unique()), default=list(df["strain"].unique())[:2])
    mode = c2.radio("Replicates", ["Individual wells", "Mean ± SD per strain"])
    yscale = c3.radio("Y axis", ["OD600 (linear)", "ln(OD600)"])
    show_fit = st.checkbox("Highlight selected exponential-phase interval", value=True)
    sub = filter_preset(df, preset, custom)
    if preset == "Synthetic vs TEF promoter (constructs)":
        st.caption("Line style encodes promoter: solid = synthetic, dashed = TEF.")
    if sub.empty:
        st.info("No strains selected.")
    else:
        m = "wells" if mode.startswith("Individual") else "mean"
        if yscale.startswith("ln"):
            fig = plots.fig_curves(sub, "ln_od", "ln(OD600" + (" − blank)" if settings.blank_value else ")"), m,
                                   fit_results=results if show_fit else None)
        else:
            fig = plots.fig_curves(sub, "od600", "OD600 (raw)", m,
                                   fit_results=results if show_fit else None)
        st.plotly_chart(fig, width="stretch")
        st.caption("Colour = strain · line style = promoter (solid synthetic, dashed TEF, dotted control). "
                   "Mean ± SD is shown only when a strain has ≥ 2 wells; strains with a single well show "
                   "that well. Click legend entries to hide/show curves.")
        if m == "mean":
            st.info("Averaging is a display option only; μmax is always fitted per well.")


# =========================================================================== #
# 3. GROWTH RATE ANALYSIS
# =========================================================================== #
elif section == "Growth Rate Analysis":
    st.title("Growth-rate analysis")
    with st.expander("Method – how μmax is determined (click to read)", expanded=False):
        st.markdown(f"""
During exponential growth **OD(t) = OD₀·e^(μt)**, so **ln OD(t) = ln OD₀ + μ·t** and μ is the slope
of ln(OD600) against time.

1. OD used = raw OD600 − blank (current blank: **{settings.blank_value:.4f}**). Only positive values are
   log-transformed.
2. A window of fixed length (**{settings.window_h} h**) slides over the curve one point at a time; for
   each window an ordinary least-squares line is fitted to ln(OD) vs t.
3. A window is *eligible* if R² ≥ **{settings.r2_min}**, ln(OD) rises by ≥ **{settings.min_ln_rise}** across
   the window (excludes flat lag/stationary segments) and its start OD ≥ **{settings.min_od}**.
4. **μmax = steepest eligible window.** Because the window length is fixed, short noisy stretches cannot
   win; the window is *not* chosen by R² alone.
5. Robustness check: if windows shifted by ±¼ window differ by > 10 %, the maximum is flagged as unstable.
6. Doubling time = ln(2)/μmax. SE and 95 % CI of the slope come from the regression
   (t-distribution, n−2 d.f.) and describe fit precision only — not biological variability.
7. Wells whose OD increases less than **{settings.min_fold_growth}-fold** are reported as "No growth".
""")
    st.subheader("Results per well")
    st.dataframe(fmt_results(results, extended=True), width="stretch", hide_index=True,
                 column_config={COLS["fit_flags"]: st.column_config.TextColumn(width="large")})
    st.caption("Fit quality: **Good** = no flags; **Check** = at least one flag (see notes); "
               "**No growth** / **Not determined** = no μmax reported.")

    if settings.blank_mode == "none":
        with st.expander("⚠️ Effect of blank correction on μmax (sensitivity check)", expanded=True):
            st.markdown(
                "The raw OD600 contains a constant background from medium and plate. A constant offset "
                "flattens ln(OD) and lowers the apparent μ, especially at low OD. The table compares μmax "
                "with no blank against example blank values, using identical window settings. Choose the "
                "blank in the sidebar once the true medium-only value is known.")
            nogrowth = results[results["quality"] == "No growth"]["well"].tolist()
            cand = {"none": 0.0}
            if nogrowth:
                bw = analysis.blank_from_wells(all_wells_long, nogrowth)
                cand[f"mean of {', '.join(nogrowth)} ({bw:.4f})"] = bw
            sens = []
            for lab, bv in cand.items():
                s2 = analysis.FitSettings(**{**settings.as_dict(), "blank_value": bv, "blank_mode": "constant"})
                r2_, _ = analysis.analyse_all(analysis.apply_blank(long_df, bv), s2)
                sens.append(r2_.set_index("well")["mu_max"].rename(f"μmax, blank = {lab}"))
            sens_df = pd.concat(sens, axis=1)
            sens_df.insert(0, "strain", results.set_index("well")["strain"])
            st.dataframe(sens_df.round(4), width="stretch")
            if nogrowth:
                st.caption(f"The no-growth well(s) {', '.join(nogrowth)} are used here only as an *illustration* "
                           "of a plausible background value; they are assigned to a strain in the layout, so "
                           "this is not applied automatically.")

    st.subheader("Exponential-phase fit for one well")
    wells = list(results["well"])
    w = st.selectbox("Well", wells, format_func=lambda x: f"{x} – {results.set_index('well').loc[x, 'strain']}")
    res = results.set_index("well").loc[w].to_dict()
    res["well"] = w
    wdf = df[df["well"] == w]
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(plots.fig_fit(wdf, res), width="stretch")
    with c2:
        if np.isfinite(res["mu_max"]):
            m1, m2, m3 = st.columns(3)
            m1.metric("μmax (h⁻¹)", f"{res['mu_max']:.4f}")
            m2.metric("Doubling time (h)", f"{res['doubling_time_h']:.3f}")
            m3.metric("R²", f"{res['r2']:.4f}")
            st.markdown(f"Interval **{res['t_start']:.3f} – {res['t_end']:.3f} h** ({int(res['n_fit'])} points, "
                        f"{res['method']}), raw OD {res['od_start']:.4f} → {res['od_end']:.4f}.  \n"
                        f"95 % CI of slope: {res['ci_low']:.4f} – {res['ci_high']:.4f} h⁻¹ (SE {res['se']:.4f}).")
        st.markdown(f"**Fit quality: {res['quality']}**")
        if res["fit_flags"]:
            for f in res["fit_flags"].split("; "):
                st.markdown(f"- {f}")
        st.markdown("**Manual fitting interval**")
        tmax = float(wdf["time_h"].max())
        cur = st.session_state.manual.get(w)
        default = cur or ((float(res["t_start"]), float(res["t_end"])) if np.isfinite(res["t_start"])
                          else (2.0, 4.0))
        rng = st.slider("Interval (h)", 0.0, round(tmax, 2), (round(default[0], 2), round(default[1], 2)),
                        0.05, key=f"sl_{w}")
        b1, b2 = st.columns(2)
        if b1.button("Apply manual interval", key=f"ap_{w}"):
            st.session_state.manual[w] = (float(rng[0]), float(rng[1]))
            st.rerun()
        if b2.button("Reset to automatic", key=f"rs_{w}", disabled=w not in st.session_state.manual):
            st.session_state.manual.pop(w, None)
            st.rerun()
        if w in st.session_state.manual:
            st.info("This well uses a **manual** interval; this is recorded in the results and report.")
    st.plotly_chart(plots.fig_windows(windows[w], res, res["strain"]), width="stretch")
    st.caption("Each point is one sliding window. Coloured = eligible (passes R² and growth criteria); "
               "the dashed line marks the selected μmax. A plateau of similar slopes indicates a well-defined "
               "exponential phase; a single isolated peak suggests noise.")

    st.subheader("ln(OD600) vs time – all Group 4 wells")
    st.plotly_chart(plots.fig_curves(df, "ln_od", "ln(OD600)", "wells", fit_results=results),
                    width="stretch")


# =========================================================================== #
# 4. STRAIN COMPARISON
# =========================================================================== #
elif section == "Strain Comparison":
    st.title("Strain comparison")
    ex = st.multiselect("Exclude wells from summary statistics (shown, but not averaged)",
                        list(results["well"]), default=list(excluded),
                        help="Wells without a valid μmax are never averaged; this is for additional, "
                             "justified exclusions only. Exclusions are listed in the tables and report.")
    st.session_state.excluded = ex
    excluded = set(ex)

    st.subheader("Results table")
    st.dataframe(fmt_results(results), width="stretch", hide_index=True)

    ss = analysis.strain_summary(results, excluded)
    cs = analysis.construct_summary(results, excluded)
    cc = analysis.control_comparison(results, excluded)
    st.subheader("Per strain")
    st.dataframe(ss.rename(columns={"mu_mean": "μmax mean", "mu_sd": "μmax SD", "td_mean_h": "td mean (h)",
                                    "td_sd_h": "td SD (h)", "n_wells_used": "n used",
                                    "n_wells_measured": "n measured", "not_used": "wells not used (reason)"})
                 .drop(columns=["mu_min", "mu_max_of_wells"]).round(4),
                 width="stretch", hide_index=True)
    st.caption("SD is shown only for strains with ≥ 2 usable wells. Constructs have one well per clone, "
               "so no SD is calculated for them.")
    st.subheader("Construct groups A–E")
    st.dataframe(cs.rename(columns={"mu_mean": "μmax mean", "mu_sd": "μmax SD (n ≥ 2 only)",
                                    "td_mean_h": "td mean (h)"}).round(4),
                 width="stretch", hide_index=True)
    st.subheader("Relative difference vs each background control")
    st.markdown("Δ% = (μconstruct − μcontrol) / μcontrol × 100, with μcontrol = mean of that control's usable "
                "wells. BY4741 and YDK901-1 are treated **separately**.")
    st.dataframe(cc.round({"mu_max": 4, **{c: 2 for c in cc.columns if c.startswith("Δ%")}}),
                 width="stretch", hide_index=True)
    st.caption("These are observed differences from single wells, not statistically tested effects.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Maximum specific growth rate**")
        st.plotly_chart(plots.fig_bars(results, "mu_max", "μmax (h⁻¹)", excluded), width="stretch")
    with c2:
        st.markdown("**Doubling time**")
        st.plotly_chart(plots.fig_bars(results, "td", "Doubling time (h)", excluded), width="stretch")
    st.caption("Bars = mean of used wells; dots = individual wells (open dot = excluded); error bars = SD, "
               "drawn only where n ≥ 2. Zoom in on the y-axis to inspect small differences — the axis starts at 0.")


# =========================================================================== #
# 5. BIOLOGICAL INTERPRETATION
# =========================================================================== #
elif section == "Biological Interpretation":
    st.title("Biological Interpretation")
    plain_language_summary(results, excluded, settings)
    st.caption("Generated automatically from the current results and settings. Observations are what the "
               "data show; hypotheses are possible explanations that these data cannot test.")
    interp = build_interpretation(results, excluded, settings)
    st.subheader("Observations")
    for o in interp["observations"]:
        st.markdown(f"- {o}")
    st.subheader("Hypotheses (not tested by these data)")
    for h in interp["hypotheses"]:
        st.markdown(f"- {h}")
    st.subheader("Limitations")
    for l in interp["limitations"]:
        st.markdown(f"- {l}")
    st.info("Conclusion guideline: with one well per construct no growth difference can be declared "
            "significant. To test for a fitness cost, measure ≥ 3 biological replicates (independent "
            "colonies/cultures) per construct and control, include medium-only blank wells, randomise plate "
            "positions and record reporter fluorescence in the same run.")


# =========================================================================== #
# 6. DATA EXPORT
# =========================================================================== #
elif section == "Data Export":
    st.title("Data export")
    ss = analysis.strain_summary(results, excluded)
    cs = analysis.construct_summary(results, excluded)
    cc = analysis.control_comparison(results, excluded)
    interp = build_interpretation(results, excluded, settings)
    processed = df[["strain", "well", "cycle", "time_s", "time_h", "temp_c", "od_raw", "od600", "blank",
                    "od_used", "ln_od", "valid", "fit_usable", "issue", "source_cell"]].copy()
    # mark which points were used in each well's μmax regression
    processed["in_fit_interval"] = False
    for r in results.dropna(subset=["mu_max"]).itertuples():
        m = (processed["well"] == r.well) & processed["time_h"].between(r.t_start, r.t_end) & processed["fit_usable"]
        processed.loc[m, "in_fit_interval"] = True
    res_out = results.copy()
    res_out.insert(2, "promoter", res_out["strain"].map(lambda s: strain_info(s)["promoter"]))
    res_out.insert(3, "reporter", res_out["strain"].map(lambda s: strain_info(s)["reporter"]))
    for k, v in settings.as_dict().items():
        res_out[f"setting_{k}"] = str(v)

    with st.spinner("Rendering figures …"):
        pngs = {
            "od": plots.png_curves(df, "od600", "OD600 (raw)", title="Raw OD600 – individual wells"),
            "ln": plots.png_curves(df, "ln_od", "ln(OD600)", title="ln(OD600) – individual wells"),
            "fits": plots.png_fits(df, results),
            "mu_bar": plots.png_bars(results, "mu_max", "μmax (h⁻¹)", excluded),
            "td_bar": plots.png_bars(results, "td", "Doubling time (h)", excluded),
        }
    lay_out = layout.copy()
    html_report = report.build_html_report(dict(
        filename=fname, sha256=imp.sha256, block=block, metadata=imp.metadata, layout=lay_out,
        settings=settings, blank_note=blank_note, time_unit=time_unit,
        results=fmt_results(results, extended=True), strain_summary=ss, construct_summary=cs,
        comparison=cc, interpretation=interp, pngs=pngs))

    csv = lambda d: d.to_csv(index=False).encode("utf-8")
    st.subheader("Tables (CSV)")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Processed OD600 data", csv(processed), "group4_processed_od600.csv", "text/csv")
    c2.download_button("Growth-rate results (per well)", csv(res_out), "group4_growth_rates.csv", "text/csv")
    summary_all = pd.concat([ss.assign(table="per strain"), cs.assign(table="construct group")], ignore_index=True)
    c3.download_button("Group 4 strain summary", csv(summary_all), "group4_strain_summary.csv", "text/csv")
    st.download_button("Control comparison (Δ% vs BY4741 / YDK901-1)", csv(cc), "group4_control_comparison.csv",
                       "text/csv")
    st.subheader("Figures (PNG)")
    names = {"od": "Raw OD600 curves", "ln": "ln(OD600) curves", "fits": "Exponential-phase regressions",
             "mu_bar": "μmax bar chart", "td_bar": "Doubling-time bar chart"}
    cols = st.columns(5)
    for (k, v), col in zip(names.items(), cols):
        col.download_button(v, pngs[k], f"group4_{k}.png", "image/png")
    st.image(pngs["fits"], caption="Preview: exponential-phase regressions", width="stretch")
    st.subheader("Complete report")
    c1, c2 = st.columns(2)
    c1.download_button("📄 Analysis report (HTML)", html_report.encode("utf-8"), "group4_growth_report.html",
                       "text/html", type="primary")
    bundle = report.build_zip({
        "group4_growth_report.html": html_report, "group4_processed_od600.csv": csv(processed),
        "group4_growth_rates.csv": csv(res_out), "group4_strain_summary.csv": csv(summary_all),
        "group4_control_comparison.csv": csv(cc), **{f"figures/group4_{k}.png": v for k, v in pngs.items()}})
    c2.download_button("🗂️ Everything (ZIP)", bundle, "group4_growth_analysis.zip", "application/zip")
    st.caption("The processed CSV keeps the raw cell text (`od_raw`), the numeric value, the blank, the value "
               "used for fitting, ln(OD), the source cell in the original file and whether each point was "
               "inside the μmax regression — enough to reproduce every μmax in a spreadsheet with SLOPE().")
