"""Interactive (Plotly) and static PNG (Matplotlib) figures.

Encoding: colour = strain (fixed per strain), line dash = promoter
(solid synthetic, dashed TEF, dotted control), marker = reporter.
"""
from __future__ import annotations

import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .config import PROMOTER_DASH, REPORTER_SYMBOL, strain_color, strain_info

FONT = dict(family="Inter, Segoe UI, Arial, sans-serif", size=13)
GRID = "rgba(128,128,128,0.18)"
MPL_DASH = {"solid": "-", "dash": "--", "dot": ":"}


def _layout(fig, xtitle, ytitle, height=480, log_y=False):
    fig.update_layout(
        template="plotly_white", font=FONT, height=height, hovermode="x unified",
        margin=dict(l=60, r=20, t=60, b=50),
        legend=dict(title="", orientation="h", x=0, y=1.02, yanchor="bottom", bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title=xtitle, gridcolor=GRID, zeroline=False),
        yaxis=dict(title=ytitle, gridcolor=GRID, zeroline=False,
                   type="log" if log_y else "linear"),
    )
    return fig


def _label(strain, well, show_well=True):
    return f"{strain} ({well})" if show_well else strain


# --------------------------------------------------------------------------- #
# Curves
# --------------------------------------------------------------------------- #
def curve_data(df: pd.DataFrame, ycol: str, mode: str) -> list[dict]:
    """Return traces as dicts: individual wells, or mean ± SD per strain."""
    traces = []
    if mode == "wells":
        for (strain, well), g in df.groupby(["strain", "well"], sort=False):
            traces.append({"strain": strain, "name": _label(strain, well), "t": g["time_h"].values,
                           "y": g[ycol].values, "sd": None, "n": 1})
    else:
        for strain, g in df.groupby("strain", sort=False):
            p = g.pivot_table(index="cycle", columns="well", values=ycol)
            tt = g.groupby("cycle")["time_h"].mean().reindex(p.index)
            n = p.shape[1]
            traces.append({"strain": strain, "name": f"{strain} (mean of {n} well{'s' if n > 1 else ''})",
                           "t": tt.values, "y": p.mean(axis=1).values,
                           "sd": p.std(axis=1, ddof=1).values if n > 1 else None, "n": n})
    return traces


def fig_curves(df: pd.DataFrame, ycol="od600", ytitle="OD600", mode="wells", log_y=False,
               fit_results: pd.DataFrame | None = None) -> go.Figure:
    fig = go.Figure()
    for tr in curve_data(df, ycol, mode):
        info = strain_info(tr["strain"])
        col = strain_color(tr["strain"])
        if tr["sd"] is not None:
            fig.add_trace(go.Scatter(
                x=np.r_[tr["t"], tr["t"][::-1]], y=np.r_[tr["y"] + tr["sd"], (tr["y"] - tr["sd"])[::-1]],
                fill="toself", fillcolor=col, opacity=0.15, line=dict(width=0),
                hoverinfo="skip", showlegend=False, legendgroup=tr["name"]))
        fig.add_trace(go.Scatter(
            x=tr["t"], y=tr["y"], name=tr["name"], legendgroup=tr["name"], mode="lines",
            line=dict(color=col, width=2, dash=PROMOTER_DASH.get(info["promoter"], "solid")),
            hovertemplate="%{y:.4f}"))
    if fit_results is not None and mode == "wells":
        # shade the selected exponential interval of each well on hover-able markers
        for _, r in fit_results.dropna(subset=["mu_max"]).iterrows():
            g = df[(df["well"] == r["well"]) & df["time_h"].between(r["t_start"], r["t_end"])]
            fig.add_trace(go.Scatter(
                x=g["time_h"], y=g[ycol], mode="lines", showlegend=False,
                line=dict(color=strain_color(r["strain"]), width=6), opacity=0.25,
                hoverinfo="skip", legendgroup=_label(r["strain"], r["well"])))
    return _layout(fig, "Time (h)", ytitle, log_y=log_y)


def fig_fit(wdf: pd.DataFrame, res: dict) -> go.Figure:
    """ln(OD) vs time for one well with the selected regression line."""
    fig = go.Figure()
    col = strain_color(res["strain"])
    usable = wdf[wdf["fit_usable"]]
    in_win = usable["time_h"].between(res["t_start"], res["t_end"]) if np.isfinite(res["mu_max"]) \
        else pd.Series(False, index=usable.index)
    fig.add_trace(go.Scatter(x=usable.loc[~in_win, "time_h"], y=usable.loc[~in_win, "ln_od"],
                             mode="markers", name="ln(OD) – outside fit", marker=dict(color="#9c9c9c", size=6),
                             customdata=usable.loc[~in_win, ["od600", "source_cell"]],
                             hovertemplate="t=%{x:.3f} h<br>ln(OD)=%{y:.4f}<br>raw OD=%{customdata[0]}<br>%{customdata[1]}<extra></extra>"))
    fig.add_trace(go.Scatter(x=usable.loc[in_win, "time_h"], y=usable.loc[in_win, "ln_od"],
                             mode="markers", name="ln(OD) – fitted interval", marker=dict(color=col, size=8),
                             customdata=usable.loc[in_win, ["od600", "source_cell"]],
                             hovertemplate="t=%{x:.3f} h<br>ln(OD)=%{y:.4f}<br>raw OD=%{customdata[0]}<br>%{customdata[1]}<extra></extra>"))
    if np.isfinite(res["mu_max"]):
        tt = np.linspace(max(res["t_start"] - 1.5, 0), res["t_end"] + 1.5, 50)
        a = float(np.mean(usable.loc[in_win, "ln_od"]) - res["mu_max"] * np.mean(usable.loc[in_win, "time_h"]))
        fig.add_trace(go.Scatter(x=tt, y=a + res["mu_max"] * tt, mode="lines", name="regression",
                                 line=dict(color="#191919", width=2, dash="dash"), hoverinfo="skip"))
        fig.add_vrect(x0=res["t_start"], x1=res["t_end"], fillcolor=col, opacity=0.08, line_width=0)
        fig.add_annotation(
            x=res["t_end"], y=a + res["mu_max"] * res["t_end"], xanchor="left", yanchor="top",
            text=f"μmax = {res['mu_max']:.4f} h⁻¹<br>R² = {res['r2']:.4f}<br>"
                 f"{res['t_start']:.2f}–{res['t_end']:.2f} h", showarrow=False,
            bgcolor="rgba(255,255,255,0.8)", font=dict(size=12))
    excluded = wdf[~wdf["fit_usable"]]
    if len(excluded):
        fig.add_trace(go.Scatter(x=excluded["time_h"], y=np.full(len(excluded), usable["ln_od"].min() if len(usable) else 0),
                                 mode="markers", name="not log-transformable / invalid",
                                 marker=dict(symbol="x", color="#ec4647", size=7)))
    fig = _layout(fig, "Time (h)", "ln(OD600)", height=420)
    fig.update_layout(hovermode="closest", title=dict(text=f"{res['strain']} – well {res['well']}", x=0))
    return fig


def fig_windows(win: pd.DataFrame, res: dict, strain: str) -> go.Figure:
    """Diagnostic: slope of every sliding window vs window midpoint."""
    fig = go.Figure()
    if len(win):
        e = win[win["eligible"]]
        ne = win[~win["eligible"]]
        fig.add_trace(go.Scatter(x=ne["t_mid"], y=ne["slope"], mode="markers", name="not eligible",
                                 marker=dict(color="#c4c4c4", size=5),
                                 customdata=ne[["r2", "t_start", "t_end"]],
                                 hovertemplate="window %{customdata[1]:.2f}–%{customdata[2]:.2f} h<br>μ=%{y:.4f}<br>R²=%{customdata[0]:.4f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=e["t_mid"], y=e["slope"], mode="markers", name="eligible window",
                                 marker=dict(color=strain_color(strain), size=6),
                                 customdata=e[["r2", "t_start", "t_end"]],
                                 hovertemplate="window %{customdata[1]:.2f}–%{customdata[2]:.2f} h<br>μ=%{y:.4f}<br>R²=%{customdata[0]:.4f}<extra></extra>"))
        if np.isfinite(res["mu_max"]):
            fig.add_hline(y=res["mu_max"], line=dict(color="#191919", dash="dash", width=1),
                          annotation_text=f"selected μ = {res['mu_max']:.4f} h⁻¹", annotation_position="top left")
    fig = _layout(fig, "Window midpoint (h)", "Window slope μ (h⁻¹)", height=320)
    fig.update_layout(hovermode="closest", title=dict(text="Sliding-window slopes (diagnostic)", x=0))
    return fig


def fig_bars(results: pd.DataFrame, value="mu_max", ytitle="μmax (h⁻¹)", excluded=frozenset()) -> go.Figure:
    """Bar per strain (mean of used wells) with every individual well overlaid.
    Error bars (SD) only for strains with ≥ 2 used wells."""
    fig = go.Figure()
    r = results.copy()
    r["val"] = r["mu_max"] if value == "mu_max" else r["doubling_time_h"]
    r["used"] = r["mu_max"].notna() & ~r["well"].isin(excluded)
    strains = list(dict.fromkeys(r["strain"]))
    for st in strains:
        g = r[(r["strain"] == st) & r["used"]]
        if not len(g):
            continue
        n = len(g)
        sd = g["val"].std(ddof=1) if n >= 2 else None
        fig.add_trace(go.Bar(
            x=[st], y=[g["val"].mean()], name=st, marker_color=strain_color(st), opacity=0.85,
            error_y=dict(type="data", array=[sd], visible=sd is not None, color="#444"),
            hovertemplate=f"{st}<br>mean %{{y:.4f}} (n={n}{', SD %.4f' % sd if sd is not None else ''})<extra></extra>",
            showlegend=False, width=0.6))
    pts = r[r["val"].notna()]
    fig.add_trace(go.Scatter(
        x=pts["strain"], y=pts["val"], mode="markers", name="individual wells",
        marker=dict(color=["#191919" if u else "#ffffff" for u in pts["used"]], size=9,
                    line=dict(color="#191919", width=1.5)),
        text=pts["well"] + np.where(pts["used"], "", " (excluded)"),
        hovertemplate="%{text}: %{y:.4f}<extra></extra>"))
    fig = _layout(fig, "", ytitle, height=420)
    fig.update_layout(hovermode="closest", bargap=0.3,
                      legend=dict(orientation="h", y=1.08, x=0))
    return fig


# --------------------------------------------------------------------------- #
# Static PNG versions (Matplotlib – no browser dependency)
# --------------------------------------------------------------------------- #
def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def png_curves(df, ycol="od600", ytitle="OD600", mode="wells", title="") -> bytes:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for tr in curve_data(df, ycol, mode):
        info = strain_info(tr["strain"])
        col = strain_color(tr["strain"])
        ax.plot(tr["t"], tr["y"], color=col, lw=1.8,
                ls=MPL_DASH[PROMOTER_DASH.get(info["promoter"], "solid")], label=tr["name"])
        if tr["sd"] is not None:
            ax.fill_between(tr["t"], tr["y"] - tr["sd"], tr["y"] + tr["sd"], color=col, alpha=0.15, lw=0)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(ytitle)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    return _png(fig)


def png_fits(df, results) -> bytes:
    """Grid of ln(OD) vs time with regression line for every well."""
    wells = list(results["well"])
    ncol = 3
    nrow = int(np.ceil(len(wells) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.1 * nrow), squeeze=False)
    for ax, (_, r) in zip(axes.flat, results.iterrows()):
        w = df[(df["well"] == r["well"]) & df["fit_usable"]]
        col = strain_color(r["strain"])
        ax.plot(w["time_h"], w["ln_od"], ".", color="#9c9c9c", ms=3)
        if np.isfinite(r["mu_max"]):
            m = w["time_h"].between(r["t_start"], r["t_end"])
            ax.plot(w.loc[m, "time_h"], w.loc[m, "ln_od"], "o", color=col, ms=3.5)
            a = w.loc[m, "ln_od"].mean() - r["mu_max"] * w.loc[m, "time_h"].mean()
            tt = np.linspace(max(r["t_start"] - 1.5, 0), r["t_end"] + 1.5, 20)
            ax.plot(tt, a + r["mu_max"] * tt, "k--", lw=1)
            ax.text(0.03, 0.97, f"μ = {r['mu_max']:.4f} h⁻¹\nR² = {r['r2']:.4f}\n"
                    f"{r['t_start']:.2f}–{r['t_end']:.2f} h", transform=ax.transAxes,
                    va="top", fontsize=8)
        else:
            ax.text(0.03, 0.97, f"μmax not determined\n({r['quality']})", transform=ax.transAxes,
                    va="top", fontsize=8, color="#c00")
        ax.set_title(f"{r['strain']} – {r['well']}", fontsize=9, loc="left")
        ax.set_xlabel("Time (h)", fontsize=8)
        ax.set_ylabel("ln(OD600)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
    for ax in list(axes.flat)[len(wells):]:
        ax.axis("off")
    fig.tight_layout()
    return _png(fig)


def png_bars(results, value="mu_max", ytitle="μmax (h⁻¹)", excluded=frozenset()) -> bytes:
    r = results.copy()
    r["val"] = r["mu_max"] if value == "mu_max" else r["doubling_time_h"]
    r["used"] = r["mu_max"].notna() & ~r["well"].isin(excluded)
    strains = list(dict.fromkeys(r["strain"]))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, st in enumerate(strains):
        g = r[(r["strain"] == st) & r["used"]]
        if len(g):
            sd = g["val"].std(ddof=1) if len(g) >= 2 else None
            ax.bar(i, g["val"].mean(), color=strain_color(st), alpha=0.85, width=0.6,
                   yerr=sd, capsize=4 if sd is not None else 0)
        allp = r[(r["strain"] == st) & r["val"].notna()]
        for _, p in allp.iterrows():
            ax.plot(i, p["val"], "o", mfc="k" if p["used"] else "w", mec="k", ms=5)
    ax.set_xticks(range(len(strains)))
    ax.set_xticklabels(strains, rotation=20, ha="right")
    ax.set_ylabel(ytitle)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Bars: mean of used wells; points: individual wells; error bar: SD (only n ≥ 2)",
                 fontsize=8, loc="left")
    return _png(fig)
