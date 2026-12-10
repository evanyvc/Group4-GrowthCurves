"""Self-contained HTML analysis report and a ZIP bundle of all outputs."""
from __future__ import annotations

import base64
import datetime as dt
import html
import io
import zipfile

import pandas as pd

from .analysis import __doc__ as METHOD_DOC
from .config import EXPERIMENT_INFO

CSS = """
body{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#191919;line-height:1.45}
h1{font-size:1.6em;margin-bottom:0}h2{border-bottom:1px solid #ddd;padding-bottom:4px;margin-top:1.8em}
table{border-collapse:collapse;font-size:12px;margin:8px 0;width:100%}
th,td{border:1px solid #ddd;padding:4px 6px;text-align:left;vertical-align:top}th{background:#f4f4f4}
img{max-width:100%;border:1px solid #eee;margin:8px 0}.small{color:#666;font-size:12px}
pre{background:#f7f7f7;padding:10px;font-size:11.5px;white-space:pre-wrap}
"""


def _table(df: pd.DataFrame, digits=4) -> str:
    return df.to_html(index=False, float_format=lambda x: f"{x:.{digits}f}", na_rep="–", border=0)


def _img(png: bytes, alt: str) -> str:
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{base64.b64encode(png).decode()}">'


def build_html_report(ctx: dict) -> str:
    """ctx keys: filename, sha256, block, metadata, layout, settings, blank_note,
    results, strain_summary, construct_summary, comparison, interpretation, pngs"""
    s = ctx["settings"]
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Group 4 growth analysis</title>"
             f"<style>{CSS}</style></head><body>",
             "<h1>Group 4 – Yeast growth-curve analysis</h1>",
             f"<p class='small'>Generated {dt.datetime.now():%Y-%m-%d %H:%M} · source file "
             f"<b>{html.escape(ctx['filename'])}</b> · SHA-256 {ctx['sha256'][:16]}…</p>",
             "<h2>1. Experiment</h2><table>" +
             "".join(f"<tr><th>{k}</th><td>{html.escape(v)}</td></tr>" for k, v in EXPERIMENT_INFO.items()) +
             "</table>",
             "<h2>2. Data provenance</h2>",
             f"<p>Measurement block <b>{html.escape(ctx['block'].name)}</b> in sheet "
             f"<b>{html.escape(ctx['block'].sheet)}</b>, header at {html.escape(ctx['block'].header_cell)}, "
             f"{ctx['block'].n_cycles} cycles, {ctx['block'].orientation} layout. Time column "
             f"'{html.escape(ctx['block'].time_header)}' interpreted as <b>{ctx['time_unit']}</b> "
             f"({html.escape(ctx['block'].time_unit_note)}) and converted to hours.</p>",
             "<table>" + "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>"
                                 for k, v in list(ctx["metadata"].items())[:20]) + "</table>",
             "<h3>Plate layout used</h3>", _table(ctx["layout"]),
             "<h2>3. Method and settings</h2>", f"<pre>{html.escape(METHOD_DOC)}</pre>",
             "<table>" + "".join(f"<tr><th>{k}</th><td>{html.escape(str(v))}</td></tr>"
                                 for k, v in s.as_dict().items()) + "</table>",
             f"<p><b>Blank:</b> {html.escape(ctx['blank_note'])}</p>",
             "<h2>4. Growth curves</h2>", _img(ctx["pngs"]["od"], "OD600 curves"),
             _img(ctx["pngs"]["ln"], "ln OD600 curves"),
             "<h2>5. Exponential-phase regressions</h2>", _img(ctx["pngs"]["fits"], "fits"),
             "<h2>6. Per-well results</h2>", _table(ctx["results"]),
             "<h2>7. Strain and construct comparison</h2>", _table(ctx["strain_summary"]),
             _table(ctx["construct_summary"]),
             "<p class='small'>SD is reported only where ≥ 2 wells were used. Δ% = (μconstruct − μcontrol) / "
             "μcontrol × 100, computed separately against each control.</p>",
             _table(ctx["comparison"], 2),
             _img(ctx["pngs"]["mu_bar"], "mu bar chart"), _img(ctx["pngs"]["td_bar"], "td bar chart"),
             "<h2>8. Biological interpretation</h2><h3>Observations</h3><ul>" +
             "".join(f"<li>{html.escape(x)}</li>" for x in ctx["interpretation"]["observations"]) +
             "</ul><h3>Hypotheses (not tested by these data)</h3><ul>" +
             "".join(f"<li>{html.escape(x)}</li>" for x in ctx["interpretation"]["hypotheses"]) +
             "</ul><h3>Limitations</h3><ul>" +
             "".join(f"<li>{html.escape(x)}</li>" for x in ctx["interpretation"]["limitations"]) +
             "</ul></body></html>"]
    return "".join(parts)


def build_zip(files: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data if isinstance(data, (bytes, bytearray)) else data.encode("utf-8"))
    return buf.getvalue()
