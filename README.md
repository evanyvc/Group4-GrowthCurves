# Group 4 – Yeast Growth-Curve Analysis

Streamlit app for the analysis of kinetic OD600 data (Tecan Spark, 24-well plate, YPD, 30 °C).
It determines the maximum specific growth rate (μmax) of the Group 4 reporter constructs
and the background controls BY4741 and YDK901-1.

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

Without an upload, the app uses `data/Group4_OD600_example.xlsx` (the 2026-12-08 run).
Upload any SparkControl Excel export or CSV in the sidebar to analyse another run.

## Files

| File | Content |
|---|---|
| `app.py` | Streamlit interface (6 sections) |
| `growthapp/config.py` | Experiment info, strain metadata, **default well → strain layout** |
| `growthapp/parsing.py` | Format-independent detection of the measurement table (horizontal or vertical), raw-cell traceability |
| `growthapp/analysis.py` | Blank handling, sliding-window regression, μmax selection, flags, summaries (method in module docstring) |
| `growthapp/interpretation.py` | Rule-based interpretation (observations / hypotheses / limitations) |
| `growthapp/plots.py` | Plotly (interactive) and Matplotlib (PNG export) figures |
| `growthapp/report.py` | HTML report and ZIP bundle |
| `tests/test_growthapp.py` | Validation tests: `python -m pytest -q tests` |

## Method in short

μ = slope of ln(OD600 − blank) vs time. A fixed-length window (default 2 h = 25 points) is
slid over each curve; windows with R² ≥ 0.98 and a ln(OD) rise ≥ 0.35 are eligible; μmax is the
steepest eligible window. Doubling time = ln 2 / μmax. All settings are adjustable in the sidebar,
and any well can be refitted over a manually chosen interval (recorded as "manual").

## Reproducing a μmax by hand

Download *Processed OD600 data*. For one well, take the rows with `in_fit_interval = TRUE` and
compute `=SLOPE(ln_od, time_h)` in Excel. Each row also carries `source_cell`, the exact cell of
the original Tecan export.
