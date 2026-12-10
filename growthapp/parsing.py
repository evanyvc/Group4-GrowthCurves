"""Import of Tecan SparkControl exports (Excel) and plain CSV tables.

The parser does NOT rely on fixed row/column positions. It scans every sheet
for a *measurement block*: a header line that contains a time label
(e.g. "Time [s]") together with well labels (A1, B4, ...). Both orientations
used by Tecan software are supported:

* horizontal – one row per cycle, one column per well (SparkControl default)
* vertical   – one row per well, one column per cycle ("Time [s]" is a row)

Raw cell contents are kept unchanged next to the numeric value, together with
the source cell (sheet!A1 reference), so every number can be traced back to
the original file. Nothing is dropped: unusable cells are flagged instead.
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass, field
from datetime import time as dtime, timedelta

import numpy as np
import pandas as pd

WELL_RE = re.compile(r"^\s*([A-Pa-p])\s*0?(\d{1,2})\s*$")
TIME_RE = re.compile(r"^\s*time\b", re.I)
CYCLE_RE = re.compile(r"^\s*cycle", re.I)
TEMP_RE = re.compile(r"^\s*temp", re.I)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def normalise_well(label) -> str | None:
    """'a04' -> 'A4'; returns None if the label is not a well name."""
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return None
    m = WELL_RE.match(str(label))
    if not m:
        return None
    return f"{m.group(1).upper()}{int(m.group(2))}"


def col_letter(idx0: int) -> str:
    """0-based column index -> Excel column letters."""
    s, n = "", idx0 + 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def to_number(value) -> float:
    """Convert a raw cell to float; NaN if empty or non-numeric (e.g. 'OVER')."""
    if value is None:
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    s = str(value).strip().replace(",", ".") if isinstance(value, str) else str(value)
    try:
        return float(s)
    except ValueError:
        return np.nan


def time_to_seconds(value, unit: str) -> float:
    """Convert a time cell to seconds. Handles datetime.time / timedelta too."""
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, dtime):
        return value.hour * 3600 + value.minute * 60 + value.second + value.microsecond / 1e6
    if isinstance(value, str) and re.match(r"^\s*\d+:\d{2}(:\d{2}(\.\d+)?)?\s*$", value):
        parts = [float(p) for p in value.strip().split(":")]
        while len(parts) < 3:
            parts.append(0.0)
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    x = to_number(value)
    return x * {"s": 1.0, "min": 60.0, "h": 3600.0}.get(unit, 1.0)


def detect_time_unit(header: str, values) -> tuple[str, str]:
    """Return (unit, how_detected). unit is 's', 'min' or 'h'."""
    h = str(header).lower()
    if re.search(r"\[\s*s(ec)?\s*\]|\(s(ec)?\)|seconds", h):
        return "s", f"from header '{header}'"
    if re.search(r"\[\s*min\s*\]|\(min\)|minutes", h):
        return "min", f"from header '{header}'"
    if re.search(r"\[\s*h\s*\]|\(h\)|hours", h):
        return "h", f"from header '{header}'"
    if any(isinstance(v, (timedelta, dtime)) for v in values):
        return "s", "time objects (hh:mm:ss) in cells"
    nums = np.array([to_number(v) for v in values], dtype=float)
    nums = nums[np.isfinite(nums)]
    # Heuristic only used when the header gives no unit; shown to the user.
    if nums.size and nums.max() > 500:
        return "s", "GUESSED from magnitude (max > 500) – please confirm"
    if nums.size and nums.max() > 48:
        return "min", "GUESSED from magnitude – please confirm"
    return "h", "GUESSED from magnitude – please confirm"


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #
@dataclass
class MeasurementBlock:
    name: str                      # e.g. "OD600"
    sheet: str
    orientation: str               # "horizontal" or "vertical"
    header_cell: str               # cell reference of the time header
    time_header: str
    time_unit: str
    time_unit_note: str
    raw: pd.DataFrame              # long table of raw cells (see build_raw_long)
    wells: list[str] = field(default_factory=list)
    n_cycles: int = 0


@dataclass
class ImportResult:
    filename: str
    sha256: str
    sheets: list[str]
    metadata: dict
    blocks: list[MeasurementBlock]
    messages: list[str]


# --------------------------------------------------------------------------- #
# Reading files into "grids" of raw cells
# --------------------------------------------------------------------------- #
def read_grids(file_bytes: bytes, filename: str) -> dict[str, pd.DataFrame]:
    """Return {sheet_name: DataFrame of raw cells (no header inference)}."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        engine = "openpyxl" if not name.endswith(".xls") else None
        sheets = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None, header=None,
                               dtype=object, engine=engine)
        return {str(k): v for k, v in sheets.items()}
    # CSV / TSV / TXT: sniff encoding and delimiter.
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = file_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    sample = text[:20000]
    try:
        delim = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    except csv.Error:
        delim = ","
    rows = list(csv.reader(io.StringIO(text), delimiter=delim))
    width = max((len(r) for r in rows), default=0)
    rows = [r + [None] * (width - len(r)) for r in rows]
    df = pd.DataFrame(rows, dtype=object).replace({"": None})
    return {"CSV": df}


def _is_empty(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip())


def extract_metadata(grid: pd.DataFrame, stop_row: int) -> dict:
    """Key/value pairs from the instrument header (first text cell = key,
    next non-empty cell in the same row = value)."""
    meta = {}
    for r in range(min(stop_row, len(grid))):
        cells = [c for c in grid.iloc[r].tolist() if not _is_empty(c)]
        if len(cells) >= 2 and isinstance(cells[0], str):
            key = cells[0].rstrip(":").strip()
            if key and key not in meta and normalise_well(key) is None and key != "<>":
                meta[key] = str(cells[1])
    return meta


def _block_name(grid: pd.DataFrame, header_row: int) -> str:
    """The label just above a Tecan data block (e.g. 'OD600')."""
    for r in range(header_row - 1, max(header_row - 4, -1), -1):
        cells = [c for c in grid.iloc[r].tolist() if not _is_empty(c)]
        if len(cells) == 1 and isinstance(cells[0], str):
            return cells[0].strip()
    return "Measurement"


def find_blocks(grid: pd.DataFrame, sheet: str) -> list[MeasurementBlock]:
    """Locate every measurement block in one sheet."""
    blocks = []
    n_rows, n_cols = grid.shape
    vals = grid.values

    # ---- horizontal: a header row with a 'Time' cell and well labels -------
    for r in range(n_rows):
        row = vals[r]
        wells = {c: normalise_well(v) for c, v in enumerate(row) if normalise_well(v)}
        time_cols = [c for c, v in enumerate(row) if isinstance(v, str) and TIME_RE.match(v)]
        if len(wells) >= 1 and time_cols:
            tc = time_cols[0]
            cycle_c = next((c for c, v in enumerate(row) if isinstance(v, str) and CYCLE_RE.match(v)), None)
            temp_c = next((c for c, v in enumerate(row) if isinstance(v, str) and TEMP_RE.match(v)), None)
            # data rows: continue while the time cell is filled
            data_rows = []
            rr = r + 1
            while rr < n_rows and not _is_empty(vals[rr][tc]):
                data_rows.append(rr)
                rr += 1
            if not data_rows:
                continue
            recs = []
            for k, dr in enumerate(data_rows):
                for c, w in wells.items():
                    recs.append({
                        "well": w,
                        "cycle": to_number(vals[dr][cycle_c]) if cycle_c is not None else k + 1,
                        "time_cell": vals[dr][tc],
                        "temp_c": to_number(vals[dr][temp_c]) if temp_c is not None else np.nan,
                        "od_raw": vals[dr][c],
                        "source_cell": f"{sheet}!{col_letter(c)}{dr + 1}",
                    })
            unit, note = detect_time_unit(row[tc], [vals[d][tc] for d in data_rows])
            blocks.append(MeasurementBlock(
                name=_block_name(grid, r), sheet=sheet, orientation="horizontal",
                header_cell=f"{sheet}!{col_letter(tc)}{r + 1}", time_header=str(row[tc]),
                time_unit=unit, time_unit_note=note, raw=pd.DataFrame(recs),
                wells=list(wells.values()), n_cycles=len(data_rows)))

    # ---- vertical: a row whose first non-empty cell is 'Time', wells below --
    for r in range(n_rows):
        first_c = next((c for c in range(n_cols) if not _is_empty(vals[r][c])), None)
        if first_c is None:
            continue
        lab = vals[r][first_c]
        if not (isinstance(lab, str) and TIME_RE.match(lab)):
            continue
        # skip if this row is already a horizontal header (has well labels)
        if any(normalise_well(v) for v in vals[r]):
            continue
        data_cols = [c for c in range(first_c + 1, n_cols) if not _is_empty(vals[r][c])]
        if not data_cols:
            continue
        cycle_r = temp_r = None
        well_rows = {}
        for rr in range(max(0, r - 3), min(n_rows, r + 400)):
            v = vals[rr][first_c]
            if isinstance(v, str) and CYCLE_RE.match(v):
                cycle_r = rr
            elif isinstance(v, str) and TEMP_RE.match(v):
                temp_r = rr
            elif rr > r and normalise_well(v):
                well_rows[rr] = normalise_well(v)
            elif rr > r + 2 and _is_empty(v) and well_rows:
                break
        if not well_rows:
            continue
        recs = []
        for k, c in enumerate(data_cols):
            for rr, w in well_rows.items():
                recs.append({
                    "well": w,
                    "cycle": to_number(vals[cycle_r][c]) if cycle_r is not None else k + 1,
                    "time_cell": vals[r][c],
                    "temp_c": to_number(vals[temp_r][c]) if temp_r is not None else np.nan,
                    "od_raw": vals[rr][c],
                    "source_cell": f"{sheet}!{col_letter(c)}{rr + 1}",
                })
        unit, note = detect_time_unit(lab, [vals[r][c] for c in data_cols])
        blocks.append(MeasurementBlock(
            name=_block_name(grid, cycle_r if cycle_r is not None else r), sheet=sheet,
            orientation="vertical", header_cell=f"{sheet}!{col_letter(first_c)}{r + 1}",
            time_header=str(lab), time_unit=unit, time_unit_note=note,
            raw=pd.DataFrame(recs), wells=list(well_rows.values()), n_cycles=len(data_cols)))
    return blocks


def import_file(file_bytes: bytes, filename: str) -> ImportResult:
    """Read a file and return all measurement blocks plus instrument metadata."""
    grids = read_grids(file_bytes, filename)
    blocks, metadata, messages = [], {}, []
    for sheet, grid in grids.items():
        found = find_blocks(grid, sheet)
        blocks.extend(found)
        if found:
            first_row = int(re.search(r"(\d+)$", found[0].header_cell).group(1))
            metadata.update(extract_metadata(grid, first_row - 1))
    if not blocks:
        messages.append("No measurement table found: expected a header containing a "
                        "'Time' label and well names such as A1, B4 …")
    return ImportResult(filename=filename, sha256=hashlib.sha256(file_bytes).hexdigest(),
                        sheets=list(grids), metadata=metadata, blocks=blocks, messages=messages)


def pick_od_block(blocks: list[MeasurementBlock]) -> int:
    """Index of the block most likely to be OD600 (name contains OD/600/Abs)."""
    for i, b in enumerate(blocks):
        if re.search(r"od\s*600|600", b.name, re.I):
            return i
    for i, b in enumerate(blocks):
        if re.search(r"\bod\b|abs", b.name, re.I):
            return i
    return 0


# --------------------------------------------------------------------------- #
# Building the processed long table
# --------------------------------------------------------------------------- #
def build_long_table(block: MeasurementBlock, layout: pd.DataFrame, time_unit: str) -> pd.DataFrame:
    """Join raw measurements with the plate layout.

    layout: columns 'well', 'strain' (+ optional 'include').
    Returns one row per (well, cycle) with raw and numeric OD600, time in s
    and h, and a validity flag + reason. Raw values are never altered.
    """
    raw = block.raw.copy()
    lay = layout.copy()
    lay["well"] = lay["well"].map(normalise_well)
    if "include" in lay:
        lay = lay[lay["include"].astype(bool)]
    lay = lay.dropna(subset=["well"]).drop_duplicates("well")
    df = raw.merge(lay[["well", "strain"]], on="well", how="inner")

    df["time_s"] = [time_to_seconds(v, time_unit) for v in df["time_cell"]]
    df["time_h"] = df["time_s"] / 3600.0          # seconds -> hours
    df["od600"] = [to_number(v) for v in df["od_raw"]]

    def reason(row):
        if _is_empty(row["od_raw"]):
            return "missing value"
        if not np.isfinite(row["od600"]):
            return f"non-numeric value '{row['od_raw']}'"
        if not np.isfinite(row["time_s"]):
            return "missing/invalid time"
        if row["od600"] <= 0:
            return "OD600 ≤ 0 (cannot be log-transformed)"
        return ""

    df["issue"] = df.apply(reason, axis=1)
    df["valid"] = df["issue"] == ""
    df["od_raw"] = df["od_raw"].astype(str)
    order = {w: i for i, w in enumerate(lay["well"])}
    df["_o"] = df["well"].map(order)
    df = df.sort_values(["_o", "time_s"]).drop(columns=["_o", "time_cell"]).reset_index(drop=True)
    return df[["strain", "well", "cycle", "time_s", "time_h", "temp_c", "od_raw",
               "od600", "valid", "issue", "source_cell"]]
