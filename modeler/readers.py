"""
Read uploaded tabular files into DataFrames.

Every reader returns a list of `Table` (one per file, or one per Excel sheet). Text-like formats
(CSV/TSV/TXT and Excel) are read with every cell as a string and no header, so the header row,
types and nulls are decided here and in profile.py rather than guessed by pandas.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
from dataclasses import dataclass, field

import pandas as pd

TEXT_EXT = {".csv", ".tsv", ".txt", ".tab", ".psv", ".dat"}
EXCEL_EXT = {".xlsx", ".xlsm", ".xls"}
PARQUET_EXT = {".parquet", ".pq"}
JSON_EXT = {".json", ".jsonl", ".ndjson"}
SUPPORTED = sorted(TEXT_EXT | EXCEL_EXT | PARQUET_EXT | JSON_EXT)

ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
NULL_TOKENS = {"", "null", "none", "nan", "na", "n/a", "#n/a", "nil", "(null)"}

_NUM = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_DATEISH = re.compile(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}([ T].*)?$")


@dataclass
class Table:
    name: str                      # dataset name proposal (file stem, or stem + sheet)
    file: str
    df: pd.DataFrame
    headers: list = field(default_factory=list)   # original header text per column ("" when missing)
    has_header: bool = True
    sheet: str | None = None
    total_rows: int = 0            # rows in the file (before the profiling cap)
    typed: bool = False            # True when the format carries real types (Parquet, JSON)
    notes: list = field(default_factory=list)


@dataclass
class ReadOptions:
    delimiter: str | None = None   # None = sniff
    header: str = "auto"           # auto | none | first
    max_rows: int = 200_000


def stem(file_name: str) -> str:
    return os.path.splitext(os.path.basename(file_name))[0]


def read_file(file_name: str, data: bytes, opts: ReadOptions | None = None) -> list[Table]:
    opts = opts or ReadOptions()
    ext = os.path.splitext(file_name)[1].lower()
    if ext in EXCEL_EXT:
        return _read_excel(file_name, data, opts)
    if ext in PARQUET_EXT:
        return [_typed(file_name, pd.read_parquet(io.BytesIO(data)), opts)]
    if ext in JSON_EXT:
        return [_typed(file_name, _read_json(data, ext), opts)]
    if ext in TEXT_EXT or not ext:
        return [_read_text(file_name, data, opts)]
    raise ValueError(f"{file_name}: unsupported file type {ext}. Supported: {', '.join(SUPPORTED)}")


# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #
def decode(data: bytes) -> tuple[str, str]:
    for enc in ENCODINGS:
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace"), "latin-1"


def sniff_delimiter(text: str, ext: str = "") -> str:
    if ext in (".tsv", ".tab"):
        return "\t"
    if ext == ".psv":
        return "|"
    sample = "\n".join(text.splitlines()[:50])
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        counts = {d: sample.count(d) for d in (",", "\t", ";", "|")}
        best = max(counts, key=counts.get)
        return best if counts[best] else ","


def _read_text(file_name: str, data: bytes, opts: ReadOptions) -> Table:
    text, enc = decode(data)
    ext = os.path.splitext(file_name)[1].lower()
    delim = opts.delimiter or sniff_delimiter(text, ext)
    raw = pd.read_csv(io.StringIO(text), sep=delim, header=None, dtype=str, keep_default_na=False,
                      skip_blank_lines=True, engine="python", on_bad_lines="warn")
    notes = [f"Read as text ({enc}), delimiter {delim!r}."]
    return _from_raw(file_name, raw, opts, notes)


def _read_excel(file_name: str, data: bytes, opts: ReadOptions) -> list[Table]:
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, dtype=object)
    out = []
    for sheet, raw in sheets.items():
        raw = raw.dropna(how="all").dropna(axis=1, how="all")
        if raw.empty:
            continue
        raw = raw.map(_cell_text).reset_index(drop=True)
        raw.columns = range(raw.shape[1])
        name = stem(file_name) if len(sheets) == 1 else f"{stem(file_name)}_{sheet}"
        t = _from_raw(file_name, raw, opts, [f"Excel sheet {sheet!r}."], name=name)
        t.sheet = str(sheet)
        out.append(t)
    if not out:
        raise ValueError(f"{file_name}: every sheet is empty")
    return out


def _cell_text(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    if isinstance(v, pd.Timestamp):
        return v.isoformat(sep=" ") if (v.hour or v.minute or v.second) else v.date().isoformat()
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _looks_typed(value: str) -> bool:
    v = value.strip()
    return bool(_NUM.match(v.replace(",", ""))) or bool(_DATEISH.match(v))


def detect_header(raw: pd.DataFrame) -> bool:
    """True when row 1 reads as column labels. Evidence comes from columns whose body is numbers or dates:
    a text cell on top of them is a label, a number or date on top means row 1 is data."""
    if len(raw) < 2:
        return True
    first, body = raw.iloc[0], raw.iloc[1:min(len(raw), 201)]
    label, data = 0, 0
    for c in raw.columns:
        vals = [str(v).strip() for v in body[c] if str(v).strip().lower() not in NULL_TOKENS]
        if not vals:
            continue
        typed_share = sum(_looks_typed(v) for v in vals) / len(vals)
        top = str(first[c]).strip()
        if typed_share >= 0.9:
            if top and not _looks_typed(top):
                label += 1
            elif top:
                data += 1
    if label or data:
        return label >= data
    # all-text file: labels are usually unique, non-empty and do not repeat in the body
    tops = [str(v).strip() for v in first]
    in_body = sum(any(t == str(x).strip() for x in body[c]) for c, t in zip(raw.columns, tops) if t)
    return all(tops) and len(set(tops)) == len(tops) and in_body == 0


def _from_raw(file_name: str, raw: pd.DataFrame, opts: ReadOptions, notes: list, name: str | None = None) -> Table:
    if raw.empty:
        raise ValueError(f"{file_name}: no rows")
    has_header = {"none": False, "first": True}.get(opts.header) if opts.header != "auto" else detect_header(raw)
    if has_header:
        headers = [str(v).strip() for v in raw.iloc[0]]
        body = raw.iloc[1:].reset_index(drop=True)
    else:
        headers = [""] * raw.shape[1]
        body = raw
        notes.append("Row 1 looks like data, so the file was read without a header.")
    total = len(body)
    if total > opts.max_rows:
        body = body.iloc[:opts.max_rows]
        notes.append(f"Profiled the first {opts.max_rows:,} of {total:,} rows.")
    body = body.copy()
    body.columns = [f"__c{i}" for i in range(body.shape[1])]
    return Table(name=name or stem(file_name), file=os.path.basename(file_name), df=body, headers=headers,
                 has_header=bool(has_header), total_rows=total, notes=notes)


# --------------------------------------------------------------------------- #
# Typed formats
# --------------------------------------------------------------------------- #
def _read_json(data: bytes, ext: str) -> pd.DataFrame:
    text, _ = decode(data)
    stripped = text.lstrip()
    if ext in (".jsonl", ".ndjson") or (stripped.startswith("{") and "\n{" in stripped):
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        doc = json.loads(text)
        if isinstance(doc, dict):
            lists = [v for v in doc.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
            rows = lists[0] if len(lists) == 1 else [doc]
        else:
            rows = doc
    if not isinstance(rows, list) or not rows:
        raise ValueError("JSON has no list of records")
    df = pd.json_normalize(rows, max_level=1, sep="_")
    for c in df.columns:   # deeper nesting stays as JSON text
        if df[c].map(lambda v: isinstance(v, (dict, list))).any():
            df[c] = df[c].map(lambda v: json.dumps(v) if isinstance(v, (dict, list)) else v)
    return df


def _typed(file_name: str, df: pd.DataFrame, opts: ReadOptions) -> Table:
    if df.empty:
        raise ValueError(f"{file_name}: no rows")
    headers = [str(c).strip() for c in df.columns]
    total = len(df)
    notes = [f"Read {os.path.splitext(file_name)[1].lstrip('.').upper()} with its own column types."]
    if total > opts.max_rows:
        df = df.iloc[:opts.max_rows]
        notes.append(f"Profiled the first {opts.max_rows:,} of {total:,} rows.")
    df = df.reset_index(drop=True).copy()
    df.columns = [f"__c{i}" for i in range(df.shape[1])]
    return Table(name=stem(file_name), file=os.path.basename(file_name), df=df, headers=headers,
                 total_rows=total, typed=True, notes=notes)
