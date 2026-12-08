"""
Deterministic profiling: per-column stats and type inference, primary/unique keys, relationships
between uploaded datasets, column roles and possible PII. No AI here.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

import pandas as pd

from . import naming
from .readers import NULL_TOKENS, Table

FIT = 0.95            # share of non-null values a type must fit
MIXED_MIN = 0.5       # below this the column stays String
SAMPLE_FOR_TYPES = 5_000

TYPES = ["String", "Integer", "Decimal", "Float", "Boolean", "Date", "DateTime", "DateTimeTz", "Time"]
ROLES = ["attribute", "key", "time", "measure"]

_INT = re.compile(r"^[+-]?\d+$")
_DEC = re.compile(r"^[+-]?(\d+\.\d*|\.\d+)$")
_FLOAT = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)[eE][+-]?\d+$")
_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")
_CURRENCY = re.compile(r"^[$€£₹¥]\s?|\s?[$€£₹¥]$")
_TIME = re.compile(r"^\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?$")
_TZ = re.compile(r"(Z|[+-]\d{2}:?\d{2})$")
TRUE_FALSE = [{"true", "false"}, {"t", "f"}, {"yes", "no"}, {"y", "n"}]
DATE_FORMATS = ["%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%m-%d-%Y", "%d.%m.%Y",
                "%d-%b-%Y", "%d %b %Y", "%b %d, %Y", "%d-%b-%y", "%m/%d/%y", "%d/%m/%y"]
DATETIME_FORMATS = [f + t for f in ("%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d") for t in (" %H:%M", " %H:%M:%S")]

KEY_WORDS = re.compile(r"(^|_)(id|key|code|cd|no|nbr|num|number|sku|guid|uuid)$")
MEASURE_WORDS = re.compile(r"(amount|amt|qty|quantity|price|prc|cost|total|tot|revenue|sales|value|val|"
                           r"balance|bal|weight|volume|discount|disc|tax|fee|margin|profit|count|cnt|units|hours|"
                           r"spend|budget|actual|freight|charge|duration|dur_|_ms$|seconds|minutes|score|rate)")
TIME_WORDS = re.compile(r"(^|_)(date|dt|time|ts|timestamp|year|yr|month|mth|mo|week|wk|day|period|quarter|qtr)($|_)|"
                        r"_(at|on)$")
PII_NAME = {
    "email": re.compile(r"e_?mail|eml"),
    "phone": re.compile(r"phone|mobile|cell|tel(ephone)?($|_)|fax|^ph($|_)"),
    "national id": re.compile(r"(^|_)(ssn|sin|nin|aadhaar|pan|passport|tax_?id)($|_)"),
    "birth date": re.compile(r"birth|dob($|_)"),
    "card number": re.compile(r"card_?(no|num|number)|credit_?card|iban|account_?(no|num|number)"),
    "person name": re.compile(r"(^|_)(first|last|full|given|family|sur)_?name($|_)|(^|_)[fl]name($|_)"),
    "address": re.compile(r"(^|_)(street|address|addr|postal_?code|postcode)($|_)"),
}
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
_PHONE = re.compile(r"^(\+\d{1,3}[\s.-]?)?(\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}$")
_CARD = re.compile(r"^\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{1,7}$")


@dataclass
class Column:
    idx: int
    original: str                  # header text ("" when missing)
    field: str                     # proposed field name (snake_case, unique in the dataset)
    datatype: str = "String"
    role: str = "attribute"
    rows: int = 0
    nulls: int = 0
    distinct: int = 0
    unique: bool = False
    fit: float = 1.0
    date_format: str | None = None
    samples: list = field(default_factory=list)
    bad_examples: list = field(default_factory=list)
    ambiguous: list = field(default_factory=list)   # reasons the type is unclear
    pii: str | None = None
    expansion: str | None = None   # dictionary name suggestion
    duplicate_of: int | None = None  # idx of the earlier column with the same header

    @property
    def physical(self) -> str | None:
        """The source column to read, or None when the header is missing or repeats an earlier one."""
        return self.original if self.original and self.duplicate_of is None else None

    @property
    def null_pct(self) -> float:
        return 100.0 * self.nulls / self.rows if self.rows else 0.0

    @property
    def distinct_pct(self) -> float:
        nn = self.rows - self.nulls
        return 100.0 * self.distinct / nn if nn else 0.0

    @property
    def label(self) -> str:
        return self.original or f"column {self.idx + 1}"


@dataclass
class Dataset:
    name: str
    table: Table
    columns: list[Column]
    primary_key: list[int] = field(default_factory=list)       # column idx
    unique_keys: list[list[int]] = field(default_factory=list)
    key_notes: list = field(default_factory=list)


@dataclass
class Relationship:
    from_ds: str
    from_cols: list[int]
    to_ds: str
    to_cols: list[int]
    containment: float
    name_match: bool


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #
def _clean(series: pd.Series) -> pd.Series:
    """Non-null values as stripped strings (text formats) or the raw values (typed formats)."""
    if pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype):
        s = series.map(lambda v: v.strip() if isinstance(v, str) else v)
        mask = s.map(lambda v: v is None or (isinstance(v, float) and pd.isna(v)) or
                     (isinstance(v, str) and v.lower() in NULL_TOKENS))
        return s[~mask]
    return series.dropna()


def _num_text(v: str) -> str:
    v = _CURRENCY.sub("", v)
    return v.replace(",", "") if _THOUSANDS.match(v) else v


def _share(values: list[str], pred) -> tuple[float, list[str]]:
    bad = [v for v in values if not pred(v)]
    return 1 - len(bad) / len(values), bad[:5]


def _date_fit(values: list[str]) -> tuple[str | None, str | None, float, list[str], list[str]]:
    """(datatype, format, fit, bad examples, ambiguity notes) for date-like text."""
    s = pd.Series(values)
    best = (None, None, 0.0, [])
    notes = []
    iso = pd.to_datetime(s, format="ISO8601", errors="coerce")
    fit = iso.notna().mean()
    if fit >= MIXED_MIN and s.str.match(r"^\d{4}-\d{2}-\d{2}").mean() >= MIXED_MIN:
        has_time = s.str.len().max() > 10
        tz = has_time and s.map(lambda v: bool(_TZ.search(v))).mean() >= FIT
        kind = "DateTimeTz" if tz else ("DateTime" if has_time else "Date")
        best = (kind, "ISO 8601", float(fit), s[iso.isna()].head(5).tolist())
    else:
        fits = {}
        for fmt in DATE_FORMATS + DATETIME_FORMATS:
            parsed = pd.to_datetime(s, format=fmt, errors="coerce")
            fits[fmt] = parsed.notna().mean()
            if fits[fmt] > best[2]:
                kind = "DateTime" if "%H" in fmt else "Date"
                best = (kind, fmt, float(fits[fmt]), s[parsed.isna()].head(5).tolist())
        if best[1]:
            twin = {"%d/%m/%Y": "%m/%d/%Y", "%m/%d/%Y": "%d/%m/%Y", "%d-%m-%Y": "%m-%d-%Y",
                    "%m-%d-%Y": "%d-%m-%Y", "%d/%m/%y": "%m/%d/%y", "%m/%d/%y": "%d/%m/%y"}.get(best[1])
            if twin and fits.get(twin, 0) >= FIT and best[2] >= FIT:
                notes.append(f"day/month order unclear: both {best[1]} and {twin} fit")
    return best[0], best[1], best[2], best[3], notes


def infer_text_type(values: list[str]) -> tuple[str, float, str | None, list, list]:
    """(datatype, fit, date_format, bad_examples, ambiguity notes) for a list of non-null strings."""
    if not values:
        return "String", 1.0, None, [], ["column is empty"]
    lower = {v.lower() for v in values}
    for pair in TRUE_FALSE:
        if lower <= pair and len(lower) == 2:
            return "Boolean", 1.0, None, [], []
    nums = [_num_text(v) for v in values]
    int_fit, int_bad = _share(nums, lambda v: bool(_INT.match(v)))
    if int_fit >= MIXED_MIN:
        notes = []
        zeros = sum(1 for v in nums if len(v.lstrip("+-")) > 1 and v.lstrip("+-").startswith("0"))
        if zeros:
            return "String", int_fit, None, [], [f"{zeros} value(s) have leading zeros (codes or ZIPs?); kept as text"]
        if lower <= {"0", "1"}:
            notes.append("only 0 and 1: a yes/no flag or a number?")
        if int_fit >= FIT or not _numeric_share_beats_dates(values):
            return "Integer", int_fit, None, int_bad, notes
    num_fit, num_bad = _share(nums, lambda v: bool(_INT.match(v) or _DEC.match(v) or _FLOAT.match(v)))
    if num_fit >= MIXED_MIN and num_fit >= int_fit:
        decs = [v for v in nums if _DEC.match(v)]
        if any(_FLOAT.match(v) for v in nums):
            kind = "Float"
        else:
            scales = {len(v.split(".")[1]) for v in decs}
            kind = "Decimal" if decs and max(scales) <= 4 else "Float"
        if num_fit >= FIT or not _numeric_share_beats_dates(values):
            return kind, num_fit, None, num_bad, []
    if all(_TIME.match(v) for v in values[:200]):
        return "Time", 1.0, None, [], []
    kind, fmt, fit, bad, notes = _date_fit(values)
    if kind and fit >= MIXED_MIN:
        return kind, fit, fmt, bad, notes
    return "String", 1.0, None, [], []


def _numeric_share_beats_dates(values: list[str]) -> bool:
    return not any("/" in v or "-" in v[1:] for v in values[:50])


def infer_typed(series: pd.Series) -> tuple[str, list]:
    dt = series.dtype
    if pd.api.types.is_bool_dtype(dt):
        return "Boolean", []
    if pd.api.types.is_integer_dtype(dt):
        return "Integer", []
    if pd.api.types.is_float_dtype(dt):
        nn = series.dropna()
        return ("Integer", []) if len(nn) and (nn % 1 == 0).all() else ("Float", [])
    if isinstance(dt, pd.DatetimeTZDtype):
        return "DateTimeTz", []
    if pd.api.types.is_datetime64_any_dtype(dt):
        nn = series.dropna()
        return ("Date", []) if len(nn) and (nn.dt.normalize() == nn).all() else ("DateTime", [])
    return "", []   # object: infer from text


# --------------------------------------------------------------------------- #
# Columns and datasets
# --------------------------------------------------------------------------- #
def profile_table(t: Table) -> Dataset:
    fields = []
    for i, h in enumerate(t.headers):
        base = naming.snake(h) if h and not naming.is_generic(h) else f"column_{i + 1}"
        fields.append(base)
    fields = naming.unique(fields)
    cols = []
    first_seen: dict[str, int] = {}
    for i, (h, f) in enumerate(zip(t.headers, fields)):
        s = t.df.iloc[:, i]
        vals = _clean(s)
        c = Column(idx=i, original=h, field=f, rows=len(s), nulls=len(s) - len(vals))
        if h:
            c.duplicate_of = first_seen.get(h.casefold())
            first_seen.setdefault(h.casefold(), i)
        texty = vals.map(lambda v: v if isinstance(v, str) else str(v))
        c.distinct = int(texty.nunique())
        c.unique = c.distinct == len(vals) and len(vals) > 0
        c.samples = texty.drop_duplicates().head(5).tolist()
        kind, notes = ("", []) if not t.typed else infer_typed(s)
        if kind:
            c.datatype, c.ambiguous = kind, notes
        else:
            sample = texty.sample(min(len(texty), SAMPLE_FOR_TYPES), random_state=0).tolist() if len(texty) else []
            c.datatype, c.fit, c.date_format, c.bad_examples, c.ambiguous = infer_text_type(sample)
        if not len(vals):
            c.ambiguous = ["column is empty"]
        c.pii = pii_kind(h or f, texty.head(200).tolist())
        if h and naming.is_cryptic(h):
            c.expansion = naming.expand(h)
        cols.append(c)
    ds = Dataset(name=naming.snake(t.name, "dataset"), table=t, columns=cols)
    find_keys(ds)
    for c in cols:
        c.role = guess_role(c, ds)
    return ds


def pii_kind(name: str, values: list[str]) -> str | None:
    n = naming.snake(name)
    for kind, rx in PII_NAME.items():
        if rx.search(n):
            return kind
    if values:
        for kind, rx in (("email", _EMAIL), ("card number", _CARD), ("phone", _PHONE)):
            if sum(bool(rx.match(v)) for v in values) / len(values) >= 0.8:
                return kind
    return None


def _key_candidate(c: Column) -> bool:
    return c.nulls == 0 and c.unique and c.datatype in ("Integer", "String") and c.rows > 1


def _key_rank(c: Column) -> tuple:
    n = naming.snake(c.original or c.field)
    return (0 if KEY_WORDS.search(n) else 1, 0 if c.datatype == "Integer" else 1, c.idx)


def find_keys(ds: Dataset) -> None:
    cands = sorted([c for c in ds.columns if _key_candidate(c)], key=_key_rank)
    keyish = [c for c in cands if KEY_WORDS.search(naming.snake(c.original or c.field))]
    if cands and (keyish or cands[0].idx < 2):
        ds.primary_key = [cands[0].idx]
        ds.unique_keys = [[c.idx] for c in keyish if c.idx != cands[0].idx]
        return
    df = ds.table.df
    pool = [c for c in ds.columns[:10] if c.nulls == 0 and c.datatype in ("Integer", "String", "Date")]
    for a, b in itertools.combinations(pool, 2):
        if not df.iloc[:, [a.idx, b.idx]].astype(str).duplicated().any():
            ds.primary_key = [a.idx, b.idx]
            ds.key_notes.append(f"Composite key: {a.field} + {b.field}.")
            return
    if cands:
        ds.primary_key = [cands[0].idx]


def guess_role(c: Column, ds: Dataset) -> str:
    n = naming.snake(c.original or c.field)
    if c.idx in ds.primary_key:
        return "key"
    if c.datatype in ("Date", "DateTime", "DateTimeTz") or (TIME_WORDS.search(n) and c.datatype in
                                                            ("Integer", "String", "Time")):
        return "time"
    if KEY_WORDS.search(n) and c.datatype in ("Integer", "String"):
        return "key"
    if c.datatype in ("Decimal", "Float") or (c.datatype == "Integer" and MEASURE_WORDS.search(n)):
        return "measure"
    return "attribute"


# --------------------------------------------------------------------------- #
# Relationships across datasets
# --------------------------------------------------------------------------- #
def _family(t: str) -> str:
    return {"Integer": "num", "Decimal": "num", "Float": "num"}.get(t, t)


def _value_set(ds: Dataset, idx: int) -> set:
    return set(_clean(ds.table.df.iloc[:, idx]).map(lambda v: str(v).strip()).map(_norm_num))


def _norm_num(v: str) -> str:
    return v[:-2] if v.endswith(".0") and v[:-2].lstrip("-").isdigit() else v


def _name_match(col: str, target_ds: str, key: str) -> bool:
    col, key = naming.snake(col), naming.snake(key)
    ent = naming.singular(target_ds)
    return (col == key and key not in ("id", "key", "code")) or col in (f"{ent}_{key}", f"{ent}{key}", f"{target_ds}_{key}") \
        or (key.endswith("_id") and col.endswith(key)) or (key == "id" and col == f"{ent}_id")


def find_relationships(datasets: list[Dataset], min_containment: float = 0.95) -> list[Relationship]:
    rels = []
    for to in datasets:
        if len(to.primary_key) != 1:
            continue
        k = to.columns[to.primary_key[0]]
        k_vals = _value_set(to, k.idx)
        for fr in datasets:
            if fr is to:
                continue
            for c in fr.columns:
                if c.idx in fr.primary_key and len(fr.primary_key) == 1 or c.nulls == c.rows:
                    continue
                if _family(c.datatype) != _family(k.datatype) or c.datatype in ("Boolean",):
                    continue
                named = _name_match(c.original or c.field, to.name, k.original or k.field)
                if not named and not KEY_WORDS.search(naming.snake(c.original or c.field)):
                    continue
                vals = _value_set(fr, c.idx)
                if not vals or (len(vals) < 2 and not named):
                    continue
                share = len(vals & k_vals) / len(vals)
                if share >= min_containment and named:
                    rels.append(Relationship(fr.name, [c.idx], to.name, [k.idx], share, named))
    # keep the best target per from-column
    best: dict = {}
    for r in rels:
        key = (r.from_ds, tuple(r.from_cols))
        if key not in best or (r.name_match, r.containment) > (best[key].name_match, best[key].containment):
            best[key] = r
    return list(best.values())
