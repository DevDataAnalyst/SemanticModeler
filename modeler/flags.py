"""
Gap flags: what a person (or the AI) still needs to look at before the model is trustworthy.
Flags are recomputed from the current model on every change, so a fixed gap disappears.
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import asdict, dataclass

from . import naming
from .spec import ModelSpec

SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}

TITLES = {
    "NAME_MISSING": "Missing column name",
    "NAME_DUPLICATE": "Duplicate column name",
    "NAME_CRYPTIC": "Cryptic column name",
    "NAME_RENAMED": "Column renamed",
    "NAME_NOT_PORTABLE": "Name needs quoting in SQL",
    "DESC_MISSING": "Missing description",
    "DATASET_DESC_MISSING": "Dataset has no description",
    "TYPE_MIXED": "Mixed values in column",
    "TYPE_AMBIGUOUS": "Type is unclear",
    "KEY_MISSING": "No primary key",
    "KEY_NULLS": "Id-like column has nulls",
    "KEY_DUPES": "Id-like column has repeats",
    "COL_EMPTY": "Empty column",
    "COL_CONSTANT": "Constant column",
    "HIGH_NULLS": "Mostly empty column",
    "PII_POSSIBLE": "Possible personal data",
    "REL_ORPHANS": "Relationship has orphan rows",
    "SAMPLED": "Profiled on a sample",
    "NO_HEADER": "File has no header row",
}


@dataclass
class Flag:
    code: str
    severity: str
    dataset: str
    field: str
    message: str
    suggestion: str = ""

    @property
    def title(self) -> str:
        return TITLES.get(self.code, self.code)


def compute(model: ModelSpec) -> list[Flag]:
    out: list[Flag] = []
    for d in model.datasets:
        if not d.include:
            continue
        p, t = d.profile, d.profile.table
        add = lambda code, sev, fld, msg, fix="": out.append(Flag(code, sev, d.name, fld, msg, fix))  # noqa: E731
        if not t.has_header:
            add("NO_HEADER", "warning", "", f"{t.file}: row 1 looked like data, so every column got a placeholder name.",
                "Name the columns, or use 'Suggest with Gemini'. If row 1 is a header, set Header to 'first row'.")
        if t.total_rows > len(t.df):
            add("SAMPLED", "info", "", f"Stats use the first {len(t.df):,} of {t.total_rows:,} rows.",
                "Raise 'Rows to profile' if keys or types look wrong.")
        if not d.description.strip():
            add("DATASET_DESC_MISSING", "warning", "", "No description of what one row is.",
                "Describe the grain, e.g. 'One row per order line'.")
        fields = [f for f in d.fields if f.include]
        seen: dict[str, str] = {}
        for f in fields:
            c = p.columns[f.idx]
            name = f.name.strip()
            if not c.original:
                if re.fullmatch(r"column_\d+(_\d+)?", name):
                    add("NAME_MISSING", "error", name, f"Column {c.idx + 1} has no header. Samples: {_s(c.samples)}",
                        "Give it a name from what the values mean.")
            elif naming.is_generic(c.original) and (naming.is_generic(name) or name == naming.snake(c.original)):
                add("NAME_MISSING", "error", name, f"Header '{c.original}' is a placeholder. Samples: {_s(c.samples)}",
                    "Give it a meaningful name.")
            if c.duplicate_of is not None:
                add("NAME_DUPLICATE", "error", name, f"Header '{c.original}' repeats column {c.duplicate_of + 1}, so SQL "
                    f"cannot tell them apart. The model reads it as '{name}' until the source is renamed.",
                    "Rename the column in the source file (and here), or untick it.")
            if name.lower() in seen:
                add("NAME_DUPLICATE", "error", name, f"Two fields are named '{name}'.", "Rename one of them.")
            seen[name.lower()] = name
            if name and not name.startswith("column_") and naming.is_cryptic(name):
                fix = f"Try '{c.expansion}'." if c.expansion and c.expansion != name else "Spell out the abbreviations."
                add("NAME_CRYPTIC", "warning", name, f"'{name}' is hard to read for people and AI.", fix)
            if c.original and naming.needs_quotes(c.original):
                add("NAME_NOT_PORTABLE", "info", name, f"Header '{c.original}' has spaces, symbols or is a SQL word; "
                    f"the model maps field '{name}' to it with a quoted expression.")
            if not f.description.strip():
                add("DESC_MISSING", "warning", name, "No description.", "Write one sentence, or use Gemini.")
            if c.rows and c.nulls == c.rows:
                add("COL_EMPTY", "warning", name, "Every value is empty.", "Untick it, or explain why it is empty.")
                continue
            if c.fit < 0.95 and f.datatype == c.datatype:
                add("TYPE_MIXED", "warning", name, f"Only {c.fit:.0%} of values are {c.datatype}. "
                    f"Not matching: {_s(c.bad_examples)}", "Check the data or choose String.")
            for why in c.ambiguous:
                if why != "column is empty":
                    add("TYPE_AMBIGUOUS", "info", name, why.capitalize() + ".", "Confirm the type.")
            if c.distinct == 1 and c.rows > 1:
                add("COL_CONSTANT", "info", name, f"Always '{c.samples[0]}'.", "Probably not useful for analysis.")
            elif c.null_pct > 50:
                add("HIGH_NULLS", "info", name, f"{c.null_pct:.0f}% empty.", "Mention when it is filled in the description.")
            if c.pii:
                add("PII_POSSIBLE", "info", name, f"Looks like {c.pii}. Sample values are not sent to AI.",
                    "Tag or mask it before sharing.")
            if f.idx not in d.primary_key and f.role == "key" and _id_like(c.original or name) and c.nulls:
                add("KEY_NULLS", "warning", name, f"{c.nulls:,} empty values in an id-like column.", "Check data quality.")
        kept = {f.idx for f in fields}
        if not d.primary_key or not all(i in kept for i in d.primary_key):
            add("KEY_MISSING", "warning", "", "No column (or pair of columns) is unique and never empty.",
                "Pick a key in the grid, or accept that the data has none.")
        else:
            for idx in d.primary_key:
                c = p.columns[idx]
                if c.nulls or not c.unique and len(d.primary_key) == 1:
                    add("KEY_DUPES", "warning", d.field_by_idx(idx).name,
                        f"Chosen key has {c.nulls:,} empty and {c.rows - c.nulls - c.distinct:,} repeated values.",
                        "Choose another key.")
    for r in model.relationships:
        if r.include and r.rel.containment < 1.0:
            fd = model.dataset(r.rel.from_ds)
            fname = fd.field_by_idx(r.rel.from_cols[0]).name if fd else ""
            out.append(Flag("REL_ORPHANS", "info", fd.name if fd else r.rel.from_ds, fname,
                            f"{1 - r.rel.containment:.1%} of distinct values have no match in {r.rel.to_ds}.",
                            "Some rows point at a parent that is not in the upload."))
    return sorted(out, key=lambda f: (SEVERITY_ORDER[f.severity], f.dataset, f.code, f.field))


def _id_like(name: str) -> bool:
    from .profile import KEY_WORDS
    return bool(KEY_WORDS.search(naming.snake(name)))


def _s(values, n: int = 3) -> str:
    vals = [str(v) for v in list(values)[:n]]
    return ", ".join(f"'{v[:30]}'" for v in vals) if vals else "none"


def counts(flags: list[Flag]) -> dict:
    out = {"error": 0, "warning": 0, "info": 0}
    for f in flags:
        out[f.severity] += 1
    return out


def to_markdown(model: ModelSpec, flags: list[Flag]) -> str:
    c = counts(flags)
    lines = [f"# Semantic Modeler flags: {model.name}", "",
             f"{c['error']} errors, {c['warning']} warnings, {c['info']} notes.", ""]
    for d in model.datasets:
        if not d.include:
            continue
        t = d.profile.table
        mine = [f for f in flags if f.dataset == d.name]
        lines += [f"## {d.name}", "", f"File `{t.file}`" + (f", sheet `{t.sheet}`" if t.sheet else "") +
                  f", {t.total_rows:,} rows, {len(d.fields)} columns.", ""]
        lines += [f"- {n}" for n in t.notes + d.profile.key_notes]
        if mine:
            lines += ["", "| Severity | Flag | Field | Detail | Suggested fix |", "|---|---|---|---|---|"]
            for f in mine:
                lines.append(f"| {f.severity} | {f.title} | {f.field or '—'} | {_md(f.message)} | {_md(f.suggestion)} |")
        else:
            lines += ["", "No flags."]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _md(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def to_csv(flags: list[Flag]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["severity", "code", "title", "dataset", "field", "message", "suggestion"])
    w.writeheader()
    for f in flags:
        row = asdict(f)
        row["title"] = f.title
        w.writerow(row)
    return buf.getvalue()
