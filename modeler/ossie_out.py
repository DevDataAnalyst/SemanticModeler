"""
ModelSpec -> Apache Ossie 0.3.0.dev0 document, YAML text and validation report.

Mapping:
  file / sheet         -> datasets[] (source = <prefix>.<dataset>)
  key                  -> primary_key, unique_keys
  column               -> fields[] (expression.sql = original column, quoted when needed)
  role "time"          -> dimension.is_time
  synonyms             -> ai_context.synonyms
  relationship         -> relationships[] (from = many side, to = one side)
  row counts, sums     -> metrics[]
  profile, flags       -> nonportable_extensions (vendor SEMANTIC_MODELER)
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone

from . import naming
from .flags import Flag
from .ossie.validator import CURRENT_VERSION, Report, dump_yaml, validate_document, validate_text
from .spec import DatasetSpec, ModelSpec

VENDOR = "SEMANTIC_MODELER"
TEMPORAL = {"Date", "DateTime", "DateTimeTz", "Time"}
# prices, rates and ratios are not additive: no SUM metric for them
NON_ADDITIVE = re.compile(r"price|prc|rate|ratio|pct|percent|avg|average|score|temperature|lat|lon")


def _ext(data: dict) -> list[dict]:
    return [{"vendor_name": VENDOR, "data": {k: v for k, v in data.items() if v not in (None, "", [], {})}}]


def _field_name(d: DatasetSpec, idx: int) -> str:
    return d.field_by_idx(idx).name


def build(model: ModelSpec, flags: list[Flag] | None = None) -> dict:
    datasets, metrics = [], []
    included = [d for d in model.datasets if d.include]
    for d in included:
        p = d.profile
        fields = []
        for f in d.fields:
            if not f.include:
                continue
            c = p.columns[f.idx]
            physical = c.physical or f.name    # repeated or missing header: the field name stands in
            fd: dict = {"name": f.name, "expression": {"sql": naming.sql_ident(physical)}}
            if f.datatype:
                fd["datatype"] = f.datatype
            temporal = f.datatype in TEMPORAL
            if f.role == "time" and not temporal:
                fd["dimension"] = {"is_time": True}
            elif temporal and f.role != "time":
                fd["dimension"] = {"is_time": False}
            if f.description.strip():
                fd["description"] = f.description.strip()
            if f.synonyms:
                fd["ai_context"] = {"synonyms": list(dict.fromkeys(s.strip() for s in f.synonyms if s.strip()))}
            fd["nonportable_extensions"] = _ext({
                "original_column": c.original if c.original != f.name else None,
                "duplicate_header": bool(c.duplicate_of is not None) or None,
                "role": f.role, "name_source": f.source,
                "null_pct": round(c.null_pct, 2), "distinct_pct": round(c.distinct_pct, 2),
                "date_format": c.date_format, "possible_pii": c.pii})
            fields.append(fd)
        if not fields:
            continue
        kept = {f.idx for f in d.fields if f.include}
        ds: dict = {"name": d.name,
                    "source": f"{model.source_prefix.strip('.')}.{d.name}" if model.source_prefix.strip() else d.name}
        pk = [i for i in d.primary_key if i in kept]
        if pk and len(pk) == len(d.primary_key):
            ds["primary_key"] = [_field_name(d, i) for i in pk]
        uks = [[_field_name(d, i) for i in uk] for uk in p.unique_keys if all(i in kept for i in uk) and uk != d.primary_key]
        if uks:
            ds["unique_keys"] = uks
        if d.description.strip():
            ds["description"] = d.description.strip()
        ds["fields"] = fields
        t = p.table
        ds["nonportable_extensions"] = _ext({"file": t.file, "sheet": t.sheet, "rows": t.total_rows,
                                             "profiled_rows": len(t.df), "has_header": t.has_header})
        datasets.append(ds)

        if model.row_count_metrics:   # COUNT(*): a nullable or edited key must not undercount rows
            metrics.append({"name": f"{d.name}_count", "expression": {"sql": "COUNT(*)"},
                            "description": f"Number of {d.name} rows.", "datatype": "Integer",
                            "nonportable_extensions": _ext({"dataset": d.name})})
        if model.sum_metrics:
            for f in d.fields:
                if f.include and f.role == "measure" and f.datatype in ("Integer", "Decimal", "Float") \
                        and not NON_ADDITIVE.search(f.name):
                    metrics.append({"name": f"total_{f.name}" if not f.name.startswith("total_") else f.name + "_sum",
                                    "expression": {"sql": f"SUM({d.name}.{f.name})"},
                                    "description": f"Sum of {f.name} in {d.name}.",
                                    "datatype": "Decimal" if f.datatype != "Integer" else "Integer"})
    names = {d["name"] for d in datasets}
    rels = []
    for r in model.relationships:
        if not r.include or r.rel.from_ds not in names or r.rel.to_ds not in names:
            continue
        fd, td = model.dataset(r.rel.from_ds), model.dataset(r.rel.to_ds)
        fcols = [_field_name(fd, i) for i in r.rel.from_cols]
        tcols = [_field_name(td, i) for i in r.rel.to_cols]
        if not all(fd.field_by_idx(i).include for i in r.rel.from_cols) or \
                not all(td.field_by_idx(i).include for i in r.rel.to_cols):
            continue
        rels.append({"name": f"{fd.name}_{'_'.join(fcols)}_to_{td.name}", "from": fd.name, "to": td.name,
                     "from_columns": fcols, "to_columns": tcols})
    # metric names must be unique
    seen = Counter()
    for m in metrics:
        seen[m["name"]] += 1
        if seen[m["name"]] > 1:
            m["name"] = f"{m['name']}_{seen[m['name']]}"

    doc: dict = {"version": CURRENT_VERSION, "name": model.name}
    if model.description.strip():
        doc["description"] = model.description.strip()
    doc["datasets"] = datasets
    if rels:
        doc["relationships"] = rels
    if metrics:
        doc["metrics"] = metrics
    root = {"generator": "Semantic Modeler", "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "files": sorted({d.profile.table.file for d in included})}
    if flags is not None:
        root["flag_counts"] = dict(Counter(f.severity for f in flags))
        root["open_flags"] = [{"code": f.code, "dataset": f.dataset, **({"field": f.field} if f.field else {})}
                              for f in flags if f.severity != "info"]
    doc["nonportable_extensions"] = _ext(root)
    return doc


def to_yaml(doc: dict) -> str:
    return dump_yaml(doc)


def validate(yaml_text: str) -> Report:
    return validate_text(yaml_text, "model.ossie.yaml")


def validate_doc(doc: dict) -> Report:
    return validate_document(doc)
