"""
Semantic Modeler: upload tabular files, get an Apache Ossie semantic model plus a list of gaps to fix.
One page. Deterministic profiling first; AI (Gemini or a Databricks endpoint) only on request.
"""
from __future__ import annotations

import copy
import glob
import hashlib
import os

import pandas as pd
import streamlit as st

from modeler import flags as flagmod
from modeler import llm, naming, ossie_out, readers
from modeler.profile import ROLES, TYPES, find_relationships, profile_table
from modeler.spec import ModelSpec, apply_dictionary_names, from_profiles, unique_dataset_names

st.set_page_config(page_title="Semantic Modeler", page_icon="🧩", layout="wide")
ss = st.session_state
ss.setdefault("rev", 0)
ss.setdefault("ai_status", None)

SAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
SEV_ICON = {"error": "🔴", "warning": "🟠", "info": "🔵"}
DELIMS = {"Auto": None, "Comma ,": ",", "Semicolon ;": ";", "Tab": "\t", "Pipe |": "|"}


# --------------------------------------------------------------------------- #
# Sidebar: reading options and AI
# --------------------------------------------------------------------------- #
cfg = llm.settings()
with st.sidebar:
    st.header("Reading")
    delim = st.selectbox("Delimiter (text files)", list(DELIMS), help="Auto sniffs , ; tab and |.")
    header = st.selectbox("Header row", ["auto", "first", "none"],
                          help="auto: row 1 is a header unless it looks like data.")
    max_rows = st.number_input("Rows to profile", 1_000, 2_000_000, 200_000, step=50_000)
    use_dictionary = st.toggle("Expand abbreviations (cust_nm → customer_name)", value=True)

    st.header("AI (optional)")
    backend = st.selectbox("Backend", ["gemini", "databricks", "off"],
                           index=["gemini", "databricks", "off"].index(cfg["backend"]) if cfg["backend"] in
                           ("gemini", "databricks", "off") else 2)
    cfg["backend"] = backend
    if backend == "gemini":
        if not cfg["key"]:
            cfg["key"] = st.text_input("Gemini API key", type="password",
                                       help="Kept for this browser session only. Set GEMINI_API_KEY in the app "
                                            "(secret resource) to skip this.").strip()
        else:
            st.caption("Gemini API key: from the app's secret ✓")
        cfg["model"] = st.text_input("Model", cfg["model"])
    elif backend == "databricks":
        cfg["endpoint"] = st.text_input("Serving endpoint", cfg["endpoint"])
    send_samples = st.toggle("Send sample values to AI", value=True,
                             help="Off: only column names, types and stats are sent. Columns that look like "
                                  "personal data never send samples. Gemini's free tier may use prompts to "
                                  "improve Google products, so keep this off for client data.")
    if backend != "off" and st.button("Test AI connection", use_container_width=True):
        with st.spinner("Calling the model…"):
            ss.ai_status = llm.ping(cfg)
    if ss.ai_status:
        (st.success if ss.ai_status[0] else st.error)(ss.ai_status[1])
ai_ready = backend == "databricks" or (backend == "gemini" and bool(cfg["key"]))


# --------------------------------------------------------------------------- #
# Upload and build
# --------------------------------------------------------------------------- #
st.title("🧩 Semantic Modeler")
st.caption("Upload tabular files. Get an Apache Ossie semantic model and a list of gaps to fix. "
           "Everything runs in this app; nothing is stored.")

files = st.file_uploader("Files", type=[e.lstrip(".") for e in readers.SUPPORTED], accept_multiple_files=True,
                         help="CSV, TSV, TXT, Excel (one dataset per sheet), Parquet, JSON or JSON Lines.")
if files:
    ss.use_samples = False
    inputs = [(f.name, f.getvalue()) for f in files]
elif ss.get("use_samples"):
    inputs = [(os.path.basename(p), open(p, "rb").read()) for p in sorted(glob.glob(os.path.join(SAMPLES, "*.*")))]
    st.caption("Using the sample files: " + ", ".join(n for n, _ in inputs))
else:
    st.info("Upload one or more files to start. Several files are modelled together, with joins between them.")
    if st.button("Try it with the sample files"):
        ss.use_samples = True
        st.rerun()
    st.stop()

opts = readers.ReadOptions(delimiter=DELIMS[delim], header=header, max_rows=int(max_rows))
sig = hashlib.md5(repr([(n, len(b), hashlib.md5(b).hexdigest()) for n, b in inputs] +
                       [opts.delimiter, opts.header, opts.max_rows, use_dictionary]).encode()).hexdigest()
if ss.get("sig") != sig:
    tables, errors = [], []
    with st.spinner("Reading and profiling…"):
        for name, data in inputs:
            try:
                tables += readers.read_file(name, data, opts)
            except Exception as e:  # noqa: BLE001 - show any reader error next to the file
                errors.append(f"**{name}**: {e}")
        profiles = unique_dataset_names([profile_table(t) for t in tables])
        model = from_profiles(profiles, find_relationships(profiles))
        if use_dictionary:
            apply_dictionary_names(model)
    ss.update(sig=sig, model=model, read_errors=errors, before_ai=None, ai_log=[])
    ss.rev += 1

model: ModelSpec = ss.model
for e in ss.read_errors:
    st.error(e)
if not model.datasets:
    st.stop()


# --------------------------------------------------------------------------- #
# Model settings and AI
# --------------------------------------------------------------------------- #
c1, c2, c3 = st.columns([2, 2, 3])
model.name = naming.snake(c1.text_input("Model name", model.name), "model")
model.source_prefix = c2.text_input("Source prefix", model.source_prefix,
                                    help="Datasets get source <prefix>.<dataset>. Use a real catalog.schema "
                                         "if you will load the files there.")
model.description = c3.text_input("Model description", model.description)
m1, m2, m3, m4 = st.columns([1, 1, 2, 1])
model.row_count_metrics = m1.checkbox("Row count metrics", model.row_count_metrics)
model.sum_metrics = m2.checkbox("Sum metrics for measures", model.sum_metrics)

need = sum(bool(llm.build_prompts(d, send_samples)) for d in model.datasets if d.include)
label = f"✨ Suggest names & descriptions ({need} request{'s' if need != 1 else ''})"
if m3.button(label, disabled=not ai_ready or not need, use_container_width=True,
             help="One request per dataset. Fills only empty descriptions and flagged names; never overwrites "
                  "what you typed." if ai_ready else "Add a Gemini key or pick the Databricks backend in the sidebar."):
    ss.before_ai = copy.deepcopy(model)
    bar = st.progress(0.0, "Asking the model…")
    todo = [d for d in model.datasets if d.include and llm.build_prompts(d, send_samples)]
    log = []
    for i, d in enumerate(todo):
        try:
            n = llm.apply(d, llm.suggest(d, cfg, send_samples))
            log.append(("ok", f"{d.name}: {n} suggestion(s) applied"))
        except llm.QuotaError as e:
            log.append(("error", str(e)))
            break
        except llm.LLMError as e:
            log.append(("error", f"{d.name}: {e}"))
            if isinstance(e, llm.UnreachableError):
                break
        bar.progress((i + 1) / len(todo), f"{d.name} done")
    bar.empty()
    ss.ai_log = log
    ss.rev += 1
    st.rerun()
if ss.get("before_ai") is not None and m4.button("↩ Undo AI", use_container_width=True):
    ss.model, ss.before_ai, ss.ai_log = ss.before_ai, None, []
    ss.rev += 1
    st.rerun()
for kind, msg in ss.get("ai_log", []):
    (st.success if kind == "ok" else st.error)(msg)


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
flags = flagmod.compute(model)
by_field: dict = {}
for f in flags:
    by_field.setdefault((f.dataset, f.field), []).append(SEV_ICON[f.severity] + " " + f.title)

st.subheader("Datasets")
tabs = st.tabs([("" if d.include else "⊘ ") + d.name for d in model.datasets])
for d, tab in zip(model.datasets, tabs):
    with tab:
        p, t = d.profile, d.profile.table
        k = f"{p.name}_{ss.rev}"
        a, b = st.columns([3, 1])
        new_name = naming.snake(a.text_input("Dataset name", d.name, key=f"dn_{k}"), "dataset")
        d.include = b.checkbox("Include in model", d.include, key=f"inc_{k}")
        if new_name != d.name and new_name not in {x.name for x in model.datasets}:
            d.name = new_name
        d.description = st.text_area("What is one row? (dataset description)", d.description, key=f"dd_{k}",
                                     height=68)
        st.caption(f"`{t.file}`" + (f" · sheet `{t.sheet}`" if t.sheet else "") +
                   f" · {t.total_rows:,} rows · {len(d.fields)} columns · " + " ".join(t.notes + p.key_notes))
        with st.expander("Preview (first 20 rows)"):
            prev = t.df.head(20).copy()
            prev.columns = [c.original or f"(column {c.idx + 1})" for c in p.columns]
            st.dataframe(prev, use_container_width=True, hide_index=True)

        grid = pd.DataFrame([{
            "include": f.include, "header": p.columns[f.idx].original or "—", "name": f.name,
            "type": f.datatype, "role": f.role, "description": f.description,
            "synonyms": ", ".join(f.synonyms), "by": f.source,
            "null %": round(p.columns[f.idx].null_pct, 1), "distinct %": round(p.columns[f.idx].distinct_pct, 1),
            "samples": ", ".join(str(v)[:25] for v in p.columns[f.idx].samples[:3]),
            "flags": " · ".join(by_field.get((d.name, f.name), [])),
        } for f in d.fields], index=[f.idx for f in d.fields])
        edited = st.data_editor(
            grid, key=f"grid_{k}", use_container_width=True, hide_index=True,
            disabled=["header", "by", "null %", "distinct %", "samples", "flags"],
            column_config={
                "include": st.column_config.CheckboxColumn("✓", width="small"),
                "name": st.column_config.TextColumn("field name", required=True),
                "type": st.column_config.SelectboxColumn("type", options=TYPES, required=True),
                "role": st.column_config.SelectboxColumn("role", options=ROLES, required=True),
                "description": st.column_config.TextColumn("description", width="large"),
                "by": st.column_config.TextColumn("named by", help="profile, dictionary, ai or user"),
                "flags": st.column_config.TextColumn("flags", width="medium"),
            })
        changed = renamed = False
        for idx, row in edited.iterrows():
            f = d.field_by_idx(int(idx))
            name = naming.snake(str(row["name"] or f.name), "column")
            if name != f.name:
                f.name, f.source, changed = name, "user", True
                renamed = True
            syn = [s.strip() for s in str(row["synonyms"] or "").split(",") if s.strip()]
            for attr, val in (("include", bool(row["include"])), ("datatype", row["type"]), ("role", row["role"]),
                              ("description", str(row["description"] or "")), ("synonyms", syn)):
                if getattr(f, attr) != val:
                    setattr(f, attr, val)
                    changed = True
        pk = st.multiselect("Primary key", [f.idx for f in d.fields], default=d.primary_key, key=f"pk_{k}",
                            format_func=lambda i, d=d: d.field_by_idx(i).name,
                            help="Detected from unique, never-empty columns. Change it if it is wrong.")
        if pk != d.primary_key:
            d.primary_key, changed = pk, True
        if changed:
            if renamed:        # fresh widgets so the grid and key picker show the cleaned names
                ss.rev += 1
            st.rerun()


# --------------------------------------------------------------------------- #
# Relationships
# --------------------------------------------------------------------------- #
if len(model.datasets) > 1:
    st.subheader("Relationships")
    if not model.relationships:
        st.caption("No joins found: no column matched another dataset's key by name and values.")
    else:
        rows = []
        for r in model.relationships:
            fd, td = model.dataset(r.rel.from_ds), model.dataset(r.rel.to_ds)
            rows.append({"include": r.include, "from (many)": fd.name,
                         "columns": ", ".join(fd.field_by_idx(i).name for i in r.rel.from_cols),
                         "to (one)": td.name, "key": ", ".join(td.field_by_idx(i).name for i in r.rel.to_cols),
                         "values matched": f"{r.rel.containment:.0%}"})
        rel_ed = st.data_editor(pd.DataFrame(rows), key=f"rels_{ss.rev}", hide_index=True, use_container_width=True,
                                disabled=["from (many)", "columns", "to (one)", "key", "values matched"])
        for r, inc in zip(model.relationships, rel_ed["include"]):
            r.include = bool(inc)


# --------------------------------------------------------------------------- #
# Flags
# --------------------------------------------------------------------------- #
flags = flagmod.compute(model)
cnt = flagmod.counts(flags)
st.subheader("Flags")
f1, f2, f3, f4 = st.columns(4)
f1.metric("🔴 Errors", cnt["error"])
f2.metric("🟠 Warnings", cnt["warning"])
f3.metric("🔵 Notes", cnt["info"])
show = f4.multiselect("Show", ["error", "warning", "info"], default=["error", "warning"])
fl_df = pd.DataFrame([{"": SEV_ICON[f.severity], "flag": f.title, "dataset": f.dataset, "field": f.field,
                       "detail": f.message, "suggested fix": f.suggestion} for f in flags if f.severity in show])
if fl_df.empty:
    st.success("Nothing to show at this level.")
else:
    st.dataframe(fl_df, hide_index=True, use_container_width=True, height=min(420, 38 + 35 * len(fl_df)))


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
st.subheader("Apache Ossie model")
doc = ossie_out.build(model, flags)
yaml_text = ossie_out.to_yaml(doc)
report = ossie_out.validate(yaml_text)
(st.success if report.ok else st.error)(report.headline())
for f in report.errors + report.warnings:
    st.write(f"- **{f.severity}** `{f.path}` {f.message}" + (f" _{f.hint}_" if f.hint else ""))
d1, d2, d3 = st.columns(3)
d1.download_button("⬇ model.ossie.yaml", yaml_text, f"{model.name}.ossie.yaml", "application/x-yaml",
                   use_container_width=True, type="primary")
d2.download_button("⬇ flags.md", flagmod.to_markdown(model, flags), f"{model.name}.flags.md", "text/markdown",
                   use_container_width=True)
d3.download_button("⬇ flags.csv", flagmod.to_csv(flags), f"{model.name}.flags.csv", "text/csv",
                   use_container_width=True)
with st.expander("YAML preview"):
    st.code(yaml_text, language="yaml")
