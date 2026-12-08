# 🧩 Semantic Modeler

Upload tabular files and get an **Apache Ossie** semantic model (spec `0.3.0.dev0`) plus a **flags report**
that lists the gaps to fix: missing or cryptic column names, missing descriptions, mixed or unclear types,
missing keys, empty columns and possible personal data.

It is a small spin-off of [Ontology Studio](https://github.com/DevDataAnalyst/OntologyStudio): one page, no
SQL warehouse, no Unity Catalog access. Files are profiled in the app's memory with pandas and nothing is stored.
AI is optional and kept to a minimum.

![Semantic Modeler](docs/screenshot-top.png)

## What it does

1. **Read** CSV, TSV, TXT (delimiter sniffed), Excel (one dataset per sheet), Parquet, JSON and JSON Lines
   (nested objects flattened one level). Header rows are detected; a file whose row 1 looks like data is read
   without a header.
2. **Profile** each column with no AI: type (String, Integer, Decimal, Float, Boolean, Date, DateTime,
   DateTimeTz, Time) with date formats, null and distinct share, role (key, time, measure, attribute), possible
   PII, primary key (single or two-column), and joins between files (column name match plus ≥95% of values
   found in the other file's key).
3. **Name** fields in snake_case and expand common abbreviations from a dictionary (`cust_nm` →
   `customer_name`). The original header is kept as the field's SQL expression, so renames never lose the
   mapping.
4. **Flag** gaps (table below). Flags are recomputed after every edit, so fixed gaps disappear.
5. **Optional AI**: one button asks Gemini (or a Databricks model endpoint) for names of flagged columns,
   descriptions and synonyms, **one request per dataset**. It fills only empty descriptions and flagged names,
   never overwrites what you typed, and can be undone.
6. **Download** `<model>.ossie.yaml` (validated against the official Ossie schema before download),
   `<model>.flags.md` and `<model>.flags.csv`.

Without an API key, the app still produces a complete, valid model and the full flags report.

## Flags

| Flag | Severity | When |
|---|---|---|
| Missing column name | error | blank header, `Unnamed: n` / `col7`-style placeholder, or headerless file |
| Duplicate column name | error | two fields with the same name |
| Cryptic column name | warning | mostly abbreviations or no vowels (`ctry_cd`, `x1`) and not expanded yet |
| Missing description / Dataset has no description | warning | nothing written yet |
| Mixed values in column | warning | fewer than 95% of values fit the chosen type |
| No primary key | warning | no unique, never-empty column or pair of columns |
| Id-like column has nulls / Chosen key has repeats | warning | data quality on keys |
| Empty column | warning | every value empty |
| Type is unclear | note | leading zeros (codes, ZIPs), only 0/1, day/month order unclear |
| Name needs quoting in SQL | note | spaces, symbols or SQL words in the header |
| Constant / Mostly empty column | note | one distinct value / more than 50% empty |
| Possible personal data | note | email, phone, card, national id, birth date, name or address (samples never go to AI) |
| Relationship has orphan rows | note | 95–99% of child values match the parent key |
| Profiled on a sample / File has no header row | note / warning | file larger than the profiling cap / headerless file |

## Ossie mapping

| Semantic Modeler | Apache Ossie |
|---|---|
| file or sheet | `datasets[]`, `source: <prefix>.<dataset>` (prefix editable, default `uploads`) |
| key | `primary_key`, `unique_keys` |
| column | `fields[]` with `expression.sql` = original header (quoted when needed), `datatype`, `description` |
| role "time" | `dimension.is_time` |
| synonyms | `ai_context.synonyms` |
| join | `relationships[]` (`from` = many side, `to` = one side) |
| row counts, sums of measures | `metrics[]` (prices, rates and ratios are not summed) |
| profile stats, original header, flags | `nonportable_extensions` with vendor `SEMANTIC_MODELER` |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py          # "Try it with the sample files" loads samples/
pytest -q                     # 25 tests
```

Set `GEMINI_API_KEY` (or paste a key in the sidebar) to try the AI button.

## Deploy as a Databricks App (Free Edition works)

1. Get a Gemini API key in [Google AI Studio](https://aistudio.google.com/) (free tier; no billing needed).
2. Store it as a secret (Databricks CLI):
   ```bash
   databricks secrets create-scope semantic-modeler
   databricks secrets put-secret semantic-modeler gemini-api-key
   ```
3. **Compute → Apps → Create app → Custom**, name `semantic-modeler`. Add a resource of type **Secret**:
   scope `semantic-modeler`, key `gemini-api-key`, permission **Can read**, resource key **`gemini-key`**.
4. Deploy from Git: this repo, branch `main`, **leave Source code path empty** (`app.yaml` is at the root).
   Or sync a local copy to a workspace folder and run `databricks apps deploy semantic-modeler --source-code-path <folder>`.
5. Open the app and press **Test AI connection** in the sidebar.

Free Edition notes: at most 3 apps per account, and an app stops 24 hours after it starts (start it again
from the Apps page). Outbound internet from Free Edition is limited to a set of trusted domains that Databricks
does not publish. If the test says Google cannot be reached, set `LLM_BACKEND` to `databricks` and pick a
serving endpoint you can query (add it as a **Serving endpoint** resource, Can query), or run without AI.

## AI and data

- Only columns that need a name or description are asked about, plus their stats and up to 5 sample values.
  Turn off **Send sample values to AI** to send names, types and stats only. Columns that look like personal
  data never send samples.
- **Gemini's free tier may use prompts and responses to improve Google's products, and people may review
  them.** Use it for demo or public data, not client data; use a paid key or the Databricks backend for that.
- Free-tier limits are per Google Cloud project and are shown in AI Studio. The default model
  `gemini-3.5-flash-lite` had about 15 requests a minute and 500 a day in October 2026; the app throttles
  itself to `GEMINI_RPM` (default 10) and stops cleanly on HTTP 429.

## Layout

```
app.py                 the one page
modeler/readers.py     files -> DataFrames (header detection, delimiter sniffing, Excel sheets, JSON flattening)
modeler/profile.py     types, keys, roles, PII, joins
modeler/naming.py      snake_case, cryptic names, abbreviation dictionary
modeler/spec.py        the editable model
modeler/flags.py       flag rules, Markdown and CSV reports
modeler/ossie_out.py   model -> Ossie document, YAML, validation
modeler/llm.py         Gemini REST / Databricks endpoint, prompts, throttle
modeler/ossie/         Ossie validator and official schemas (from Ontology Studio)
samples/               demo files (regenerate with scripts/make_samples.py)
```
