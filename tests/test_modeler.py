import glob
import json
import os

import pytest

from modeler import flags, llm, naming, ossie_out, profile, readers, spec

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = sorted(glob.glob(os.path.join(HERE, "samples", "*.*")))


def read(path, **kw):
    return readers.read_file(os.path.basename(path), open(path, "rb").read(), readers.ReadOptions(**kw))


def build(paths, dictionary=True):
    tables = [t for p in paths for t in read(p)]
    dss = spec.unique_dataset_names([profile.profile_table(t) for t in tables])
    m = spec.from_profiles(dss, profile.find_relationships(dss))
    if dictionary:
        spec.apply_dictionary_names(m)
    return m


def by_name(m, name):
    return m.dataset(name)


@pytest.mark.parametrize("path", SAMPLES, ids=os.path.basename)
def test_every_sample_gives_valid_ossie(path):
    m = build([path])
    fl = flags.compute(m)
    rep = ossie_out.validate(ossie_out.to_yaml(ossie_out.build(m, fl)))
    assert rep.ok, [f.message for f in rep.errors]


def test_all_samples_together_valid_with_relationships():
    m = build(SAMPLES)
    doc = ossie_out.build(m, flags.compute(m))
    rep = ossie_out.validate(ossie_out.to_yaml(doc))
    assert rep.ok and not rep.warnings, [f.message for f in rep.findings if f.severity != "info"]
    pairs = {(r["from"], r["to"]) for r in doc["relationships"]}
    assert pairs == {("order_lines", "catalog_products"), ("catalog_products", "catalog_categories"),
                     ("sls_ord_hdr", "customers"), ("order_lines", "sls_ord_hdr")}


def test_headerless_detected_and_flagged():
    t = read(os.path.join(HERE, "samples", "sensor_readings_noheader.csv"))[0]
    assert not t.has_header and len(t.df) == 60
    m = build([os.path.join(HERE, "samples", "sensor_readings_noheader.csv")])
    codes = [f.code for f in flags.compute(m)]
    assert codes.count("NAME_MISSING") == 4 and "NO_HEADER" in codes
    types = [f.datatype for f in m.datasets[0].fields]
    assert types == ["Integer", "DateTime", "Decimal", "String"]


def test_types_keys_roles_and_dictionary_names():
    m = build([os.path.join(HERE, "samples", "sls_ord_hdr.csv")])
    d = m.datasets[0]
    got = {f.name: (f.datatype, f.role) for f in d.fields}
    assert got["order_id"] == ("Integer", "key")
    assert got["order_date"] == ("Date", "time")
    assert got["total_amount"] == ("Decimal", "measure")
    assert got["online_flag"][0] == "Boolean"
    assert got["status_code"] == ("String", "attribute")     # code that joins nothing
    assert [d.field_by_idx(i).name for i in d.primary_key] == ["order_id"]
    col = d.profile.columns[3]
    assert col.nulls == 1 and col.fit == 1.0                   # 'n/a' is a null, not a bad value
    codes = {(f.code, f.field) for f in flags.compute(m)}
    assert ("COL_EMPTY", "notes") in codes and ("COL_CONSTANT", "region") in codes


def test_leading_zeros_pii_and_day_first_dates():
    m = build([os.path.join(HERE, "samples", "customers.csv")])
    d = m.datasets[0]
    cols = {c.original: c for c in d.profile.columns}
    assert cols["zip"].datatype == "String" and cols["zip"].ambiguous
    assert cols["eml"].pii == "email"
    assert cols["Sign-up Date"].datatype == "Date" and cols["Sign-up Date"].date_format == "%d/%m/%Y"
    f = d.field_by_idx(cols["Sign-up Date"].idx)
    doc = ossie_out.build(m)
    fld = next(x for x in doc["datasets"][0]["fields"] if x["name"] == f.name)
    assert fld["expression"]["sql"] == '"Sign-up Date"'


def test_composite_key_and_excel_sheets():
    m = build([os.path.join(HERE, "samples", "order_lines.parquet")])
    d = m.datasets[0]
    assert [d.field_by_idx(i).name for i in d.primary_key] == ["order_id", "line_no"]
    sheets = read(os.path.join(HERE, "samples", "catalog.xlsx"))
    assert [t.sheet for t in sheets] == ["products", "categories"]


def test_json_lines_flattened():
    t = read(os.path.join(HERE, "samples", "web_events.jsonl"))[0]
    assert "user_id" in t.headers and "user_country" in t.headers


def test_sum_metrics_skip_prices():
    m = build(SAMPLES)
    names = {x["name"] for x in ossie_out.build(m)["metrics"]}
    assert "total_total_amount" not in names and "total_amount_sum" in names
    assert "total_quantity" in names and not any("price" in n for n in names)


def test_naming_rules():
    assert naming.snake("Order Date") == "order_date"
    assert naming.snake("customerID") == "customer_id"
    assert naming.snake("2024 sales") == "column_2024_sales"
    assert naming.is_cryptic("cust_nm") and naming.expand("cust_nm") == "customer_name"
    assert not naming.is_cryptic("customer_name") and not naming.is_cryptic("sku")
    assert naming.is_generic("Unnamed: 3") and naming.is_generic("col7")
    assert naming.unique(["a", "A", "a"]) == ["a", "A_2", "a_3"]


def test_header_detection_text_only_and_delimiter():
    t = readers.read_file("x.csv", b"name;city\nAnn;Pune\nBob;Delhi\n")[0]
    assert t.has_header and t.headers == ["name", "city"]
    t = readers.read_file("y.tsv", b"1\t2.5\n2\t3.5\n")[0]
    assert not t.has_header


def test_ai_suggestions_are_bounded(monkeypatch):
    m = build([os.path.join(HERE, "samples", "sensor_readings_noheader.csv")])
    d = m.datasets[0]
    d.fields[3].name, d.fields[3].source = "my_label", "user"
    answer = {"dataset_description": "One row per sensor reading.", "columns": [
        {"id": 0, "name": "reading id", "description": "Sequence number.", "synonyms": ["Reading"]},
        {"id": 1, "name": "read_at", "description": "When the reading was taken."},
        {"id": 3, "name": "should_not_apply", "description": "Sensor group."},
        {"id": 99, "name": "ghost", "description": "Not a column."}]}
    monkeypatch.setattr(llm, "chat", lambda s, u, c: "```json\n" + json.dumps(answer) + "\n```")
    sugg = llm.suggest(d, {"backend": "gemini"})
    assert 99 not in sugg["fields"]
    n = llm.apply(d, sugg)
    assert n >= 5 and d.description.startswith("One row")
    assert [f.name for f in d.fields] == ["reading_id", "read_at", "column_3", "my_label"]
    assert d.fields[0].synonyms == ["reading"] and d.fields[3].description == ""
    assert "NAME_MISSING" in {f.code for f in flags.compute(m)}   # column_3 still unnamed


def test_prompt_withholds_pii_samples():
    m = build([os.path.join(HERE, "samples", "customers.csv")])
    body = json.loads(llm.build_prompts(m.datasets[0], send_samples=True)[0])
    eml = next(c for c in body["columns"] if c["header"] == "eml")
    assert "samples" not in eml and "note" in eml
    body = json.loads(llm.build_prompts(m.datasets[0], send_samples=False)[0])
    assert not any("samples" in c for c in body["columns"])


def test_no_key_means_off(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BACKEND", raising=False)
    assert llm.settings()["backend"] == "off"
    with pytest.raises(llm.LLMError):
        llm.chat("s", "u", llm.settings())


def test_flags_report_formats():
    m = build(SAMPLES)
    fl = flags.compute(m)
    md, csv_text = flags.to_markdown(m, fl), flags.to_csv(fl)
    assert md.startswith("# Semantic Modeler flags") and "## customers" in md
    assert csv_text.splitlines()[0].startswith("severity,code,title")


def test_duplicate_headers_flagged_and_read_apart():
    t = readers.read_file("dup.csv", b"id,value,value\n1,a,x\n2,b,y\n")[0]
    m = spec.from_profiles(spec.unique_dataset_names([profile.profile_table(t)]), [])
    assert [f.name for f in m.datasets[0].fields] == ["id", "value", "value_2"]
    assert ("NAME_DUPLICATE", "value_2") in {(f.code, f.field) for f in flags.compute(m)}
    fields = ossie_out.build(m)["datasets"][0]["fields"]
    assert [f["expression"]["sql"] for f in fields] == ["id", '"value"', "value_2"]


def test_same_dataset_names_get_unique_before_joins():
    a = readers.read_file("orders.csv", b"order_id,customer_id\n1,10\n2,11\n")[0]
    b = readers.read_file("orders.tsv", b"customer_id\tname\n10\tAnn\n11\tBob\n")[0]
    dss = spec.unique_dataset_names([profile.profile_table(a), profile.profile_table(b)])
    assert [d.name for d in dss] == ["orders", "orders_2"]
    m = spec.from_profiles(dss, profile.find_relationships(dss))
    rels = ossie_out.build(m)["relationships"]
    assert [(r["from"], r["to"]) for r in rels] == [("orders", "orders_2")]
    with pytest.raises(ValueError):
        spec.from_profiles([profile.profile_table(a), profile.profile_table(a)], [])


def test_row_count_is_count_star():
    m = build([os.path.join(HERE, "samples", "sls_ord_hdr.csv")])
    counts = [x for x in ossie_out.build(m)["metrics"] if x["name"].endswith("_count")]
    assert counts and all(x["expression"]["sql"] == "COUNT(*)" for x in counts)
