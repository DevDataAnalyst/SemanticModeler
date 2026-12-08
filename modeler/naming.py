"""
Column-name rules: snake_case field names, cryptic-name detection and a deterministic expansion
from a small abbreviation dictionary (cust_nm -> customer_name), used before any AI.
"""
from __future__ import annotations

import re

# Abbreviation -> expansion. Kept to unambiguous, common data-warehouse abbreviations.
ABBREV = {
    "acct": "account", "addr": "address", "amt": "amount", "avg": "average", "bal": "balance",
    "beg": "begin", "cat": "category", "catg": "category", "ccy": "currency", "cd": "code",
    "cmpy": "company", "cnt": "count", "cntry": "country", "ctry": "country", "curr": "currency",
    "cust": "customer", "dept": "department", "desc": "description", "dob": "date_of_birth",
    "dt": "date", "dtl": "detail", "dur": "duration", "emp": "employee", "eml": "email",
    "fname": "first_name", "flg": "flag", "grp": "group", "hdr": "header", "ind": "indicator",
    "inv": "invoice", "lname": "last_name", "ln": "line", "loc": "location", "mgr": "manager",
    "mo": "month", "mstr": "master", "mth": "month", "nbr": "number", "nm": "name", "num": "number",
    "onl": "online", "ord": "order", "org": "organization", "pct": "percent", "ph": "phone",
    "pmt": "payment", "prc": "price", "prd": "product", "prod": "product", "prov": "province",
    "qty": "quantity", "rcv": "received", "rcvd": "received", "ref": "reference", "reg": "region",
    "req": "required", "seq": "sequence", "shp": "ship", "sls": "sales", "src": "source",
    "stat": "status", "sts": "status", "supp": "supplier", "tel": "telephone", "tgt": "target",
    "tm": "time", "tot": "total", "ts": "timestamp", "ttl": "total", "trx": "transaction",
    "txn": "transaction", "typ": "type", "uom": "unit_of_measure", "val": "value", "vend": "vendor",
    "vnd": "vendor", "whse": "warehouse", "wk": "week", "yr": "year", "disc": "discount",
}
# Short tokens that are fine as they are (no vowels or very short, but well known).
OK_SHORT = {"id", "sku", "url", "uri", "vat", "gst", "hst", "pst", "ytd", "mtd", "qtd", "kpi", "usd", "cad",
            "eur", "gbp", "inr", "ip", "zip", "fy", "gl", "po", "so", "sql", "utc", "iso", "api", "pk", "fk",
            "x", "y", "z", "lat", "lon", "lng", "age", "day", "tax", "key", "top", "min", "max", "sum", "net"}
GENERIC = re.compile(r"^(col(umn)?|field|var|attr|unnamed|_?c|x|f|v)[\s_:]*\d*$", re.I)
RESERVED = {"select", "from", "where", "group", "order", "by", "table", "join", "on", "and", "or", "not",
            "null", "union", "having", "limit", "as", "case", "when", "then", "end", "user", "date",
            "time", "timestamp", "year", "month", "day", "key", "value", "values", "index", "range", "rank"}
_VOWEL = re.compile(r"[aeiou]")
_SIMPLE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def tokens(name: str) -> list[str]:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    return [t for t in re.split(r"[^A-Za-z0-9]+", s.lower()) if t]


def snake(name: str, fallback: str = "column") -> str:
    toks = tokens(name)
    out = "_".join(toks) or fallback
    if out[0].isdigit():
        out = f"{fallback}_{out}"
    return out


def is_generic(name: str) -> bool:
    return not str(name).strip() or bool(GENERIC.match(str(name).strip()))


def cryptic_tokens(name: str) -> list[str]:
    bad = []
    for t in tokens(name):
        if t.isdigit() or t in OK_SHORT:
            continue
        if t in ABBREV or (len(t) <= 4 and not _VOWEL.search(t)) or len(t) == 1:
            bad.append(t)
    return bad


def is_cryptic(name: str) -> bool:
    if is_generic(name):
        return True
    toks = [t for t in tokens(name) if not t.isdigit()]
    return bool(toks) and len(cryptic_tokens(name)) * 2 >= len(toks)


def expand(name: str) -> str | None:
    """Dictionary expansion when every cryptic token has one; None otherwise."""
    toks = tokens(name)
    if not toks or is_generic(name):
        return None
    out, changed = [], False
    for t in toks:
        if t in ABBREV:
            out.append(ABBREV[t])
            changed = True
        elif t in cryptic_tokens(t):
            return None
        else:
            out.append(t)
    return "_".join(out) if changed else None


def needs_quotes(name: str) -> bool:
    return not _SIMPLE.match(name) or name.lower() in RESERVED


def sql_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"' if needs_quotes(name) else name


def unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        k = n.lower()
        if k in seen:
            seen[k] += 1
            n2 = f"{n}_{seen[k]}"
            while n2.lower() in seen:
                seen[k] += 1
                n2 = f"{n}_{seen[k]}"
            seen[n2.lower()] = 1
            out.append(n2)
        else:
            seen[k] = 1
            out.append(n)
    return out


def singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "ches", "shes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word
