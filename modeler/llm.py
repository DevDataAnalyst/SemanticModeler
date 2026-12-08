"""
Minimal AI: names and descriptions for flagged columns, one request per dataset.

Backends (LLM_BACKEND): "gemini" (Google AI Studio key, REST, no SDK), "databricks" (a Databricks model
serving endpoint, used when Google is unreachable from the workspace) or "off". The app works without any.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

from . import naming
from .spec import DatasetSpec

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_DATABRICKS_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"
CHUNK = 60                 # columns per request
TIMEOUT = 60


class LLMError(Exception):
    pass


class QuotaError(LLMError):
    pass


class UnreachableError(LLMError):
    pass


def settings() -> dict:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    backend = os.getenv("LLM_BACKEND", "").strip().lower() or ("gemini" if key else "off")
    return {"backend": backend, "key": key, "model": os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            "rpm": int(os.getenv("GEMINI_RPM", "10") or 10),
            "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "8192") or 8192),
            "endpoint": os.getenv("DATABRICKS_LLM_ENDPOINT", DEFAULT_DATABRICKS_ENDPOINT)}


# --------------------------------------------------------------------------- #
# Rate limiting (per process; the free tier counts per Google Cloud project)
# --------------------------------------------------------------------------- #
_lock = threading.Lock()
_calls: list[float] = []


def _throttle(rpm: int) -> None:
    with _lock:
        now = time.time()
        while _calls and now - _calls[0] > 60:
            _calls.pop(0)
        if rpm > 0 and len(_calls) >= rpm:
            time.sleep(max(0.0, 60 - (now - _calls[0])) + 0.5)
        _calls.append(time.time())


# --------------------------------------------------------------------------- #
# Calls
# --------------------------------------------------------------------------- #
def _gemini(system: str, user: str, key: str, model: str, max_tokens: int, rpm: int) -> str:
    _throttle(rpm)
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens,
                                 "responseMimeType": "application/json"}}
    req = urllib.request.Request(GEMINI_URL.format(model=model), data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:400]
        if e.code == 429:
            raise QuotaError("Gemini quota reached (HTTP 429). The model is complete without AI; try later "
                             "or switch to a model with a higher free limit.") from e
        if e.code in (400, 401, 403) and "API key" in detail:
            raise LLMError("Gemini rejected the API key. Check the key in Google AI Studio.") from e
        if e.code == 404:
            raise LLMError(f"Model '{model}' is not available to this key (HTTP 404).") from e
        raise LLMError(f"Gemini HTTP {e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise UnreachableError(f"Cannot reach generativelanguage.googleapis.com from here ({e}). "
                               "Databricks Free Edition may block this domain; set LLM_BACKEND=databricks.") from e
    cands = data.get("candidates") or []
    if not cands:
        raise LLMError(f"Gemini returned no answer: {json.dumps(data.get('promptFeedback', data))[:300]}")
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text.strip():
        raise LLMError(f"Gemini returned an empty answer (finishReason {cands[0].get('finishReason')}). "
                       "Raise LLM_MAX_TOKENS.")
    return text


def _databricks(system: str, user: str, endpoint: str, max_tokens: int) -> str:
    try:
        from databricks.sdk import WorkspaceClient
        from databricks.sdk.service.serving import ChatMessage, ChatMessageRole
        resp = WorkspaceClient().serving_endpoints.query(
            name=endpoint, max_tokens=max_tokens, temperature=0,
            messages=[ChatMessage(role=ChatMessageRole.SYSTEM, content=system),
                      ChatMessage(role=ChatMessageRole.USER, content=user)])
    except Exception as e:  # noqa: BLE001 - surface any SDK / permission error as one message
        if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
            raise QuotaError(f"Endpoint {endpoint} is rate limited: {e}") from e
        raise LLMError(f"Databricks endpoint {endpoint} failed: {e}") from e
    content = resp.choices[0].message.content
    if isinstance(content, list):   # some endpoints return content parts
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return (content or "").strip()


def chat(system: str, user: str, cfg: dict) -> str:
    if cfg["backend"] == "gemini":
        if not cfg.get("key"):
            raise LLMError("No Gemini API key.")
        return _gemini(system, user, cfg["key"], cfg["model"], cfg["max_tokens"], cfg["rpm"])
    if cfg["backend"] == "databricks":
        return _databricks(system, user, cfg["endpoint"], cfg["max_tokens"])
    raise LLMError("AI is off.")


def ping(cfg: dict) -> tuple[bool, str]:
    """One tiny request: proves the network path, the key and the model."""
    t0 = time.time()
    try:
        out = chat("Reply with JSON only.", 'Return {"ok": true}', {**cfg, "max_tokens": 256})
        ok = '"ok"' in out
        where = cfg["model"] if cfg["backend"] == "gemini" else cfg["endpoint"]
        return ok, f"{where} answered in {time.time() - t0:.1f}s: {out[:80]}"
    except LLMError as e:
        return False, str(e)


# --------------------------------------------------------------------------- #
# Suggestions
# --------------------------------------------------------------------------- #
SYSTEM = """You help document a tabular dataset for a semantic model. You get the file name and, for each column, \
its header (null when the file had none), current field name, inferred type, role, null and distinct percentages \
and sometimes sample values. Each column lists what is needed in "need".

Rules:
- "name": a clear snake_case business name (2-4 words, no abbreviations, no table prefix). Only when "name" is needed.
- "description": one factual sentence on what the column holds, with units, codes or formats visible in the samples. \
Do not speculate beyond the evidence; say "Probably ..." when unsure.
- "synonyms": REQUIRED for every column you return: a list of 2-5 lower-case words or short phrases a business \
user might type for this column (e.g. for order_date: "purchase date", "ordered on"). Never an empty list.
- "dataset_description": one or two sentences on what one row is (the grain) and what population the file covers. \
Only when the dataset needs it.
- Never invent columns. Use the given column ids.
Respond with JSON only, in exactly this shape:
{"dataset_description": "...", "columns": [{"id": 0, "name": "...", "description": "...", "synonyms": ["..."]}]}"""


def _needs(d: DatasetSpec, f) -> list[str]:
    c = d.profile.columns[f.idx]
    need = []
    if f.source not in ("user", "ai") and (not c.original or naming.is_generic(f.name) or naming.is_cryptic(f.name)
                                           or f.name.startswith("column_")):
        need.append("name")
    if not f.description.strip():
        need.append("description")
    return need


def build_prompts(d: DatasetSpec, send_samples: bool = True) -> list[str]:
    t = d.profile.table
    cols = []
    for f in d.fields:
        if not f.include:
            continue
        c = d.profile.columns[f.idx]
        need = _needs(d, f)
        item = {"id": f.idx, "header": c.original or None, "current_name": f.name, "type": f.datatype, "role": f.role,
                "null_pct": round(c.null_pct, 1), "distinct_pct": round(c.distinct_pct, 1), "need": need}
        if need and send_samples and not c.pii:
            item["samples"] = [str(v)[:60] for v in c.samples[:5]]
        if c.pii:
            item["note"] = f"possible {c.pii}; samples withheld"
        if c.date_format:
            item["date_format"] = c.date_format
        cols.append(item)
    if not any(c["need"] for c in cols) and d.description.strip():
        return []
    prompts = []
    for i in range(0, len(cols), CHUNK):
        chunk = cols[i:i + CHUNK]
        if not any(c["need"] for c in chunk) and i > 0:
            continue
        prompts.append(json.dumps({
            "file": t.file, "sheet": t.sheet, "dataset": d.name, "rows": t.total_rows,
            "dataset_needs_description": not d.description.strip() and i == 0,
            "columns": chunk}, ensure_ascii=False))
    return prompts


def parse_json(text: str) -> dict:
    """The model's JSON object; tolerates code fences, prose around it and trailing commas."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    for t in (text, text[start:end + 1], re.sub(r",\s*([}\]])", r"\1", text[start:end + 1])):
        try:
            out = json.loads(t)
            if isinstance(out, dict):
                return out
        except json.JSONDecodeError:
            continue
    raise LLMError("The AI answer was not valid JSON.")


def suggest(d: DatasetSpec, cfg: dict, send_samples: bool = True) -> dict:
    """{"dataset_description": str, "fields": {idx: {"name", "description", "synonyms"}}}; nothing is applied."""
    out = {"dataset_description": "", "fields": {}}
    valid = {f.idx: f for f in d.fields}
    for prompt in build_prompts(d, send_samples):
        data = parse_json(chat(SYSTEM, prompt, cfg))
        if data.get("dataset_description") and not out["dataset_description"]:
            out["dataset_description"] = str(data["dataset_description"]).strip()
        for item in data.get("columns") or []:
            try:
                idx = int(item.get("id"))
            except (TypeError, ValueError):
                continue
            if idx not in valid:
                continue      # never accept columns that do not exist
            name = naming.snake(str(item.get("name") or "")) if item.get("name") else ""
            syn = [str(s).strip().lower() for s in (item.get("synonyms") or []) if str(s).strip()][:6]
            out["fields"][idx] = {"name": name if "name" in _needs(d, valid[idx]) else "",
                                  "description": str(item.get("description") or "").strip(), "synonyms": syn}
    return out


def apply(d: DatasetSpec, sugg: dict, overwrite_user: bool = False) -> int:
    """Copy suggestions into the dataset where the user has not written anything. Returns the count applied."""
    n = 0
    if sugg.get("dataset_description") and not d.description.strip():
        d.description = sugg["dataset_description"]
        n += 1
    taken = {f.name.lower() for f in d.fields}
    for idx, s in sugg.get("fields", {}).items():
        f = d.field_by_idx(idx)
        if f.source == "user" and not overwrite_user:
            continue
        if s.get("name") and s["name"].lower() not in taken:
            taken.discard(f.name.lower())
            f.name, f.source = s["name"], "ai"
            taken.add(f.name.lower())
            n += 1
        if s.get("description") and not f.description.strip():
            f.description = s["description"]
            n += 1
        if s.get("synonyms") and not f.synonyms:
            f.synonyms = s["synonyms"]
    return n
