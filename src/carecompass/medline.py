"""Part 1, step 2 - the disease-information search tool.

MedlinePlus (named in the brief) and PubMed E-utilities, both US National
Library of Medicine services, both free and keyless, both XML - which is why
`xmltodict` appears in the course's own requirements file. Decision 2 in
`docs/decision-log.md` records why these were chosen over a keyed web search:
they keep the no-credential path able to cover search, and "according to
MedlinePlus" is a citation a reader can actually check.

Three things this module has to get right:

* **Strip the highlight markup.** MedlinePlus embeds `<span class="qt0">` tags
  *inside* its XML content fields, so a title parses out as
  `<span class="qt0">Chronic</span> <span class="qt1">Kidney</span>...`.
  Parsing the XML is not enough; the field text needs HTML stripping too.
* **Throttle PubMed.** E-utilities allows roughly 3 requests/second without a
  key, and answers a burst with an HTTP 429.
* **Degrade rather than fail.** Results are cached to disk; when the network is
  unavailable the cache is used even if stale, and a small bundled snapshot
  covers the demo topics so the project still demonstrates search offline.
"""
from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .config import (
    CACHE_DIR,
    MEDLINE_ENDPOINT,
    PUBMED_ESEARCH,
    PUBMED_ESUMMARY,
    PUBMED_MIN_INTERVAL,
    PUBMED_RECENCY_DAYS,
    SEARCH_CACHE_TTL_DAYS,
    SEARCH_TIMEOUT,
    ncbi_key,
)

log = logging.getLogger(__name__)

FIXTURES_PATH = Path(__file__).resolve().parent / "search_fixtures.json"

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def strip_markup(text: str | None) -> str:
    """Remove HTML that is embedded inside an XML content field.

    Unescaped twice on purpose: MedlinePlus escapes the markup once for XML
    transport, so `&lt;span&gt;` has to become `<span>` before it can be stripped.
    """
    if not text:
        return ""
    unescaped = html.unescape(html.unescape(str(text)))
    text = _WS_RE.sub(" ", _TAG_RE.sub(" ", unescaped))
    # Stripping an inline tag leaves a space before the punctuation it wrapped
    # ("your kidneys , each about"), so close that up.
    return re.sub(r"\s+([,.;:!?%)])", r"\1", text).strip()


# ------------------------------------------------------------------- caching

def _cache_key(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:32]


def _cache_read(key: str, *, allow_stale: bool = False) -> dict | None:
    path = CACHE_DIR / f"{key}.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    fetched = datetime.fromisoformat(payload.get("fetched_at"))
    if allow_stale:
        return payload
    if datetime.now(timezone.utc) - fetched > timedelta(days=SEARCH_CACHE_TTL_DAYS):
        return None
    return payload


def _cache_write(key: str, payload: dict) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_DIR / f"{key}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:                     # a read-only cache is not fatal
        log.warning("Could not write the search cache (%s).", exc)


def _fixtures() -> dict:
    """A committed snapshot of a few topics, so search works with no network."""
    if not FIXTURES_PATH.exists():
        return {}
    try:
        return json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _fixture_for(source: str, term: str) -> dict | None:
    entry = _fixtures().get("topics", {}).get(term.strip().lower())
    return (entry or {}).get(source)


# ------------------------------------------------------------------ fetching

_pubmed_lock = threading.Lock()
_pubmed_last = 0.0


def _throttle_pubmed() -> None:
    """Serialise PubMed calls to stay inside the unauthenticated rate limit."""
    global _pubmed_last
    with _pubmed_lock:
        gap = time.monotonic() - _pubmed_last
        interval = PUBMED_MIN_INTERVAL / 3 if ncbi_key() else PUBMED_MIN_INTERVAL
        if gap < interval:
            time.sleep(interval - gap)
        _pubmed_last = time.monotonic()


def _get_xml(url: str, params: dict) -> dict:
    import requests
    import xmltodict

    response = requests.get(url, params=params, timeout=SEARCH_TIMEOUT,
                            headers={"User-Agent": "CareCompass/1.0 (capstone project)"})
    response.raise_for_status()
    return xmltodict.parse(response.text)


def _as_list(value) -> list:
    """xmltodict collapses a single repeated element into a dict, not a list."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


# ---------------------------------------------------------------- MedlinePlus

def search_medlineplus(term: str, retmax: int = 4) -> dict:
    """MedlinePlus health topics for `term`.

    Returns `{"source", "results": [...], "origin": live|cache|fixture, "error"}`.
    `origin` is surfaced in the UI so a reader can tell a live answer from a
    cached one.
    """
    term = (term or "").strip()
    if not term:
        return {"source": "MedlinePlus", "results": [], "origin": "none",
                "error": "No search term."}
    key = _cache_key("medline", term.lower(), str(retmax))

    cached = _cache_read(key)
    if cached:
        return {**cached["payload"], "origin": "cache"}

    try:
        parsed = _get_xml(MEDLINE_ENDPOINT,
                          {"db": "healthTopics", "term": term, "retmax": retmax})
        root = parsed.get("nlmSearchResult") or {}
        documents = _as_list((root.get("list") or {}).get("document"))
        results = []
        for document in documents[:retmax]:
            contents = {c.get("@name"): strip_markup(c.get("#text"))
                        for c in _as_list(document.get("content"))}
            summary = contents.get("FullSummary") or contents.get("snippet") or ""
            results.append({
                "title": contents.get("title") or "(untitled topic)",
                "url": document.get("@url", ""),
                "organization": contents.get("organizationName") or "MedlinePlus",
                "also_called": contents.get("altTitle") or "",
                "summary": summary,
            })
        payload = {"source": "MedlinePlus", "term": term, "results": results,
                   "total": int(root.get("count") or 0), "error": None}
        _cache_write(key, {"fetched_at": datetime.now(timezone.utc).isoformat(),
                           "payload": payload})
        return {**payload, "origin": "live"}
    except Exception as exc:
        log.warning("MedlinePlus lookup failed for %r: %s", term, exc)
        stale = _cache_read(key, allow_stale=True)
        if stale:
            return {**stale["payload"], "origin": "cache", "error": f"live lookup failed: {exc}"}
        fixture = _fixture_for("medline", term)
        if fixture:
            return {**fixture, "origin": "fixture", "error": f"live lookup failed: {exc}"}
        return {"source": "MedlinePlus", "term": term, "results": [], "total": 0,
                "origin": "none", "error": str(exc)}


# --------------------------------------------------------------------- PubMed

def search_pubmed(term: str, retmax: int = 4) -> dict:
    """Recent PubMed citations for `term`, newest first.

    Two calls (esearch then esummary), both throttled. Abstracts are not
    fetched: the summary carries title, journal and date, which is enough to
    cite a study without restating conclusions we have not read.
    """
    term = (term or "").strip()
    if not term:
        return {"source": "PubMed", "results": [], "origin": "none",
                "error": "No search term."}
    key = _cache_key("pubmed", term.lower(), str(retmax))

    cached = _cache_read(key)
    if cached:
        return {**cached["payload"], "origin": "cache"}

    api_key = ncbi_key()
    common = {"db": "pubmed", "retmode": "xml"}
    if api_key:
        common["api_key"] = api_key
    try:
        # Sorting purely by date answers "chronic kidney disease treatment" with
        # whatever was indexed this morning - verified: three unrelated papers.
        # Relevance, restricted to reviews and guidelines from the last five
        # years, returns the KDIGO practice guideline instead, which is what a
        # question about current treatment is actually asking for.
        _throttle_pubmed()
        found = _get_xml(PUBMED_ESEARCH, {
            **common, "retmax": retmax, "sort": "relevance",
            "datetype": "pdat", "reldate": PUBMED_RECENCY_DAYS,
            "term": f"{term} AND (review[pt] OR guideline[pt] OR practice guideline[pt])",
        })
        ids = _as_list(((found.get("eSearchResult") or {}).get("IdList") or {}).get("Id"))
        if not ids:
            # A narrow topic may have no review literature at all; fall back to
            # the unfiltered search rather than reporting nothing.
            _throttle_pubmed()
            found = _get_xml(PUBMED_ESEARCH, {
                **common, "term": term, "retmax": retmax, "sort": "relevance"})
            ids = _as_list(((found.get("eSearchResult") or {}).get("IdList") or {}).get("Id"))
        ids = [str(i) for i in ids][:retmax]
        results = []
        if ids:
            _throttle_pubmed()
            summaries = _get_xml(PUBMED_ESUMMARY, {**common, "id": ",".join(ids)})
            for document in _as_list((summaries.get("eSummaryResult") or {}).get("DocSum")):
                fields = {i.get("@Name"): i.get("#text")
                          for i in _as_list(document.get("Item"))}
                pmid = document.get("Id")
                results.append({
                    "title": strip_markup(fields.get("Title")) or "(untitled)",
                    "journal": fields.get("Source") or "",
                    "date": fields.get("PubDate") or "",
                    "pmid": pmid,
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                })
        payload = {"source": "PubMed", "term": term, "results": results,
                   "total": int((found.get("eSearchResult") or {}).get("Count") or 0),
                   "error": None}
        _cache_write(key, {"fetched_at": datetime.now(timezone.utc).isoformat(),
                           "payload": payload})
        return {**payload, "origin": "live"}
    except Exception as exc:
        log.warning("PubMed lookup failed for %r: %s", term, exc)
        stale = _cache_read(key, allow_stale=True)
        if stale:
            return {**stale["payload"], "origin": "cache", "error": f"live lookup failed: {exc}"}
        fixture = _fixture_for("pubmed", term)
        if fixture:
            return {**fixture, "origin": "fixture", "error": f"live lookup failed: {exc}"}
        return {"source": "PubMed", "term": term, "results": [], "total": 0,
                "origin": "none", "error": str(exc)}
