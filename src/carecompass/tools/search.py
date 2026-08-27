"""`search_medical_info` - current disease information from trusted sources.

MedlinePlus (named in the brief) and PubMed, both keyless. The same provenance
guard that governs record summaries governs this one: statements carry `[S#]`
markers, no source may be cited that was not retrieved, and no drug or dose may
appear that no source states.

The deterministic path is not a stub here either. With no API key the tool
returns MedlinePlus's own topic summary, quoted and attributed, plus the PubMed
citations - which is a genuinely useful answer, and one that cannot misstate its
sources because it does not paraphrase them.
"""
from __future__ import annotations

import logging
import re

from ..config import DISCLAIMER
from ..llm import invoke_text
from ..medline import search_medlineplus, search_pubmed
from ..prompts import NO_LLM_NOTE, SEARCH_SUMMARY_TEMPLATE
from ..provenance import build_citations, check, render_sources
from ..schemas import ToolResult
from .base import ToolContext, tool

log = logging.getLogger(__name__)

# Personal detail must not travel to an external endpoint in a search term.
_PHI_PATTERNS = (
    (re.compile(r"\bmy (?:father|mother|dad|mom|wife|husband|son|daughter)\b", re.I), ""),
    (re.compile(r"\b\d{1,3}[- ]year[- ]old\b", re.I), ""),
    (re.compile(r"\bP\d{3}\b"), ""),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), ""),
    (re.compile(r"\+?\d[\d\s-]{7,}\d"), ""),
)


def scrub_query(query: str) -> str:
    """Strip patient-identifying detail from an outbound search term.

    A disease lookup does not need to know whose father has the disease, and a
    third-party endpoint is exactly the wrong place to learn it.
    """
    cleaned = query or ""
    for pattern, replacement in _PHI_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ,.")


# Words that describe what is wanted *about* a condition rather than naming the
# condition. MedlinePlus matches topic titles, so leaving them in is how
# "chronic kidney disease latest treatment options" returns nothing while
# "chronic kidney disease" returns the topic page.
_GENERIC_TERMS = {
    "latest", "current", "recent", "new", "newest", "modern", "best", "standard",
    "treatment", "treatments", "therapy", "therapies", "option", "options",
    "management", "managing", "guideline", "guidelines", "method", "methods",
    "approach", "approaches", "information", "info", "care", "advice",
    "research", "studies", "study", "evidence", "update", "updates", "for",
    "about", "on", "of", "the", "a", "an", "and", "in", "with",
}


def narrow_term(term: str) -> str:
    """Reduce a search phrase to the condition it is about."""
    words = [w for w in re.split(r"\s+", term or "") if w]
    kept = [w for w in words if w.lower().strip(",.") not in _GENERIC_TERMS]
    return " ".join(kept).strip() or term


def deterministic_summary(topic: str, medline: dict, pubmed: dict,
                          citations: list) -> str:
    """Quoted, attributed source material - no paraphrase, so nothing to distort."""
    lines: list[str] = []
    # Two topics, trimmed. The full text of three MedlinePlus articles is not a
    # summary, and it buries the appointment the same reply just confirmed.
    for index, result in enumerate(medline.get("results") or [], start=1):
        if index > 2:
            break
        marker = f"[S{index}]"
        excerpt = " ".join((result.get("summary") or "").split())
        if len(excerpt) > 420:
            excerpt = excerpt[:420].rsplit(" ", 1)[0] + " [...]"
        if excerpt:
            lines.append(f"MedlinePlus, \"{result['title']}\": {excerpt} {marker}")
    offset = len(medline.get("results") or [])
    articles = pubmed.get("results") or []
    if articles:
        listed = "; ".join(
            f"\"{a['title']}\" ({a['journal']}, {a['date']}, PMID {a['pmid']}) "
            f"[S{offset + i}]"
            for i, a in enumerate(articles, start=1))
        lines.append(f"Recent PubMed citations on this topic: {listed}")
    if not lines:
        return f"No results were returned for '{topic}'."
    lines.append("Note: this is source material as published, not a clinical "
                 "recommendation, and article titles are listed without their "
                 "findings having been read.")
    return "\n".join(lines)


@tool("search_medical_info")
def search_medical_info(context: ToolContext, query: str = "", topic: str = "",
                        retmax: int = 3, **_) -> ToolResult:
    raw = (query or topic or context.stated_context or "").strip()
    if not raw:
        return ToolResult(tool="search_medical_info", ok=False,
                          summary="No topic to search for.",
                          error="empty query",
                          data={"needs": "What condition should I look up?"})
    term = scrub_query(raw)
    if not term:
        return ToolResult(tool="search_medical_info", ok=False,
                          summary="The search term held only patient details.",
                          error="query was entirely identifying",
                          data={"needs": "Name the condition to look up."})

    medline = search_medlineplus(term, retmax=retmax)
    narrowed = narrow_term(term)
    if not medline["results"] and narrowed.lower() != term.lower():
        # A planner - or a caller - can over-specify a topic into zero hits.
        # Retrying on the condition alone is what the caller meant.
        medline = search_medlineplus(narrowed, retmax=retmax)
        if medline["results"]:
            term = narrowed
    pubmed = search_pubmed(f"{narrow_term(term)} treatment", retmax=retmax)
    if not medline["results"] and not pubmed["results"]:
        return ToolResult(
            tool="search_medical_info", ok=False,
            summary=f"No sources found for '{term}'.",
            error=medline.get("error") or pubmed.get("error") or "no results",
            data={"term": term, "medline": medline, "pubmed": pubmed})

    documents = [
        {"kind": "medline", "title": f"MedlinePlus - {r['title']}",
         "locator": r["url"], "text": r.get("summary") or ""}
        for r in medline["results"]
    ] + [
        {"kind": "pubmed",
         "title": f"PubMed - {a['title']} ({a['journal']}, {a['date']})",
         "locator": a["url"], "text": f"{a['title']}. {a['journal']}, {a['date']}."}
        for a in pubmed["results"]
    ]
    citations = build_citations(documents, "S")
    source_text = "\n\n".join(f"{d['title']}\n{d['text']}" for d in documents)
    fallback = deterministic_summary(term, medline, pubmed, citations)

    summary_text, source, report = fallback, "deterministic", None
    if context.llm is not None:
        try:
            generated = invoke_text(context.llm, SEARCH_SUMMARY_TEMPLATE.format(
                topic=term, sources=render_sources(citations)))
        except Exception as exc:                    # rate limit, outage, no credit
            log.warning("Search summary failed (%s); quoting the sources instead.", exc)
            generated, report = None, None
            source = "deterministic (model unavailable)"
        if generated is not None:
            report = check(generated, citations, source_text, require_any_marker=True)
            if report.ok:
                summary_text, source = generated, "llm"
            else:
                summary_text = fallback
                source = "deterministic (generated summary rejected)"

    # `origin` says whether this came off the live endpoint, the disk cache or
    # the bundled snapshot. A cached answer presented as current is its own
    # small dishonesty, so it is carried through to the UI.
    origins = sorted({medline.get("origin", "none"), pubmed.get("origin", "none")} - {"none"})
    return ToolResult(
        tool="search_medical_info", ok=True,
        summary=f"{len(documents)} source(s) on '{term}' "
                f"({len(medline['results'])} MedlinePlus, {len(pubmed['results'])} PubMed).",
        data={"term": term, "original_query": raw, "text": summary_text,
              "medline": medline, "pubmed": pubmed,
              "origin": "+".join(origins) or "none",
              "provenance": report.as_dict() if report else None,
              "source_text": source_text,
              "note": None if context.llm is not None else NO_LLM_NOTE,
              "disclaimer": DISCLAIMER},
        citations=[c.as_dict() for c in citations],
        source=source,
    )
