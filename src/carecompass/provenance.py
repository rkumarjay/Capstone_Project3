"""The guard that makes decision 3 enforceable.

Capstone 1's rule was "the LLM never computes a number", checked by comparing
every figure in an answer against pandas. Capstone 2's was "the LLM never
decides a fact", checked by requiring the ticket number and status to survive
verbatim. The healthcare equivalent is stricter, because the cost is different:
a hallucinated dosage is not a scoring error.

So a generated clinical summary is accepted only if all four hold:

1. **No invented sources.** Every `[E2]` / `[S1]` marker it uses was actually
   offered to it. A marker with no citation behind it is a fabricated source.
2. **It cites at all.** A summary making clinical claims with no marker anywhere
   has no audit trail, whatever it says.
3. **No invented clinical values.** Every dose, ICD code and vital sign in the
   output must appear in the retrieved text. This is the check that catches
   "metformin 2000mg" written over a record that says 1000mg - the failure that
   fluent prose hides best.
4. **No advice in its own voice.** The assistant reports what a source says.
   "You should increase" is a different act from "the record states".

A summary that fails is not repaired and not shown. The caller falls back to the
deterministic summary assembled straight from the record, which cannot be wrong
about a dose because it never rewrote one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schemas import Citation

MARKER_RE = re.compile(r"\[([ES]\d{1,2})\]")

# How much of each retrieved document the summariser is shown. This was 400,
# which is a sentence or two - the model was being handed a fragment of a chart
# and asked to summarise the chart. It said so ("the objective section is
# truncated"), which was honest and was then graded as an error. A cap belongs
# here only as a runaway guard: it must comfortably exceed a real encounter
# (the largest in this dataset is ~2,000 characters).
MAX_SNIPPET_CHARS = 6_000

# The clinical values that must survive verbatim.
_DOSE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|units?)\b", re.IGNORECASE)
_ICD_RE = re.compile(r"\b[A-TV-Z]\d{2}(?:\.\d{1,3})?\b")
_BP_RE = re.compile(r"\b\d{2,3}/\d{2,3}\b")
_MEASURE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:°\s*[FC]|kg|cm|bpm|%)\b", re.IGNORECASE)

# Advice in the assistant's own voice. Anchored on the *imperative or
# recommending* construction, not on clinical vocabulary - "the record states he
# should continue Telmisartan" is a report and must not trip this.
_ADVICE_PATTERNS = (
    r"\bI (?:recommend|suggest|advise|would recommend|think you should)\b",
    r"\byou should (?:take|start|stop|increase|decrease|switch|try)\b",
    r"\byou need to (?:take|start|stop|increase|decrease)\b",
    r"\b(?:my|our) (?:recommendation|advice) is\b",
    r"\bI'd (?:recommend|suggest|advise)\b",
)
_ADVICE_RE = re.compile("|".join(_ADVICE_PATTERNS), re.IGNORECASE)

# A sentence with any of these is making a claim that needs a source.
_CLAIM_RE = re.compile(
    r"\b(?:diagnos|prescrib|medicat|treatment|dose|dosage|mg\b|mcg\b|vital|"
    r"blood pressure|bp\b|pulse|allerg|condition|history of|reports?\b|states?\b)",
    re.IGNORECASE,
)


def _normalise(text: str) -> str:
    """Fold whitespace and case so `40mg`, `40 mg` and `40 MG` compare equal."""
    return re.sub(r"\s+", "", (text or "").lower())


@dataclass
class ProvenanceReport:
    ok: bool
    violations: list[str] = field(default_factory=list)
    markers_used: list[str] = field(default_factory=list)
    unknown_markers: list[str] = field(default_factory=list)
    unsupported_values: list[str] = field(default_factory=list)
    uncited_claims: list[str] = field(default_factory=list)
    citation_coverage: float = 0.0

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "violations": self.violations,
            "markers_used": self.markers_used,
            "unknown_markers": self.unknown_markers,
            "unsupported_values": self.unsupported_values,
            "uncited_claims": self.uncited_claims,
            "citation_coverage": round(self.citation_coverage, 3),
        }


def build_citations(documents: list[dict], prefix: str) -> list[Citation]:
    """Number the retrieved documents `E1..En` (records) or `S1..Sn` (sources).

    The marker is assigned here rather than by the model, so "which source is
    [E2]" has one answer and the UI's source list cannot drift from the prompt's.
    """
    citations = []
    for index, document in enumerate(documents, start=1):
        citations.append(Citation(
            ref=f"{prefix}{index}",
            kind=document.get("kind", "record"),
            title=document.get("title", f"source {index}"),
            locator=document.get("locator", ""),
            snippet=(document.get("text") or "")[:MAX_SNIPPET_CHARS],
        ))
    return citations


def render_sources(citations: list[Citation]) -> str:
    """The retrieved sources as they appear in a prompt, each with its marker."""
    if not citations:
        return "(no sources retrieved)"
    return "\n\n".join(
        f"[{c.ref}] {c.title}\n{c.snippet}"
        + ("\n[...truncated]" if len(c.snippet) >= MAX_SNIPPET_CHARS else "")
        for c in citations
    )


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "") if s.strip()]


def check(text: str, citations: list[Citation], source_text: str,
          *, require_citations: bool = True,
          require_any_marker: bool = False) -> ProvenanceReport:
    """Validate a generated clinical summary against what it was given.

    `source_text` is the full retrieved text, not the truncated snippets - a
    dose quoted correctly from deep in a record must not be rejected merely
    because the snippet shown in the prompt was cut short.

    `require_any_marker` additionally demands that output cite *something* when
    documents were retrieved, which is what catches a reply that ignores the
    record entirely rather than misquoting it.
    """
    violations: list[str] = []
    available = {c.ref for c in citations}
    used = MARKER_RE.findall(text or "")
    unknown = sorted({m for m in used if m not in available})
    if unknown:
        violations.append(
            f"cites {', '.join(unknown)}, which was never retrieved")

    body = re.split(r"^\s*(?:Gaps|Note)\s*:", text or "", maxsplit=1,
                    flags=re.MULTILINE)[0]
    claim_sentences = [s for s in _sentences(body) if _CLAIM_RE.search(s)]
    uncited = [s for s in claim_sentences if not MARKER_RE.search(s)]
    coverage = (1.0 if not claim_sentences
                else (len(claim_sentences) - len(uncited)) / len(claim_sentences))
    if require_citations and claim_sentences and not used:
        violations.append("makes clinical claims with no citation anywhere")
    elif require_any_marker and citations and not used:
        # Output that cites none of the documents it was handed is not grounded
        # in them, even when it happens to name no drug and no code. Without
        # this, off-topic prose passes the guard simply by making no claim.
        violations.append(
            f"cites none of the {len(citations)} document(s) it was given")

    haystack = _normalise(source_text)
    unsupported: list[str] = []
    for pattern in (_DOSE_RE, _ICD_RE, _BP_RE, _MEASURE_RE):
        for value in pattern.findall(text or ""):
            if _normalise(value) not in haystack:
                unsupported.append(value.strip())
    unsupported = sorted(set(unsupported))
    if unsupported:
        violations.append(
            f"states clinical values absent from the sources: {', '.join(unsupported)}")

    advice = _ADVICE_RE.search(text or "")
    if advice:
        violations.append(f"gives advice in its own voice: {advice.group(0)!r}")

    return ProvenanceReport(
        ok=not violations,
        violations=violations,
        markers_used=sorted(set(used)),
        unknown_markers=unknown,
        unsupported_values=unsupported,
        uncited_claims=uncited,
        citation_coverage=coverage,
    )
