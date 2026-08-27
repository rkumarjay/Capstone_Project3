"""`get_history` - retrieve and summarise a patient's past care.

The RAG half of the brief's Part 1. Encounters are retrieved from FAISS scoped
to one patient, numbered `[E1]..[En]`, and summarised. Two things make this
different from a normal RAG summariser:

* **The deterministic summary is built first, every time.** It is what runs with
  no API key, and it is also the fallback when the generated summary fails the
  provenance check. Because it is assembled from the stored fields rather than
  rewritten, it cannot be wrong about a dose.

* **What the caller claimed is checked against what the record says.** The
  brief's own scenario opens with "my 70-year-old father has chronic kidney
  disease" - an assertion about a patient, made by a relative, which the record
  may not support. Treating that as established fact is how a chart acquires a
  diagnosis nobody made. It is reported as an unverified claim, with the
  conditions the record actually carries.
"""
from __future__ import annotations

import re

from .. import database as db
from ..config import DISCLAIMER
from ..ingest import age_from_dob
import logging

from ..llm import invoke_text
from ..prompts import HISTORY_SUMMARY_TEMPLATE, NO_LLM_NOTE
from ..provenance import build_citations, check, render_sources
from ..schemas import ToolResult
from .base import ToolContext, tool

log = logging.getLogger(__name__)

_STOP = {"has", "have", "with", "the", "a", "an", "of", "and", "is", "was", "his",
         "her", "their", "my", "year", "years", "old", "chronic", "acute", "severe"}


def _claim_tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", (text or "").lower())
            if len(w) > 3 and w not in _STOP}


def check_stated_context(stated: str | None, encounters: list[dict]) -> dict | None:
    """Compare the caller's claim about the patient with the recorded diagnoses.

    Returns None when nothing was claimed. Otherwise reports whether the claim
    is corroborated by the record, and by which encounter.
    """
    if not stated or not stated.strip():
        return None
    claim = _claim_tokens(stated)
    if not claim:
        return None
    recorded = []
    for encounter in encounters:
        for diagnosis in encounter.get("diagnoses") or []:
            recorded.append((diagnosis["label"], encounter["encounter_id"]))
    for label, encounter_id in recorded:
        if claim & _claim_tokens(label):
            return {"stated": stated, "corroborated": True,
                    "matched": label, "encounter_id": encounter_id}
    return {"stated": stated, "corroborated": False, "matched": None,
            "recorded_conditions": sorted({label for label, _ in recorded})}


def deterministic_summary(patient: dict, encounters: list[dict],
                          memory_text: str, claim: dict | None,
                          total_encounters: int | None = None) -> str:
    """The summary assembled straight from stored fields, with no model involved.

    Every clinical value here is copied out of a database column, so this text
    is correct by construction. It is deliberately the fallback rather than a
    stub: what runs with no credential must be usable.
    """
    if not encounters:
        return (f"No clinical encounters are on file for {patient['name']} "
                f"({patient['patient_id']}). "
                f"{'Intake summary: ' + patient['summary'] if patient.get('summary') else ''}").strip()

    lines: list[str] = []
    age_now = age_from_dob(patient.get("dob"))
    identity = f"{patient['name']} ({patient['patient_id']})"
    if age_now is not None:
        identity += f", {age_now} today, born {patient['dob']}"
    elif patient.get("age_on_record") is not None:
        identity += f", {patient['age_on_record']} at intake"
    total = len(encounters) if total_encounters is None else total_encounters
    # Retrieval is capped, so "N encounters on file" was wrong whenever the cap
    # bit - it reported the retrieved count as the whole chart.
    scope = (f"{len(encounters)} encounter(s) on file."
             if len(encounters) >= total
             else f"{total} encounter(s) on file; the {len(encounters)} most "
                  f"relevant are summarised below.")
    lines.append(f"{identity}. {scope}")

    for index, encounter in enumerate(encounters, start=1):
        marker = f"[E{index}]"
        diagnoses = "; ".join(
            f"{d['label']}{f' ({d['code']})' if d.get('code') else ''}"
            for d in encounter.get("diagnoses") or []) or "no coded diagnosis"
        parts = [f"{encounter.get('encounter_date') or 'undated'}: {diagnoses} {marker}"]
        if encounter.get("medications"):
            parts.append(f"Medications recorded: {'; '.join(encounter['medications'])} {marker}")
        if encounter.get("vitals"):
            vitals = ", ".join(f"{k} {v}" for k, v in encounter["vitals"].items())
            parts.append(f"Vitals: {vitals} {marker}")
        lines.append(" ".join(parts))

    if claim and not claim["corroborated"]:
        recorded = ", ".join(claim.get("recorded_conditions") or []) or "none"
        lines.append(
            f"Unverified caller claim: \"{claim['stated']}\" does not appear in this "
            f"record. Conditions actually recorded: {recorded}.")
    elif claim and claim["corroborated"]:
        lines.append(f"Caller's statement \"{claim['stated']}\" matches the recorded "
                     f"diagnosis {claim['matched']}.")

    gaps = []
    if not any(e.get("medications") for e in encounters):
        gaps.append("no medications recorded")
    if not any((e.get("vitals") or {}) for e in encounters):
        gaps.append("no vitals recorded")
    if not patient.get("dob"):
        gaps.append("no date of birth on file")
    lines.append(f"Gaps: {'; '.join(gaps) if gaps else 'none identified in the stored fields'}.")
    # Conditions and medications are already stated per encounter above; repeating
    # them from memory pads the summary without adding anything. Only the kinds
    # the encounters cannot supply are worth carrying.
    extra = "\n".join(l for l in (memory_text or "").splitlines()
                      if l.startswith(("- preference", "- alert", "- note")))
    if extra:
        lines.append(f"Long-term memory:\n{extra}")
    return "\n".join(lines)


@tool("get_history")
def get_history(context: ToolContext, focus: str = "", use_embeddings: bool = True,
                **_) -> ToolResult:
    if not context.patient_id:
        return ToolResult(tool="get_history", ok=False,
                          summary="No patient has been identified yet.",
                          error="patient not resolved",
                          data={"needs": "Tell me which patient this is about."})

    patient = db.get_patient(context.patient_id, context.db_path)
    if patient is None:
        return ToolResult(tool="get_history", ok=False,
                          summary=f"No patient record for {context.patient_id}.",
                          error="patient missing")

    knowledge_base = context.knowledge_base(use_embeddings=use_embeddings)
    query = focus.strip() or f"{patient['name']} diagnoses medications history"
    all_encounters = db.list_encounters(context.patient_id, context.db_path)
    documents = knowledge_base.search(query, context.patient_id,
                                      k=max(6, len(all_encounters)))

    # Order the retrieved encounters the way the record reads: newest first.
    encounter_ids = [d.metadata["encounter_id"] for d in documents
                     if d.metadata.get("encounter_id")]
    encounters = [e for e in all_encounters if e["encounter_id"] in encounter_ids]

    citations = build_citations([
        {"kind": "encounter", "title": e["encounter_id"] + " - "
         + (e.get("encounter_date") or "undated") + " ("
         + (e.get("source_file") or "record") + ")",
         "locator": e["encounter_id"],
         "text": next((d.page_content for d in documents
                       if d.metadata.get("encounter_id") == e["encounter_id"]), "")}
        for e in encounters
    ], "E")
    source_text = "\n\n".join(d.page_content for d in documents)

    claim = check_stated_context(context.stated_context, encounters)
    memory_text = context.memory().as_context(context.patient_id)
    fallback = deterministic_summary(patient, encounters, memory_text, claim,
                                     total_encounters=len(all_encounters))

    summary_text, source, report = fallback, "deterministic", None
    if context.llm is not None and encounters:
        age_now = age_from_dob(patient.get("dob"))
        prompt = HISTORY_SUMMARY_TEMPLATE.format(
            patient_name=patient["name"],
            patient_id=patient["patient_id"],
            age_line=(f"{age_now} years old (born {patient['dob']})" if age_now is not None
                      else f"{patient.get('age_on_record') or 'age unknown'} at intake"),
            memory=memory_text,
            records=render_sources(citations),
            focus_line=(f"Focus the summary on: {focus}" if focus.strip()
                        else "Cover the record as a whole."),
        )
        try:
            generated = invoke_text(context.llm, prompt)
        except Exception as exc:                    # rate limit, outage, no credit
            # The deterministic summary is already built. Losing the whole tool
            # because the model was unreachable would cost the caller an answer
            # we can produce without it - found when the API credit ran out
            # mid-evaluation and this tool failed instead of degrading.
            log.warning("Summary generation failed (%s); using the stored record.", exc)
            generated, report = None, None
            source = "deterministic (model unavailable)"
        if generated is not None:
            report = check(generated, citations, source_text, require_any_marker=True)
            if report.ok:
                summary_text, source = generated, "llm"
            else:
                # Rejected rather than repaired: a summary that invented a dose
                # does not become trustworthy by having the dose corrected.
                summary_text = fallback
                source = "deterministic (generated summary rejected)"

    if claim and not claim["corroborated"]:
        note = (f"Note: the request states \"{claim['stated']}\", which is not in this "
                f"patient's record.")
        if note not in summary_text:
            summary_text = f"{summary_text}\n{note}"

    return ToolResult(
        tool="get_history", ok=True,
        summary=f"Summarised {len(encounters)} encounter(s) for {patient['name']}.",
        data={
            "patient_id": patient["patient_id"],
            "patient_name": patient["name"],
            "text": summary_text,
            "encounter_ids": [e["encounter_id"] for e in encounters],
            "retrieved": len(documents),
            "encounters_on_file": len(all_encounters),
            "semantic": knowledge_base.semantic_enabled,
            "claim_check": claim,
            "provenance": report.as_dict() if report else None,
            # Carried so the composed reply can be checked against the same
            # sources the summary was checked against.
            "source_text": source_text,
            "note": None if context.llm is not None else NO_LLM_NOTE,
            "disclaimer": DISCLAIMER,
        },
        citations=[c.as_dict() for c in citations],
        source=source,
    )
