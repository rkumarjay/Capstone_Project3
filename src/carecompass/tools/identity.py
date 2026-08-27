"""`resolve_patient` - turning "my father" into a patient record.

This is a tool rather than a line in the planner prompt, and that was a
deliberate choice (it was one of the two questions BRIEF.md left open). Reading
the wrong chart is the most damaging error this system can make, so which record
gets opened is a database lookup against a stored relationship, not something a
model decides while it is also deciding six other things.

The consequence that matters: when a reference is ambiguous - two patients whose
names both match, or a relation the caller has never registered - the tool fails
and says who the candidates are. It does not pick.
"""
from __future__ import annotations

import re

from .. import database as db
from ..schemas import ToolResult
from .base import ToolContext, tool

# Spoken relations mapped to the ones stored in the relationships table.
RELATION_ALIASES = {
    "father": "father", "dad": "father", "papa": "father", "daddy": "father",
    "mother": "mother", "mom": "mother", "mum": "mother", "mummy": "mother",
    "wife": "wife", "husband": "husband", "spouse": "wife",
    "son": "son", "daughter": "daughter",
    "brother": "brother", "sister": "sister",
    "self": "self", "me": "self", "myself": "self", "i": "self", "my own": "self",
}

_STRIP_RE = re.compile(r"^\s*(?:for\s+|my\s+|the\s+|our\s+)+", re.IGNORECASE)


def detect_relation(reference: str) -> str | None:
    """The relation named in a reference, or None if it names a person instead."""
    lowered = (reference or "").lower()
    for alias, relation in sorted(RELATION_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            return relation
    return None


@tool("resolve_patient")
def resolve_patient(context: ToolContext, reference: str = "", **_) -> ToolResult:
    reference = (reference or "").strip()
    if not reference:
        return ToolResult(
            tool="resolve_patient", ok=False,
            summary="No person was named in the request.",
            error="empty reference",
            data={"needs": "Which patient is this about?"},
        )

    relation = detect_relation(reference)
    if relation:
        match = db.get_relationship(context.user_id, relation, context.db_path)
        if match:
            context.patient_id = match["patient_id"]
            context.patient_name = match["patient_name"]
            return ToolResult(
                tool="resolve_patient", ok=True,
                summary=f"{reference} -> {match['patient_name']} ({match['patient_id']})",
                data={"patient_id": match["patient_id"],
                      "patient_name": match["patient_name"],
                      "matched_on": f"relationship:{relation}",
                      "user_id": context.user_id,
                      "text": (f"Identified the patient as {match['patient_name']} "
                               f"({match['patient_id']}), recorded as your {relation}.")},
            )
        known = [r["relation"] for r in db.list_relationships(context.user_id, context.db_path)]
        return ToolResult(
            tool="resolve_patient", ok=False,
            summary=f"No patient is registered as your {relation}.",
            error=f"no relationship '{relation}' for {context.user_id}",
            data={"needs": f"Who is your {relation}? Give their name and I will look them up.",
                  "known_relations": known},
        )

    # Not a relation, so treat it as a name.
    name = _STRIP_RE.sub("", reference).strip(" ?.,'\"")
    candidates = db.find_patients_by_name(name, context.db_path)
    if len(candidates) == 1:
        patient = candidates[0]
        context.patient_id = patient["patient_id"]
        context.patient_name = patient["name"]
        return ToolResult(
            tool="resolve_patient", ok=True,
            summary=f"{reference} -> {patient['name']} ({patient['patient_id']})",
            data={"patient_id": patient["patient_id"], "patient_name": patient["name"],
                  "matched_on": "name",
                  "text": (f"Identified the patient as {patient['name']} "
                           f"({patient['patient_id']}).")},
        )
    if len(candidates) > 1:
        # Ambiguity is reported, never resolved by guessing.
        listed = ", ".join(f"{p['name']} ({p['patient_id']})" for p in candidates)
        return ToolResult(
            tool="resolve_patient", ok=False,
            summary=f"{len(candidates)} patients match '{name}'.",
            error="ambiguous name",
            data={"needs": f"Which one do you mean: {listed}?",
                  "candidates": [{"patient_id": p["patient_id"], "name": p["name"]}
                                 for p in candidates]},
        )
    return ToolResult(
        tool="resolve_patient", ok=False,
        summary=f"No patient on file matches '{name}'.",
        error="no match",
        data={"needs": f"I have no record for '{name}'. Check the spelling, "
                       "or give the patient id."},
    )
