"""`update_record` - adding or updating patient history.

The brief asks for attendants to "add or update structured/unstructured patient
history", so both shapes are supported:

* **structured** - a contact field on the patient row (phone, email, address).
  The old value is read first and written to `record_edits`, so an update is
  reversible and attributable.
* **unstructured** - an allergy, medication, condition or free note, appended to
  long-term patient memory with its author and timestamp.

Nothing here overwrites a *clinical* field on an ingested encounter. A parsed
document is the record as the clinician wrote it; corrections are additive and
carry their own provenance, which is how a chart stays auditable.
"""
from __future__ import annotations

from .. import database as db
from ..schemas import ToolResult
from .base import ToolContext, tool

# field -> where it goes. `alert` covers allergies, which is the one category
# where being missed matters most, so it is stored as an alert rather than a note.
STRUCTURED_FIELDS = {"phone", "email", "address"}
MEMORY_FIELDS = {
    "allergy": "alert",
    "medication": "medication",
    "condition": "condition",
    "preference": "preference",
    "note": "note",
    "alert": "alert",
}


@tool("update_record")
def update_record(context: ToolContext, field: str = "", value: str = "",
                  note: str = "", **_) -> ToolResult:
    if not context.patient_id:
        return ToolResult(tool="update_record", ok=False,
                          summary="No patient has been identified yet.",
                          error="patient not resolved",
                          data={"needs": "Tell me which patient's record to update."})

    field = (field or "").strip().lower()
    value = (value or "").strip()
    if not value:
        return ToolResult(tool="update_record", ok=False,
                          summary="Nothing to record - no value was given.",
                          error="empty value",
                          data={"needs": "What should I add to the record?"})
    if field not in STRUCTURED_FIELDS and field not in MEMORY_FIELDS:
        allowed = ", ".join(sorted(STRUCTURED_FIELDS | set(MEMORY_FIELDS)))
        return ToolResult(tool="update_record", ok=False,
                          summary=f"'{field}' is not a field I can update.",
                          error="unknown field",
                          data={"needs": f"Use one of: {allowed}."})

    patient = db.get_patient(context.patient_id, context.db_path)
    author = f"user:{context.user_id}"

    if field in STRUCTURED_FIELDS:
        old = patient.get(field)
        db.upsert_patient({"patient_id": context.patient_id, field: value},
                          context.db_path)
        db.log_record_edit({"patient_id": context.patient_id, "field": field,
                            "old_value": old, "new_value": value,
                            "author": author, "note": note}, context.db_path)
        return ToolResult(
            tool="update_record", ok=True,
            summary=f"{patient['name']}: {field} updated to {value}.",
            data={"patient_id": context.patient_id, "field": field,
                  "old_value": old, "new_value": value, "kind": "structured",
                  "text": (f"Updated {field} for {patient['name']} "
                           f"from {old or '(blank)'} to {value}.")},
        )

    kind = MEMORY_FIELDS[field]
    context.memory().remember(context.patient_id, kind, value, source=author)
    db.log_record_edit({"patient_id": context.patient_id, "field": kind,
                        "old_value": None, "new_value": value,
                        "author": author, "note": note}, context.db_path)
    return ToolResult(
        tool="update_record", ok=True,
        summary=f"{patient['name']}: {kind} recorded - {value}.",
        data={"patient_id": context.patient_id, "field": kind, "new_value": value,
              "kind": "unstructured",
              "text": f"Added to {patient['name']}'s history ({kind}): {value}."},
    )
