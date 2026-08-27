"""`find_slots` and `book_appointment` - the appointment capability.

This is where the project's governing rule bites hardest. **The appointment slot
is a fact the model is not allowed to decide.** Slot times come from the `slots`
table; the booking is a conditional UPDATE that either claims a row or fails;
and the confirmation the caller reads is built from the appointment row that was
written, not from anything generated.

A model asked to restate an appointment time will eventually shift it by half an
hour, and a patient who arrives at the wrong time has been failed completely -
regardless of how well the sentence read. So `book_appointment` composes the
confirmation itself. There is no LLM in this path at all, by design.
"""
from __future__ import annotations

import re

from .. import database as db
from ..config import CONDITION_SPECIALTY, SPECIALTIES
from ..schemas import ToolResult
from .base import ToolContext, tool


def infer_specialty(*texts: str) -> tuple[str | None, str]:
    """Pick the specialty a request implies, and say why.

    Deterministic and inspectable: an explicit specialty always wins, then a
    condition keyword, and if neither appears the caller is asked rather than
    being routed to a default that happens to be wrong.
    """
    blob = " ".join(t for t in texts if t).lower()
    for specialty in SPECIALTIES:
        if specialty.lower() in blob:
            return specialty, f"named explicitly ({specialty})"
    # "nephrologist" -> Nephrology, "cardiologist" -> Cardiology
    for specialty in SPECIALTIES:
        stem = specialty.lower().rstrip("y")
        if re.search(rf"\b{re.escape(stem)}(?:ist|ologist)?\b", blob):
            return specialty, f"named as a specialist ({specialty})"
    for keyword, specialty in CONDITION_SPECIALTY.items():
        if keyword in blob:
            return specialty, f"inferred from '{keyword}' -> {specialty}"
    return None, "no specialty named or implied"


@tool("find_slots")
def find_slots(context: ToolContext, specialty: str = "", on_or_after: str = "",
               doctor: str = "", limit: int = 5, **_) -> ToolResult:
    # The doctor is resolved first: naming one settles the specialty, so
    # "book me in with Dr. Arjun Rao" needs no specialty in the request.
    doctor_id, doctor_specialty = None, None
    if doctor.strip():
        matches = [d for d in db.list_doctors(db_path=context.db_path)
                   if doctor.strip().lower() in d["name"].lower()]
        if len(matches) == 1:
            doctor_id = matches[0]["doctor_id"]
        elif len(matches) > 1:
            listed = ", ".join(d["name"] for d in matches)
            return ToolResult(tool="find_slots", ok=False,
                              summary=f"Several doctors match '{doctor}'.",
                              error="ambiguous doctor",
                              data={"needs": f"Which one: {listed}?"})
        else:
            # Falling through here would search by specialty alone and book a
            # different doctor than the one the caller named - a silent
            # substitution, and exactly the class of error this project exists
            # to prevent.
            available = ", ".join(sorted({d["name"] for d in
                                          db.list_doctors(db_path=context.db_path)}))
            return ToolResult(tool="find_slots", ok=False,
                              summary=f"No doctor on file matches '{doctor}'.",
                              error="unknown doctor",
                              data={"needs": f"Doctors available: {available}."})
        if doctor_id:
            doctor_specialty = matches[0]["specialty"]

    if specialty.strip() and specialty.strip().title() in SPECIALTIES:
        chosen, why = specialty.strip().title(), "given in the request"
    elif doctor_specialty:
        chosen, why = doctor_specialty, f"from the named doctor ({doctor_specialty})"
    else:
        chosen, why = infer_specialty(specialty, context.request,
                                      context.stated_context or "")
    if not chosen:
        return ToolResult(
            tool="find_slots", ok=False,
            summary="No specialty was named or implied.",
            error="no specialty",
            data={"needs": f"Which specialty should I look at? Available: "
                           f"{', '.join(SPECIALTIES)}."})

    slots = db.find_slots(chosen, doctor_id=doctor_id,
                          on_or_after=on_or_after.strip() or None,
                          limit=limit, db_path=context.db_path)
    if not slots:
        return ToolResult(
            tool="find_slots", ok=False,
            summary=f"No {chosen} slots are available"
                    f"{' on or after ' + on_or_after if on_or_after.strip() else ''}.",
            error="no availability",
            data={"specialty": chosen,
                  "needs": "Try a later date, or a different specialty."})

    context.slot_candidates = slots
    listed = "; ".join(
        f"{s['slot_id']} {s['doctor_name']} on {s['slot_date']} at {s['slot_time']}"
        for s in slots[:3])
    return ToolResult(
        tool="find_slots", ok=True,
        summary=f"{len(slots)} {chosen} slot(s) available; earliest "
                f"{slots[0]['slot_date']} {slots[0]['slot_time']} with {slots[0]['doctor_name']}.",
        data={"specialty": chosen, "specialty_reason": why, "slots": slots,
              "text": f"Available {chosen} slots: {listed}."},
    )


def confirmation_text(appointment: dict) -> str:
    """The confirmation, built from the stored appointment row.

    Every field here is read back from the database after the write. This string
    is the one the caller sees; nothing downstream is permitted to reword the
    doctor, date, time or reference - see `agent.py`, which re-checks that these
    four survive into the final reply.
    """
    return (
        f"Appointment {appointment['appointment_id']} confirmed: "
        f"{appointment['patient_name']} with {appointment['doctor_name']} "
        f"({appointment['specialty']}, {appointment['clinic']}) on "
        f"{appointment['slot_date']} at {appointment['slot_time']}."
    )


@tool("book_appointment")
def book_appointment(context: ToolContext, slot_id: str = "", reason: str = "",
                     **_) -> ToolResult:
    if not context.patient_id:
        return ToolResult(tool="book_appointment", ok=False,
                          summary="No patient has been identified yet.",
                          error="patient not resolved",
                          data={"needs": "Tell me who the appointment is for."})

    chosen_id = slot_id.strip()
    if not chosen_id:
        if not context.slot_candidates:
            return ToolResult(
                tool="book_appointment", ok=False,
                summary="No slots have been looked up yet.",
                error="no candidates",
                data={"needs": "Search for availability before booking."})
        chosen_id = context.slot_candidates[0]["slot_id"]

    slot = db.get_slot(chosen_id, context.db_path)
    if slot is None:
        return ToolResult(tool="book_appointment", ok=False,
                          summary=f"No such slot: {chosen_id}.",
                          error="unknown slot")

    try:
        appointment = db.book_slot(chosen_id, context.patient_id,
                                   reason=reason or context.request[:200],
                                   booked_by=f"user:{context.user_id}",
                                   db_path=context.db_path)
    except db.SlotUnavailable as exc:
        # The slot went between being offered and being taken. Offer the next
        # one rather than reporting a bare failure.
        alternatives = db.find_slots(slot["specialty"], limit=3, db_path=context.db_path)
        return ToolResult(
            tool="book_appointment", ok=False,
            summary=str(exc), error="slot unavailable",
            data={"needs": "That slot has gone. Next available: " + (
                "; ".join(f"{a['slot_date']} {a['slot_time']} with {a['doctor_name']}"
                          for a in alternatives) or "nothing in the current window."),
                  "alternatives": alternatives})

    context.booked.append(appointment)
    return ToolResult(
        tool="book_appointment", ok=True,
        summary=confirmation_text(appointment),
        data={"appointment": appointment, "text": confirmation_text(appointment),
              # The four values the final reply must carry through unchanged.
              "must_preserve": [appointment["appointment_id"], appointment["doctor_name"],
                                appointment["slot_date"], appointment["slot_time"]]},
    )
