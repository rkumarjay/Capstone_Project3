"""Part 1, step 2 - the tools the planner may call.

One module per capability in the brief:

    identity.py   resolve_patient        "my father" -> a patient record
    history.py    get_history            retrieve + summarise past care
    records.py    update_record          add/update structured & unstructured history
    booking.py    find_slots, book_appointment
    search.py     search_medical_info    MedlinePlus + PubMed

Every tool returns a `ToolResult` and never raises into the graph: a failed tool
is a sub-goal the assistant reports honestly, not a crashed request.
"""
from __future__ import annotations

from .booking import book_appointment, find_slots
from .history import get_history
from .identity import resolve_patient
from .records import update_record
from .search import search_medical_info
from .base import ToolContext

# The planner names a tool; this is what turns that name into something callable.
REGISTRY = {
    "resolve_patient": resolve_patient,
    "get_history": get_history,
    "update_record": update_record,
    "find_slots": find_slots,
    "book_appointment": book_appointment,
    "search_medical_info": search_medical_info,
}

__all__ = ["REGISTRY", "ToolContext", "resolve_patient", "get_history",
           "update_record", "find_slots", "book_appointment", "search_medical_info"]
