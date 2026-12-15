"""The clinic database, and the constraints that make a slot a fact.

The booking tests are the important ones. Everything else in the project trusts
that `book_slot` either claims a row or raises - so that has to be true even
when two callers race for the same half-hour.
"""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from carecompass import database as db
from tests.conftest import CALENDAR_START


def test_seed_is_reproducible(tmp_path):
    first, second = tmp_path / "a.db", tmp_path / "b.db"
    a = db.seed_doctors_and_slots(first, start=CALENDAR_START)
    b = db.seed_doctors_and_slots(second, start=CALENDAR_START)
    assert a == b
    assert ([dict(s) for s in db.find_slots("Nephrology", on_or_after="2026-09-01",
                                            limit=5, db_path=first)]
            == [dict(s) for s in db.find_slots("Nephrology", on_or_after="2026-09-01",
                                               limit=5, db_path=second)])


def test_booking_claims_the_slot_and_writes_one_row(db_path, ramesh):
    slot = db.find_slots("Nephrology", on_or_after="2026-09-01",
                         limit=1, db_path=db_path)[0]
    appointment = db.book_slot(slot["slot_id"], ramesh["patient_id"],
                               reason="review", db_path=db_path)
    assert appointment["slot_date"] == slot["slot_date"]
    assert appointment["slot_time"] == slot["slot_time"]
    assert db.get_slot(slot["slot_id"], db_path)["status"] == "booked"
    assert len(db.list_appointments(ramesh["patient_id"], db_path=db_path)) == 1


def test_the_same_slot_cannot_be_booked_twice(db_path, ramesh):
    slot = db.find_slots("Cardiology", on_or_after="2026-09-01",
                         limit=1, db_path=db_path)[0]
    db.book_slot(slot["slot_id"], ramesh["patient_id"], db_path=db_path)
    with pytest.raises(db.SlotUnavailable):
        db.book_slot(slot["slot_id"], ramesh["patient_id"], db_path=db_path)


def test_booking_an_unknown_slot_raises(db_path, ramesh):
    with pytest.raises(db.SlotUnavailable):
        db.book_slot("SL-99999", ramesh["patient_id"], db_path=db_path)


def test_cancelling_returns_the_slot_to_the_pool(db_path, ramesh):
    slot = db.find_slots("Neurology", on_or_after="2026-09-01",
                         limit=1, db_path=db_path)[0]
    appointment = db.book_slot(slot["slot_id"], ramesh["patient_id"], db_path=db_path)
    assert db.cancel_appointment(appointment["appointment_id"], db_path)
    assert db.get_slot(slot["slot_id"], db_path)["status"] == "available"
    # Cancelling twice is a no-op, not an error.
    assert not db.cancel_appointment(appointment["appointment_id"], db_path)


def test_slots_already_past_today_are_not_offered(db_path):
    """A slot earlier today cannot be attended, so it must not be discoverable."""
    today = db.clock().date()  # pinned by conftest; "now" is 07:00 on this day
    with db.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO slots (slot_id, doctor_id, slot_date, slot_time, status)"
            " VALUES ('SL-PAST','DOC-01',?, '00:01','available')", (today.isoformat(),))
        conn.execute(
            "INSERT INTO slots (slot_id, doctor_id, slot_date, slot_time, status)"
            " VALUES ('SL-FUTURE','DOC-01',?, '09:00','available')",
            ((today + timedelta(days=1)).isoformat(),))
    offered = {s["slot_id"] for s in db.find_slots("Nephrology", limit=200,
                                                   db_path=db_path)}
    assert "SL-PAST" not in offered
    assert "SL-FUTURE" in offered


def test_find_patients_by_name_returns_every_candidate(db_path):
    # Ambiguity must be visible to the caller, not resolved by the lookup:
    # "ra" matches Rahul Negi, Ramesh Kulkarni and Anjali Mehra.
    assert len(db.find_patients_by_name("ra", db_path)) == 3
    assert db.find_patients_by_name("Ramesh", db_path)[0]["name"] == "Ramesh Kulkarni"
    assert db.find_patients_by_name("Nobody At All", db_path) == []
    # A single character would match nearly every patient; that is not a lookup.
    assert db.find_patients_by_name("a", db_path) == []


def test_upsert_never_erases_a_stored_value_with_a_blank(db_path, ramesh):
    db.upsert_patient({"patient_id": ramesh["patient_id"], "email": None,
                       "phone": ""}, db_path)
    stored = db.get_patient(ramesh["patient_id"], db_path)
    assert stored["phone"] == ramesh["phone"]
    assert stored["name"] == "Ramesh Kulkarni"


def test_memory_ignores_exact_duplicates(db_path, ramesh):
    before = len(db.list_memory(ramesh["patient_id"], db_path))
    db.add_memory(ramesh["patient_id"], "note", "prefers mornings", "test", db_path)
    db.add_memory(ramesh["patient_id"], "note", "prefers mornings", "test", db_path)
    assert len(db.list_memory(ramesh["patient_id"], db_path)) == before + 1


def test_tool_logs_aggregate_into_success_rates(db_path):
    db.log_tool_call("run1", "find_slots", True, latency_ms=5.0, db_path=db_path)
    db.log_tool_call("run1", "find_slots", False, latency_ms=7.0, db_path=db_path)
    rates = {r["tool"]: r for r in db.tool_success_rates(db_path)}
    assert rates["find_slots"]["calls"] == 2
    assert rates["find_slots"]["success_rate"] == 50.0
