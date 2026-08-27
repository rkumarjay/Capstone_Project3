"""The tool layer: identity, history, records, booking, search.

The recurring theme is that a tool must refuse rather than guess. Opening the
wrong chart, booking with the wrong doctor, or stating a dose the record does
not carry are all failures no amount of fluent phrasing repairs.
"""
from __future__ import annotations

from carecompass import database as db
from carecompass.knowledge_base import PatientKnowledgeBase
from carecompass.tools import (
    book_appointment,
    find_slots,
    get_history,
    resolve_patient,
    search_medical_info,
    update_record,
)
from carecompass.tools.booking import confirmation_text, infer_specialty
from carecompass.tools.history import check_stated_context
from carecompass.tools.search import narrow_term, scrub_query


# ------------------------------------------------------------------ identity

def test_relationship_resolves_to_the_registered_patient(context):
    result = resolve_patient(context, reference="my father")
    assert result.ok
    assert result.data["patient_name"] == "Ramesh Kulkarni"
    assert context.patient_id == result.data["patient_id"]


def test_an_unregistered_relation_fails_without_opening_a_chart(context):
    result = resolve_patient(context, reference="my brother")
    assert not result.ok
    assert context.patient_id is None
    assert "brother" in result.data["needs"]


def test_an_ambiguous_name_is_reported_not_guessed(context):
    # "ra" matches three patients.
    result = resolve_patient(context, reference="ra")
    assert not result.ok
    assert len(result.data["candidates"]) == 3
    assert context.patient_id is None


def test_an_unknown_name_fails(context):
    assert not resolve_patient(context, reference="Nobody At All").ok


# ------------------------------------------------------------------- history

def test_history_refuses_before_a_patient_is_identified(context):
    result = get_history(context, use_embeddings=False)
    assert not result.ok
    assert "patient" in result.error


def test_history_summary_quotes_the_stored_values(context):
    resolve_patient(context, reference="my father")
    result = get_history(context, use_embeddings=False)
    assert result.ok
    text = result.data["text"]
    assert "Essential Hypertension (I10)" in text
    assert "Telmisartan 40 mg" in text
    assert "130/84" in text
    assert result.citations and result.citations[0]["ref"] == "E1"


def test_a_callers_claim_is_checked_against_the_record(context):
    encounters = db.list_encounters(
        db.find_patients_by_name("Ramesh", context.db_path)[0]["patient_id"],
        context.db_path)
    unsupported = check_stated_context("chronic kidney disease", encounters)
    assert unsupported["corroborated"] is False
    assert unsupported["recorded_conditions"] == ["Essential Hypertension"]
    supported = check_stated_context("hypertension", encounters)
    assert supported["corroborated"] is True
    assert check_stated_context(None, encounters) is None


def test_an_unverified_claim_is_surfaced_in_the_summary(context):
    context.stated_context = "chronic kidney disease"
    resolve_patient(context, reference="my father")
    result = get_history(context, use_embeddings=False)
    assert "not in this patient's record" in result.data["text"]


def test_retrieval_never_crosses_patients(db_path):
    knowledge_base = PatientKnowledgeBase.from_db(db_path, use_embeddings=False)
    ramesh = db.find_patients_by_name("Ramesh", db_path)[0]["patient_id"]
    # A query worded for a different patient entirely must still return only
    # this patient's documents.
    for document in knowledge_base.search("diabetes metformin Rebeca Nagle PCOS",
                                          ramesh, k=5):
        assert document.metadata["patient_id"] == ramesh


# ------------------------------------------------------------------- records

def test_structured_update_writes_an_audit_row(context):
    resolve_patient(context, reference="my father")
    result = update_record(context, field="phone", value="+91-90000-00000")
    assert result.ok
    assert db.get_patient(context.patient_id, context.db_path)["phone"] \
        == "+91-90000-00000"
    edits = db.list_record_edits(context.patient_id, context.db_path)
    assert edits[0]["field"] == "phone"
    assert edits[0]["old_value"] == "+91-98220-45322"


def test_unstructured_update_lands_in_long_term_memory(context):
    resolve_patient(context, reference="my father")
    assert update_record(context, field="allergy", value="penicillin").ok
    alerts = [m for m in db.list_memory(context.patient_id, context.db_path)
              if m["kind"] == "alert"]
    assert any(m["text"] == "penicillin" for m in alerts)


def test_update_rejects_an_unknown_field(context):
    resolve_patient(context, reference="my father")
    result = update_record(context, field="blood_type", value="O+")
    assert not result.ok and result.error == "unknown field"


# ------------------------------------------------------------------- booking

def test_specialty_is_inferred_from_the_condition():
    assert infer_specialty("book a nephrologist")[0] == "Nephrology"
    assert infer_specialty("something about his kidney")[0] == "Nephrology"
    assert infer_specialty("his diabetes review")[0] == "Endocrinology"
    assert infer_specialty("a general question")[0] is None


def test_an_unknown_doctor_is_refused_not_substituted(context):
    """Falling through here would book a different doctor than the one named."""
    resolve_patient(context, reference="my father")
    result = find_slots(context, specialty="Nephrology", doctor="Dr. Nowhere")
    assert not result.ok and result.error == "unknown doctor"
    assert not context.slot_candidates


def test_a_named_doctor_settles_the_specialty(context):
    resolve_patient(context, reference="my father")
    result = find_slots(context, doctor="Arjun Rao")
    assert result.ok
    assert result.data["specialty"] == "Nephrology"
    assert all(s["doctor_name"] == "Dr. Arjun Rao" for s in result.data["slots"])


def test_booking_quotes_the_row_the_database_wrote(context):
    resolve_patient(context, reference="my father")
    find_slots(context, specialty="Nephrology")
    offered = context.slot_candidates[0]
    result = book_appointment(context, reason="review")
    assert result.ok
    appointment = result.data["appointment"]
    assert appointment["slot_date"] == offered["slot_date"]
    assert appointment["slot_time"] == offered["slot_time"]
    assert confirmation_text(appointment) == result.data["text"]
    # The four values no downstream text may alter.
    assert set(result.data["must_preserve"]) == {
        appointment["appointment_id"], appointment["doctor_name"],
        appointment["slot_date"], appointment["slot_time"]}


def test_booking_refuses_without_a_slot_search(context):
    resolve_patient(context, reference="my father")
    result = book_appointment(context)
    assert not result.ok and result.error == "no candidates"


def test_booking_a_taken_slot_offers_alternatives(context):
    resolve_patient(context, reference="my father")
    find_slots(context, specialty="Nephrology")
    slot_id = context.slot_candidates[0]["slot_id"]
    assert book_appointment(context, slot_id=slot_id).ok
    second = book_appointment(context, slot_id=slot_id)
    assert not second.ok and second.error == "slot unavailable"
    assert second.data["alternatives"]


# -------------------------------------------------------------------- search

def test_patient_detail_is_stripped_before_leaving_the_clinic():
    assert "father" not in scrub_query("my father's chronic kidney disease")
    assert "70-year-old" not in scrub_query("70-year-old with chronic kidney disease")
    assert scrub_query("chronic kidney disease") == "chronic kidney disease"
    assert "P003" not in scrub_query("P003 chronic kidney disease")


def test_an_over_specified_topic_is_narrowed():
    # This exact phrasing came from the LLM planner and returned zero hits.
    assert narrow_term("chronic kidney disease latest treatment options") \
        == "chronic kidney disease"
    assert narrow_term("type 2 diabetes") == "type 2 diabetes"


def test_search_falls_back_to_the_bundled_snapshot(context, monkeypatch):
    """With no network and no cache, search still answers - from the snapshot."""
    import carecompass.medline as medline

    monkeypatch.setattr(medline, "_cache_read", lambda *a, **k: None)
    monkeypatch.setattr(medline, "_get_xml",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("no network")))
    result = search_medical_info(context, query="chronic kidney disease")
    assert result.ok
    assert result.data["origin"] == "fixture"
    assert result.citations


def test_search_with_no_topic_fails_cleanly(context):
    assert not search_medical_info(context, query="").ok
