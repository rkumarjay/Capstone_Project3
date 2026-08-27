"""Planning and goal decomposition, plus the structural repairs.

`validate_plan` is where a plan is made safe rather than merely plausible, so
each repair gets a test that feeds it the broken plan it exists to fix.
"""
from __future__ import annotations

from carecompass.evaluation import PLANNING_CASES, evaluate_planning
from carecompass.planner import (
    extract_doctor,
    extract_patient_reference,
    extract_stated_context,
    rule_plan,
    validate_plan,
)
from carecompass.schemas import Plan, SubGoal


def test_the_briefs_scenario_decomposes_into_its_own_workflow():
    plan = validate_plan(rule_plan(
        "My 70-year-old father has chronic kidney disease. I want to book a "
        "nephrologist for him. Also, can you summarize latest treatment methods?"))
    assert plan.tool_sequence == ["resolve_patient", "get_history", "find_slots",
                                  "book_appointment", "search_medical_info"]
    assert plan.patient_reference == "my father"
    # The caller's claim is captured as a claim, not adopted as a diagnosis.
    assert plan.stated_context == "chronic kidney disease"


def test_rule_planner_scores_full_marks_on_the_eval_set():
    frame, summary = evaluate_planning(None)
    assert summary["exact_sequence_accuracy"] == 1.0, \
        frame[~frame.exact_match][["request", "expected", "actual"]].to_string()
    assert len(PLANNING_CASES) >= 18


def test_relation_is_found_across_intervening_words():
    # "My 70-year-old father" - the brief's own phrasing.
    assert extract_patient_reference("My 70-year-old father has CKD") == "my father"
    assert extract_patient_reference("book my wife an appointment") == "my wife"
    assert extract_patient_reference("Show the record for Anjali Mehra") == "Anjali Mehra"
    assert extract_patient_reference("What is costochondritis?") is None


def test_a_doctors_name_is_not_read_as_the_patients():
    text = "Book an appointment with Dr. Arjun Rao for my father."
    assert extract_doctor(text) == "Arjun Rao"
    assert extract_patient_reference(text) == "my father"


def test_stated_context_is_the_callers_claim():
    assert extract_stated_context("my father has chronic kidney disease") \
        == "chronic kidney disease"
    assert extract_stated_context("book an appointment") is None


def test_appointment_as_a_noun_is_not_a_booking_request():
    # "prefers morning appointments" is a preference to record, not a booking.
    plan = validate_plan(rule_plan(
        "Record a note that my father prefers morning appointments."))
    assert plan.tool_sequence == ["resolve_patient", "update_record"]
    # "treatments are available" is a literature question, not a slot search.
    plan = validate_plan(rule_plan(
        "What treatments are available for essential hypertension?"))
    assert plan.tool_sequence == ["search_medical_info"]


def test_validate_drops_a_hallucinated_tool_name():
    plan = validate_plan(Plan(sub_goals=[
        SubGoal(1, "look it up", "search_medical_info", {"query": "migraine"}),
        SubGoal(2, "email the patient", "send_email", {}),
    ]))
    assert plan.tool_sequence == ["search_medical_info"]


def test_validate_prepends_identification_for_patient_scoped_goals():
    plan = validate_plan(Plan(sub_goals=[
        SubGoal(1, "summarise history", "get_history", {}),
    ], patient_reference="my father"))
    assert plan.tool_sequence == ["resolve_patient", "get_history"]
    assert plan.sub_goals[0].args["reference"] == "my father"


def test_validate_moves_identification_to_the_front():
    plan = validate_plan(Plan(sub_goals=[
        SubGoal(1, "find slots", "find_slots", {}),
        SubGoal(2, "identify", "resolve_patient", {"reference": "my father"}),
        SubGoal(3, "book", "book_appointment", {}),
    ]))
    assert plan.tool_sequence[0] == "resolve_patient"


def test_validate_inserts_a_slot_search_before_a_booking():
    plan = validate_plan(Plan(sub_goals=[
        SubGoal(1, "identify", "resolve_patient", {"reference": "my father"}),
        SubGoal(2, "book", "book_appointment", {}),
    ]))
    assert plan.tool_sequence.index("find_slots") < \
        plan.tool_sequence.index("book_appointment")


def test_validate_restores_history_retrieval_before_a_booking():
    """The LLM planner dropped this step on the brief's own sample request."""
    plan = validate_plan(Plan(sub_goals=[
        SubGoal(1, "identify", "resolve_patient", {"reference": "my father"}),
        SubGoal(2, "find slots", "find_slots", {}),
        SubGoal(3, "book", "book_appointment", {}),
    ]))
    assert plan.tool_sequence == ["resolve_patient", "get_history", "find_slots",
                                  "book_appointment"]


def test_a_record_update_does_not_trigger_a_history_retrieval():
    plan = validate_plan(rule_plan("Add that David Thompson is allergic to penicillin."))
    assert plan.tool_sequence == ["resolve_patient", "update_record"]
    assert plan.sub_goals[1].args["value"] == "penicillin"


def test_plan_is_capped():
    from carecompass.config import MAX_SUB_GOALS

    plan = validate_plan(Plan(sub_goals=[
        SubGoal(i, "x", "search_medical_info", {}) for i in range(1, 20)]))
    assert len(plan.sub_goals) == MAX_SUB_GOALS
