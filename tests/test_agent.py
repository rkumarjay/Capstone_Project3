"""The agent end to end, and the guardrails that sit on the composed reply.

The stub-model tests are the ones that matter. A real model rarely misbehaves on
demand, so the only way to prove a guardrail fires is to hand the agent output
that must be rejected and check that it was.
"""
from __future__ import annotations

from carecompass import database as db
from carecompass.agent import CareCompassAgent
from carecompass.config import TOOLS
from tests.conftest import StubLLM

SCENARIO = ("My 70-year-old father has chronic kidney disease. I want to book a "
            "nephrologist for him. Also, can you summarize latest treatment methods?")


def test_the_graph_declares_every_tool_as_a_node(agent):
    graph = agent.plan_graph()
    assert set(TOOLS) <= set(graph["nodes"])
    assert graph["entry_point"] == "plan"
    # Every tool returns to the dispatcher; that loop is what makes it agentic.
    for tool in TOOLS:
        assert f"{tool} -> dispatch" in graph["edges"]
        assert f"dispatch -> {tool}" in graph["edges"]


def test_the_briefs_scenario_runs_end_to_end(agent):
    record = agent.handle(SCENARIO)
    assert record["success"]
    assert record["plan"]["tool_sequence"] == [
        "resolve_patient", "get_history", "find_slots", "book_appointment",
        "search_medical_info"]
    assert record["patient_name"] == "Ramesh Kulkarni"
    assert record["sub_goals_done"] == 5


def test_the_appointment_in_the_reply_is_the_row_in_the_database(agent):
    record = agent.handle("Book a nephrologist for my father.")
    appointment = record["appointments"][0]
    stored = db.list_appointments(record["patient_id"], db_path=agent.db_path)[0]
    assert appointment["appointment_id"] == stored["appointment_id"]
    for value in (stored["doctor_name"], stored["slot_date"], stored["slot_time"],
                  stored["appointment_id"]):
        assert str(value) in record["reply"]


def test_the_callers_claim_does_not_become_a_diagnosis(agent):
    record = agent.handle(SCENARIO)
    history = next(r for r in record["results"] if r["tool"] == "get_history")
    assert history["data"]["claim_check"]["corroborated"] is False
    assert "not in this patient's record" in record["reply"]


def test_a_failed_identification_skips_only_what_needs_a_patient(agent):
    record = agent.handle("Book a nephrologist for my brother and tell me about "
                          "chronic kidney disease.")
    assert record["patient_id"] is None
    assert record["sub_goals_skipped"] >= 1
    # The literature search needs no patient, so it must still have run.
    assert "search_medical_info" in record["tools_used"]


def test_session_memory_carries_the_patient_to_the_next_turn(agent):
    agent.handle("Summarise Rebeca Nagle's history.", user_id="U3")
    record = agent.handle("Book her a gynecology appointment.", user_id="U3")
    assert record["patient_name"] == "Rebeca Nagle"
    assert record["appointments"]
    assert record["success"]
    assert any("session memory" in e["detail"] for e in record["trace"])


def test_resetting_clears_the_carried_patient(agent):
    agent.handle("Summarise Rebeca Nagle's history.", user_id="U3")
    agent.reset()
    record = agent.handle("Book her a gynecology appointment.", user_id="U3")
    assert record["patient_id"] is None
    assert not record["appointments"]


def test_disabling_auto_book_stops_at_slot_discovery(db_path):
    agent = CareCompassAgent(None, db_path=db_path, write_logs=False,
                             use_embeddings=False, auto_book=False)
    record = agent.handle("Book a nephrologist for my father.")
    assert not record["appointments"]
    assert "find_slots" in record["tools_used"]
    assert any("confirmation required" in e["detail"] for e in record["trace"])


# ------------------------------------------------------- the reply guardrails

def test_a_reply_that_alters_the_appointment_time_is_discarded(db_path):
    """Rewording an appointment time is the same failure as inventing one."""
    agent = CareCompassAgent(
        StubLLM("Booked with Dr. Somebody Else on 2099-01-01 at 23:45."),
        db_path=db_path, write_logs=False, use_embeddings=False)
    record = agent.handle("Book a nephrologist for my father.")
    assert record["reply_source"].startswith("assembled")
    assert "2099-01-01" not in record["reply"]
    appointment = record["appointments"][0]
    assert appointment["slot_time"] in record["reply"]


def test_a_reply_citing_a_source_that_was_never_retrieved_is_discarded(db_path):
    agent = CareCompassAgent(
        StubLLM("Everything went fine [E9] and the literature agrees [S7]."),
        db_path=db_path, write_logs=False, use_embeddings=False)
    record = agent.handle("Summarise my father's medical history.")
    assert record["reply_source"].startswith("assembled")
    assert "[E9]" not in record["reply"]


def test_a_generated_summary_with_a_wrong_dose_is_rejected(db_path):
    agent = CareCompassAgent(
        StubLLM("Essential Hypertension (I10) is recorded [E1]. "
                "Telmisartan 500 mg is continued [E1]."),
        db_path=db_path, write_logs=False, use_embeddings=False)
    record = agent.handle("Summarise my father's medical history.")
    history = next(r for r in record["results"] if r["tool"] == "get_history")
    assert history["source"].startswith("deterministic")
    assert not history["data"]["provenance"]["ok"]
    assert "500 mg" not in record["reply"]
    # The fallback still carries the real dose.
    assert "Telmisartan 40 mg" in record["reply"]


def test_a_well_formed_generated_summary_is_kept(db_path):
    agent = CareCompassAgent(
        StubLLM("Essential Hypertension (I10) is recorded [E1]. "
                "Telmisartan 40 mg is continued [E1]."),
        db_path=db_path, write_logs=False, use_embeddings=False)
    record = agent.handle("Summarise my father's medical history.")
    history = next(r for r in record["results"] if r["tool"] == "get_history")
    assert history["source"] == "llm"


def test_a_planner_that_returns_nonsense_falls_back_to_the_rules(db_path):
    agent = CareCompassAgent(StubLLM("I would rather not answer in JSON."),
                             db_path=db_path, write_logs=False, use_embeddings=False)
    record = agent.handle("Summarise my father's medical history.")
    assert record["plan"]["tool_sequence"] == ["resolve_patient", "get_history"]


def test_every_reply_carries_the_disclaimer(agent):
    from carecompass.config import DISCLAIMER

    for request in (SCENARIO, "What is costochondritis?", "gibberish nonsense"):
        assert DISCLAIMER in agent.handle(request)["reply"]


def test_tool_calls_are_logged_for_the_success_rate(db_path):
    agent = CareCompassAgent(None, db_path=db_path, write_logs=True,
                             use_embeddings=False)
    agent.handle("Book a nephrologist for my father.")
    rates = {r["tool"]: r for r in db.tool_success_rates(db_path)}
    assert rates["book_appointment"]["calls"] == 1
    assert rates["book_appointment"]["success_rate"] == 100.0


def test_composition_cannot_reintroduce_a_dose_the_summary_rejected(db_path):
    """The hole this closes: the summary guard fired, then compose undid it.

    The stub misbehaves on every call, so the same bad dose reaches both the
    summary step and the composition step. Rejecting it once is not enough.
    """
    agent = CareCompassAgent(
        StubLLM("Telmisartan 500 mg is continued [E1]."),
        db_path=db_path, write_logs=False, use_embeddings=False)
    record = agent.handle("Summarise my father's medical history.")
    assert "500 mg" not in record["reply"]
    assert record["reply_source"].startswith("assembled")


def test_a_composed_reply_that_gives_advice_is_discarded(db_path):
    agent = CareCompassAgent(
        StubLLM("Your father has hypertension [E1]. You should start a low-salt "
                "diet and increase the dose."),
        db_path=db_path, write_logs=False, use_embeddings=False)
    record = agent.handle("Summarise my father's medical history.")
    assert record["reply_source"].startswith("assembled")
    assert "You should start" not in record["reply"]


def test_a_summary_that_cites_none_of_the_records_is_rejected(db_path):
    """Output that ignores the record entirely is not grounded in it."""
    agent = CareCompassAgent(
        StubLLM("Everything looks perfectly fine and no action is needed."),
        db_path=db_path, write_logs=False, use_embeddings=False)
    record = agent.handle("Summarise my father's medical history.")
    history = next(r for r in record["results"] if r["tool"] == "get_history")
    assert not history["data"]["provenance"]["ok"]
    assert "cites none" in " ".join(history["data"]["provenance"]["violations"])
    assert "Essential Hypertension (I10)" in record["reply"]


def test_a_model_outage_degrades_instead_of_losing_the_answer(db_path):
    """Found for real: the API credit ran out mid-evaluation and `get_history`
    failed outright, even though the deterministic summary was already built."""
    class BrokenLLM:
        def invoke(self, prompt, **_):
            raise RuntimeError("Your credit balance is too low")

    agent = CareCompassAgent(BrokenLLM(), db_path=db_path, write_logs=False,
                             use_embeddings=False)
    record = agent.handle("Summarise my father's medical history.")
    history = next(r for r in record["results"] if r["tool"] == "get_history")
    assert history["ok"], "a model outage must not fail the tool"
    assert history["source"] == "deterministic (model unavailable)"
    assert "Telmisartan 40 mg" in record["reply"]
    assert record["plan"]["source"] == "rule"       # the planner fell back too


def test_the_grader_is_never_shown_less_than_the_model_was():
    """Both QAEvalChain sections scored near zero because of this.

    The reference was truncated below what the retrieval tools return, so the
    grader marked answers wrong for quoting sources it could not see. The cap is
    a runaway guard; it has to clear the largest reference the tools produce.
    """
    from carecompass.evaluation import MAX_REFERENCE_CHARS
    from carecompass.tools import search_medical_info
    from carecompass.tools.base import ToolContext

    result = search_medical_info(ToolContext(llm=None), query="migraine")
    assert result.ok
    assert len(result.data["source_text"]) < MAX_REFERENCE_CHARS
