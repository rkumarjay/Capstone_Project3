"""The provenance guard - the check that makes the safety posture enforceable.

Each test feeds it output that is wrong in exactly one way. A guard that only
ever accepts is indistinguishable from no guard, so the negative cases are the
substance here and the positive one is the control.
"""
from __future__ import annotations

from carecompass.evaluation import run_provenance_control
from carecompass.provenance import build_citations, check, render_sources
from carecompass.schemas import Citation

SOURCE = ("Encounter E1 for Ramesh Kulkarni on 2024-02-28. Diagnoses: Essential "
          "Hypertension (I10). Medications: Telmisartan 40 mg. Vitals: BP 130/84, "
          "Pulse 76, Temp 98.4°F.")
CITATIONS = [Citation(ref="E1", kind="encounter", title="Ramesh - 2024-02-28",
                      locator="E1", snippet=SOURCE)]


def test_a_correctly_cited_summary_is_accepted():
    report = check(
        "Essential Hypertension (I10) is recorded [E1]. Telmisartan 40 mg is "
        "continued [E1]. Blood pressure was 130/84 [E1].", CITATIONS, SOURCE)
    assert report.ok and report.violations == []
    assert report.citation_coverage == 1.0


def test_an_altered_dose_is_rejected():
    """The failure fluent prose hides best, and the one that matters most."""
    report = check("Telmisartan 80 mg is continued [E1].", CITATIONS, SOURCE)
    assert not report.ok
    assert "80 mg" in report.unsupported_values


def test_an_invented_icd_code_is_rejected():
    report = check("He has chronic kidney disease (N18.3) [E1].", CITATIONS, SOURCE)
    assert not report.ok and "N18.3" in report.unsupported_values


def test_an_altered_vital_sign_is_rejected():
    report = check("Blood pressure was 160/100 [E1].", CITATIONS, SOURCE)
    assert not report.ok and "160/100" in report.unsupported_values


def test_a_fabricated_citation_is_rejected():
    report = check("Hypertension is recorded [E4].", CITATIONS, SOURCE)
    assert not report.ok and report.unknown_markers == ["E4"]


def test_an_uncited_clinical_claim_is_rejected():
    report = check("The patient has a diagnosis of Essential Hypertension.",
                   CITATIONS, SOURCE)
    assert not report.ok
    assert report.citation_coverage == 0.0


def test_advice_in_its_own_voice_is_rejected():
    report = check("Hypertension is recorded [E1]. You should increase the dose [E1].",
                   CITATIONS, SOURCE)
    assert not report.ok
    assert any("advice" in v for v in report.violations)


def test_reporting_what_a_record_advises_is_not_advice():
    """The guard must fire on the construction, not on clinical vocabulary."""
    report = check(
        "The plan states he should continue Telmisartan 40 mg [E1] and records a "
        "recommendation of lifestyle modification [E1].", CITATIONS, SOURCE)
    assert report.ok, report.violations


def test_spacing_and_case_do_not_change_a_value():
    assert check("Telmisartan 40mg is continued [E1].", CITATIONS, SOURCE).ok
    assert check("Telmisartan 40 MG is continued [E1].", CITATIONS, SOURCE).ok


def test_the_gaps_line_is_exempt_from_citation_coverage():
    # "Gaps:" states what is *absent*, so it has no source to cite.
    report = check("Hypertension is recorded [E1].\nGaps: no allergies recorded.",
                   CITATIONS, SOURCE)
    assert report.ok


def test_markers_are_assigned_by_us_not_by_the_model():
    citations = build_citations(
        [{"kind": "encounter", "title": "a", "text": "x"},
         {"kind": "encounter", "title": "b", "text": "y"}], "E")
    assert [c.ref for c in citations] == ["E1", "E2"]
    assert "[E1] a" in render_sources(citations)


def test_the_offline_negative_control_holds():
    frame, summary = run_provenance_control()
    assert summary["accuracy"] == 1.0, frame.to_string()
    # Meaningless unless it actually rejects things.
    assert (~frame["should_pass"]).sum() >= 5


def test_the_summariser_is_shown_the_whole_encounter():
    """It was shown 400 characters - a fragment - and asked to summarise a chart.

    It then reported the record as truncated, which was true and was graded as
    an error. The prompt must carry the encounter, not a preview of it.
    """
    from carecompass import database as db
    from carecompass.knowledge_base import PatientKnowledgeBase
    from carecompass.provenance import MAX_SNIPPET_CHARS

    knowledge_base = PatientKnowledgeBase.from_db(use_embeddings=False)
    for patient in db.list_patients():
        for document in knowledge_base.for_patient(patient["patient_id"]):
            body = document.page_content
            citations = build_citations(
                [{"kind": "encounter", "title": "t", "text": body}], "E")
            # The whole document survives into the prompt.
            assert citations[0].snippet == body[:MAX_SNIPPET_CHARS]
            assert len(body) < MAX_SNIPPET_CHARS, (
                f"an encounter exceeds the snippet guard: {len(body)} chars")
            assert body in render_sources(citations)
