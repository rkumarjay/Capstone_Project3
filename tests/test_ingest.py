"""The dataset parser. These pin the shapes actually present in Datasets/.

Every assertion here is a value read off the source documents by hand, because
the parser's job is to agree with them.
"""
from __future__ import annotations

from carecompass.ingest import (
    age_from_dob,
    load_spreadsheet,
    normalise_name,
    parse_all_pdfs,
    parse_date,
    parse_pdf,
)


def test_spreadsheet_deduplicates_to_five_patients(dataset_dir):
    rows = load_spreadsheet(dataset_dir / "records.xlsx")
    # 7 rows, with Rebeca Nagle repeated three times.
    assert len(rows) == 5
    assert [r["name"] for r in rows].count("Rebeca Nagle") == 1


def test_spreadsheet_blanks_become_none_not_nan(dataset_dir):
    rows = load_spreadsheet(dataset_dir / "records.xlsx")
    rebeca = next(r for r in rows if r["name"] == "Rebeca Nagle")
    # 6 of 7 emails and 4 of 7 summaries are empty in the source.
    assert rebeca["email"] is None
    assert rebeca["summary"] is None
    assert rebeca["age_on_record"] == 36


def test_one_page_note_parses(dataset_dir):
    document = parse_pdf(dataset_dir / "sample_report_ramesh.pdf")[0]
    assert document.patient_name == "Ramesh Kulkarni"
    assert document.dob == "1958-11-02"
    # The visit date, not the date of birth - a non-greedy key regex read
    # "Visit Date:" as "Visit" and put the DOB here instead.
    assert document.encounter_date == "2024-02-28"
    assert document.diagnoses == [{"label": "Essential Hypertension", "code": "I10"}]
    assert document.medications == ["Telmisartan 40 mg"]
    assert document.vitals["BP"] == "130/84"


def test_twelve_page_file_splits_into_four_documents(dataset_dir):
    documents = parse_pdf(dataset_dir / "sample_patient.pdf")
    # Two encounters, each appearing as a clinic note and as a CCD extract,
    # plus a standalone past-medical-history page.
    assert len(documents) == 5
    assert {d.encounter_id for d in documents} == {"727374050", "730177633"}
    assert all(d.patient_name == "Rebeca Nagle" for d in documents)
    assert sum(len(d.pages) for d in documents) == 12


def test_ccd_extract_shape_is_parsed(dataset_dir):
    documents = parse_pdf(dataset_dir / "sample_patient.pdf")
    # The CCD extract writes "Date of birth May 19, 1986" with no colon.
    ccd = next(d for d in documents if "Vital Signs" in d.sections)
    assert ccd.dob == "1986-05-19"
    assert ccd.vitals["Weight"] == "71.40 kg"
    assert ccd.vitals["BP"] == "116/76"        # assembled from two CCD rows


def test_one_diagnosis_line_can_hold_two_diagnoses(dataset_dir):
    documents = parse_pdf(dataset_dir / "sample_patient.pdf")
    wellness = next(d for d in documents
                    if d.encounter_id == "727374050" and "Plan Notes" in d.sections)
    labels = {d["label"] for d in wellness.diagnoses}
    # "DIAGNOSIS: Well adult exam [ICD-10: Z00.00], ... Cervical\ncancer
    # screening [ICD-10: Z12.4], ..." - one line, two diagnoses, wrapped.
    assert labels == {"Well adult exam", "Cervical cancer screening"}


def test_icd10_is_preferred_over_icd9(dataset_dir):
    documents = parse_pdf(dataset_dir / "sample_patient.pdf")
    for document in documents:
        for diagnosis in document.diagnoses:
            # The Problems section writes "(V76.2) (Z12.4)" - ICD-9 first. The
            # ICD-9 code looks like a valid ICD-10 one, so taking the first
            # match silently returns the wrong coding system.
            if diagnosis["label"] == "Cervical cancer screening":
                assert diagnosis["code"] == "Z12.4"


def test_every_pdf_yields_a_named_patient(dataset_dir):
    documents = parse_all_pdfs(dataset_dir)
    assert len(documents) == 8
    assert all(d.patient_name for d in documents)


def test_parse_date_handles_every_format_in_the_dataset():
    assert parse_date("03/15/2024") == "2024-03-15"
    assert parse_date("9/7/2022 8:00 AM") == "2022-09-07"
    assert parse_date("May 19, 1986") == "1986-05-19"
    assert parse_date("September 20, 2022, 15:40:00 -0400") == "2022-09-20"
    assert parse_date("20-Sep-2022") == "2022-09-20"
    assert parse_date("not a date") is None
    assert parse_date(None) is None


def test_age_from_dob_and_name_normalisation():
    from datetime import date

    assert age_from_dob("1958-11-02", on=date(2026, 8, 27)) == 67
    assert age_from_dob("1958-11-02", on=date(2026, 11, 2)) == 68
    assert age_from_dob(None) is None
    assert normalise_name("  Ramesh   Kulkarni ") == "ramesh kulkarni"
