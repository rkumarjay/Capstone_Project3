"""Loading the supplied dataset into the clinic database, and seeding the parts
the brief does not supply.

Two things happen here, and they are kept visibly separate because only one of
them is real data:

* **ingested** - `records.xlsx` and the four PDFs. Patients and encounters carry
  `origin='ingested'` and name their source file.
* **synthetic** - the doctor roster, the appointment calendar, and the
  caller->patient relationships that let "my father" resolve to a record. The
  brief supplies no schedule and no family structure, so these are generated.
  Nothing here invents a *clinical* fact.
"""
from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

from . import database as db
from .config import DATASETS_DIR
from .ingest import (
    ClinicalDocument,
    age_from_dob,
    load_spreadsheet,
    normalise_name,
    parse_all_pdfs,
)

log = logging.getLogger(__name__)

# Synthetic. The brief's sample scenario is spoken by a relative ("my father"),
# which needs a caller identity the dataset does not provide. Ramesh Kulkarni is
# the oldest patient on file and the one with a cardiovascular history, so he is
# the father in the worked example.
RELATIONSHIPS = [
    ("U1", "Priya Kulkarni", "father",  "Ramesh Kulkarni"),
    ("U2", "David Thompson", "self",    "David Thompson"),
    ("U3", "Rebeca Nagle",   "self",    "Rebeca Nagle"),
    ("U4", "Rohit Mehra",    "wife",    "Anjali Mehra"),
    ("U5", "Rahul Negi",     "self",    "Rahul Negi"),
]


def _patient_id(index: int) -> str:
    return f"P{index:03d}"


def _encounter_id(document: ClinicalDocument, index: int) -> str:
    """A stable id. The PDFs' own encounter ids are reused where they exist.

    `sample_patient.pdf` holds four documents across two encounter ids, so the
    id alone is not unique - the source file and page range disambiguate.
    """
    stem = Path(document.source_file).stem
    if document.encounter_id:
        return f"E-{document.encounter_id}-p{document.pages[0]}"
    return f"E-{stem}-{index:02d}"


def ingest_dataset(db_path: Path | None = None,
                   datasets_dir: Path | None = None) -> dict:
    """Load records.xlsx + the PDFs into `patients` and `encounters`."""
    datasets_dir = Path(datasets_dir or DATASETS_DIR)
    db.init_db(db_path)

    by_name: dict[str, str] = {}
    next_index = 1

    # --- 1. the spreadsheet, deduplicated, is the patient roster
    for row in load_spreadsheet(datasets_dir / "records.xlsx"):
        patient_id = _patient_id(next_index)
        next_index += 1
        by_name[normalise_name(row["name"])] = patient_id
        db.upsert_patient({**row, "patient_id": patient_id,
                           "sources": ["records.xlsx"]}, db_path)

    # --- 2. the PDFs supply encounters, and fill in DOB / MRN on the patient
    documents = parse_all_pdfs(datasets_dir)
    unmatched: list[str] = []
    for index, document in enumerate(documents, start=1):
        key = normalise_name(document.patient_name)
        if not key:
            unmatched.append(f"{document.source_file} p{document.pages}")
            continue
        if key not in by_name:
            # A patient who appears only in a PDF still gets a record, rather
            # than having their encounters silently dropped.
            by_name[key] = _patient_id(next_index)
            next_index += 1
            db.upsert_patient({"patient_id": by_name[key],
                               "name": document.patient_name,
                               "sources": [document.source_file]}, db_path)
        patient_id = by_name[key]

        stored = db.get_patient(patient_id, db_path) or {}
        sources = sorted(set(stored.get("sources") or []) | {document.source_file})
        db.upsert_patient({
            "patient_id": patient_id,
            "name": stored.get("name") or document.patient_name,
            "dob": document.dob,
            "gender": document.gender,
            "phone": document.phone,
            "address": document.address,
            "mrn": document.mrn,
            "sources": sources,
        }, db_path)

        db.upsert_encounter({
            "encounter_id": _encounter_id(document, index),
            "patient_id": patient_id,
            "encounter_date": document.encounter_date,
            "source_file": document.source_file,
            "pages": document.pages,
            "location": document.location,
            "provider": document.provider,
            "chief_complaint": document.chief_complaint,
            "subjective": document.subjective,
            "objective": document.objective,
            "assessment": document.assessment,
            "plan": document.plan,
            "diagnoses": document.diagnoses,
            "medications": document.medications,
            "vitals": document.vitals,
            "raw_text": document.raw_text,
            "origin": "ingested",
        }, db_path)

    if unmatched:
        log.warning("%d document(s) had no patient name: %s", len(unmatched), unmatched)

    patients = db.list_patients(db_path)
    encounters = db.list_encounters(db_path=db_path)
    return {"patients": len(patients), "encounters": len(encounters),
            "documents": len(documents), "unmatched": unmatched}


def seed_relationships(db_path: Path | None = None) -> dict:
    """Wire the synthetic caller identities to real patient records."""
    patients = {normalise_name(p["name"]): p["patient_id"]
                for p in db.list_patients(db_path)}
    written, skipped = 0, []
    for user_id, user_name, relation, patient_name in RELATIONSHIPS:
        patient_id = patients.get(normalise_name(patient_name))
        if not patient_id:
            skipped.append(f"{user_id}:{relation} -> {patient_name}")
            continue
        db.set_relationship(user_id, user_name, relation, patient_id, db_path)
        written += 1
    return {"relationships": written, "skipped": skipped}


def seed_patient_memory(db_path: Path | None = None) -> dict:
    """Seed long-term patient memory from what the records already state.

    These are derived, not invented: each entry names the encounter or the
    spreadsheet summary it came from, so the Memory view can be audited against
    the source the same way a generated summary can.
    """
    written = 0
    for patient in db.list_patients(db_path):
        if patient.get("summary"):
            db.add_memory(patient["patient_id"], "intake_summary",
                          patient["summary"], "records.xlsx", db_path)
            written += 1
        for encounter in db.list_encounters(patient["patient_id"], db_path):
            for diagnosis in encounter["diagnoses"]:
                code = f" ({diagnosis['code']})" if diagnosis.get("code") else ""
                db.add_memory(
                    patient["patient_id"], "condition",
                    f"{diagnosis['label']}{code}, recorded {encounter['encounter_date']}",
                    encounter["encounter_id"], db_path)
                written += 1
            for medication in encounter["medications"]:
                db.add_memory(patient["patient_id"], "medication", medication,
                              encounter["encounter_id"], db_path)
                written += 1
    return {"memories": written}


def build_all(db_path: Path | None = None, *, start: date | None = None,
              datasets_dir: Path | None = None) -> dict:
    """Full build: ingest the dataset, seed the clinic, wire the callers."""
    result = ingest_dataset(db_path, datasets_dir)
    result.update(db.seed_doctors_and_slots(db_path, start=start))
    result.update(seed_relationships(db_path))
    result.update(seed_patient_memory(db_path))
    return result


def dataset_report(db_path: Path | None = None) -> list[dict]:
    """One row per patient, for the Data view and for `scripts/seed_db.py`."""
    rows = []
    for patient in db.list_patients(db_path):
        encounters = db.list_encounters(patient["patient_id"], db_path)
        diagnoses = sorted({d["label"] for e in encounters for d in e["diagnoses"]})
        current_age = age_from_dob(patient.get("dob"))
        rows.append({
            "patient_id": patient["patient_id"],
            "name": patient["name"],
            "dob": patient.get("dob"),
            "age_on_record": patient.get("age_on_record"),
            "age_now": current_age,
            "encounters": len(encounters),
            "diagnoses": ", ".join(diagnoses) or "-",
            "sources": ", ".join(patient.get("sources") or []),
        })
    return rows
