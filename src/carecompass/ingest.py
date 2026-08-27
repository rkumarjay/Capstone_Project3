"""Reading the supplied dataset into structured records.

The dataset arrives in two forms and the PDFs in three different shapes, so this
module is deliberately tolerant rather than clever:

* `records.xlsx` - 7 rows, 4 distinct patients. Rebeca Nagle appears three
  times identically, 4 of 7 summaries and 6 of 7 emails are blank. Deduplicated
  on a normalised identity key, with the most complete row winning.

* The three one-page notes (`sample_report_*.pdf`) share a clean
  `Key: value` header followed by Subjective / Objective / Assessment / Plan.

* `sample_patient.pdf` is 12 pages holding *four* documents across *two*
  encounters, in two further shapes: a clinic note (`Patient #:`, headings
  without colons) and a CCD extract (`Patient Rebeca Nagle`, `Date of birth`,
  and a table-of-contents layout with Problems / Medications / Results /
  Vital Signs sections).

One regex would not survive that. Instead: pages are grouped into documents by
encounter id, each document is split on any *known section heading*, and the
header is read as loose key/value pairs accepting either `Key: value` or
`Key value`. Anything unrecognised is kept in `raw_text` rather than dropped -
the retrieval layer can still find it even when the parser cannot label it.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

log = logging.getLogger(__name__)

# --------------------------------------------------------------------- dates

_DATE_FORMATS = (
    "%m/%d/%Y", "%m/%d/%y", "%d/%m/%Y",
    "%B %d, %Y", "%b %d, %Y",
    "%d-%b-%Y", "%d-%B-%Y",
    "%Y-%m-%d",
)


def parse_date(text: str | None) -> str | None:
    """Best-effort date -> ISO `YYYY-MM-DD`. Returns None rather than guessing.

    The dataset uses `03/15/2024`, `9/7/2022 8:00 AM`, `May 19, 1986`,
    `September 20, 2022, 15:40:00 -0400` and `20-Sep-2022` - all in one file.
    """
    if not text:
        return None
    cleaned = str(text).strip()
    # Drop a trailing time / timezone so the date formats can match.
    cleaned = re.sub(r"\s+\d{1,2}:\d{2}(:\d{2})?\s*([AaPp]\.?[Mm]\.?)?", " ", cleaned)
    # Anchored on the preceding space: unanchored, this strips "-2022" out of
    # "20-Sep-2022" and the date stops parsing entirely.
    cleaned = re.sub(r"\s[-+]\d{4}\b", "", cleaned)
    cleaned = cleaned.strip().strip(",").strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            continue
    match = re.search(r"\b(\d{1,2}/\d{1,2}/\d{2,4})\b", cleaned)
    if match:
        return parse_date(match.group(1))
    return None


def age_from_dob(dob_iso: str | None, on: date | None = None) -> int | None:
    """Age in whole years, or None. Used to flag ages that have gone stale."""
    if not dob_iso:
        return None
    try:
        dob = date.fromisoformat(dob_iso)
    except ValueError:
        return None
    on = on or date.today()
    return on.year - dob.year - ((on.month, on.day) < (dob.month, dob.day))


def normalise_name(name: str | None) -> str:
    """Identity key for joining a spreadsheet row to a PDF."""
    return re.sub(r"[^a-z]+", " ", (name or "").lower()).strip()


def normalise_phone(phone: str | None) -> str:
    digits = re.sub(r"\D+", "", str(phone or ""))
    return digits[-10:] if len(digits) >= 10 else digits


# ------------------------------------------------------------------ xlsx

SPREADSHEET_COLUMNS = ("Phone_number", "Email", "Name", "Age", "Gender", "Address", "Summary")


def _blank(value) -> bool:
    import math

    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return not str(value).strip()


def load_spreadsheet(path: Path) -> list[dict]:
    """Read `records.xlsx`, deduplicate patients, and normalise blanks to None.

    Duplicates are collapsed on `(normalised name, normalised phone)`. Where two
    rows disagree the more complete value wins, so a blank in one row cannot
    erase a value present in another - which is the failure mode a naive
    `drop_duplicates()` would have here.
    """
    import pandas as pd

    frame = pd.read_excel(path)
    missing = [c for c in SPREADSHEET_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing expected columns: {missing}")

    merged: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []
    for _, row in frame.iterrows():
        name = None if _blank(row["Name"]) else str(row["Name"]).strip()
        if not name:
            continue                       # a row with no name is not a patient
        key = (normalise_name(name), normalise_phone(row["Phone_number"]))
        record = {
            "name": name,
            "phone": None if _blank(row["Phone_number"]) else str(row["Phone_number"]).strip(),
            "email": None if _blank(row["Email"]) else str(row["Email"]).strip(),
            "age_on_record": None if _blank(row["Age"]) else int(row["Age"]),
            "gender": None if _blank(row["Gender"]) else str(row["Gender"]).strip(),
            "address": None if _blank(row["Address"]) else str(row["Address"]).strip(),
            "summary": None if _blank(row["Summary"]) else str(row["Summary"]).strip(),
        }
        if key not in merged:
            merged[key] = record
            order.append(key)
            continue
        existing = merged[key]
        for field_name, value in record.items():
            # Fill blanks, and prefer the longer of two competing free-text values.
            if existing.get(field_name) in (None, "") and value not in (None, ""):
                existing[field_name] = value
            elif (field_name == "summary" and value and existing.get(field_name)
                  and len(str(value)) > len(str(existing[field_name]))):
                existing[field_name] = value

    rows = [merged[k] for k in order]
    log.info("records.xlsx: %d rows -> %d distinct patients", len(frame), len(rows))
    return rows


# ------------------------------------------------------------------- pdf

# Every section heading seen across the three shapes. Matching is done on a
# whole line so that the word "Medications" inside a sentence is not a heading.
SECTION_HEADINGS = (
    "Subjective Notes", "Objective Notes", "Assessment Notes", "Plan Notes",
    "Reason for Visit", "Review of Systems", "Physical Exam", "Assessments",
    "Problems", "General Status", "Allergies and Adverse Reactions",
    "Medications", "Immunizations", "Procedures", "Past Medical History",
    "Family History", "Social History", "Interventions", "Plan of Treatment",
    "Results", "Vital Signs", "Encounters", "Encounter", "Table of Contents",
)
_HEADING_RE = re.compile(
    r"^\s*(" + "|".join(re.escape(h) for h in SECTION_HEADINGS) + r")\s*:?\s*$",
    re.IGNORECASE,
)

# Header fields, in both `Key: value` and `Key value` forms.
_HEADER_KEYS = {
    "patient": "name", "patient name": "name",
    "dob": "dob", "date of birth": "dob",
    "gender": "gender", "sex": "gender",
    "phone": "phone", "tel": "phone",
    "address": "address",
    "visit date": "encounter_date", "encounter date": "encounter_date",
    "location": "location",
    "patient #": "mrn", "patient ids": "mrn", "patient mrn": "mrn",
    "performer": "provider", "author": "provider",
    "encounter id": "encounter_id",
    "chiefcomplaint": "chief_complaint", "chief complaint": "chief_complaint",
}
# Keys are matched longest-first: a non-greedy regex reads "Visit Date: 03/15/2024"
# as key "Visit", which silently turned every visit date into a date of birth.
_HEADER_KEYS_BY_LENGTH = sorted(_HEADER_KEYS, key=len, reverse=True)
_COLON_LINE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z #/]{0,30}?)\s*:\s*(\S.*)$")

_ENCOUNTER_ID_RE = re.compile(r"Encounter\s*Id[:\s]+(\d{6,})", re.IGNORECASE)


@dataclass
class ClinicalDocument:
    """One parsed clinical document: an encounter as recorded in one note."""

    source_file: str
    pages: list[int]
    patient_name: str | None = None
    dob: str | None = None
    gender: str | None = None
    phone: str | None = None
    address: str | None = None
    mrn: str | None = None
    location: str | None = None
    provider: str | None = None
    encounter_id: str | None = None
    encounter_date: str | None = None
    chief_complaint: str | None = None
    sections: dict[str, str] = field(default_factory=dict)
    diagnoses: list[dict] = field(default_factory=list)
    medications: list[str] = field(default_factory=list)
    vitals: dict[str, str] = field(default_factory=dict)
    raw_text: str = ""

    @property
    def subjective(self) -> str:
        return self.sections.get("Subjective Notes", "")

    @property
    def objective(self) -> str:
        return self.sections.get("Objective Notes", "")

    @property
    def assessment(self) -> str:
        return "\n".join(
            self.sections[k] for k in ("Assessment Notes", "Assessments", "Problems")
            if self.sections.get(k)
        )

    @property
    def plan(self) -> str:
        return "\n".join(
            self.sections[k] for k in ("Plan Notes", "Plan of Treatment")
            if self.sections.get(k)
        )


def _clean(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_sections(text: str) -> tuple[str, dict[str, str]]:
    """Split a document into (header block, {heading: body}).

    Everything before the first recognised heading is the header. Repeated
    headings are concatenated, which is what the CCD extract needs - it emits
    `Past Medical History` four times with a different sub-block under each.
    """
    header_lines: list[str] = []
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            # Canonical casing, so "DIAGNOSIS"-style variance does not fork a key.
            current = next(h for h in SECTION_HEADINGS
                           if h.lower() == match.group(1).strip().lower())
            sections.setdefault(current, [])
            continue
        (sections[current] if current else header_lines).append(line)
    return (
        "\n".join(header_lines).strip(),
        {k: _clean("\n".join(v)) for k, v in sections.items() if _clean("\n".join(v))},
    )


def _parse_header(block: str) -> dict:
    """Read the loose key/value header. Unknown keys are ignored, not guessed."""
    found: dict[str, str] = {}
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    for line in lines:
        key = value = None
        match = _COLON_LINE_RE.match(line)
        if match and match.group(1).strip().lower() in _HEADER_KEYS:
            key, value = match.group(1).strip().lower(), match.group(2).strip()
        else:
            # No colon: the CCD extract writes "Date of birth May 19, 1986".
            lowered = line.lower()
            for candidate in _HEADER_KEYS_BY_LENGTH:
                if lowered.startswith(candidate + " "):
                    key, value = candidate, line[len(candidate):].strip()
                    break
        if key and value and _HEADER_KEYS[key] not in found:
            found[_HEADER_KEYS[key]] = value

    # The clinic-note shape puts the patient name on the bare first line and the
    # encounter date on the second, with no keys at all.
    if "name" not in found and lines:
        first = lines[0]
        if re.fullmatch(r"[A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+){1,3}", first):
            found["name"] = first
    if "encounter_date" not in found:
        for line in lines[:4]:
            if parse_date(line):
                found["encounter_date"] = line
                break
    return found


# `Diagnosis: Upper Respiratory Infection (J06.9)`
# `DIAGNOSIS: Costochondritis [ICD-10: M94.0], [ICD-9: 733.6], [SNOMED: 64109004]`
# `Costochondritis (733.6) (M94.0)`  <- the Problems-section shape
_ICD_RE = re.compile(r"\b([A-TV-Z]\d{2}(?:\.\d{1,3})?)\b")
_DIAG_LINE_RE = re.compile(r"^\s*(?:DIAGNOSIS|Diagnosis)\s*:\s*(.+)$", re.MULTILINE)
_CODE_RUN_RE = re.compile(r"(?:\s*\[[^\]]*\]\s*,?)+")
_ICD10_IN_RUN_RE = re.compile(r"ICD-10:\s*([A-TV-Z]\d{2}(?:\.\d{1,3})?)", re.IGNORECASE)


def _last_icd(text: str) -> str | None:
    """The *last* ICD-looking code on a line.

    The Problems section writes `Costochondritis (733.6) (M94.0)` - ICD-9 first,
    ICD-10 second - so taking the first match returns the wrong coding system
    whenever the ICD-9 code happens to look like an ICD-10 one (`(V76.2) (Z12.4)`).
    """
    matches = _ICD_RE.findall(text)
    return matches[-1] if matches else None


def _split_coded_labels(line: str) -> list[tuple[str, str | None]]:
    """Split a DIAGNOSIS line that carries several coded diagnoses in a row.

    `DIAGNOSIS: Well adult exam [ICD-10: Z00.00], [ICD-9: V70.0], [SNOMED: ...]
    Cervical cancer screening [ICD-10: Z12.4], ...` is two diagnoses, not one -
    each label is the text preceding its own run of bracketed codes.
    """
    parts: list[tuple[str, str | None]] = []
    position = 0
    for run in _CODE_RUN_RE.finditer(line):
        label = line[position:run.start()]
        code = _ICD10_IN_RUN_RE.search(run.group(0))
        parts.append((label, code.group(1) if code else None))
        position = run.end()
    if not parts:
        return [(line, _last_icd(line))]
    # Labels precede their own code run, so anything trailing the last run is
    # formatting noise rather than a further diagnosis.
    return parts


def _extract_diagnoses(document: ClinicalDocument) -> list[dict]:
    """Pull labelled diagnoses out of the assessment sections.

    Only the ICD-10 pattern is trusted for the code; ICD-9 and SNOMED numbers
    are left in the label rather than being mistaken for one.
    """
    out: list[dict] = []
    seen: set[str] = set()

    def add(label: str, code: str | None) -> None:
        label = re.sub(r"\[[^\]]*\]", "", label)
        label = re.sub(r"\((?:[A-TV-Z]?\d[\d.]*)\)", "", label)
        label = re.sub(r"\s+", " ", label).strip(" .,;:-")
        if not label or len(label) > 120:
            return
        key = label.lower()
        if key in seen:
            return
        seen.add(key)
        out.append({"label": label, "code": code})

    # A coded diagnosis routinely wraps mid-label in the PDF text layer
    # ("... [SNOMED: 268565007] Cervical\ncancer screening [ICD-10: Z12.4]"), so
    # the assessment is flattened before the DIAGNOSIS lines are read off it.
    flattened = re.sub(r"\s*\n\s*", " ", document.assessment)
    for line in _DIAG_LINE_RE.findall(flattened):
        for label, code in _split_coded_labels(line):
            add(label, code)

    # The Problems / Assessments sections list one condition per line.
    for key in ("Problems", "Assessments"):
        for line in document.sections.get(key, "").splitlines():
            line = line.strip(" :")
            if not line or _HEADING_RE.match(line):
                continue
            add(line, _last_icd(line))
    return out


_DOSE_RE = re.compile(
    r"\b(\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?)*)\s*"
    r"(mg|mcg|g|ml|iu|units?)\b(?:\s*-\s*(?:MG|MCG)\b)?",
    re.IGNORECASE,
)
_MED_STOPWORDS = {
    "to", "of", "and", "or", "the", "a", "an", "increase", "increased", "dosage",
    "dose", "take", "continue", "with", "for", "per", "started", "start", "on",
    "recommend", "recommended", "prescribe", "prescribed", "orally", "oral",
    "daily", "tablet", "capsule", "po", "was", "is", "at", "by", "in", "up",
    # unit and sig words, which sit between a drug name and a second dose on the
    # same line ("Magnesium 300 MG Oral Capsule 400MG po qAM")
    "mg", "mcg", "ml", "iu", "units", "unit", "refills", "ordered", "status",
    "quantity", "end", "bid", "od", "tid", "qam", "qd", "qhs", "prn", "times",
}


def _drug_before(text: str) -> str | None:
    """Walk backwards from a dose for the drug name that owns it.

    Short tokens are kept as qualifiers rather than treated as the name, so
    "Vitamin B-2 100 MG" does not reduce to "Vitamin".
    """
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9\-]*", text)
    collected: list[str] = []
    for token in reversed(tokens):
        if token.lower() in _MED_STOPWORDS:
            continue
        collected.insert(0, token)
        if len(token) >= 4:
            break
    else:
        return None
    return " ".join(w.title() if w.islower() else w for w in collected) or None


def _extract_medications(document: ClinicalDocument) -> list[str]:
    """Drug + dose pairs, from the plan text and any Medications block.

    Anchored on the *dose*, then walking backwards for the drug name, because
    the dataset writes them every way round: `Telmisartan 40mg OD`,
    `Increase metformin dosage to 1000mg BID`, `Claritin 10 MG Oral Capsule`.
    """
    sources = [document.plan, document.sections.get("Medications", "")]
    sources += re.findall(r"MEDICATIONS?\s*:\s*(.+)", document.raw_text)
    found: list[str] = []
    seen: set[str] = set()
    for text in sources:
        for line in (text or "").splitlines():
            for match in _DOSE_RE.finditer(line):
                dose = f"{match.group(1)} {match.group(2).lower()}"
                drug = _drug_before(line[: match.start()])
                if not drug:
                    continue
                entry = f"{drug} {dose}"
                if entry.lower() not in seen:
                    seen.add(entry.lower())
                    found.append(entry)
    return found


_VITAL_PATTERNS = {
    "BP": r"\bBP\s*:?\s*(\d{2,3}/\d{2,3})",
    "Pulse": r"\bPulse\s*:?\s*(\d{2,3})",
    "Temp": r"\bTemp(?:erature)?\s*:?\s*(\d{2,3}(?:\.\d+)?\s*°?\s*[FfCc]?)",
    "Weight": r"\bWeight\s+(\d{2,3}(?:\.\d+)?\s*kg)",
    "Height": r"\bHeight\s+(\d{2,3}(?:\.\d+)?\s*cm)",
    "BMI": r"\bBMI\s+(\d{2}(?:\.\d+)?)",
    "O2 Sat": r"\bO2 SAT\s+(\d{2,3}\s*%)",
}


def _extract_vitals(document: ClinicalDocument) -> dict[str, str]:
    text = "\n".join([document.objective, document.sections.get("Vital Signs", "")])
    vitals = {}
    for name, pattern in _VITAL_PATTERNS.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            vitals[name] = match.group(1).strip()
    # The CCD extract splits blood pressure across two rows.
    systolic = re.search(r"BP Systolic\s+(\d{2,3})", text)
    diastolic = re.search(r"BP Diastolic\s+(\d{2,3})", text)
    if systolic and diastolic and "BP" not in vitals:
        vitals["BP"] = f"{systolic.group(1)}/{diastolic.group(1)}"
    return vitals


def _first_token(value: str | None, *, title: bool = False) -> str | None:
    """First whitespace-delimited token, or None.

    `Patient IDs` and `Sex` both carry trailing junk in the CCD extract
    (`D2147783321-907568 1.3.6.1.4.1...`, `Female ` with empty Race/Ethnicity
    lines following), so only the leading token is kept.
    """
    token = (value or "").split()
    if not token:
        return None
    return token[0].title() if title else token[0]


def parse_pdf(path: Path) -> list[ClinicalDocument]:
    """Parse one PDF into its constituent clinical documents.

    Pages are grouped by encounter id where the file provides one, and by
    `(patient, visit date)` where it does not - which is what separates
    `sample_patient.pdf` into four documents across two encounters instead of
    collapsing 12 pages into one unreadable blob.
    """
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [_clean(page.extract_text() or "") for page in reader.pages]

    groups: list[dict] = []
    for number, text in enumerate(pages, start=1):
        if not text:
            continue
        encounter_id = _ENCOUNTER_ID_RE.search(text)
        # `Encounter ID: 727374050` in the clinic-note footer, same key.
        if not encounter_id:
            encounter_id = re.search(r"Encounter\s*ID[:\s]+(\d{6,})", text, re.IGNORECASE)
        key = encounter_id.group(1) if encounter_id else None
        starts_document = bool(
            re.match(r"^\s*History and Physical Note", text)
            or re.search(r"^\s*(Patient #|Location)\s*:", text, re.MULTILINE)
        )
        if groups and not starts_document and (key is None or key == groups[-1]["key"]):
            groups[-1]["pages"].append(number)
            groups[-1]["text"].append(text)
            groups[-1]["key"] = groups[-1]["key"] or key
        else:
            groups.append({"key": key, "pages": [number], "text": [text]})

    documents = []
    for group in groups:
        raw = "\n".join(group["text"])
        header_block, sections = _split_sections(raw)
        header = _parse_header(header_block)
        document = ClinicalDocument(
            source_file=path.name,
            pages=group["pages"],
            patient_name=header.get("name"),
            dob=parse_date(header.get("dob")),
            gender=_first_token(header.get("gender"), title=True),
            phone=header.get("phone"),
            address=header.get("address"),
            mrn=_first_token(header.get("mrn")),
            location=header.get("location"),
            provider=header.get("provider"),
            encounter_id=group["key"],
            encounter_date=parse_date(header.get("encounter_date")),
            sections=sections,
            raw_text=raw,
        )
        # The CCD extract carries the visit date only in its Encounter block.
        if not document.encounter_date:
            match = re.search(r"Encounter Date From\s*(.+?)(?: to |$)", raw, re.IGNORECASE)
            document.encounter_date = parse_date(match.group(1)) if match else None
        chief = re.search(r"ChiefComplaint\s*:\s*(.+)", raw)
        if not chief:
            reason = sections.get("Reason for Visit", "").splitlines()
            chief = reason[0] if reason else None
            document.chief_complaint = chief.strip() if isinstance(chief, str) else None
        else:
            document.chief_complaint = chief.group(1).strip()
        if document.chief_complaint:
            document.chief_complaint = re.split(
                r"\s*\((?:Appt|Arrival) time", document.chief_complaint
            )[0].strip()

        document.diagnoses = _extract_diagnoses(document)
        document.medications = _extract_medications(document)
        document.vitals = _extract_vitals(document)
        documents.append(document)

    log.info("%s: %d pages -> %d documents", path.name, len(pages), len(documents))
    return documents


def parse_all_pdfs(directory: Path) -> list[ClinicalDocument]:
    """Every PDF in `directory`, sorted so ingestion order is reproducible."""
    documents = []
    for path in sorted(directory.glob("*.pdf")):
        try:
            documents.extend(parse_pdf(path))
        except Exception as exc:              # one bad file must not stop the load
            log.warning("Could not parse %s: %s", path.name, exc)
    return documents
