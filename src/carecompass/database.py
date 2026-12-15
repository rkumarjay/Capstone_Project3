"""The clinic database - the single owner of every SQL statement in the project.

No agent and no tool builds SQL. They call the functions here, which is what
lets the two facts that must never be invented be enforced structurally rather
than by prompt:

* **an appointment slot** - `book_slot()` claims a row with a conditional
  UPDATE inside a transaction and a UNIQUE constraint on `appointments.slot_id`,
  so a double booking is impossible even if two agents race;
* **a clinical detail** - every diagnosis, medication and vital lives on an
  `encounters` row that came from a parsed document, and the retrieval layer
  hands the agent the row, never a paraphrase of it.

Tables
  patients        who the clinic knows about (from records.xlsx + the PDFs)
  encounters      one row per parsed clinical document
  relationships   caller -> patient, so "my father" resolves to a record
  doctors, slots  the doctor schedule (synthetic - see scripts/seed_db.py)
  appointments    bookings, one per slot
  patient_memory  long-term patient context accumulated across sessions
  record_edits    audit trail for the "add or update history" requirement
  tool_logs       one row per tool call, for per-module success rates
"""
from __future__ import annotations

import json
import random
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .config import (
    APPOINTMENT_STATUSES,
    CLINIC_HOURS,
    DB_PATH,
    SLOT_HORIZON_DAYS,
    SLOT_MINUTES,
    SLOT_SEED,
    SLOT_STATUSES,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    patient_id     TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    dob            TEXT,
    age_on_record  INTEGER,
    gender         TEXT,
    phone          TEXT,
    email          TEXT,
    address        TEXT,
    mrn            TEXT,
    summary        TEXT,
    sources        TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS encounters (
    encounter_id    TEXT PRIMARY KEY,
    patient_id      TEXT NOT NULL REFERENCES patients(patient_id),
    encounter_date  TEXT,
    source_file     TEXT,
    pages           TEXT,
    location        TEXT,
    provider        TEXT,
    chief_complaint TEXT,
    subjective      TEXT,
    objective       TEXT,
    assessment      TEXT,
    plan            TEXT,
    diagnoses       TEXT NOT NULL DEFAULT '[]',
    medications     TEXT NOT NULL DEFAULT '[]',
    vitals          TEXT NOT NULL DEFAULT '{}',
    raw_text        TEXT,
    origin          TEXT NOT NULL DEFAULT 'ingested'
);

CREATE TABLE IF NOT EXISTS relationships (
    user_id     TEXT NOT NULL,
    user_name   TEXT NOT NULL,
    relation    TEXT NOT NULL,
    patient_id  TEXT NOT NULL REFERENCES patients(patient_id),
    PRIMARY KEY (user_id, relation)
);

CREATE TABLE IF NOT EXISTS doctors (
    doctor_id   TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    specialty   TEXT NOT NULL,
    clinic      TEXT NOT NULL,
    languages   TEXT
);

CREATE TABLE IF NOT EXISTS slots (
    slot_id    TEXT PRIMARY KEY,
    doctor_id  TEXT NOT NULL REFERENCES doctors(doctor_id),
    slot_date  TEXT NOT NULL,
    slot_time  TEXT NOT NULL,
    status     TEXT NOT NULL CHECK (status IN ('available','booked','blocked')),
    UNIQUE (doctor_id, slot_date, slot_time)
);

CREATE TABLE IF NOT EXISTS appointments (
    appointment_id TEXT PRIMARY KEY,
    slot_id        TEXT NOT NULL UNIQUE REFERENCES slots(slot_id),
    patient_id     TEXT NOT NULL REFERENCES patients(patient_id),
    doctor_id      TEXT NOT NULL REFERENCES doctors(doctor_id),
    reason         TEXT,
    status         TEXT NOT NULL CHECK (status IN ('Confirmed','Cancelled','Completed')),
    booked_by      TEXT,
    booked_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS patient_memory (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id  TEXT NOT NULL REFERENCES patients(patient_id),
    ts          TEXT NOT NULL,
    kind        TEXT NOT NULL,
    text        TEXT NOT NULL,
    source      TEXT
);

CREATE TABLE IF NOT EXISTS record_edits (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           TEXT NOT NULL,
    patient_id   TEXT NOT NULL,
    encounter_id TEXT,
    field        TEXT NOT NULL,
    old_value    TEXT,
    new_value    TEXT,
    author       TEXT,
    note         TEXT
);

CREATE TABLE IF NOT EXISTS tool_logs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     TEXT NOT NULL,
    ts         TEXT NOT NULL,
    tool       TEXT NOT NULL,
    sub_goal   TEXT,
    ok         INTEGER NOT NULL,
    latency_ms REAL,
    detail     TEXT
);

CREATE INDEX IF NOT EXISTS idx_encounters_patient ON encounters(patient_id);
CREATE INDEX IF NOT EXISTS idx_slots_lookup ON slots(slot_date, status);
CREATE INDEX IF NOT EXISTS idx_appts_patient ON appointments(patient_id);
CREATE INDEX IF NOT EXISTS idx_tool_logs_tool ON tool_logs(tool);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(db_path: Path | None = None):
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def _rows(cursor) -> list[dict]:
    return [dict(r) for r in cursor.fetchall()]


def _decode(row: dict, *fields: str) -> dict:
    for field in fields:
        if isinstance(row.get(field), str):
            try:
                row[field] = json.loads(row[field])
            except json.JSONDecodeError:
                pass
    return row


# ------------------------------------------------------------------ patients

def upsert_patient(record: dict, db_path: Path | None = None) -> str:
    """Insert or merge a patient. Blank incoming values never erase stored ones."""
    with connect(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM patients WHERE patient_id = ?", (record["patient_id"],)
        ).fetchone()
        merged = dict(existing) if existing else {}
        for key, value in record.items():
            if value not in (None, "", [], {}):
                merged[key] = value
        merged.setdefault("sources", "[]")
        if isinstance(merged["sources"], list):
            merged["sources"] = json.dumps(merged["sources"])
        columns = ["patient_id", "name", "dob", "age_on_record", "gender", "phone",
                   "email", "address", "mrn", "summary", "sources"]
        values = [merged.get(c) for c in columns]
        conn.execute(
            f"INSERT OR REPLACE INTO patients ({','.join(columns)}) "
            f"VALUES ({','.join('?' * len(columns))})",
            values,
        )
    return record["patient_id"]


def list_patients(db_path: Path | None = None) -> list[dict]:
    with connect(db_path) as conn:
        return [_decode(r, "sources") for r in
                _rows(conn.execute("SELECT * FROM patients ORDER BY patient_id"))]


def get_patient(patient_id: str, db_path: Path | None = None) -> dict | None:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM patients WHERE patient_id = ?", (patient_id,)
        ).fetchone()
    return _decode(dict(row), "sources") if row else None


def find_patients_by_name(text: str, db_path: Path | None = None) -> list[dict]:
    """Case-insensitive substring match on name. Returns every candidate.

    Deliberately returns a list: when a name is ambiguous the agent must ask,
    not pick. Opening the wrong chart is the worst error this system can make.
    """
    needle = (text or "").strip().lower()
    if len(needle) < 2:
        return []
    with connect(db_path) as conn:
        return [_decode(r, "sources") for r in _rows(conn.execute(
            "SELECT * FROM patients WHERE LOWER(name) LIKE ? ORDER BY patient_id",
            (f"%{needle}%",),
        ))]


# ---------------------------------------------------------------- encounters

def upsert_encounter(record: dict, db_path: Path | None = None) -> str:
    columns = ["encounter_id", "patient_id", "encounter_date", "source_file", "pages",
               "location", "provider", "chief_complaint", "subjective", "objective",
               "assessment", "plan", "diagnoses", "medications", "vitals",
               "raw_text", "origin"]
    payload = dict(record)
    for field in ("pages", "diagnoses", "medications", "vitals"):
        if not isinstance(payload.get(field), str):
            payload[field] = json.dumps(payload.get(field) or ([] if field != "vitals" else {}))
    with connect(db_path) as conn:
        conn.execute(
            f"INSERT OR REPLACE INTO encounters ({','.join(columns)}) "
            f"VALUES ({','.join('?' * len(columns))})",
            [payload.get(c) for c in columns],
        )
    return record["encounter_id"]


def list_encounters(patient_id: str | None = None, db_path: Path | None = None) -> list[dict]:
    """Encounters, newest first. Undated rows sort last rather than first."""
    query = "SELECT * FROM encounters"
    params: tuple = ()
    if patient_id:
        query += " WHERE patient_id = ?"
        params = (patient_id,)
    query += " ORDER BY COALESCE(encounter_date, '0000-00-00') DESC, encounter_id"
    with connect(db_path) as conn:
        return [_decode(r, "pages", "diagnoses", "medications", "vitals")
                for r in _rows(conn.execute(query, params))]


def get_encounter(encounter_id: str, db_path: Path | None = None) -> dict | None:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM encounters WHERE encounter_id = ?", (encounter_id,)
        ).fetchone()
    return _decode(dict(row), "pages", "diagnoses", "medications", "vitals") if row else None


def log_record_edit(entry: dict, db_path: Path | None = None) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO record_edits (ts, patient_id, encounter_id, field, old_value,"
            " new_value, author, note) VALUES (?,?,?,?,?,?,?,?)",
            (entry.get("ts") or now_iso(), entry["patient_id"], entry.get("encounter_id"),
             entry["field"], entry.get("old_value"), entry.get("new_value"),
             entry.get("author"), entry.get("note")),
        )


def list_record_edits(patient_id: str | None = None, db_path: Path | None = None) -> list[dict]:
    query = "SELECT * FROM record_edits"
    params: tuple = ()
    if patient_id:
        query += " WHERE patient_id = ?"
        params = (patient_id,)
    with connect(db_path) as conn:
        return _rows(conn.execute(query + " ORDER BY id DESC", params))


# -------------------------------------------------------------- relationships

def set_relationship(user_id: str, user_name: str, relation: str,
                     patient_id: str, db_path: Path | None = None) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO relationships (user_id, user_name, relation, patient_id)"
            " VALUES (?,?,?,?)",
            (user_id, user_name, relation.lower(), patient_id),
        )


def get_relationship(user_id: str, relation: str, db_path: Path | None = None) -> dict | None:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT r.*, p.name AS patient_name FROM relationships r"
            " JOIN patients p ON p.patient_id = r.patient_id"
            " WHERE r.user_id = ? AND r.relation = ?",
            (user_id, relation.lower()),
        ).fetchone()
    return dict(row) if row else None


def list_relationships(user_id: str | None = None, db_path: Path | None = None) -> list[dict]:
    query = ("SELECT r.*, p.name AS patient_name FROM relationships r"
             " JOIN patients p ON p.patient_id = r.patient_id")
    params: tuple = ()
    if user_id:
        query += " WHERE r.user_id = ?"
        params = (user_id,)
    with connect(db_path) as conn:
        return _rows(conn.execute(query + " ORDER BY r.user_id, r.relation", params))


def list_users(db_path: Path | None = None) -> list[dict]:
    with connect(db_path) as conn:
        return _rows(conn.execute(
            "SELECT user_id, user_name, COUNT(*) AS relations FROM relationships"
            " GROUP BY user_id, user_name ORDER BY user_id"
        ))


# -------------------------------------------------------------------- memory

def add_memory(patient_id: str, kind: str, text: str, source: str = "",
               db_path: Path | None = None) -> None:
    """Append one long-term memory. Exact duplicates are ignored, not stacked."""
    with connect(db_path) as conn:
        duplicate = conn.execute(
            "SELECT 1 FROM patient_memory WHERE patient_id = ? AND kind = ? AND text = ?",
            (patient_id, kind, text),
        ).fetchone()
        if duplicate:
            return
        conn.execute(
            "INSERT INTO patient_memory (patient_id, ts, kind, text, source)"
            " VALUES (?,?,?,?,?)",
            (patient_id, now_iso(), kind, text, source),
        )


def list_memory(patient_id: str | None = None, db_path: Path | None = None) -> list[dict]:
    query = "SELECT * FROM patient_memory"
    params: tuple = ()
    if patient_id:
        query += " WHERE patient_id = ?"
        params = (patient_id,)
    with connect(db_path) as conn:
        return _rows(conn.execute(query + " ORDER BY id DESC", params))


# ------------------------------------------------------------------- doctors

def list_doctors(specialty: str | None = None, db_path: Path | None = None) -> list[dict]:
    query = "SELECT * FROM doctors"
    params: tuple = ()
    if specialty:
        query += " WHERE LOWER(specialty) = ?"
        params = (specialty.lower(),)
    with connect(db_path) as conn:
        return _rows(conn.execute(query + " ORDER BY doctor_id", params))


def get_doctor(doctor_id: str, db_path: Path | None = None) -> dict | None:
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM doctors WHERE doctor_id = ?", (doctor_id,)).fetchone()
    return dict(row) if row else None


# --------------------------------------------------------------------- slots

def clock() -> datetime:
    """The current local time: the one place the calendar logic reads the clock.

    Kept as a seam so tests can pin "now" to their fixed calendar. Reading
    `datetime.now()` directly made the suite a time bomb - it passed while the
    pinned calendar was in the future and failed once the real date overtook it.
    """
    return datetime.now()


def find_slots(specialty: str | None = None, *, doctor_id: str | None = None,
               on_or_after: str | None = None, limit: int = 10,
               db_path: Path | None = None) -> list[dict]:
    """Available slots, earliest first. This is the only source of a slot time.

    Nothing downstream may state an appointment time that did not come from a
    row returned here - see the guardrail in tools/booking.py.
    """
    # A slot earlier today has already passed. Offering it is the calendar
    # equivalent of inventing one - the caller cannot attend it.
    now = clock()
    query = (
        "SELECT s.*, d.name AS doctor_name, d.specialty, d.clinic FROM slots s"
        " JOIN doctors d ON d.doctor_id = s.doctor_id"
        " WHERE s.status = 'available' AND s.slot_date >= ?"
        " AND (s.slot_date > ? OR s.slot_time >= ?)"
    )
    params: list = [on_or_after or now.date().isoformat(),
                    now.date().isoformat(), now.strftime("%H:%M")]
    if specialty:
        query += " AND LOWER(d.specialty) = ?"
        params.append(specialty.lower())
    if doctor_id:
        query += " AND s.doctor_id = ?"
        params.append(doctor_id)
    query += " ORDER BY s.slot_date, s.slot_time, s.slot_id LIMIT ?"
    params.append(limit)
    with connect(db_path) as conn:
        return _rows(conn.execute(query, params))


def get_slot(slot_id: str, db_path: Path | None = None) -> dict | None:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT s.*, d.name AS doctor_name, d.specialty, d.clinic FROM slots s"
            " JOIN doctors d ON d.doctor_id = s.doctor_id WHERE s.slot_id = ?",
            (slot_id,),
        ).fetchone()
    return dict(row) if row else None


def slot_counts(db_path: Path | None = None) -> dict[str, int]:
    with connect(db_path) as conn:
        rows = _rows(conn.execute(
            "SELECT status, COUNT(*) AS n FROM slots GROUP BY status"))
    return {r["status"]: r["n"] for r in rows}


# -------------------------------------------------------------- appointments

class SlotUnavailable(RuntimeError):
    """Raised when a slot was taken between being offered and being booked."""


def book_slot(slot_id: str, patient_id: str, reason: str = "",
              booked_by: str = "", db_path: Path | None = None) -> dict:
    """Claim a slot and create the appointment, atomically.

    The conditional UPDATE plus the UNIQUE constraint on `appointments.slot_id`
    is what makes a double booking impossible. The appointment row is read back
    from the database and returned - callers must quote that row, never their
    own idea of the time.
    """
    with connect(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        slot = conn.execute(
            "SELECT s.*, d.name AS doctor_name, d.specialty, d.clinic FROM slots s"
            " JOIN doctors d ON d.doctor_id = s.doctor_id WHERE s.slot_id = ?",
            (slot_id,),
        ).fetchone()
        if slot is None:
            raise SlotUnavailable(f"No such slot: {slot_id}")
        claimed = conn.execute(
            "UPDATE slots SET status = 'booked'"
            " WHERE slot_id = ? AND status = 'available'",
            (slot_id,),
        )
        if claimed.rowcount != 1:
            raise SlotUnavailable(
                f"Slot {slot_id} is no longer available (status: {slot['status']})."
            )
        appointment_id = f"APT-{slot_id.split('-')[-1]}"
        conn.execute(
            "INSERT INTO appointments (appointment_id, slot_id, patient_id, doctor_id,"
            " reason, status, booked_by, booked_at) VALUES (?,?,?,?,?,?,?,?)",
            (appointment_id, slot_id, patient_id, slot["doctor_id"], reason,
             "Confirmed", booked_by, now_iso()),
        )
        row = conn.execute(
            "SELECT a.*, s.slot_date, s.slot_time, d.name AS doctor_name,"
            " d.specialty, d.clinic, p.name AS patient_name"
            " FROM appointments a"
            " JOIN slots s ON s.slot_id = a.slot_id"
            " JOIN doctors d ON d.doctor_id = a.doctor_id"
            " JOIN patients p ON p.patient_id = a.patient_id"
            " WHERE a.appointment_id = ?",
            (appointment_id,),
        ).fetchone()
    return dict(row)


def cancel_appointment(appointment_id: str, db_path: Path | None = None) -> bool:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT slot_id, status FROM appointments WHERE appointment_id = ?",
            (appointment_id,),
        ).fetchone()
        if row is None or row["status"] != "Confirmed":
            return False
        conn.execute("UPDATE appointments SET status = 'Cancelled' WHERE appointment_id = ?",
                     (appointment_id,))
        conn.execute("UPDATE slots SET status = 'available' WHERE slot_id = ?",
                     (row["slot_id"],))
    return True


def list_appointments(patient_id: str | None = None, doctor_id: str | None = None,
                      db_path: Path | None = None) -> list[dict]:
    query = (
        "SELECT a.*, s.slot_date, s.slot_time, d.name AS doctor_name, d.specialty,"
        " d.clinic, p.name AS patient_name FROM appointments a"
        " JOIN slots s ON s.slot_id = a.slot_id"
        " JOIN doctors d ON d.doctor_id = a.doctor_id"
        " JOIN patients p ON p.patient_id = a.patient_id"
    )
    clauses, params = [], []
    if patient_id:
        clauses.append("a.patient_id = ?")
        params.append(patient_id)
    if doctor_id:
        clauses.append("a.doctor_id = ?")
        params.append(doctor_id)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    with connect(db_path) as conn:
        return _rows(conn.execute(query + " ORDER BY s.slot_date, s.slot_time", params))


# ------------------------------------------------------------------ tool logs

def log_tool_call(run_id: str, tool: str, ok: bool, *, sub_goal: str = "",
                  latency_ms: float | None = None, detail: dict | None = None,
                  db_path: Path | None = None) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO tool_logs (run_id, ts, tool, sub_goal, ok, latency_ms, detail)"
            " VALUES (?,?,?,?,?,?,?)",
            (run_id, now_iso(), tool, sub_goal, int(ok), latency_ms,
             json.dumps(detail or {}, default=str)),
        )


def tool_success_rates(db_path: Path | None = None) -> list[dict]:
    """Per-module success rate - the Part-2 'log agent performance' requirement."""
    with connect(db_path) as conn:
        return _rows(conn.execute(
            "SELECT tool, COUNT(*) AS calls, SUM(ok) AS successes,"
            " ROUND(100.0 * SUM(ok) / COUNT(*), 1) AS success_rate,"
            " ROUND(AVG(latency_ms), 1) AS avg_latency_ms"
            " FROM tool_logs GROUP BY tool ORDER BY tool"
        ))


def list_tool_logs(limit: int = 200, db_path: Path | None = None) -> list[dict]:
    with connect(db_path) as conn:
        return [_decode(r, "detail") for r in _rows(conn.execute(
            "SELECT * FROM tool_logs ORDER BY id DESC LIMIT ?", (limit,)))]


# ------------------------------------------------------------------- seeding

DOCTORS = [
    ("DOC-01", "Dr. Arjun Rao",      "Nephrology",       "Riverside Renal Unit"),
    ("DOC-02", "Dr. Meera Iyer",     "Nephrology",       "Riverside Renal Unit"),
    ("DOC-03", "Dr. Sunita Nair",    "General Medicine", "Bridport Family Medicine"),
    ("DOC-04", "Dr. Kabir Shah",     "General Medicine", "Bridport Family Medicine"),
    ("DOC-05", "Dr. Anil Menon",     "Cardiology",       "Heartcare Centre"),
    ("DOC-06", "Dr. Farah Qureshi",  "Endocrinology",    "Metabolic Clinic"),
    ("DOC-07", "Dr. Vikram Desai",   "Pulmonology",      "Chest & Lung Institute"),
    ("DOC-08", "Dr. Leena Joshi",    "Gynecology",       "Women's Health Wing"),
    ("DOC-09", "Dr. Rohan Bhatt",    "Neurology",        "Neurosciences Block"),
    ("DOC-10", "Dr. Nisha Verma",    "Dermatology",      "Skin & Allergy Clinic"),
]


def seed_doctors_and_slots(db_path: Path | None = None, *, start: date | None = None,
                           days: int = SLOT_HORIZON_DAYS, seed: int = SLOT_SEED) -> dict:
    """Generate the doctor roster and their calendar.

    The brief supplies no schedule data, so this is synthetic. The seed is fixed
    so doctor rosters, slot ids and the available/booked pattern are identical
    across runs; only the dates roll forward from `start`, which keeps the demo
    bookable on any day it is run without making tests date-dependent.
    """
    rng = random.Random(seed)
    start = start or date.today()
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute("DELETE FROM appointments")
        conn.execute("DELETE FROM slots")
        conn.execute("DELETE FROM doctors")
        conn.executemany(
            "INSERT INTO doctors (doctor_id, name, specialty, clinic, languages)"
            " VALUES (?,?,?,?,?)",
            [(d[0], d[1], d[2], d[3], "English") for d in DOCTORS],
        )
        counter = 0
        rows = []
        for doctor_id, *_ in DOCTORS:
            # Each doctor works a fixed subset of weekdays, drawn once per doctor.
            working = sorted(rng.sample(range(5), rng.choice([3, 4])))
            for offset in range(days):
                day = start + timedelta(days=offset)
                if day.weekday() not in working:
                    continue
                hour, minute = CLINIC_HOURS[0], 0
                while hour < CLINIC_HOURS[1]:
                    if rng.random() < 0.55:          # not every half-hour is a clinic slot
                        counter += 1
                        status = "available"
                        roll = rng.random()
                        if roll < 0.22:
                            status = "booked"
                        elif roll < 0.30:
                            status = "blocked"
                        rows.append((f"SL-{counter:05d}", doctor_id, day.isoformat(),
                                     f"{hour:02d}:{minute:02d}", status))
                    minute += SLOT_MINUTES
                    hour, minute = hour + minute // 60, minute % 60
        conn.executemany(
            "INSERT INTO slots (slot_id, doctor_id, slot_date, slot_time, status)"
            " VALUES (?,?,?,?,?)",
            rows,
        )
    return {"doctors": len(DOCTORS), "slots": len(rows),
            "from": start.isoformat(), "days": days}
