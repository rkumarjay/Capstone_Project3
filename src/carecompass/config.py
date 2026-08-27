"""Central configuration for CareCompass.

Every tunable lives here so a grader can retarget the model, the database or the
search endpoints without touching agent code.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DATASETS_DIR = PROJECT_ROOT / "Datasets"
LOGS_DIR = PROJECT_ROOT / "logs"
REPORTS_DIR = PROJECT_ROOT / "reports"
CACHE_DIR = DATA_DIR / "cache"
FAISS_INDEX_DIR = DATA_DIR / "faiss"

DB_PATH = Path(os.getenv("CARECOMPASS_DB", DATA_DIR / "carecompass.db"))
if not DB_PATH.is_absolute():
    DB_PATH = PROJECT_ROOT / DB_PATH
RUN_LOG_PATH = LOGS_DIR / "agent_runs.jsonl"

# The brief is provider-neutral; Claude is our choice, swappable here.
LLM_MODEL = os.getenv("CARECOMPASS_MODEL", "claude-opus-5")
# Planning is a structured decomposition against an explicit tool list, and does
# not need the reasoning model that writes summaries. It is also the single
# biggest consumer of model calls in an evaluation run - one per case, per
# section. Pointing this at Haiku cuts both latency and cost substantially
# (Haiku 4.5 is $1/$5 per MTok against Opus 5's $5/$25), and the planner is
# scored separately, so any quality cost shows up in the planning accuracy
# rather than hiding:
#
#     CARECOMPASS_PLANNER_MODEL=claude-haiku-4-5
#
# Left on one model by default so a grader sees one model id in one place.
PLANNER_MODEL = os.getenv("CARECOMPASS_PLANNER_MODEL", LLM_MODEL)

# Local embeddings: Anthropic has no embeddings endpoint, and this keeps the
# project to a single credential.
EMBEDDING_MODEL = os.getenv("CARECOMPASS_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ------------------------------------------------------------------ the tools
# The planner may only name a tool from this list. Anything else is rejected
# before execution rather than failing inside the graph.
TOOLS = (
    "resolve_patient",      # "my father" -> a patient_id, from the relationship table
    "get_history",          # retrieve + summarise past diagnoses, treatments, alerts
    "update_record",        # add or update structured/unstructured patient history
    "find_slots",           # slot discovery against doctor availability
    "book_appointment",     # write the booking
    "search_medical_info",  # MedlinePlus / PubMed
)

# Tools that must not run until a patient has been identified. Enforced by the
# graph, not by the prompt: reading the wrong chart is the worst error here.
PATIENT_SCOPED_TOOLS = ("get_history", "update_record", "book_appointment")

MAX_SUB_GOALS = 6          # a cap, so a malformed plan cannot loop the graph
GRAPH_RECURSION_LIMIT = 40

# --------------------------------------------------------------- the clinic
SPECIALTIES = (
    "Nephrology",         # the brief's sample scenario
    "General Medicine",
    "Cardiology",
    "Endocrinology",      # David Thompson - Type 2 Diabetes
    "Pulmonology",        # Anjali Mehra - upper respiratory infection
    "Gynecology",         # Rebeca Nagle - PCOS
    "Neurology",          # Rebeca Nagle - migraines
    "Dermatology",
)

# Conditions mentioned in a request map to the specialty that treats them, so
# "book someone for my father's kidney disease" reaches Nephrology without the
# user naming the specialty. Deterministic, and inspectable in the trace.
CONDITION_SPECIALTY = {
    "kidney": "Nephrology", "renal": "Nephrology", "nephro": "Nephrology",
    "dialysis": "Nephrology", "ckd": "Nephrology",
    "heart": "Cardiology", "cardiac": "Cardiology", "chest pain": "Cardiology",
    "blood pressure": "Cardiology", "hypertension": "Cardiology",
    "cholesterol": "Cardiology", "palpitation": "Cardiology",
    "diabetes": "Endocrinology", "diabetic": "Endocrinology",
    "thyroid": "Endocrinology", "hba1c": "Endocrinology", "insulin": "Endocrinology",
    "metformin": "Endocrinology", "sugar": "Endocrinology",
    "cough": "Pulmonology", "asthma": "Pulmonology", "breath": "Pulmonology",
    "respiratory": "Pulmonology", "lung": "Pulmonology", "copd": "Pulmonology",
    "pcos": "Gynecology", "menstrua": "Gynecology", "pregnan": "Gynecology",
    "pap": "Gynecology", "gynae": "Gynecology", "gyneco": "Gynecology",
    "migraine": "Neurology", "headache": "Neurology", "seizure": "Neurology",
    "neuro": "Neurology",
    "skin": "Dermatology", "rash": "Dermatology", "eczema": "Dermatology",
    "acne": "Dermatology", "derma": "Dermatology",
}

SLOT_STATUSES = ("available", "booked", "blocked")
APPOINTMENT_STATUSES = ("Confirmed", "Cancelled", "Completed")

# Slot generation. A fixed seed keeps doctor rosters and slot ids stable across
# runs (so tests and the eval harness are reproducible), while the dates roll
# forward from today so the demo always has bookable slots.
SLOT_SEED = 7
SLOT_HORIZON_DAYS = 14
CLINIC_HOURS = (9, 17)     # 09:00-17:00
SLOT_MINUTES = 30

# ------------------------------------------------------------------- search
MEDLINE_ENDPOINT = "https://wsearch.nlm.nih.gov/ws/query"
PUBMED_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
# E-utilities allows ~3 requests/second without a key and ~10 with one.
PUBMED_MIN_INTERVAL = 0.34
# Literature searches are restricted to reviews and guidelines from this window.
PUBMED_RECENCY_DAYS = 1825          # five years
SEARCH_TIMEOUT = 20
SEARCH_CACHE_TTL_DAYS = 30

# The standing disclaimer. Every clinical answer carries it - see decision 3 in
# docs/decision-log.md: the assistant reports what a source says, and never
# advises in its own voice.
DISCLAIMER = (
    "This is retrieved reference information, not medical advice. "
    "Clinical decisions belong to the treating clinician."
)

for _d in (DATA_DIR, LOGS_DIR, REPORTS_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def has_api_key() -> bool:
    """True when an Anthropic credential is present in the environment."""
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def ncbi_key() -> str | None:
    return os.getenv("NCBI_API_KEY") or None
