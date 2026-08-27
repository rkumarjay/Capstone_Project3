"""Part 1, step 1 - planning and goal decomposition.

The planner turns one sentence into an ordered list of tool-bound sub-goals.
The brief's own example is the reason it exists:

    "My 70-year-old father has chronic kidney disease. I want to book a
     nephrologist for him. Also, can you summarize latest treatment methods?"

That is three sub-goals across two tools plus a relationship lookup, and no
single tool call answers it.

There are two planners and they produce the same `Plan` object:

* `LLMPlanner` - the model decomposes the request. Its output is *validated*,
  not trusted: unknown tool names are dropped, patient-scoped sub-goals get a
  `resolve_patient` prepended, and `book_appointment` without a preceding
  `find_slots` gets one. A plan is a structure, so it can be repaired
  structurally rather than by asking the model again.
* `rule_plan` - a deterministic decomposition on intent keywords. This is what
  runs with no API key, and it is what the evaluation harness scores offline.
  It is not a stub: it handles the brief's scenario and every case in the
  planning eval set.
"""
from __future__ import annotations

import logging
import re
from datetime import date

from langchain_core.language_models import BaseChatModel

from .config import MAX_SUB_GOALS, PATIENT_SCOPED_TOOLS, SPECIALTIES, TOOLS
from .llm import invoke_text, parse_json
from .prompts import PLANNER_TEMPLATE, TOOL_CATALOGUE
from .schemas import Plan, SubGoal
from .tools.identity import RELATION_ALIASES

log = logging.getLogger(__name__)

# ------------------------------------------------------------------ intents

# Booking needs an *action*, not merely the word "appointment". Matching the
# noun alone read "my father prefers morning appointments" as a booking request,
# and "what treatments are available" as a search for free slots.
BOOKING_RE = re.compile(
    r"\b(?:book|schedule|reschedul\w*|arrange)\b"
    r"|\b(?:need|want|get|find|make)\s+(?:\w+\s+){0,3}?(?:appointment|slot|consultation)s?\b"
    r"|\b(?:appointment|slot)s?\s+(?:with|for)\b"
    r"|\bavailab\w*\s+(?:slot|appointment|time)s?\b"
    r"|\bsee\s+(?:a|an|the)\s+\w*(?:ologist|ician|doctor|specialist)\b",
    re.IGNORECASE)
SEARCH_RE = re.compile(
    r"\b(latest|current|recent|new|treatment methods|treatments|therapy|therapies|"
    r"guidelines?|research|studies|evidence|what is|what are|tell me about|"
    r"information (?:on|about)|look up|search)\b", re.IGNORECASE)
HISTORY_RE = re.compile(
    r"\b(history|histories|past|previous|prior|record|records|chart|diagnos\w*|"
    r"medications?|meds|allerg\w*|summar\w* (?:his|her|their|the patient|my))\b",
    re.IGNORECASE)
UPDATE_RE = re.compile(
    r"\b(add|update|record that|note that|log that|change|correct|set (?:his|her|their|my))\b",
    re.IGNORECASE)

_RELATION_WORDS = "|".join(sorted(RELATION_ALIASES, key=len, reverse=True))
# Modifiers routinely sit between the possessive and the relation - the brief's
# own example is "My 70-year-old father", which an adjacent-word pattern misses.
PATIENT_REF_RE = re.compile(
    rf"\bmy\s+(?:[\w-]+\s+){{0,3}}?({_RELATION_WORDS})\b", re.IGNORECASE)
NAMED_REF_RE = re.compile(
    r"\bfor\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b|\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)'s\b")
# A bare full name anywhere: "Add that David Thompson is allergic to penicillin."
FULL_NAME_RE = re.compile(r"\b([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})\b")
# "has chronic kidney disease", "with type 2 diabetes"
CLAIM_RE = re.compile(
    r"\b(?:has|have|had|with|suffers? from|diagnosed with)\s+"
    r"((?:[a-z0-9][\w-]*\s+){0,3}[a-z0-9][\w-]*)", re.IGNORECASE)
_CLAIM_STOP = {"an", "a", "the", "been", "his", "her", "my", "their", "some", "any",
               "appointment", "question", "concern", "problem", "issue"}

DOCTOR_RE = re.compile(r"\bDr\.?\s+([A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+)?)")
UPDATE_FIELD_RE = re.compile(
    r"\b(allergy|allergic to|medication|medicine|drug|condition|diagnosis|"
    r"phone|email|address|note|preference)\b", re.IGNORECASE)
_FIELD_ALIASES = {"allergic to": "allergy", "medicine": "medication",
                  "drug": "medication", "diagnosis": "condition"}


def extract_doctor(text: str) -> str:
    """A named clinician, e.g. "with Dr. Arjun Rao"."""
    match = DOCTOR_RE.search(text or "")
    return match.group(1).strip() if match else ""


def extract_patient_reference(text: str) -> str | None:
    # A doctor's name must never be read as the patient's.
    text = DOCTOR_RE.sub(" ", text or "")
    match = PATIENT_REF_RE.search(text)
    if match:
        return f"my {match.group(1).lower()}"
    match = NAMED_REF_RE.search(text)
    if match:
        name = match.group(1) or match.group(2)
        # "for Nephrology" is a specialty, not a person.
        if name and name not in SPECIALTIES:
            return name
    if re.search(r"\b(?:for me|for myself|my own)\b", text, re.IGNORECASE):
        return "me"
    match = FULL_NAME_RE.search(text)
    if match and match.group(1) not in SPECIALTIES:
        return match.group(1)
    return None


def extract_stated_context(text: str) -> str | None:
    """The clinical claim the *caller* makes, kept separate from the record."""
    for match in CLAIM_RE.finditer(text):
        phrase = " ".join(w for w in match.group(1).split()
                          if w.lower() not in _CLAIM_STOP).strip(" .,")
        if len(phrase) > 3 and not BOOKING_RE.search(phrase):
            return phrase
    return None


def _search_topic(text: str, stated: str | None) -> str:
    """What to search for: the stated condition, or the specialty's subject."""
    if stated:
        return stated
    match = re.search(r"\b(?:about|on|for)\s+([a-z0-9][\w\s-]{3,40})", text, re.IGNORECASE)
    if match:
        return match.group(1).strip(" .,?")
    return text.strip(" .?")[:80]


def rule_plan(request: str, today: str | None = None) -> Plan:
    """Decompose a request deterministically. The no-API-key planner."""
    today = today or date.today().isoformat()
    reference = extract_patient_reference(request)
    stated = extract_stated_context(request)

    wants_booking = bool(BOOKING_RE.search(request))
    wants_update = bool(UPDATE_RE.search(request))
    wants_history = bool(HISTORY_RE.search(request)) and not wants_update
    # "summarize latest treatment methods" is a literature question, not a chart
    # question, even though it shares the verb with "summarise his history".
    wants_search = bool(SEARCH_RE.search(request)) and not re.search(
        r"\b(?:his|her|their|my|the patient'?s)\s+(?:history|record|chart|"
        r"medications?|diagnos\w*)\b", request, re.IGNORECASE)

    if not any([wants_booking, wants_update, wants_history, wants_search]):
        # A request naming a person and nothing else is a request for their chart.
        wants_history = bool(reference)
        wants_search = not wants_history

    goals: list[SubGoal] = []

    def add(goal: str, tool: str, args: dict) -> None:
        if len(goals) >= MAX_SUB_GOALS:
            return
        goals.append(SubGoal(index=len(goals) + 1, goal=goal, tool=tool, args=args,
                             depends_on_patient=tool in PATIENT_SCOPED_TOOLS))

    # The brief's worked example books an appointment and never asks for a
    # history, yet its agent workflow retrieves one first ("2. Retrieve father's
    # medical history"). That is the right order: what the chart says is what
    # the appointment is for, and an alert in it should surface before booking.
    if wants_booking and reference and not wants_update:
        wants_history = True

    needs_patient = wants_history or wants_booking or wants_update
    if reference and needs_patient:
        add(f"Identify the patient referred to as '{reference}'",
            "resolve_patient", {"reference": reference})

    if wants_history:
        add("Retrieve and summarise the patient's medical history",
            "get_history", {"focus": stated or ""})

    if wants_update:
        field_match = UPDATE_FIELD_RE.search(request)
        if field_match:
            field = _FIELD_ALIASES.get(field_match.group(1).lower(),
                                       field_match.group(1).lower())
            # The value is what follows the field phrase, so "is allergic to
            # penicillin" yields "penicillin" rather than the whole sentence.
            value = re.sub(
                r"^\s*(?:number|details?|id|line)?\s*(?:to|is|are|as|:)\s+", "",
                request[field_match.end():], flags=re.IGNORECASE).strip(" .\"'")
        else:
            field, value = "note", re.sub(
                r"^.*?\b(?:add|update|record that|note that|log that)\b\s*",
                "", request, flags=re.IGNORECASE).strip(" .")
        add(f"Record the {field} on the patient's history",
            "update_record", {"field": field, "value": value})

    if wants_booking:
        specialty = next((s for s in SPECIALTIES
                          if re.search(rf"\b{s.lower().rstrip('y')}", request, re.IGNORECASE)), "")
        add("Find available appointment slots", "find_slots",
            {"specialty": specialty, "on_or_after": "",
             "doctor": extract_doctor(request)})
        add("Book the earliest suitable slot", "book_appointment",
            {"reason": stated or "consultation"})

    if wants_search:
        add("Search trusted sources for current information on the condition",
            "search_medical_info", {"query": _search_topic(request, stated)})

    return Plan(sub_goals=goals, patient_reference=reference, stated_context=stated,
                source="rule",
                reasoning="Decomposed from intent keywords without a language model.")


def validate_plan(plan: Plan) -> Plan:
    """Repair a plan structurally. Applied to every plan, however it was made.

    Three repairs, each for a failure that has a concrete cost:
    a tool name that does not exist (the graph would have nowhere to route);
    a patient-scoped sub-goal with no identification step (the wrong chart, or
    none); and a booking with no slot lookup (nothing to book).
    """
    kept: list[SubGoal] = []
    for goal in plan.sub_goals:
        if goal.tool not in TOOLS:
            log.warning("Dropping sub-goal with unknown tool %r", goal.tool)
            continue
        goal.depends_on_patient = goal.tool in PATIENT_SCOPED_TOOLS
        kept.append(goal)

    if any(g.depends_on_patient for g in kept) and not any(
            g.tool == "resolve_patient" for g in kept):
        kept.insert(0, SubGoal(
            index=0, goal="Identify which patient this concerns", tool="resolve_patient",
            args={"reference": plan.patient_reference or ""}))
    elif any(g.tool == "resolve_patient" for g in kept):
        # Identification must come first, wherever the planner put it.
        identify = [g for g in kept if g.tool == "resolve_patient"][:1]
        kept = identify + [g for g in kept if g.tool != "resolve_patient"]

    # The brief's own agent workflow retrieves the patient's history before it
    # books ("2. Retrieve father's medical history"), and an alert in the chart
    # should surface before an appointment is made rather than after. The rule
    # planner already does this; enforcing it here means the LLM planner cannot
    # quietly drop the step, which is exactly what it did on the brief's own
    # sample request.
    if (any(g.tool == "book_appointment" for g in kept)
            and any(g.tool == "resolve_patient" for g in kept)
            and not any(g.tool in ("get_history", "update_record") for g in kept)):
        position = next(i for i, g in enumerate(kept) if g.tool == "find_slots") \
            if any(g.tool == "find_slots" for g in kept) \
            else next(i for i, g in enumerate(kept) if g.tool == "book_appointment")
        kept.insert(position, SubGoal(
            index=0, goal="Retrieve the patient's history before booking",
            tool="get_history", args={}, depends_on_patient=True))

    if any(g.tool == "book_appointment" for g in kept) and not any(
            g.tool == "find_slots" for g in kept):
        position = next(i for i, g in enumerate(kept) if g.tool == "book_appointment")
        kept.insert(position, SubGoal(
            index=0, goal="Find available appointment slots", tool="find_slots", args={}))
    elif any(g.tool == "book_appointment" for g in kept):
        book_at = next(i for i, g in enumerate(kept) if g.tool == "book_appointment")
        find_at = next(i for i, g in enumerate(kept) if g.tool == "find_slots")
        if find_at > book_at:
            kept[book_at], kept[find_at] = kept[find_at], kept[book_at]

    for index, goal in enumerate(kept[:MAX_SUB_GOALS], start=1):
        goal.index = index
    plan.sub_goals = kept[:MAX_SUB_GOALS]
    return plan


class LLMPlanner:
    """The model-driven planner, with the same output contract as `rule_plan`."""

    def __init__(self, llm: BaseChatModel | None = None):
        self.llm = llm

    def plan(self, request: str, history: str = "", today: str | None = None) -> Plan:
        today = today or date.today().isoformat()
        if self.llm is None:
            return validate_plan(rule_plan(request, today))
        prompt = PLANNER_TEMPLATE.format(
            tool_catalogue=TOOL_CATALOGUE.format(specialties=", ".join(SPECIALTIES)),
            max_sub_goals=MAX_SUB_GOALS, today=today,
            history=history or "(no previous turns)", request=request)
        try:
            parsed = parse_json(invoke_text(self.llm, prompt))
        except Exception as exc:                      # network, rate limit, timeout
            log.warning("Planner call failed (%s); using the rule planner.", exc)
            parsed = None
        if not parsed or not isinstance(parsed.get("sub_goals"), list):
            fallback = rule_plan(request, today)
            fallback.reasoning = "Model planning unavailable; decomposed by keyword."
            return validate_plan(fallback)

        goals = []
        for index, raw in enumerate(parsed["sub_goals"], start=1):
            if not isinstance(raw, dict):
                continue
            args = raw.get("args")
            goals.append(SubGoal(index=index, goal=str(raw.get("goal", "")).strip(),
                                 tool=str(raw.get("tool", "")).strip(),
                                 args=args if isinstance(args, dict) else {}))
        plan = Plan(
            sub_goals=goals,
            # The model reads the reference; the *lookup* is still a tool call.
            patient_reference=(parsed.get("patient_reference")
                               or extract_patient_reference(request)),
            stated_context=(parsed.get("stated_context")
                            or extract_stated_context(request)),
            source="llm",
            reasoning=str(parsed.get("reasoning", "")).strip(),
        )
        if not plan.sub_goals:
            return validate_plan(rule_plan(request, today))
        return validate_plan(plan)
