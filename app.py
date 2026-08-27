"""Part 2, steps 7 and 8 - the Streamlit dashboard.

Six views, mapped to what the brief asks for:

    Assistant              interactive scenario testing, plan + trace + citations
    Patients               the patient view; records, memory, and record updates
    Doctors & Appointments the doctor view; calendar and real-time appointment tracking
    Medical Search         the latest retrieved medical information
    Evaluation             metrics for responses and per-tool success
    Memory & Logs          agent memory traces, planning breakdowns, tool logs

The dashboard is also the place the project is meant to be *checked* rather than
admired: every reply shows which tools ran, which sources it cited, and whether
the generated text was accepted or rejected by the provenance guard.
"""
from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import altair as alt
import pandas as pd
import streamlit as st

from carecompass import database as db, evaluation as ev, seed
from carecompass.agent import CareCompassAgent
from carecompass.config import (
    DB_PATH,
    DISCLAIMER,
    EMBEDDING_MODEL,
    LLM_MODEL,
    SPECIALTIES,
    has_api_key,
)
from carecompass.medline import search_medlineplus, search_pubmed
from carecompass.tools.records import MEMORY_FIELDS, STRUCTURED_FIELDS

st.set_page_config(page_title="CareCompass", page_icon="🧭", layout="wide")

# The skill-validated slot-1 blue, used as a single-hue ramp. Both charts here
# are single-series, so there is no categorical pair to keep apart - the only
# job the colour does is "this is the data".
_BLUE = {"light": "#2a78d6", "dark": "#3987e5"}


def series_colour() -> str:
    try:
        return _BLUE[st.context.theme.type]
    except Exception:
        return _BLUE["light"]


# --------------------------------------------------------------------- setup

@st.cache_resource(show_spinner=False)
def build_agent(use_llm: bool, use_embeddings: bool, auto_book: bool) -> CareCompassAgent:
    return CareCompassAgent.create(use_llm=use_llm, db_path=DB_PATH,
                                   use_embeddings=use_embeddings, auto_book=auto_book)


@st.cache_data(show_spinner=False)
def patients_frame(_token: int) -> pd.DataFrame:
    return pd.DataFrame(seed.dataset_report(DB_PATH))


def bump() -> None:
    """Invalidate cached reads after a write."""
    st.session_state.data_token = st.session_state.get("data_token", 0) + 1


st.session_state.setdefault("data_token", 0)
st.session_state.setdefault("history", [])
st.session_state.setdefault("last_search", None)

if not DB_PATH.exists():
    st.title("🧭 CareCompass")
    st.error(f"No database at `{DB_PATH}`.")
    st.code(".venv/bin/python scripts/seed_db.py --reset", language="bash")
    st.stop()

# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🧭 CareCompass")
    st.caption("Agentic Healthcare Assistant")

    key_present = has_api_key()
    use_llm = st.toggle("Use the language model", value=key_present,
                        disabled=not key_present,
                        help="Off, everything still works: plans are built from intent "
                             "keywords and summaries are assembled from the record.")
    if not key_present:
        st.info("No `ANTHROPIC_API_KEY` found — running the deterministic path. "
                "Every view below still works.")

    use_embeddings = st.toggle("Semantic retrieval (FAISS)", value=False,
                               help=f"Downloads {EMBEDDING_MODEL} (~90 MB) on first use. "
                                    "Off, retrieval uses deterministic keyword scoring.")
    auto_book = st.toggle("Book automatically", value=True,
                          help="Off, the assistant finds slots but stops before writing "
                               "a booking.")

    users = db.list_users(DB_PATH)
    labels = {f"{u['user_name']} ({u['user_id']})": u["user_id"] for u in users}
    chosen = st.selectbox("Signed in as", list(labels), help="Whose relationships "
                                                            "resolve \"my father\".")
    user_id = labels[chosen]
    relations = db.list_relationships(user_id, DB_PATH)
    if relations:
        st.caption("Registered: " + ", ".join(
            f"**{r['relation']}** → {r['patient_name']}" for r in relations))

    agent = build_agent(use_llm, use_embeddings, auto_book)
    st.divider()
    st.metric("Mode", agent.mode)
    st.caption(f"Model `{LLM_MODEL}`" if agent.mode == "llm"
               else "No model calls are made in this mode.")
    if st.button("Clear session memory", width="stretch"):
        agent.reset()
        st.session_state.history = []
        st.rerun()
    st.caption(f"Session memory: {len(agent.memory)} turn(s)")

tabs = st.tabs(["💬 Assistant", "🧑‍⚕️ Patients", "📅 Doctors & Appointments",
                "🔎 Medical Search", "📊 Evaluation", "🧠 Memory & Logs"])


def render_result(result: dict) -> None:
    """One tool result, with its provenance verdict made visible."""
    icon = "✅" if result["ok"] else "⚠️"
    with st.expander(f"{icon} `{result['tool']}` — {result['summary']}", expanded=False):
        if result["error"]:
            st.warning(f"{result['error']}")
        if result["data"].get("needs"):
            st.info(result["data"]["needs"])
        text = result["data"].get("text")
        if text:
            st.markdown(text)
        provenance = result["data"].get("provenance")
        if provenance:
            if provenance["ok"]:
                st.success(f"Provenance check passed · citation coverage "
                           f"{provenance['citation_coverage']:.0%}")
            else:
                st.error("Generated text **rejected**: "
                         + "; ".join(provenance["violations"])
                         + ". The assembled summary was used instead.")
        if result["citations"]:
            st.caption("Sources")
            for citation in result["citations"]:
                locator = citation["locator"]
                link = (f"[{locator}]({locator})" if str(locator).startswith("http")
                        else f"`{locator}`")
                st.caption(f"**[{citation['ref']}]** {citation['title']} — {link}")


# ---------------------------------------------------------------- 1. Assistant
with tabs[0]:
    st.subheader("Assistant")
    st.caption("A request is decomposed into sub-goals, each bound to a tool, then "
               "executed in order. The plan is shown before the reply.")

    examples = {
        "The brief's sample scenario":
            "My 70-year-old father has chronic kidney disease. I want to book a "
            "nephrologist for him. Also, can you summarize latest treatment methods?",
        "Retrieve a medical history": "Summarise my father's medical history.",
        "Book with a named doctor": "Book an appointment with Dr. Arjun Rao for my father.",
        "Add to a patient's history": "Add that my father is allergic to penicillin.",
        "Search only": "What are the latest treatments for type 2 diabetes?",
        "Ambiguity is reported, not guessed": "Book a nephrologist for my brother.",
    }
    picked = st.selectbox("Try a scenario", ["(write my own)"] + list(examples))
    default = "" if picked == "(write my own)" else examples[picked]
    request = st.text_area("Request", value=default, height=90,
                           placeholder="e.g. Summarise my father's history and book him "
                                       "a nephrology appointment.")

    left, right = st.columns([1, 1])
    preview = left.button("Preview the plan", width="stretch")
    run = right.button("Run", type="primary", width="stretch")

    if preview and request.strip():
        plan = agent.preview_plan(request)
        st.caption(f"Planner: **{plan.source}** — {plan.reasoning}")
        st.dataframe(pd.DataFrame([
            {"#": g.index, "sub-goal": g.goal, "tool": g.tool, "args": str(g.args)}
            for g in plan.sub_goals]), hide_index=True, width="stretch")

    if run and request.strip():
        with st.spinner("Planning and executing…"):
            record = agent.handle(request, user_id=user_id)
        st.session_state.history.insert(0, record)
        bump()

    for index, record in enumerate(st.session_state.history):
        st.divider()
        st.markdown(f"**You:** {record['request']}")
        plan = record["plan"]
        st.caption(f"Plan ({plan['source']}): " +
                   " → ".join(f"`{t}`" for t in plan["tool_sequence"]))
        st.dataframe(pd.DataFrame([
            {"#": g["index"], "sub-goal": g["goal"], "tool": g["tool"],
             "status": g["status"]} for g in plan["sub_goals"]]),
            hide_index=True, width="stretch")

        st.markdown(record["reply"])
        source = record["reply_source"]
        if source.startswith("assembled ("):
            st.error(f"The generated reply was **rejected** — {source}")
        else:
            st.caption(f"Reply composed by: **{source}**")

        for result in record["results"]:
            render_result(result)
        st.caption(f"{record['sub_goals_done']}/{record['sub_goals_total']} sub-goals "
                   f"completed · {record['latency_ms']:.0f} ms · run `{record['run_id']}`")
        if index >= 4:
            break

# ----------------------------------------------------------------- 2. Patients
with tabs[1]:
    st.subheader("Patients")
    frame = patients_frame(st.session_state.data_token)
    st.caption(f"{len(frame)} patients ingested from `Datasets/` — records.xlsx "
               "deduplicated, plus every encounter parsed out of the PDFs.")
    st.dataframe(frame, hide_index=True, width="stretch")

    names = {f"{r['name']} ({r['patient_id']})": r["patient_id"]
             for _, r in frame.iterrows()}
    selected = st.selectbox("Patient", list(names))
    patient_id = names[selected]
    patient = db.get_patient(patient_id, DB_PATH)

    columns = st.columns(4)
    columns[0].metric("Encounters", len(db.list_encounters(patient_id, DB_PATH)))
    columns[1].metric("Appointments",
                      len(db.list_appointments(patient_id, db_path=DB_PATH)))
    columns[2].metric("Memory entries", len(db.list_memory(patient_id, DB_PATH)))
    columns[3].metric("Age on record", patient.get("age_on_record") or "—")

    detail, edit = st.columns([2, 1])
    with detail:
        st.markdown("**Contact and identity**")
        st.dataframe(pd.DataFrame([{
            "field": k, "value": patient.get(k) or "—"} for k in
            ("dob", "gender", "phone", "email", "address", "mrn")]),
            hide_index=True, width="stretch")
        if patient.get("summary"):
            st.markdown("**Intake summary** *(records.xlsx)*")
            st.info(patient["summary"])

        st.markdown("**Encounters**")
        encounters = db.list_encounters(patient_id, DB_PATH)
        if not encounters:
            st.caption("No clinical documents were parsed for this patient.")
        for encounter in encounters:
            label = (f"{encounter.get('encounter_date') or 'undated'} — "
                     f"{encounter.get('chief_complaint') or 'no chief complaint'} "
                     f"({encounter['source_file']} p{encounter['pages']})")
            with st.expander(label):
                diagnoses = encounter["diagnoses"]
                st.markdown("**Diagnoses:** " + ("; ".join(
                    f"{d['label']}" + (f" ({d['code']})" if d.get("code") else "")
                    for d in diagnoses) if diagnoses else "none coded"))
                st.markdown("**Medications:** "
                            + ("; ".join(encounter["medications"]) or "none recorded"))
                st.markdown("**Vitals:** " + (", ".join(
                    f"{k} {v}" for k, v in encounter["vitals"].items()) or "none recorded"))
                for field in ("subjective", "objective", "assessment", "plan"):
                    if encounter.get(field):
                        st.markdown(f"**{field.title()}**")
                        st.caption(encounter[field])

        st.markdown("**Long-term memory**")
        memory = db.list_memory(patient_id, DB_PATH)
        st.dataframe(pd.DataFrame(memory)[["kind", "text", "source", "ts"]]
                     if memory else pd.DataFrame(columns=["kind", "text", "source", "ts"]),
                     hide_index=True, width="stretch")

        edits = db.list_record_edits(patient_id, DB_PATH)
        if edits:
            st.markdown("**Edit history**")
            st.dataframe(pd.DataFrame(edits)[
                ["ts", "field", "old_value", "new_value", "author"]],
                hide_index=True, width="stretch")

    with edit:
        st.markdown("**Add or update history**")
        st.caption("Structured fields are versioned in `record_edits`; everything else "
                   "is appended to long-term memory. Ingested clinical notes are never "
                   "overwritten.")
        with st.form("update_record"):
            field = st.selectbox("Field",
                                 sorted(STRUCTURED_FIELDS | set(MEMORY_FIELDS)))
            value = st.text_input("Value")
            note = st.text_input("Note (optional)")
            if st.form_submit_button("Save", width="stretch"):
                from carecompass.tools import update_record
                from carecompass.tools.base import ToolContext

                context = ToolContext(db_path=DB_PATH, llm=None, user_id=user_id)
                context.patient_id = patient_id
                result = update_record(context, field=field, value=value, note=note)
                if result.ok:
                    st.success(result.summary)
                    bump()
                else:
                    st.error(result.data.get("needs") or result.summary)

# ------------------------------------------------- 3. Doctors & Appointments
with tabs[2]:
    st.subheader("Doctors & appointments")
    st.caption("The roster and calendar are synthetic — the brief supplies no schedule "
               "data. Slot ids are stable across runs; the dates roll forward from the "
               "day the database was seeded.")

    counts = db.slot_counts(DB_PATH)
    appointments = db.list_appointments(db_path=DB_PATH)
    confirmed = [a for a in appointments if a["status"] == "Confirmed"]
    columns = st.columns(4)
    columns[0].metric("Doctors", len(db.list_doctors(db_path=DB_PATH)))
    columns[1].metric("Slots available", counts.get("available", 0))
    columns[2].metric("Slots booked", counts.get("booked", 0))
    columns[3].metric("Confirmed appointments", len(confirmed))

    with db.connect(DB_PATH) as connection:
        by_day = pd.DataFrame([dict(r) for r in connection.execute(
            "SELECT slot_date, SUM(status='available') AS available,"
            " SUM(status='booked') AS booked, SUM(status='blocked') AS blocked"
            " FROM slots GROUP BY slot_date ORDER BY slot_date").fetchall()])

    if len(by_day):
        st.markdown("**Availability by day**")
        chart = (
            alt.Chart(by_day)
            .mark_bar(color=series_colour(), cornerRadiusTopLeft=4,
                      cornerRadiusTopRight=4, size=18)
            .encode(
                x=alt.X("slot_date:O", title=None,
                        axis=alt.Axis(labelAngle=-45, grid=False)),
                y=alt.Y("available:Q", title="Slots available",
                        axis=alt.Axis(grid=True, tickCount=5)),
                tooltip=[alt.Tooltip("slot_date:O", title="Date"),
                         alt.Tooltip("available:Q", title="Available"),
                         alt.Tooltip("booked:Q", title="Booked"),
                         alt.Tooltip("blocked:Q", title="Blocked")],
            ).properties(height=220)
        )
        st.altair_chart(chart, width="stretch")
        with st.expander("Table view"):
            st.dataframe(by_day, hide_index=True, width="stretch")

    doctor_view, appointment_view = st.columns(2)
    with doctor_view:
        st.markdown("**Doctor view**")
        specialty = st.selectbox("Specialty", ["All"] + list(SPECIALTIES))
        doctors = db.list_doctors(None if specialty == "All" else specialty, DB_PATH)
        st.dataframe(pd.DataFrame(doctors)[["doctor_id", "name", "specialty", "clinic"]],
                     hide_index=True, width="stretch")
        if doctors:
            picked_doctor = st.selectbox(
                "Calendar for", [d["name"] for d in doctors])
            doctor_id = next(d["doctor_id"] for d in doctors
                             if d["name"] == picked_doctor)
            their_slots = db.find_slots(doctor_id=doctor_id, limit=20, db_path=DB_PATH)
            st.caption(f"Next {len(their_slots)} available slots")
            st.dataframe(pd.DataFrame(their_slots)[["slot_id", "slot_date", "slot_time"]]
                         if their_slots else pd.DataFrame(
                             columns=["slot_id", "slot_date", "slot_time"]),
                         hide_index=True, width="stretch")
            booked_for = db.list_appointments(doctor_id=doctor_id, db_path=DB_PATH)
            st.caption(f"{len(booked_for)} appointment(s) on this doctor's list")
            if booked_for:
                st.dataframe(pd.DataFrame(booked_for)[
                    ["appointment_id", "patient_name", "slot_date", "slot_time", "status"]],
                    hide_index=True, width="stretch")

    with appointment_view:
        st.markdown("**Appointment tracking**")
        if appointments:
            frame = pd.DataFrame(appointments)[
                ["appointment_id", "patient_name", "doctor_name", "specialty",
                 "slot_date", "slot_time", "status", "booked_by"]]
            st.dataframe(frame, hide_index=True, width="stretch")
            active = [a["appointment_id"] for a in confirmed]
            if active:
                to_cancel = st.selectbox("Cancel an appointment", active)
                if st.button("Cancel", width="stretch"):
                    if db.cancel_appointment(to_cancel, DB_PATH):
                        st.success(f"{to_cancel} cancelled; the slot is available again.")
                        bump()
                        st.rerun()
                    else:
                        st.warning("That appointment is not active.")
        else:
            st.caption("No appointments yet. Book one from the Assistant tab.")

# --------------------------------------------------------- 4. Medical Search
with tabs[3]:
    st.subheader("Medical information search")
    st.caption("MedlinePlus and PubMed — both National Library of Medicine services, "
               "both keyless. Answers are labelled live, cached, or snapshot.")

    topic = st.text_input("Condition", value="chronic kidney disease")
    if st.button("Search", type="primary"):
        with st.spinner("Querying MedlinePlus and PubMed…"):
            from carecompass.tools.search import narrow_term

            term = narrow_term(topic)
            st.session_state.last_search = {
                "term": term,
                "medline": search_medlineplus(term, retmax=4),
                "pubmed": search_pubmed(f"{term} treatment", retmax=4),
                "at": datetime.now().strftime("%H:%M:%S"),
            }

    found = st.session_state.last_search
    if found:
        origins = {found["medline"].get("origin"), found["pubmed"].get("origin")}
        st.caption(f"“{found['term']}” · retrieved {found['at']} · "
                   f"source: {', '.join(sorted(o for o in origins if o))}")
        if "fixture" in origins:
            st.warning("Served from the bundled offline snapshot — the live lookup "
                       "failed. These results are not current.")
        medline_column, pubmed_column = st.columns(2)
        with medline_column:
            st.markdown("**MedlinePlus health topics**")
            for result in found["medline"]["results"]:
                with st.expander(result["title"]):
                    if result["also_called"]:
                        st.caption(f"Also called: {result['also_called']}")
                    st.write(result["summary"][:1500])
                    st.caption(f"[{result['url']}]({result['url']}) — "
                               f"{result['organization']}")
            if found["medline"]["error"]:
                st.error(found["medline"]["error"])
        with pubmed_column:
            st.markdown("**PubMed — reviews and guidelines, last 5 years**")
            for article in found["pubmed"]["results"]:
                st.markdown(f"**{article['title']}**")
                st.caption(f"{article['journal']} · {article['date']} · "
                           f"PMID [{article['pmid']}]({article['url']})")
            if found["pubmed"]["error"]:
                st.error(found["pubmed"]["error"])
        st.info(DISCLAIMER)

# ------------------------------------------------------------- 5. Evaluation
with tabs[4]:
    st.subheader("Evaluation")
    st.caption("Planning, booking and the provenance guard need no API key — and they "
               "are the measures that say whether the agent worked, rather than how it "
               "read.")

    if st.button("Run the offline evaluation", type="primary"):
        with st.spinner("Scoring…"):
            st.session_state.eval = {
                "planning": ev.evaluate_planning(agent),
                "booking": ev.evaluate_booking(agent),
                "guard": ev.run_provenance_control(),
            }
            bump()

    results = st.session_state.get("eval")
    if results:
        planning_frame, planning = results["planning"]
        booking_frame, booking = results["booking"]
        guard_frame, guard = results["guard"]

        columns = st.columns(4)
        columns[0].metric("Plan accuracy",
                          f"{planning['exact_sequence_accuracy']:.0%}",
                          help=f"{planning['cases']} cases, exact tool sequence")
        columns[1].metric("Booking success", f"{booking['booking_success_rate']:.0%}",
                          help="Verified against the database, not the wording")
        columns[2].metric("Double bookings", booking["double_bookings"])
        columns[3].metric("Guard accuracy", f"{guard['accuracy']:.0%}",
                          help="Six deliberately wrong answers, one right one")

        st.markdown("**Planning — per tool**")
        st.dataframe(planning["per_tool"], hide_index=True, width="stretch")
        with st.expander("Planning cases"):
            st.dataframe(planning_frame[["request", "expected", "actual",
                                         "exact_match", "dependencies_ok", "note"]],
                         hide_index=True, width="stretch")
        st.markdown("**Booking**")
        st.dataframe(booking_frame[["request", "expected", "booked", "appointment_id",
                                    "slot", "checks_failed", "pass"]],
                     hide_index=True, width="stretch")
        st.markdown("**Provenance guard — negative control**")
        st.dataframe(guard_frame, hide_index=True, width="stretch")

    st.divider()
    st.markdown("**Per-module performance** — every tool call against this database")
    modules = ev.module_performance(DB_PATH)
    if len(modules):
        st.dataframe(modules, hide_index=True, width="stretch")
        chart = (
            alt.Chart(modules)
            .mark_bar(color=series_colour(), cornerRadiusTopRight=4,
                      cornerRadiusBottomRight=4, size=18)
            .encode(
                x=alt.X("success_rate:Q", title="Success rate (%)",
                        scale=alt.Scale(domain=[0, 100]),
                        axis=alt.Axis(grid=True, tickCount=5)),
                y=alt.Y("tool:N", title=None, sort="-x", axis=alt.Axis(grid=False)),
                tooltip=[alt.Tooltip("tool:N", title="Tool"),
                         alt.Tooltip("calls:Q", title="Calls"),
                         alt.Tooltip("successes:Q", title="Successes"),
                         alt.Tooltip("success_rate:Q", title="Success rate (%)"),
                         alt.Tooltip("avg_latency_ms:Q", title="Avg latency (ms)")],
            ).properties(height=28 * len(modules) + 40)
        )
        labels = chart.mark_text(align="left", dx=6, fontSize=12).encode(
            text=alt.Text("success_rate:Q", format=".0f"), color=alt.value("#52514e"))
        st.altair_chart(chart + labels, width="stretch")
        st.caption("Rates below 100% are expected — the booking evaluation deliberately "
                   "includes requests that must be refused.")
    else:
        st.caption("No tool calls logged yet. Run a request on the Assistant tab.")

    st.divider()
    st.caption("The QAEvalChain sections need an API key and are written by "
               "`scripts/run_eval.py` into `reports/evaluation.md`.")

# --------------------------------------------------------- 6. Memory & Logs
with tabs[5]:
    st.subheader("Memory and logs")

    st.markdown("**The agent graph**")
    st.caption("Read back off the compiled LangGraph object, so this cannot drift from "
               "what actually executes.")
    graph = agent.plan_graph()
    graph_column, memory_column = st.columns([1, 1])
    with graph_column:
        st.code("\n".join(graph["edges"]), language="text")
    with memory_column:
        st.markdown("**Session memory**")
        if len(agent.memory):
            st.dataframe(pd.DataFrame(agent.memory.turns)[
                ["message", "patient_id", "tools"]], hide_index=True, width="stretch")
        else:
            st.caption("No turns yet this session.")
        st.markdown("**Long-term memory (all patients)**")
        all_memory = db.list_memory(db_path=DB_PATH)
        st.dataframe(pd.DataFrame(all_memory)[["patient_id", "kind", "text", "source"]]
                     if all_memory else pd.DataFrame(
                         columns=["patient_id", "kind", "text", "source"]),
                     hide_index=True, width="stretch")

    st.divider()
    st.markdown("**Planning breakdowns and traces**")
    if not st.session_state.history:
        st.caption("Run a request on the Assistant tab to see its trace here.")
    for record in st.session_state.history[:5]:
        with st.expander(f"`{record['run_id']}` — {record['request'][:80]}"):
            st.caption(f"Planner **{record['planner_source']}** · reply "
                       f"**{record['reply_source']}** · {record['latency_ms']:.0f} ms")
            st.dataframe(pd.DataFrame([
                {"#": g["index"], "sub-goal": g["goal"], "tool": g["tool"],
                 "status": g["status"], "args": str(g["args"])}
                for g in record["plan"]["sub_goals"]]),
                hide_index=True, width="stretch")
            st.caption("Trace")
            st.dataframe(pd.DataFrame([
                {"step": e["step"], "detail": e["detail"],
                 "ms": e["latency_ms"]} for e in record["trace"]]),
                hide_index=True, width="stretch")

    st.divider()
    st.markdown("**Tool usage log** — success and failure across tasks")
    logs = db.list_tool_logs(200, DB_PATH)
    if logs:
        frame = pd.DataFrame(logs)
        frame["ok"] = frame["ok"].map({1: "✅", 0: "⚠️"})
        st.dataframe(frame[["ts", "run_id", "tool", "ok", "sub_goal", "latency_ms"]],
                     hide_index=True, width="stretch")
    else:
        st.caption("No tool calls logged yet.")
    st.caption(f"Full traces are appended to `logs/agent_runs.jsonl`. "
               f"Database: `{DB_PATH.name}` · {date.today().isoformat()}")
