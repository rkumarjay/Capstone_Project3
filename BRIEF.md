# Capstone 3 — Agentic Healthcare Assistant for Medical Task Automation

Starting context for a fresh session. Nothing is built yet: this folder holds the
problem statement, the supplied dataset, and the conventions carried over from
Capstone 1 (InsightForge) and Capstone 2 (TrustLine), both complete.

Source of truth is the PDF in this folder. This file is a summary, not a substitute.

## What the brief asks for

An agentic virtual medical assistant that plans multi-step requests and executes
them through tools. Four capabilities:

- **Book appointments** — slot discovery and scheduling against doctor availability
- **Manage medical records** — add/update structured and unstructured patient history
- **Retrieve medical histories** — LLM summaries of past diagnoses, treatments, alerts
- **Search medical information** — current disease information from trusted external
  sources (the brief names Medline and WHO)

### Part 1 — Agentic system design

1. **Planning and goal decomposition** — a planner interprets a multi-step query,
   breaks it into sequential sub-goals, and picks the tool for each
2. **Tools and memory** — appointment/doctor-schedule API, EHR or patient DB,
   web search; **FAISS** over patient summaries; long-term patient memory
3. **Prompt engineering and task chaining** — per-sub-task prompts, chains for
   summarize → plan → act, patient context injected via memory lookups
4. **Execution flow**, worked example:

   > *"My 70-year-old father has chronic kidney disease. I want to book a
   > nephrologist for him. Also, can you summarize latest treatment methods?"*

   → identify patient and context → retrieve father's history → query doctor
   calendar and book → search and summarize treatments via RAG

   Note this single input requires **two different tools plus a relationship
   lookup** ("my father"), which is the whole point of the planner.

### Part 2 — LLMOps

6. **Evaluation** — QAEvalChain or equivalent on summary and search accuracy;
   per-module performance logs (booking success rate, response precision)
7. **Streamlit dashboard** — patient and doctor views, real-time appointment
   tracking, latest retrieved medical information, evaluation metrics
8. **Memory and logs interface** — memory traces and planning breakdowns,
   interactive scenario testing, tool usage and success/failure logs

## What the dataset actually contains

`Datasets/` (copied from `Capstone_Project1/Datasets/CEP_dataset/`, which is where
the course shipped it — it was never a Capstone 1 asset):

| File | Contents |
|---|---|
| `records.xlsx` | 7 rows × 7 cols: `Phone_number, Email, Name, Age, Gender, Address, Summary`. 4 distinct patients — Rebeca Nagle is duplicated across 3 rows, and 4 of 7 `Summary` / 6 of 7 `Email` cells are empty. **Needs deduplication and null handling.** |
| `sample_report_anjali.pdf` | 1p SOAP note — URI (J06.9), 33F, Pune |
| `sample_report_david.pdf` | 1p SOAP note — Type 2 Diabetes (E11.9), 51M, Bangalore |
| `sample_report_ramesh.pdf` | 1p SOAP note — Essential Hypertension (I10), 65M, Chennai |
| `sample_patient.pdf` | **12p**, different format — a full US clinic record for Rebeca Nagle, with `Patient #`, DOB, PCOS/migraine history. Much richer and messier than the other three. |
| `requirements.txt` | The course's stack: `langchain-ollama`, `langchain_groq`, `langgraph`, `pdf2image`, `pypdf`, `openpyxl`, `faiss-cpu`, `sentence_transformers`, `xmltodict` |

The three one-pagers share a clean structure (Patient / DOB / Gender / Phone /
Address / Visit Date, then Subjective / Objective / Assessment / Plan) and parse
well with `pypdf`. `sample_patient.pdf` does not follow it — plan for two shapes,
or a tolerant parser, not one regex.

**No doctor schedule or appointment data is supplied.** As in Capstone 2, that will
have to be generated; document it as synthetic rather than implying it shipped.

`xmltodict` in the requirements is a hint: MedlinePlus and PubMed/NCBI E-utilities
return XML, and both have free endpoints that need no API key — worth preferring
over Bing Search, which does.

## Conventions carried over from Capstones 1 and 2

Both are complete and scored 100% on their evaluation harnesses. Reuse:

- **Stack** — Claude `claude-opus-5` via `langchain-anthropic`; `uv` + Python 3.12;
  plain `.py` modules, **no Jupyter notebook** (no brief has ever asked for one);
  local `sentence-transformers` + FAISS for embeddings (Anthropic has no embeddings
  endpoint, and this avoids a second API key). Read `Capstone_Project1/README.md`
  and `Capstone_Project2/README.md` before starting.
- **Do not pass `temperature`/`top_p`/`top_k` to `ChatAnthropic`** — Opus 5 rejects
  sampling params with a 400. Thinking is on by default with display "omitted", so
  normalise `AIMessage.content` defensively; it may be a list of blocks, not a str.
  Both projects have a `message_text()` helper for exactly this.
- **`QAEvalChain` moved** — `langchain.evaluation.qa` on 0.3.x,
  `langchain_classic.evaluation.qa` on 1.x. Import with try/except across both.
- **Streamlit** — `use_container_width` is past removal; use `width="stretch"`.
- **The governing principle from both projects: the LLM never decides a fact.**
  In Capstone 1 every number came from pandas; in Capstone 2 every ticket number
  came from a regex and a DB primary key, and generated replies were discarded
  unless they preserved the fact verbatim. Here the equivalents are the
  **appointment slot** (must come from the calendar, never invented) and any
  **clinical detail** in a summary (must be traceable to the retrieved record).
  This matters more here than in either previous project — a hallucinated dosage
  is not a scoring error.
- **Always ship a working no-API-key path.** Capstone 2 runs fully offline on a
  deterministic classifier and templates; a grader running cold never hits a dead
  end. Do the same here.
- **Evaluate with a negative control.** A 100% score is meaningless unless the same
  harness demonstrably rejects a wrong answer. Both projects have one.
- **Verify by looking at rendered output, not by reading code.** Every real bug in
  both projects was found that way — a classifier calling a thank-you a complaint,
  a partial month plotting as a sales collapse, a foreign key silently rejecting
  every insert.

## Decisions already taken (settled 2026-08-26)

These were agreed before the build started. Do not silently revisit them; the
alternatives are recorded so they *can* be revisited deliberately.

> **The rejected options are written up in full in
> [`docs/decision-log.md`](docs/decision-log.md)** — how each works, what it
> costs, when you would actually pick it, and the signal that should make you
> switch. Read that before changing any of the three.

1. **Planner: LangGraph.** An explicit state graph — plan → route → tool →
   observe → loop. The graph doubles as the "planning breakdown" the Part-2 UI
   must display, read back off the compiled graph so the diagram cannot drift
   from what executes.

   *Alternatives, documented for revisit:* a hand-rolled coordinator (shortest
   code, but the plan stays implicit and the trace format must be reinvented); a
   LangChain `AgentExecutor` with native tool-calling (least code, but the plan
   lives inside the model's turns and can only be reconstructed after the fact).

   **Capstone 2 was converted to LangGraph too**, for consistency — see
   `Capstone_Project2/src/trustline/orchestrator.py` for the pattern to copy:
   a `TypedDict` state with `Annotated[list, operator.add]` for trace
   accumulation, nodes as bound methods, a conditional edge for routing, and a
   `plan()` method the UI renders. All 50 of its tests passed the conversion
   unchanged, which is the bar to hold here.

2. **Search: MedlinePlus + PubMed E-utilities.** Free, keyless, XML — which is
   why `xmltodict` is in the course requirements. MedlinePlus is named in the
   brief. Keeps the no-API-key path able to cover search, unlike a keyed
   provider (Tavily/Brave/Bing), which would need a cached-response fallback.

3. **Safety: strict provenance, no advice.** Every clinical claim in a summary
   cites the source record or article. The assistant never gives treatment advice
   in its own voice — it reports what a retrieved record or trusted source says,
   with a standing disclaimer. This is the healthcare analogue of the rule that
   carried Capstones 1 and 2: the LLM never decides a fact. Here the facts that
   must never be invented are the **appointment slot** (from the calendar) and any
   **clinical detail** (traceable to a retrieved document).

## Still open

- Whether the doctor-schedule data is seeded from a fixed seed (as Capstone 2
  does for tickets) or generated per-session.
- Whether patient identity resolution ("my father") is a tool or part of the
  planner prompt.
