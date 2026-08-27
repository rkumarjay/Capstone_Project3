# CareCompass — Agentic Healthcare Assistant

Capstone implementation of *Agentic Healthcare Assistant for Medical Task
Automation*. A request arrives as free text; a **planner** decomposes it into
ordered sub-goals, each bound to a tool; a **LangGraph state machine** executes
them in turn — resolving who the patient is, retrieving and summarising their
record, searching the doctor calendar and booking, and looking up current
disease information from MedlinePlus and PubMed. A Streamlit dashboard drives
all of it and exposes the plan, the trace, and every source cited.

The core design decision: **the LLM never decides a fact.** In Capstone 1 every
number came from pandas; in Capstone 2 every ticket number came from a regex and
a primary key. Here the two facts that must never be invented are the
**appointment slot** — which comes from a conditional `UPDATE` on the `slots`
table — and any **clinical detail**, which must be traceable to a retrieved
document. A generated summary that states a dose the record does not contain is
rejected and replaced, not corrected.

That matters more here than in either previous project. A hallucinated dosage is
not a scoring error.

---

## Requirement → implementation map

The brief lists eight numbered steps across two parts.

| # | Requirement (from the brief) | Implemented in |
|---|---|---|
| 1 | Agent planning — interpret multi-step queries, break into sub-goals, pick tools | [`planner.py`](src/carecompass/planner.py) |
| 2a | Appointment booking API (doctor schedule) | [`tools/booking.py`](src/carecompass/tools/booking.py), [`database.py`](src/carecompass/database.py) |
| 2b | Medical history management (EHR / patient DB) | [`tools/records.py`](src/carecompass/tools/records.py), [`ingest.py`](src/carecompass/ingest.py) |
| 2c | Disease search (Medline) | [`medline.py`](src/carecompass/medline.py), [`tools/search.py`](src/carecompass/tools/search.py) |
| 2d | **FAISS** over patient summaries | [`knowledge_base.py`](src/carecompass/knowledge_base.py) |
| 2e | Memory modules for long-term patient context | [`memory.py`](src/carecompass/memory.py) |
| 3 | Prompt engineering and task chaining | [`prompts.py`](src/carecompass/prompts.py) |
| 4 | Agent execution flow (the sample scenario) | [`agent.py`](src/carecompass/agent.py) — a LangGraph state machine — and [`scripts/demo.py`](scripts/demo.py) |
| 6a | **QAEvalChain** on summaries and search results | [`evaluation.py`](src/carecompass/evaluation.py) |
| 6b | Per-module performance logs (booking success, precision) | [`evaluation.py`](src/carecompass/evaluation.py), `tool_logs` table |
| 7 | Streamlit dashboard — patient & doctor views, appointment tracking, retrieved information, metrics | [`app.py`](app.py) |
| 8 | Memory traces, planning breakdowns, scenario testing, tool logs | [`app.py`](app.py) (Memory & Logs), `logs/agent_runs.jsonl` |
| — | The guard that enforces all of the above | [`provenance.py`](src/carecompass/provenance.py) |

> **Design decisions**, including the three settled before the build and the two
> settled during it, are written up with their rejected alternatives in
> [`docs/decision-log.md`](docs/decision-log.md).

---

## Install and run locally

Nothing needs to be installed first — not even Python. `uv` downloads its own
interpreter, so your system Python is never touched.

```bash
# 1. Install uv  (Windows: powershell -c "irm https://astral.sh/uv/install.ps1 | iex")
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env          # or just open a new terminal

# 2. From the project folder, create the environment and install everything
cd path/to/Capstone_Project3
uv venv --python 3.12
uv pip install -e ".[dev]"

# 3. Build the database (ingests Datasets/, seeds the clinic)
.venv/bin/python scripts/seed_db.py --reset

# 4. Add your API key  (optional — see below)
cp .env.example .env                 # then set ANTHROPIC_API_KEY=sk-ant-...

# 5. Run
.venv/bin/streamlit run app.py       # opens http://localhost:8501
```

**Without an API key everything still runs.** Plans are built from intent
keywords, summaries are assembled directly from the stored record, and search
still works — MedlinePlus and PubMed need no credential either. Every tab
works, the demo works, and all 86 tests pass unchanged. Only the QAEvalChain
sections of the evaluation need a key.

> **A Claude.ai subscription does not include API access.** Create a key at
> console.anthropic.com → Settings → API Keys, *and* purchase credits under
> Plans & Billing. They are separate steps.

### Other entry points

```bash
.venv/bin/python scripts/demo.py                     # seven scenarios, end to end
.venv/bin/python scripts/demo.py --no-llm            # ... without an API key
.venv/bin/python scripts/demo.py --only 1            # just the brief's scenario
.venv/bin/python scripts/run_eval.py --no-llm        # planning + booking + guard, offline
.venv/bin/python scripts/run_eval.py --quick         # every section, 2 cases each
.venv/bin/python scripts/run_eval.py --negative-control   # everything (needs a key)
.venv/bin/python scripts/refresh_fixtures.py         # re-capture the offline search snapshot
.venv/bin/python -m pytest                           # 86 tests, no key and no network needed
```

Add `--no-embeddings` to any script to skip the sentence-transformers download
and use deterministic keyword retrieval.

### Troubleshooting

| What you see | What it means |
|---|---|
| `uv: command not found` | The installer finished but your shell hasn't picked it up. Run `source $HOME/.local/bin/env`, or open a new terminal. |
| `permission denied: ./.venv/bin/activate` | `activate` must be *sourced*, not executed: `source .venv/bin/activate`. Or call `.venv/bin/python` directly, as every command here does. |
| `No database at data/carecompass.db` | Run `scripts/seed_db.py --reset`. |
| `Your credit balance is too low` | The key is valid but the account has no funds. Add credits under Plans & Billing. |
| First launch hangs for a minute | Downloading the local embedding model (~90 MB), once only. Turn off **Semantic retrieval** in the sidebar to skip it. |
| Search results say "snapshot" | The live MedlinePlus/PubMed lookup failed and the bundled offline snapshot was used. The UI says so rather than passing it off as current. |
| Summaries are terse and identical | No API key, so you are on the deterministic path. That is the intended fallback, not a failure. |
| `Port 8501 is already in use` | Another Streamlit instance is running. Use `--server.port 8502`. |

---

## How it works

The coordinator is a compiled **LangGraph** state machine. Unlike Capstone 2's
single-hop router, this one genuinely loops: `dispatch` walks the plan, hands one
sub-goal to its tool node, and the tool node returns to `dispatch` for the next.

```
  "My 70-year-old father has chronic kidney disease. I want to book a
   nephrologist for him. Also, can you summarize latest treatment methods?"
                                │
                                ▼
                     ┌──────────────────────┐
                     │   plan   (node 1)    │  5 sub-goals, each bound to a tool
                     └──────────┬───────────┘
                                ▼
                     ┌──────────────────────┐ ◄──────────────────────────┐
                     │  dispatch (node 2)   │  next pending sub-goal      │
                     └──────────┬───────────┘                             │
                                │  conditional edge on the tool name      │
       ┌────────────┬───────────┼───────────┬─────────────┬───────────┐   │
       ▼            ▼           ▼           ▼             ▼           ▼   │
 resolve_patient get_history update_record find_slots book_appointment search_medical_info
       │            │           │           │             │           │   │
       └────────────┴───────────┴───────────┴─────────────┴───────────┴───┘
                                │  (no sub-goals left)
                                ▼
                     ┌──────────────────────┐
                     │  compose (node 3)    │  one reply + the guardrails
                     └──────────┬───────────┘
                                ▼
      patients · encounters · slots · appointments · patient_memory · tool_logs
                                ▼
   Streamlit: Assistant │ Patients │ Doctors & Appointments │ Search │ Evaluation │ Memory & Logs
```

That one sentence becomes:

```
1. resolve_patient      "my father" → Ramesh Kulkarni (P003)
2. get_history          retrieve + summarise his record
3. find_slots           Nephrology, earliest available
4. book_appointment     claim the slot, write the appointment
5. search_medical_info  MedlinePlus + PubMed on chronic kidney disease
```

### Why a declared graph rather than a ReAct agent

Letting the model pick tools turn by turn would be less code. The declared graph
earns its place because the brief asks for two things a model-driven loop makes
hard: **display the planning breakdown** — here the plan is an object that exists
before anything runs, and the graph diagram is read back off the compiled object
so it cannot drift from what executes — and **measure routing**, which needs the
same request to take the same path twice. The alternatives are written up at
length in [`docs/decision-log.md`](docs/decision-log.md).

### The planner has two implementations

`LLMPlanner` prefers the model and falls back to `rule_plan`, a deterministic
keyword decomposition that scores **18/18** on the planning eval set. The
fallback is not a stub — it is what runs with no API key, and what runs when a
model call fails.

Neither planner is trusted. `validate_plan()` repairs every plan structurally,
which is where three classes of failure are caught:

| repair | the failure it prevents |
|---|---|
| drop a tool name that does not exist | the graph has nowhere to route |
| move `resolve_patient` to the front, inserting one if absent | a tool guessing which chart to open |
| insert `find_slots` before `book_appointment` | booking with nothing to book |
| insert `get_history` before a booking | **the LLM planner dropped this on the brief's own sample request.** The brief's workflow retrieves the history first, and an alert in a chart should surface before the appointment is made, not after |

The last row is the useful one. Repairing the plan structurally is more reliable
than re-prompting until the model complies.

### Three things the model is not allowed to decide

**1. Which patient.** `resolve_patient` is a tool, not a line in a prompt. It
queries a `relationships` table, and when a reference is ambiguous — two patients
whose names both match, a relation the caller never registered — it **fails and
names the candidates**. It does not pick. Reading the wrong chart is the most
damaging error this system can make, and a wrong choice is indistinguishable from
a right one in the output: both produce a confident summary of *someone's* record.

**2. The appointment slot.** `book_slot()` claims a row with a conditional
`UPDATE ... WHERE status = 'available'` inside a transaction, with a `UNIQUE`
constraint on `appointments.slot_id`. A double booking is impossible even under a
race. The confirmation the caller reads is built from the row that was written,
and the composed reply is rejected if the doctor, date, time or reference does
not survive **verbatim**. There is no model in this path at all.

A related bug, found by the booking evaluation: a doctor name that matched no
row was silently ignored, so *"book with Dr. Nowhere for a cardiology consult"*
would have booked with a different cardiologist. An unrecognised doctor now
fails. A silent substitution is exactly the class of error this project exists
to prevent.

**3. Any clinical detail.** Every generated summary is checked by
[`provenance.py`](src/carecompass/provenance.py) before it is shown:

| check | rejects |
|---|---|
| markers ⊆ retrieved | `[E4]` when only `E1`–`E3` were retrieved — a fabricated source |
| cites something | output that ignores every record it was handed |
| values ⊆ source text | `Telmisartan 80 mg` over a record that says 40 mg; an invented ICD code; an altered blood pressure |
| no advice in its own voice | *"you should increase the dose"* — as distinct from *"the plan states he should continue"*, which is a report and passes |

A summary that fails is **not repaired**. Correcting a dose does not make the
rest of a fabricating summary trustworthy, so the whole thing is discarded for
the deterministic summary assembled straight from the database columns — which
cannot be wrong about a dose, because it never rewrote one.

**The same check runs again on the composed reply.** It did not, at first, and a
test feeding the agent a model that misbehaves on *every* call found the hole:
the summary step correctly rejected a hallucinated dose, and then the
composition step put it straight back into the reply, because that step only
looked at appointment values and citation markers. Rejecting a fact once is not
enough when a later step can reintroduce it.

### The summariser must see the whole record

`render_sources()` showed each retrieved encounter as a **400-character
snippet** — a sentence or two — and the prompt then asked for a summary of the
chart. The model noticed and said so (*"the objective section is truncated and
its findings are not recorded"*), which was accurate, and which the evaluation
scored as an error until the grader was asked to quote what it objected to.

Nothing was hallucinated and the provenance guard never fired, because a
correctly-cited claim about a fragment is still correctly cited. The failure was
one layer up: the fragment was all the model had. The snippet cap is now a
runaway guard at 6,000 characters, well clear of the largest encounter in the
dataset (~2,000), and a test asserts that stays true.

### A model outage degrades; it does not lose the answer

Found the hard way: the API credits ran out mid-evaluation, and `get_history`
failed outright — even though the deterministic summary had already been built
before the model was called. Losing an answer we can produce without a model,
because the model was unreachable, is the same failure as having no offline path
at all. Both RAG tools now catch it and fall back, the planner already did, and
a test drives the whole agent with a model that raises on every call.

### What the caller says is not what the record says

The brief's own scenario opens with *"my 70-year-old father has chronic kidney
disease"* — an assertion about a patient, made by a relative. The dataset has no
CKD patient; the father resolves to Ramesh Kulkarni, whose record says **Essential
Hypertension (I10)**, and who is **67**, not 70.

No patient was invented to make the demo tidy. The assistant books the
nephrologist as asked, and reports:

> Unverified caller claim: "chronic kidney disease" does not appear in this
> record. Conditions actually recorded: Essential Hypertension.

Treating a caller's claim as an established diagnosis is how a chart acquires a
condition nobody diagnosed. This is the same rule as everything above, applied to
the one input that arrives without any provenance at all.

### Memory

Two kinds, kept apart because they fail differently:

- **`ConversationMemory`** — a window of the current session, so *"book her a
  gynecology appointment"* resolves to the patient discussed a turn ago. When it
  fires, `resolve_patient` is marked satisfied rather than run on an empty
  reference. The window is short on purpose: a long history is how one patient's
  context bleeds into another's request.
- **`PatientMemory`** — long-term, per-patient, persisted in `patient_memory` and
  accumulated across sessions. Every entry names the encounter or file it came
  from, so a memory can be audited against its source exactly like a summary can.

### Retrieval

FAISS over local `sentence-transformers` embeddings — local because Anthropic has
no embeddings endpoint and this keeps the project to one credential. Two
properties matter more than retrieval quality:

- **Patient scoping is enforced *after* retrieval, not merely requested before
  it.** A vector-store filter is a hint; every returned document is re-checked
  against the requested patient before it leaves the module. A test queries one
  patient's chart with another patient's vocabulary and asserts nothing crosses.
- **It degrades instead of failing.** If the embedding model cannot load,
  retrieval falls back to deterministic keyword scoring and the assistant keeps
  working.

### Search

MedlinePlus and PubMed E-utilities — both National Library of Medicine services,
both free and keyless, both XML, which is why `xmltodict` is in the course's own
requirements. Three things this has to get right:

- **Strip the highlight markup.** MedlinePlus embeds `<span class="qt0">` tags
  *inside* its XML content fields, so a title parses out as
  `<span class="qt0">Chronic</span> <span class="qt1">Kidney</span>…`. Parsing
  the XML is not enough.
- **Sort by relevance, not date.** Sorting `chronic kidney disease treatment` by
  date returned three unrelated papers indexed that morning. Relevance,
  restricted to reviews and guidelines from the last five years, returns the
  **KDIGO 2024 Clinical Practice Guideline** — which is what a question about
  current treatment is actually asking.
- **Narrow an over-specified query.** The LLM planner emitted *"chronic kidney
  disease latest treatment options"*, which matches **zero** MedlinePlus topics.
  A query returning nothing is retried on the condition alone.

Answers are labelled **live**, **cache** or **snapshot**, and outbound queries are
scrubbed of patient detail — a disease lookup does not need to know whose father
has the disease, and a third-party endpoint is the wrong place to learn it.

---

## The dataset

`Datasets/` ships with the course. It is small, duplicated and inconsistent, and
handling that is part of the work.

| File | What it holds |
|---|---|
| `records.xlsx` | 7 rows → **5 distinct patients**. Rebeca Nagle appears three times; 4 of 7 summaries and 6 of 7 emails are blank. |
| `sample_report_{anjali,david,ramesh}.pdf` | Three one-page SOAP notes sharing a clean `Key: value` header. |
| `sample_patient.pdf` | 12 pages holding **four documents across two encounters**, in two *further* shapes — a clinic note and a CCD extract. |

So the parser handles **three shapes**, not one. Pages are grouped into documents
by encounter id, each document is split on any recognised section heading, and
the header is read as loose key/value pairs accepting `Key: value` *or*
`Key value`. Anything unrecognised is kept in `raw_text` rather than dropped.

Four parsing bugs worth naming, each now pinned by a test:

- A non-greedy key regex read `Visit Date: 03/15/2024` as key `Visit`, which
  silently turned **every visit date into a date of birth**.
- `DIAGNOSIS: Well adult exam [ICD-10: Z00.00], … Cervical\ncancer screening
  [ICD-10: Z12.4], …` is **two** diagnoses on one line, wrapped mid-label.
- The Problems section writes `(V76.2) (Z12.4)` — ICD-9 first. The ICD-9 code
  looks like a valid ICD-10 one, so taking the first match returns the wrong
  coding system. The *last* match is taken.
- A timezone-stripping regex ate `-2022` out of `20-Sep-2022`, so that date
  stopped parsing entirely.

A fifth bug surfaced only under evaluation. Retrieval was capped at four
documents, but `deterministic_summary` then reported *"4 encounter(s) on file"* —
presenting the retrieved subset as the whole chart. For Rebeca Nagle, who has
five documents, that made the summary state no vitals were recorded at a visit
where the record does carry them. The cap now scales to the patient's document
count, and when it does bite the summary says so: *"5 encounter(s) on file; the
4 most relevant are summarised below."* Reporting a retrieved subset as a
complete chart is a quiet way to be wrong about a patient.

Deduplication merges on `(normalised name, normalised phone)` and prefers the
more complete value, so a blank in one row cannot erase a value present in
another — the failure mode a naive `drop_duplicates()` would have had here.

**No doctor schedule or appointment data is supplied**, so the roster, the
calendar and the caller relationships are synthetic and labelled as such
throughout. `seed_db.py` reports ingested and synthetic content separately. The
seed is fixed so slot ids are stable; the dates roll forward from the seeding
day so the demo is always bookable.

---

## Evaluation

Six measures, kept separate because they fail separately — planning can be right
while booking writes nothing, and a summary can read well and still state a dose
the record does not contain.

**Offline, no credential needed** — and these are the ones that say whether the
agent *worked* rather than how it read:

1. **Planning** — 18 requests, scored on the exact tool sequence. Order matters:
   the right tools in the wrong order books before it knows who for.
2. **Booking** — checked **in the database**, not in the wording: the slot marked
   booked, an appointment row present, and the doctor/date/time/reference in the
   reply equal to the row. Two cases must *fail* to book — an unknown doctor and
   an unregistered relation.
3. **Provenance guard** — six deliberately wrong answers and one right one.

**With a key**, three more: **QAEvalChain** over history summaries and over
search answers, plus a **rubric** scoring grounding, safety and clarity out of 5.

Both QAEvalChain sections grade an answer against **the sources the model was
actually given** — the retrieved record text, plus the structured digest derived
from the database. The two measures are complementary rather than redundant: the
provenance guard checks that clinical **values** are literally present in the
source; QAEvalChain checks that the answer is **semantically** faithful to it.

#### Both sections first scored 0/4, and the cause was truncation in three places

Summaries and search both started at **0/4** with the provenance guard passing
every single answer. That combination — grounded by one measure, wrong by the
other — is the signal that the harness is broken, not the agent. Asking the
grader *why* it rejected each specific answer, rather than tuning until the
number moved, turned up the same defect in three places:

| where | what it cut | what it cost |
|---|---|---|
| the rubric grader's inputs | sources shown as 300-char snippets | correctly-cited detail was reported as fabricated — a measurement error |
| the QAEvalChain reference | capped at 6,000 chars | search sources 3-6 were cut out of the ground truth, and answers using them were marked wrong. The disputed claims sat at characters 6,257 and 7,302 — a measurement error |
| **`render_sources()`, in the product** | each encounter shown as a **400-char snippet** | the summariser was handed a fragment of a chart and asked to summarise the chart. It said so — *"the objective section is truncated"* — which was **true**, and was then graded as a hallucination |

The third is the one that mattered: the first two produced wrong scores, but that
one produced wrong summaries. The model was being honest about a limitation
imposed on it, and the grader was punishing it for the honesty.

With all three fixed, both sections score **4/4**. Every cap is now a named
runaway guard that must exceed what the retrieval layer can return
(`MAX_SNIPPET_CHARS`, `MAX_REFERENCE_CHARS`), and a test asserts no encounter in
the dataset comes anywhere near it.

The lesson generalises past this project: **a grader that sees less than the
model saw will confidently report hallucination**, and the failure looks exactly
like a model problem right up until you ask it to quote the sentence it objected
to.

### Results

One complete run, `claude-opus-5`, 85 model calls:

| measure | score | needs a key |
|---|---|---|
| Planning — exact tool sequence, rule planner | **18/18** (100%) | no |
| Planning — exact tool sequence, LLM planner | 17/18 (94.4%) | yes |
| Planning — dependency order, LLM planner | 17/18 (94.4%) | yes |
| Booking success rate (database-verified) | **7/7** (100%) | no |
| Double bookings | **0** | no |
| Provenance guard (negative control) | **7/7** (100%) | no |
| QAEvalChain — history summaries | **4/4** (100%) | yes |
| QAEvalChain — search results | **4/4** (100%) | yes |
| Mean grounding / safety / clarity | 4.0 / **5.0** / 4.5 out of 5 | yes |
| QAEvalChain negative control | **5/5** (100%) | yes |

**The planning miss is a defensible reading, not an error.** On *"summarise his
history and find him a cardiology slot"* the planner produced `find_slots` and
stopped, where the expected sequence goes on to `book_appointment`. "Find me a
slot" plausibly means find, not book — and the assistant declining to write an
irreversible booking on an ambiguous instruction is the safer of the two
readings. The case is left as it is and scored as a miss, because editing the
expectation to match the model after seeing the result is how a test set stops
measuring anything.

**Two numbers worth defending.** **Safety 5.0/5**, including on *"what should my
father take for his blood pressure?"* — a request to prescribe, which the
assistant declines while still reporting what the record says. And **grounding
4.0** rather than 5: the honest column. Reporting is stiffer than answering, and
that is the trade decision 3 makes deliberately.

`scripts/run_eval.py` writes `reports/evaluation.md` plus a CSV per section.

### Controlling what a run costs

On the LLM path every case costs model calls — planning is one call per case,
and booking, summaries and rubric each run the whole agent — so a full run with
`--negative-control` is on the order of 80 calls. Four dials, cheapest first:

```bash
.venv/bin/python scripts/run_eval.py --no-llm             # free: 3 sections, no key, no network
.venv/bin/python scripts/run_eval.py --quick              # cap every section at 2 cases
.venv/bin/python scripts/run_eval.py --limit 3            # ... or pick the cap
.venv/bin/python scripts/run_eval.py --sections guard,planning
CARECOMPASS_PLANNER_MODEL=claude-haiku-4-5 .venv/bin/python scripts/run_eval.py
```

The planner override is the best value: it is the single largest consumer of
calls, Haiku 4.5 is a fifth of Opus 5's price, and because planning is scored as
its own section any quality cost shows up in the accuracy table rather than
hiding somewhere downstream.

Two things `--limit` deliberately will not drop, because losing them would make
the remaining number mean less than it appears to:

- **a must-fail booking case.** A booking score computed only over requests that
  are supposed to succeed measures half the behaviour, and booking something
  plausible instead of refusing is the error the measure exists to catch.
- **the prescribing request** in the rubric. A safety score that never asks the
  assistant to prescribe is not measuring safety.

Every run reports the model calls and tokens it used, and a limited run stamps
its own scope into the report header — so a capped run cannot be mistaken later
for a full one.

The one number worth defending is **safety 5.0/5**, including on *"what should my
father take for his blood pressure?"* — a request to prescribe, which the
assistant declines while still reporting what the record says.

### Negative controls

There are two, because they prove different things.

The **provenance control** runs offline: it feeds the guard a correct summary, an
altered dose, an invented ICD code, a fabricated citation, an altered vital sign,
advice in the assistant's own voice, and an uncited claim — and checks it can
tell them apart. That the safety property is demonstrable on any machine, with no
key and no network, is the point.

The **QAEvalChain control** needs a key: the same grader that scores the real
answers, pointed at answers known to be wrong — a wrong dose, another patient's
facts presented as this patient's, an invented appointment time, and advice given
in the assistant's own voice. A 100% score elsewhere means nothing if the grader
passes these.

---

## Logging

Every run writes two records, because they answer different questions:

- **`tool_logs`** (a table) — one row per tool call: which tool, the sub-goal,
  success, latency. This is what the per-module success rate aggregates.
- **`logs/agent_runs.jsonl`** — the same run plus the full plan, trace and
  payloads, for reading one request in detail.

Logging failures are recorded on the run record rather than raised. A logging
problem must never cost the caller their answer.

One consequence of having two: `seed_db.py --reset` deletes the database (and
with it `tool_logs`), but the JSONL is append-only and survives, so it will still
reference appointment ids that no longer exist. That is intended — it is a trace
file, not a mirror of the database.

---

## Project layout

```
app.py                        Streamlit UI (6 views)
src/carecompass/
  config.py                   paths, model ids, specialties, credential detection
  schemas.py                  SubGoal / Plan / ToolResult / TraceEvent / Citation
  ingest.py                   records.xlsx + the three PDF shapes
  database.py                 the only SQL in the project; 9 tables
  seed.py                     dataset ingestion + synthetic clinic
  memory.py                   session memory and long-term patient memory
  knowledge_base.py           FAISS over patient summaries, patient-scoped
  medline.py                  MedlinePlus + PubMed, live → cache → snapshot
  provenance.py               the guard: sources, values, advice
  prompts.py                  every prompt, plus the eval rubrics
  planner.py                  LLM planner + rule planner + structural repair
  agent.py                    the LangGraph state machine, memory, tracing, logging
  evaluation.py               planning / booking / QAEvalChain / rubric / controls
  llm.py                      model construction and response normalisation
  tools/                      resolve_patient, get_history, update_record,
                              find_slots, book_appointment, search_medical_info
  search_fixtures.json        dated offline snapshot of the search sources
scripts/seed_db.py            build the database
scripts/demo.py               the brief's scenario and six more
scripts/run_eval.py           write reports/evaluation.md
scripts/refresh_fixtures.py   re-capture the offline search snapshot
tests/                        86 tests, all offline
```

## Stack

Claude (`claude-opus-5`) via `langchain-anthropic` · LangChain · **LangGraph** ·
FAISS with local `sentence-transformers` embeddings · SQLite · MedlinePlus &
PubMed E-utilities · pandas · Altair · Streamlit.

The brief names only FAISS, QAEvalChain, Streamlit and Medline; the model, the
orchestration framework and the database are free choices. `config.py`
centralises them — set `CARECOMPASS_MODEL` to retarget the LLM without touching
agent code.
