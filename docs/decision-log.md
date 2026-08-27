# Decision log — Capstone 3

Three architectural decisions were settled on 2026-08-26, before any code was
written. This file records the options that were **not** chosen, with enough
detail to evaluate them properly later.

The point of writing down rejected options is that a decision you can't re-open
isn't a decision, it's an accident you're stuck with. Each section ends with the
signal that should make you switch.

---

## 1. Agent orchestration

**Chosen: a hand-declared LangGraph state graph.**

### The three options

#### A. Hand-declared LangGraph graph ← chosen

You write the nodes and edges yourself. The model runs *inside* a node; it never
decides what runs next. Routing is a conditional edge over state you control.

```python
graph.add_node("classify", self._node_classify)
graph.add_conditional_edges("route", lambda s: s["route"], {...})
```

- **Strengths.** The plan is a declared object you can read back
  (`graph.get_graph()`), so the UI's "planning breakdown" is generated from what
  actually executes rather than drawn by hand. State reducers
  (`Annotated[list, operator.add]`) let each node append trace events without
  knowing what ran before it. Deterministic: the same input takes the same path.
- **Costs.** Most boilerplate of the three. You must define the state schema up
  front, and every new capability is a node plus edges.
- **Pick it when** the control flow is known in advance and you have to *show*
  it — which is exactly what the Part 2 UI requirement asks for.

#### B. Hand-rolled coordinator

A plain class that calls agents in sequence — what Capstone 2 used originally.

- **Strengths.** Shortest code by a wide margin for simple flows. Zero
  dependencies. Nothing between you and the logic when debugging.
- **Costs.** The plan is implicit in `if`/`else`, so any diagram of it is drawn
  by hand and drifts from reality the moment someone edits the dispatcher. You
  reinvent a trace format, and later a retry policy, and later a state schema —
  arriving at a worse version of LangGraph by increments.
- **Pick it when** the flow is genuinely one hop and nothing needs to display or
  reason about the plan. Capstone 2 met that bar on the first two counts and
  failed it on the third.

#### C. Model-driven tool calling (`create_react_agent`)

Hand the model a set of tools and let it decide which to call and in what order,
looping until it stops. **Correction to how this was first described to you:**
the classic `AgentExecutor` is legacy on the installed stack — verified, it now
lives in `langchain_classic.agents`, not `langchain.agents`. The current
equivalent is `langgraph.prebuilt.create_react_agent`, which is itself a
pre-built LangGraph graph.

- **Strengths.** Least code of all — often a single call. Handles genuinely
  open-ended requests where you cannot enumerate the paths ahead of time, and
  adapts when a tool returns something unexpected.
- **Costs.** The plan lives inside the model's turns, so "display the planning
  breakdown" can only be reconstructed after the fact from message history.
  Non-deterministic: the same request may take different paths on different
  runs, which makes the routing-success metric much harder to define. Tool
  choice becomes a prompt-engineering problem rather than a code problem.
- **Pick it when** the space of valid plans is too large to enumerate. Worth
  noting for Capstone 3: the healthcare brief is closer to this than Capstone 2
  was, because *"book a nephrologist and summarise treatments"* is two tools plus
  a relationship lookup in one sentence.

### What would make us switch

If the planner starts needing to re-plan mid-run — a tool fails and the right
next step depends on *how* it failed — the declared graph will grow conditional
edges faster than it earns them. That is the point to consider a hybrid: a
declared outer graph with one node that is itself a ReAct agent.

---

## 2. Medical information search

**Chosen: MedlinePlus + PubMed E-utilities.**

### The three options

#### A. MedlinePlus + PubMed E-utilities ← chosen

Both are US National Library of Medicine services. Both return XML — which is
why `xmltodict` appears in the course's own requirements file.

**Verified working, keyless, on 2026-08-26:**

| endpoint | result |
|---|---|
| `wsearch.nlm.nih.gov/ws/query?db=healthTopics&term=chronic+kidney+disease` | HTTP 200, 79 matches |
| `eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term=...` | HTTP 200, PMIDs returned |

- **Strengths.** No credential, so the no-API-key path can cover search — the
  property that made Capstone 2 gradeable cold. MedlinePlus is named in the
  brief. Both are authoritative sources, which matters for the provenance rule
  in decision 3: "according to MedlinePlus" is a citation a reader can check.
- **Costs.** Narrower than general web search — excellent on established
  clinical topics, weak on anything recent or non-clinical. XML parsing is more
  work than JSON.
- **Gotcha found during verification.** MedlinePlus embeds highlight markup
  *inside* the XML content fields — a title comes back as
  `<span class="qt0">Chronic</span> <span class="qt1">Kidney</span>...`. The
  parser must strip HTML from field text, not just parse the XML. PubMed
  E-utilities also rate-limits to ~3 requests/second without a key (~10 with a
  free one), so a burst of parallel lookups needs throttling.

#### B. Keyed web search (Tavily, Brave, or similar)

- **Strengths.** Far broader coverage, fresher results, JSON responses, usually
  a clean LangChain integration.
- **Costs.** A second credential a grader must obtain and pay for, and the
  search module then cannot run offline at all — you would need a cached-response
  fixture to keep it demonstrable, which is real work. Results are general-web
  quality, so the provenance story weakens: "a health blog says" is not the same
  citation as "MedlinePlus says."
- **Note on the brief.** It names Bing Search as an example. Treat that as
  illustrative rather than prescriptive — verify current availability before
  building against it, as Microsoft's search API offerings have changed.

#### C. Both, keyless by default

Keyless as the default, keyed search behind an environment variable.

- **Strengths.** Most robust. Degrades gracefully.
- **Costs.** Roughly doubles that module's surface area and its tests, for a
  capability the brief doesn't require. Two result shapes to normalise into one.
- **Pick it when** you have evidence the keyless sources are actually
  insufficient for the queries you care about — not before.

### What would make us switch

If evaluation shows the assistant failing questions because MedlinePlus and
PubMed simply don't cover them. Measure that before adding a dependency;
"broader is better" is an assumption until it appears in the eval table.

---

## 3. Clinical safety posture

**Chosen: strict provenance, no advice in the assistant's own voice.**

Every clinical claim cites the source record or article. The assistant reports
what a retrieved document says; it does not answer clinically as itself.

### The three options

#### A. Strict provenance, no advice ← chosen

- **Strengths.** The strongest defence against the one failure that actually
  matters here. It is also the direct continuation of the rule that carried
  Capstones 1 and 2 — the LLM never decides a fact. In Capstone 1 every number
  came from pandas; in Capstone 2 every ticket number came from a regex and a
  primary key. Here the facts that must never be invented are the **appointment
  slot** (from the calendar) and any **clinical detail** (traceable to a
  retrieved document).
- **Costs.** Replies read more stiffly. Every summary needs a citation
  mechanism, which is real implementation work and a real evaluation dimension.
  Some genuinely helpful answers get withheld.

#### B. Provenance only

Cite sources, but let the assistant answer clinical questions conversationally.

- **Strengths.** Reads far more naturally as an assistant. Citations still let a
  reader check the claim.
- **Costs.** The line between "summarising a source" and "advising" is not
  observable from the output, so you cannot test that it held. A grader probing
  for a hallucinated dosage has a much better chance of finding one.

#### C. Decide during the build

- **Costs.** This is how safety posture becomes implicit rather than designed.
  By the time the UI is working, the prompts encode a posture nobody chose, and
  changing it means rewriting them. Rejected on principle rather than on merits.

### What would make us switch

Nothing about correctness — only scope. If the project later needed to be a
patient-facing product rather than a graded demo, the answer would get *more*
conservative, not less.

---

## 4. The doctor schedule: fixed seed, rolling dates

**Chosen: a fixed seed, with the calendar starting from the day the database is
seeded.** This was left open in `BRIEF.md` and settled during the build.

### The three options

#### A. Fixed seed, dates roll forward from today ← chosen

`seed_doctors_and_slots(seed=7, start=date.today())`. The random draws - which
weekdays each doctor works, which half-hours are clinic slots, which are already
taken - are identical on every run, so `SL-00088` is always the same slot in the
same position in the same doctor's week. Only the calendar's origin moves.

- **Strengths.** Reproducible where reproducibility is worth something (slot ids
  are stable, so a trace from last week still reads), and live where liveness is
  worth something (the demo always has bookable slots, whatever day a grader
  opens it). Tests pin `start=date(2026, 9, 1)` and get a fully deterministic
  calendar.
- **Costs.** Two runs seeded on different days produce different dates for the
  same slot id, so a slot id alone is not a full identifier across rebuilds.
- **Pick it when** the data is scaffolding for a demo rather than the subject of
  the demo - which is the case here, since the brief supplies no schedule at all.

#### B. Fixed seed, fixed absolute dates

Pin the calendar to a hard-coded month, as Capstone 2 pins its ticket numbers.

- **Strengths.** Completely reproducible: the same slot id means the same date
  forever, and a report from any run can be compared to any other.
- **Costs.** The demo rots. Run it three weeks after the date was chosen and
  every slot is in the past, so `find_slots` correctly returns nothing and the
  headline capability appears broken. Capstone 2 could pin its data because a
  ticket number carries no date; an appointment is nothing *but* a date.

#### C. Regenerate per session, unseeded

- **Strengths.** Always fresh, never stale, no seed to reason about.
- **Costs.** Nothing is reproducible. A booking test cannot assert on a slot id,
  the evaluation harness cannot compare runs, and a trace in the logs refers to
  slots that no longer exist. This is the option that quietly makes the whole
  Part-2 logging requirement useless.

### What would make us switch

If the project ever needed to demonstrate schedule behaviour *over time* -
no-shows, rescheduling patterns, utilisation trends - the calendar would have to
carry real history, and (B) with a much longer window becomes the honest choice.

---

## 5. Identity resolution: a tool, not a line in the planner prompt

**Chosen: `resolve_patient` is a tool that queries a `relationships` table.**
This was the second question `BRIEF.md` left open.

### The three options

#### A. A tool backed by a relationship table ← chosen

The planner extracts the caller's *wording* ("my father"); the tool turns that
wording into a patient id by looking it up against the signed-in user.

- **Strengths.** It is the direct application of the rule that carried all three
  capstones: the LLM never decides a fact, and *which chart to open* is the most
  consequential fact in this system. The lookup either matches or it does not,
  and when a name is ambiguous the tool returns every candidate and fails,
  rather than picking one. That behaviour is testable, and it is tested.
- **Costs.** A relationship has to exist before it can be resolved, so the demo
  needs seeded relationships - which are synthetic, and are labelled as such.
  An unregistered relation is a dead end for the caller until someone adds it.

#### B. Resolved inside the planner prompt

Let the planner emit `patient_id` directly, having been shown the roster.

- **Strengths.** One fewer tool and one fewer hop. Handles phrasings a lookup
  table has no row for ("the older gentleman from Chennai") without extra work.
- **Costs.** The model is now choosing a patient record while also choosing five
  other things, and a wrong choice is indistinguishable from a right one in the
  output - both produce a confident summary of *someone's* chart. There is no
  point at which the system can notice it is ambiguous, because ambiguity is
  resolved silently inside a token stream.

#### C. Always ask the caller to confirm

Resolve as in (A), then require an explicit confirmation before any patient-scoped tool runs.

- **Strengths.** Safest of the three. In a real clinic this is the right answer.
- **Costs.** Every single request becomes two turns, including
  "summarise my father's history" where the caller has exactly one father on
  file. The brief asks for automation; a confirmation on every hop is the
  opposite. The middle position - confirm only when it matters - is already
  available as the **Book automatically** toggle, which gates the one action
  that writes something irreversible.

### What would make us switch

Real patients. (C) is correct the moment this stops being a graded demo, and the
toggle already exists to make that a configuration change rather than a rewrite.

---

## The meta-lesson

Capstone 2's orchestrator was hand-rolled for defensible technical reasons: one
hop, no loop, no re-planning. The reasoning held; the process didn't. A framework
choice was made silently when the course's own requirements file named
`langgraph`, and it only surfaced because you asked.

The fix isn't "always use the framework." It's that choices of this class —
where a reasonable person could pick differently, and where the context (a
syllabus, a house style, a team convention) carries information the code doesn't
— should be **surfaced when made**, not discovered later. This file exists so
that the next three are.
