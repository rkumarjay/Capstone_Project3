"""Part 1, step 4 - the agent execution flow, as a LangGraph state machine.

`CareCompassAgent.handle()` is the only entry point the UI and the evaluation
harness use. One call walks the graph:

    plan ─► dispatch ─┬─► resolve_patient ────┐
                      ├─► get_history ────────┤
                      ├─► update_record ──────┼─► (back to dispatch)
                      ├─► find_slots ─────────┤
                      ├─► book_appointment ───┤
                      ├─► search_medical_info ┘
                      └─► compose ─► END

Unlike Capstone 2's single-hop router, this really loops: `dispatch` walks the
plan, hands one sub-goal to its tool node, and the tool node returns to
`dispatch` for the next. That is what the brief's example needs - two tools and
a relationship lookup from one sentence - and it is why the graph earns its
place here rather than merely being consistent with the previous project.

Declaring the nodes and edges by hand, instead of letting the model choose tools
turn by turn, buys two things the brief asks for by name: the plan is an object
that can be *displayed* before it runs, and the same request takes the same path
every time, which is what makes a routing-accuracy metric meaningful. The
trade-offs are written up in `docs/decision-log.md`.

Two guardrails sit at the end of the flow, both re-checked on the composed
reply rather than trusted to the prompt that produced it:

* an appointment's doctor, date, time and reference must survive **verbatim**;
* every `[E#]` / `[S#]` marker must correspond to a document actually retrieved.

If either fails, the generated reply is discarded for the assembled one.
"""
from __future__ import annotations

import json
import logging
import operator
import time
import uuid
from datetime import date
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, StateGraph

from . import database as db
from .config import (
    DISCLAIMER,
    GRAPH_RECURSION_LIMIT,
    LLM_MODEL,
    PLANNER_MODEL,
    RUN_LOG_PATH,
    TOOLS,
    has_api_key,
)
from .llm import build_llm, invoke_text
from .memory import ConversationMemory, PatientMemory
from .planner import LLMPlanner
from .prompts import COMPOSE_TEMPLATE
from .provenance import MARKER_RE, check
from .schemas import Plan, ToolResult, TraceEvent
from .tools import REGISTRY, ToolContext

log = logging.getLogger(__name__)

COMPOSE = "compose"


class AssistantState(TypedDict, total=False):
    """State for one request through the graph.

    `results` and `trace` are reduced with `operator.add`, so every node appends
    without needing to know what ran before it. `context` is deliberately a
    single mutable object rather than reduced state: `find_slots` has to leave
    its candidates somewhere `book_appointment` can find them, and threading
    that through the reducer would mean encoding tool-to-tool hand-offs in the
    state schema.
    """

    request: str
    plan: Plan
    context: ToolContext
    cursor: int
    next_tool: str
    results: Annotated[list[ToolResult], operator.add]
    trace: Annotated[list[TraceEvent], operator.add]
    reply: str
    reply_source: str


class CareCompassAgent:
    """The agentic assistant, compiled once."""

    def __init__(self, llm: BaseChatModel | None = None, *, db_path: Path | None = None,
                 memory: ConversationMemory | None = None, write_logs: bool = True,
                 planner_llm: BaseChatModel | None = None,
                 use_embeddings: bool = True, auto_book: bool = True):
        self.llm = llm
        self.db_path = db_path
        self.memory = memory or ConversationMemory()
        self.patient_memory = PatientMemory(db_path)
        self.write_logs = write_logs
        self.use_embeddings = use_embeddings
        self.auto_book = auto_book
        self.planner = LLMPlanner(planner_llm if planner_llm is not None else llm)
        self._kb = None
        db.init_db(db_path)
        self.graph = self._build_graph()

    @classmethod
    def create(cls, *, use_llm: bool = True, **kwargs) -> "CareCompassAgent":
        """Build an assistant, falling back to the deterministic path with no key."""
        if not (use_llm and has_api_key()):
            return cls(None, **kwargs)
        llm = build_llm()
        planner_llm = llm if PLANNER_MODEL == LLM_MODEL else build_llm(PLANNER_MODEL)
        return cls(llm, planner_llm=planner_llm, **kwargs)

    @property
    def mode(self) -> str:
        return "llm" if self.llm is not None else "deterministic"

    # ---------------------------------------------------------------- graph
    def _build_graph(self):
        graph = StateGraph(AssistantState)
        graph.add_node("plan", self._node_plan)
        graph.add_node("dispatch", self._node_dispatch)
        for tool_name in TOOLS:
            graph.add_node(tool_name, self._make_tool_node(tool_name))
        graph.add_node(COMPOSE, self._node_compose)

        graph.set_entry_point("plan")
        graph.add_edge("plan", "dispatch")
        graph.add_conditional_edges(
            "dispatch", lambda state: state["next_tool"],
            {**{t: t for t in TOOLS}, COMPOSE: COMPOSE},
        )
        for tool_name in TOOLS:
            graph.add_edge(tool_name, "dispatch")      # the loop back for the next sub-goal
        graph.add_edge(COMPOSE, END)
        return graph.compile()

    def plan_graph(self) -> dict:
        """The declared graph, read back off the compiled object.

        The UI renders this rather than a hand-drawn diagram, so the picture
        cannot drift from what actually executes.
        """
        compiled = self.graph.get_graph()
        return {
            "nodes": [n for n in compiled.nodes if n not in ("__start__", "__end__")],
            "edges": [f"{e.source} -> {e.target}" for e in compiled.edges],
            "entry_point": "plan",
            "tools": list(TOOLS),
        }

    def preview_plan(self, request: str) -> Plan:
        """Decompose without executing - what the Scenarios view shows first."""
        return self.planner.plan(request, self.memory.as_text())

    # ---------------------------------------------------------------- nodes
    def _node_plan(self, state: AssistantState) -> AssistantState:
        started = time.perf_counter()
        plan = self.planner.plan(state["request"], self.memory.as_text())
        context: ToolContext = state["context"]
        context.stated_context = plan.stated_context

        events = [TraceEvent(
            "planner",
            f"{len(plan.sub_goals)} sub-goal(s) via {plan.source}: "
            f"{' -> '.join(plan.tool_sequence) or 'none'}",
            plan.as_dict(), (time.perf_counter() - started) * 1000,
        )]

        # Session memory carries the patient forward when this turn names none,
        # so "and book him a follow-up" resolves to the person just discussed.
        if not plan.patient_reference:
            carried = self.memory.last_patient()
            if carried and any(g.depends_on_patient for g in plan.sub_goals):
                patient = db.get_patient(carried, self.db_path)
                context.patient_id = carried
                context.patient_name = patient["name"] if patient else None
                events.append(TraceEvent(
                    "memory", f"No patient named this turn; carried "
                              f"{context.patient_name or carried} from the session",
                    {"patient_id": carried}))
        return {"plan": plan, "cursor": 0, "trace": events}

    def _node_dispatch(self, state: AssistantState) -> AssistantState:
        """Walk the plan to the next runnable sub-goal.

        A sub-goal whose patient was never identified is *skipped*, not run:
        the alternative is a tool guessing which chart to open. Sub-goals that
        need no patient still run, so a failed identification costs the caller
        their history lookup but not their literature search.
        """
        plan: Plan = state["plan"]
        context: ToolContext = state["context"]
        cursor = state.get("cursor", 0)
        events: list[TraceEvent] = []

        while cursor < len(plan.sub_goals):
            goal = plan.sub_goals[cursor]
            if goal.status != "pending":
                cursor += 1
                continue
            if (goal.tool == "resolve_patient" and context.patient_id
                    and not str(goal.args.get("reference") or "").strip()):
                # Session memory already established who this is, and the turn
                # names nobody new ("book her a follow-up"). Running the tool on
                # an empty reference would fail and put "no person was named" at
                # the top of an otherwise successful reply.
                goal.status = "done"
                events.append(TraceEvent(
                    "dispatch",
                    f"resolve_patient satisfied from session memory: "
                    f"{context.patient_name or context.patient_id}",
                    {"sub_goal": goal.as_dict(), "patient_id": context.patient_id}))
                cursor += 1
                continue
            if goal.depends_on_patient and not context.patient_id:
                goal.status = "skipped"
                events.append(TraceEvent(
                    "dispatch", f"skipped {goal.tool}: no patient identified",
                    {"sub_goal": goal.as_dict()}))
                cursor += 1
                continue
            if goal.tool == "book_appointment" and not self.auto_book:
                goal.status = "skipped"
                events.append(TraceEvent(
                    "dispatch", "skipped book_appointment: confirmation required",
                    {"sub_goal": goal.as_dict(), "reason": "auto_book disabled"}))
                cursor += 1
                continue
            return {"cursor": cursor, "next_tool": goal.tool, "trace": events}

        return {"cursor": cursor, "next_tool": COMPOSE, "trace": events}

    def _make_tool_node(self, tool_name: str):
        def node(state: AssistantState) -> AssistantState:
            plan: Plan = state["plan"]
            context: ToolContext = state["context"]
            cursor = state["cursor"]
            goal = plan.sub_goals[cursor]

            kwargs = dict(goal.args)
            if tool_name == "get_history":
                kwargs.setdefault("use_embeddings", self.use_embeddings)
            result: ToolResult = REGISTRY[tool_name](context, **kwargs)
            goal.status = "done" if result.ok else "failed"

            return {
                "cursor": cursor + 1,
                "results": [result],
                "trace": [TraceEvent(tool_name, result.summary,
                                     {"sub_goal": goal.as_dict(),
                                      "ok": result.ok, "error": result.error,
                                      "source": result.source,
                                      "citations": len(result.citations)},
                                     result.latency_ms)],
            }
        return node

    def _node_compose(self, state: AssistantState) -> AssistantState:
        started = time.perf_counter()
        results: list[ToolResult] = state.get("results", [])
        plan: Plan = state["plan"]
        assembled = self._assemble_reply(plan, results)

        reply, source = assembled, "assembled"
        if self.llm is not None and results:
            rendered = "\n\n".join(
                f"[{r.tool}] {'ok' if r.ok else 'FAILED'} - {r.summary}\n"
                f"{r.data.get('text') or r.data.get('needs') or ''}".strip()
                for r in results)
            try:
                generated = invoke_text(self.llm, COMPOSE_TEMPLATE.format(
                    request=state["request"], results=rendered))
            except Exception as exc:                  # a failed call must not lose the work
                log.warning("Compose call failed (%s); using the assembled reply.", exc)
                generated = ""
            problems = self._composition_problems(generated, results)
            if generated and not problems:
                reply, source = generated, "llm"
            else:
                source = f"assembled (generated reply rejected: {'; '.join(problems)})" \
                    if problems else "assembled"

        reply = f"{reply}\n\n_{DISCLAIMER}_"
        return {"reply": reply, "reply_source": source,
                "trace": [TraceEvent("compose", source,
                                     {"characters": len(reply)},
                                     (time.perf_counter() - started) * 1000)]}

    # ----------------------------------------------------------- guardrails
    @staticmethod
    def _composition_problems(reply: str, results: list[ToolResult]) -> list[str]:
        """Why a generated reply must be thrown away, if it must.

        The composed reply gets the *same* clinical-value check the individual
        summaries got, not a weaker one. Without that, composition reopened the
        hole the summaries had just closed: a rejected summary's dose could be
        reintroduced here, because this step only looked at appointment values
        and citation markers. Caught by a test feeding the agent a model that
        misbehaves on every call.

        Citation *coverage* is deliberately not re-imposed here - the per-tool
        summaries already enforced it, and a booking confirmation legitimately
        cites nothing because no document was retrieved for it.
        """
        if not reply:
            return ["empty reply"]
        problems: list[str] = []
        for result in results:
            for value in result.data.get("must_preserve") or []:
                if str(value) not in reply:
                    problems.append(f"dropped or altered {value!r}")

        available = {c["ref"] for r in results for c in r.citations}
        used = set(MARKER_RE.findall(reply))
        invented = sorted(used - available)
        if invented:
            problems.append(f"cites {', '.join(invented)}, never retrieved")
        if available and not used:
            # A reply that drops every marker has discarded the audit trail the
            # summaries built, and with it any way to check what it now says.
            problems.append(
                f"drops all {len(available)} citation(s) from the retrieved records")

        # Everything the tools actually retrieved, plus the facts they wrote.
        sources = "\n".join(
            [r.data.get("source_text") or "" for r in results]
            + [c["snippet"] for r in results for c in r.citations]
            + [r.data.get("text") or "" for r in results if r.source != "llm"]
        )
        report = check(reply, [], sources, require_citations=False)
        problems.extend(v for v in report.violations
                        if "cites" not in v)          # markers already handled above
        return problems

    @staticmethod
    def _assemble_reply(plan: Plan, results: list[ToolResult]) -> str:
        """The reply built from tool output, with no model involved."""
        if not results:
            return ("I could not turn that into any action I can take. "
                    "Try naming a patient, a specialty, or a condition to look up.")
        lines: list[str] = []
        for result in results:
            body = result.data.get("text") or result.summary
            if result.ok:
                lines.append(body)
            else:
                needs = result.data.get("needs")
                lines.append(f"Could not complete {result.tool}: {result.summary}"
                             + (f" {needs}" if needs else ""))
        skipped = [g for g in plan.sub_goals if g.status == "skipped"]
        for goal in skipped:
            lines.append(f"Not attempted - {goal.goal.lower()} "
                         f"(needs a patient to be identified first).")
        return "\n\n".join(lines)

    # ------------------------------------------------------------------ run
    def handle(self, request: str, *, user_id: str = "U1",
               use_memory: bool = True) -> dict:
        """Plan one request, execute it, and return the reply plus its trace."""
        run_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        context = ToolContext(
            db_path=self.db_path, llm=self.llm, kb=self._kb,
            patient_memory=self.patient_memory, run_id=run_id, user_id=user_id,
            request=request, today=date.today().isoformat(),
        )

        final: AssistantState = self.graph.invoke(
            {"request": request, "context": context, "results": [], "trace": []},
            {"recursion_limit": GRAPH_RECURSION_LIMIT},
        )
        # Reuse the vector store across turns: rebuilding it per request would
        # re-embed every record on every message.
        self._kb = context.kb

        plan: Plan = final["plan"]
        results: list[ToolResult] = final.get("results", [])
        total_ms = (time.perf_counter() - started) * 1000

        record = {
            "run_id": run_id,
            "ts": db.now_iso(),
            "user_id": user_id,
            "request": request,
            "mode": self.mode,
            "planner_source": plan.source,
            "plan": plan.as_dict(),
            "graph": self.plan_graph(),
            "patient_id": context.patient_id,
            "patient_name": context.patient_name,
            "reply": final.get("reply", ""),
            "reply_source": final.get("reply_source", ""),
            "results": [r.as_dict() for r in results],
            "citations": [c for r in results for c in r.citations],
            "appointments": context.booked,
            "tools_used": [r.tool for r in results],
            "tools_failed": [r.tool for r in results if not r.ok],
            "sub_goals_total": len(plan.sub_goals),
            "sub_goals_done": sum(1 for g in plan.sub_goals if g.status == "done"),
            "sub_goals_skipped": sum(1 for g in plan.sub_goals if g.status == "skipped"),
            "success": bool(results) and all(r.ok for r in results),
            "latency_ms": total_ms,
            "trace": [e.as_dict() for e in final.get("trace", [])],
        }

        if use_memory:
            self.memory.add(request, record["reply"], context.patient_id,
                            record["tools_used"])
        if self.write_logs:
            self._persist(record, results)
        return record

    # -------------------------------------------------------------- logging
    def _persist(self, record: dict, results: list[ToolResult]) -> None:
        """Write per-tool rows and the full trace.

        Logging failures are recorded on the run rather than raised: a logging
        problem must never cost the caller their answer.
        """
        try:
            for result in results:
                db.log_tool_call(
                    record["run_id"], result.tool, result.ok,
                    sub_goal=result.summary, latency_ms=result.latency_ms,
                    detail={"error": result.error, "source": result.source,
                            "patient_id": record["patient_id"]},
                    db_path=self.db_path)
        except Exception as exc:
            record["log_error"] = f"db: {exc}"
        try:
            RUN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with RUN_LOG_PATH.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            record["log_error"] = f"{record.get('log_error', '')} jsonl: {exc}".strip()

    def reset(self) -> None:
        self.memory.clear()
