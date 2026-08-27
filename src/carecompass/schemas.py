"""Typed objects passed between the planner, the tools and the graph.

Dataclasses rather than loose dicts, because the evaluation harness asserts on
the *plan* and on *tool outcomes* - not on the wording of a reply. A planner
that names the right tools is measurable; a planner that "sounds right" is not.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SubGoal:
    """One step of a decomposed request.

    `tool` is validated against config.TOOLS before anything executes, so a
    hallucinated tool name is a planning failure rather than a runtime one.
    """

    index: int
    goal: str                          # the sub-goal in words, for the UI
    tool: str                          # one of config.TOOLS
    args: dict[str, Any] = field(default_factory=dict)
    status: str = "pending"            # pending | done | failed | skipped
    depends_on_patient: bool = False

    def as_dict(self) -> dict:
        return {
            "index": self.index, "goal": self.goal, "tool": self.tool,
            "args": self.args, "status": self.status,
            "depends_on_patient": self.depends_on_patient,
        }


@dataclass
class Plan:
    """The planner's output: an ordered list of sub-goals plus what it inferred."""

    sub_goals: list[SubGoal] = field(default_factory=list)
    patient_reference: str | None = None   # the raw phrase, e.g. "my father"
    stated_context: str | None = None      # what the caller claims, e.g. "CKD"
    source: str = "llm"                    # "llm" or "rule" (offline fallback)
    reasoning: str = ""

    @property
    def tool_sequence(self) -> list[str]:
        """The plan reduced to the tool names, in order - what evaluation scores."""
        return [g.tool for g in self.sub_goals]

    def as_dict(self) -> dict:
        return {
            "sub_goals": [g.as_dict() for g in self.sub_goals],
            "patient_reference": self.patient_reference,
            "stated_context": self.stated_context,
            "source": self.source,
            "reasoning": self.reasoning,
            "tool_sequence": self.tool_sequence,
        }


@dataclass
class ToolResult:
    """What every tool returns. `data` holds facts; `text` is only ever prose."""

    tool: str
    ok: bool
    summary: str                            # one line, for the trace
    data: dict[str, Any] = field(default_factory=dict)
    citations: list[dict] = field(default_factory=list)
    error: str | None = None
    latency_ms: float | None = None
    source: str = "deterministic"           # "llm" | "deterministic" | "cache"

    def as_dict(self) -> dict:
        return {
            "tool": self.tool, "ok": self.ok, "summary": self.summary,
            "data": self.data, "citations": self.citations, "error": self.error,
            "latency_ms": round(self.latency_ms, 1) if self.latency_ms else None,
            "source": self.source,
        }


@dataclass
class TraceEvent:
    """One step in a run, surfaced in the Streamlit Memory & Logs tab."""

    step: str
    detail: str
    payload: dict = field(default_factory=dict)
    latency_ms: float | None = None

    def as_dict(self) -> dict:
        return {
            "step": self.step, "detail": self.detail, "payload": self.payload,
            "latency_ms": round(self.latency_ms, 1) if self.latency_ms else None,
        }


@dataclass
class Citation:
    """A source a clinical claim can be traced back to.

    `ref` is the marker that appears in generated prose ("[E2]", "[S1]"), and it
    is what the provenance guard checks: a marker with no matching citation
    means the model invented a source.
    """

    ref: str
    kind: str            # "encounter" | "record" | "medline" | "pubmed"
    title: str
    locator: str = ""    # encounter id, URL, or PMID
    snippet: str = ""

    def as_dict(self) -> dict:
        return {"ref": self.ref, "kind": self.kind, "title": self.title,
                "locator": self.locator, "snippet": self.snippet}
