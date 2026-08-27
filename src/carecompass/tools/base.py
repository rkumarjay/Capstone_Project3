"""Shared plumbing for the tools: the context object and the timing wrapper."""
from __future__ import annotations

import functools
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel

from ..memory import PatientMemory
from ..schemas import ToolResult

log = logging.getLogger(__name__)


@dataclass
class ToolContext:
    """Everything a tool needs, plus the state tools hand to each other.

    The mutable fields are the reason this is a context object rather than six
    independent functions: `find_slots` has to leave its candidates somewhere
    `book_appointment` can find them, and every patient-scoped tool has to read
    the patient that `resolve_patient` established. Passing it explicitly keeps
    that hand-off visible instead of hiding it in module state.
    """

    db_path: Path | None = None
    llm: BaseChatModel | None = None
    kb: Any = None                       # PatientKnowledgeBase, built lazily
    patient_memory: PatientMemory | None = None
    run_id: str = ""
    user_id: str = "U1"
    request: str = ""                    # the original request, for tools that need it
    today: str = ""

    # --- established during a run
    patient_id: str | None = None
    patient_name: str | None = None
    stated_context: str | None = None    # what the CALLER claimed, not the record
    slot_candidates: list[dict] = field(default_factory=list)
    booked: list[dict] = field(default_factory=list)

    def memory(self) -> PatientMemory:
        if self.patient_memory is None:
            self.patient_memory = PatientMemory(self.db_path)
        return self.patient_memory

    def knowledge_base(self, *, use_embeddings: bool = True):
        """Build the vector store on first use, not on every construction.

        The embedding model is a ~90 MB download on a cold machine; a request
        that never touches a patient record should not pay for it.
        """
        if self.kb is None:
            from ..knowledge_base import PatientKnowledgeBase

            self.kb = PatientKnowledgeBase.from_db(
                self.db_path, use_embeddings=use_embeddings)
        return self.kb


def tool(name: str) -> Callable:
    """Time the call, and turn an unexpected exception into a failed ToolResult.

    A tool that raises would abort the whole graph and lose the sub-goals that
    already succeeded. Reporting "this step failed" alongside the steps that
    worked is more useful to the caller, and it is what the per-module success
    rate in the Logs view is measuring.
    """
    def decorator(function: Callable[..., ToolResult]) -> Callable[..., ToolResult]:
        @functools.wraps(function)
        def wrapper(context: ToolContext, **kwargs) -> ToolResult:
            started = time.perf_counter()
            try:
                result = function(context, **kwargs)
            except Exception as exc:                    # noqa: BLE001 - deliberate
                log.exception("Tool %s failed", name)
                result = ToolResult(tool=name, ok=False,
                                    summary=f"{name} could not complete.",
                                    error=f"{type(exc).__name__}: {exc}")
            result.tool = name
            result.latency_ms = (time.perf_counter() - started) * 1000
            return result
        return wrapper
    return decorator
