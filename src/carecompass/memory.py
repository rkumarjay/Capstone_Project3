"""Part 1, step 2 - the memory modules.

Two kinds of memory, kept apart because they answer different questions and
fail differently:

* `ConversationMemory` - a short window of the current session, so "book him in
  for that too" can resolve to the patient discussed a turn ago. Lives in
  process, cleared when the session ends.
* `PatientMemory` - long-term context for one patient, persisted in the
  `patient_memory` table and accumulated across sessions. Every entry names the
  encounter or file it came from, so a memory can be audited against its source
  the same way a generated summary can.

The window on session memory is deliberately short. A long history is how an
earlier patient's context bleeds into a later request - which in this domain
means summarising the wrong person's chart.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from . import database as db

# Only these kinds are written. A free-for-all vocabulary makes the memory view
# unreadable and the retrieval prompt unpredictable.
MEMORY_KINDS = ("intake_summary", "condition", "medication", "preference", "alert", "note")


@dataclass
class ConversationMemory:
    """A windowed buffer of prior turns in this session."""

    max_turns: int = 8
    turns: list[dict] = field(default_factory=list)

    def add(self, message: str, reply: str, patient_id: str | None,
            tools: list[str] | None = None) -> None:
        self.turns.append({"message": message, "reply": reply,
                           "patient_id": patient_id, "tools": tools or []})
        self.turns = self.turns[-self.max_turns:]

    def last_patient(self) -> str | None:
        """The most recent patient this session actually acted on."""
        for turn in reversed(self.turns):
            if turn["patient_id"]:
                return turn["patient_id"]
        return None

    def as_text(self) -> str:
        if not self.turns:
            return "(no previous turns)"
        return "\n".join(
            f"User: {t['message']}\nAssistant: {t['reply']}" for t in self.turns
        )

    def clear(self) -> None:
        self.turns.clear()

    def __len__(self) -> int:
        return len(self.turns)


class PatientMemory:
    """Long-term, per-patient context backed by the database."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path

    def remember(self, patient_id: str, kind: str, text: str, source: str = "") -> bool:
        if kind not in MEMORY_KINDS:
            raise ValueError(f"Unknown memory kind {kind!r}; expected one of {MEMORY_KINDS}")
        text = (text or "").strip()
        if not text:
            return False
        db.add_memory(patient_id, kind, text, source, self.db_path)
        return True

    def recall(self, patient_id: str, kinds: tuple[str, ...] | None = None) -> list[dict]:
        entries = db.list_memory(patient_id, self.db_path)
        if kinds:
            entries = [e for e in entries if e["kind"] in kinds]
        return entries

    def as_context(self, patient_id: str, limit: int = 20) -> str:
        """Memory rendered for a prompt, grouped by kind and capped.

        Uncapped, a patient with many encounters would push the retrieved
        records out of the context window with material the records already say.
        """
        entries = self.recall(patient_id)
        if not entries:
            return "(no stored context for this patient)"
        grouped: dict[str, list[str]] = {}
        for entry in entries[:limit]:
            grouped.setdefault(entry["kind"], []).append(entry["text"])
        return "\n".join(
            f"- {kind.replace('_', ' ')}: {'; '.join(dict.fromkeys(values))}"
            for kind, values in grouped.items()
        )
