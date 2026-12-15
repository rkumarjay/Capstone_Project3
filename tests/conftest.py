"""Shared fixtures. Every test runs against a throwaway database.

`db_path` is threaded explicitly through the agent and the tools rather than
monkeypatching config, so a failing test can never write to the developer's real
carecompass.db. Embeddings are off everywhere: the tests assert on retrieval
*scoping* and on guardrails, neither of which should depend on a 90 MB download.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from carecompass import database as db, seed  # noqa: E402
from carecompass.agent import CareCompassAgent  # noqa: E402
from carecompass.tools.base import ToolContext  # noqa: E402

# A fixed calendar start, so slot ids and dates are identical on every run.
CALENDAR_START = date(2026, 9, 1)
DATASETS = Path(__file__).resolve().parents[1] / "Datasets"


@dataclass
class StubMessage:
    content: str


class StubLLM:
    """A model that returns whatever it was told to, and records its prompts.

    Used to drive the guardrails from the wrong side: a real model rarely
    invents a dose on demand, so the only way to prove the provenance check
    fires is to hand it output that should be rejected.
    """

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def invoke(self, prompt, **_):
        self.prompts.append(str(prompt))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return StubMessage(reply)


@pytest.fixture(autouse=True)
def pinned_clock(monkeypatch):
    """Pin "now" to the morning the fixed calendar starts.

    Without this, slots seeded from CALENDAR_START fall into the past once the
    real date passes it, and every booking test fails for a reason unrelated
    to the code under test.
    """
    monkeypatch.setattr(db, "clock", lambda: datetime.combine(CALENDAR_START, time(7, 0)))


@pytest.fixture(scope="session")
def dataset_dir() -> Path:
    if not (DATASETS / "records.xlsx").exists():
        pytest.skip("Datasets/ is not present")
    return DATASETS


@pytest.fixture
def db_path(tmp_path, dataset_dir) -> Path:
    path = tmp_path / "test_carecompass.db"
    seed.build_all(path, start=CALENDAR_START, datasets_dir=dataset_dir)
    return path


@pytest.fixture
def agent(db_path) -> CareCompassAgent:
    """A deterministic agent: no API key, no network, no embeddings."""
    return CareCompassAgent(None, db_path=db_path, write_logs=False,
                            use_embeddings=False)


@pytest.fixture
def context(db_path) -> ToolContext:
    return ToolContext(db_path=db_path, llm=None, user_id="U1", request="")


@pytest.fixture
def ramesh(db_path) -> dict:
    """The patient in the brief's sample scenario."""
    return db.find_patients_by_name("Ramesh", db_path)[0]
