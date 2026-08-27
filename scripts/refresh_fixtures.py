"""Refresh the bundled offline search snapshot.

CareCompass prefers a live MedlinePlus/PubMed lookup, falls back to its on-disk
cache, and falls back again to the snapshot this script writes. The snapshot is
what makes the search capability demonstrable with no network at all - which is
the same property that makes the rest of the project runnable without an API key.

    .venv/bin/python scripts/refresh_fixtures.py

Committed deliberately: it is a dated snapshot of a public source, and the UI
labels any answer served from it as such rather than passing it off as live.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from carecompass.medline import FIXTURES_PATH, search_medlineplus, search_pubmed  # noqa: E402

# The conditions actually present in the dataset, plus the brief's scenario.
TOPICS = [
    "chronic kidney disease",
    "essential hypertension",
    "type 2 diabetes",
    "upper respiratory infection",
    "costochondritis",
    "migraine",
    "pcos",
]


def main() -> int:
    snapshot: dict = {
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Offline snapshot of MedlinePlus and PubMed. Used only when a live "
                "lookup and the local cache both fail; answers served from it are "
                "labelled 'fixture'.",
        "topics": {},
    }
    for topic in TOPICS:
        medline = search_medlineplus(topic, retmax=3)
        pubmed = search_pubmed(f"{topic} treatment", retmax=3)
        for payload in (medline, pubmed):
            payload.pop("origin", None)
        snapshot["topics"][topic] = {"medline": medline, "pubmed": pubmed}
        print(f"{topic:32s} medline={len(medline['results'])} pubmed={len(pubmed['results'])}")
        if medline["error"] or pubmed["error"]:
            print(f"  ! {medline['error'] or ''} {pubmed['error'] or ''}")

    FIXTURES_PATH.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False),
                             encoding="utf-8")
    size = FIXTURES_PATH.stat().st_size / 1024
    print(f"\nWrote {FIXTURES_PATH.relative_to(Path.cwd())} ({size:.0f} KB, "
          f"{len(snapshot['topics'])} topics)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
