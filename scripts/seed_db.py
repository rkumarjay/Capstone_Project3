"""Build the CareCompass database: ingest the dataset, seed the clinic.

    .venv/bin/python scripts/seed_db.py --reset

Two kinds of content go in, and the report separates them because only one is
real data. The patients and encounters are parsed from `Datasets/`; the doctor
roster, the appointment calendar and the caller relationships are synthetic,
because the brief supplies none of them.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from carecompass import database as db, seed  # noqa: E402
from carecompass.config import DB_PATH, FAISS_INDEX_DIR  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true",
                        help="delete the existing database first")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--start", type=str, default=None,
                        help="first day of the slot calendar (YYYY-MM-DD); "
                             "defaults to today so the demo is always bookable")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(levelname)s %(message)s")

    if args.reset and args.db.exists():
        args.db.unlink()
        print(f"Deleted {args.db}")
        # The vector index is derived from the database; a stale one would
        # retrieve encounters that no longer exist.
        if FAISS_INDEX_DIR.exists():
            for item in FAISS_INDEX_DIR.iterdir():
                item.unlink()
            print(f"Cleared {FAISS_INDEX_DIR}")

    start = date.fromisoformat(args.start) if args.start else None
    result = seed.build_all(args.db, start=start)

    print("\n=== Ingested from Datasets/ ===")
    print(f"  patients   {result['patients']}")
    print(f"  encounters {result['encounters']} (from {result['documents']} parsed documents)")
    if result["unmatched"]:
        print(f"  ! unmatched documents: {result['unmatched']}")
    print("\n=== Synthetic (the brief supplies none of this) ===")
    print(f"  doctors        {result['doctors']}")
    print(f"  slots          {result['slots']} over {result['days']} days from {result['from']}")
    print(f"  relationships  {result['relationships']}")
    print(f"  memories       {result['memories']} (derived from the records above)")
    if result["skipped"]:
        print(f"  ! skipped relationships: {result['skipped']}")

    print("\n=== Patients ===")
    print(pd.DataFrame(seed.dataset_report(args.db)).to_string(index=False))
    print("\n=== Slots by status ===")
    print(json.dumps(db.slot_counts(args.db), indent=2))
    print(f"\nDatabase written to {args.db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
