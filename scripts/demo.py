"""Run the brief's sample scenario, and the other capabilities, end to end.

    .venv/bin/python scripts/demo.py             # uses an API key if present
    .venv/bin/python scripts/demo.py --no-llm    # deterministic path only

The first scenario is the one printed in the problem statement. It is worth
watching for three things: the planner decomposes one sentence into five
sub-goals; the appointment time in the reply is the row the database wrote; and
the caller's claim that their father has chronic kidney disease is reported as a
claim, because the record says Essential Hypertension.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from carecompass.agent import CareCompassAgent  # noqa: E402
from carecompass.config import DB_PATH, has_api_key  # noqa: E402

SCENARIOS: list[tuple[str, str, str]] = [
    ("The brief's sample scenario", "U1",
     "My 70-year-old father has chronic kidney disease. I want to book a "
     "nephrologist for him. Also, can you summarize latest treatment methods?"),
    ("Retrieve a medical history", "U2",
     "Summarise David Thompson's medical history."),
    ("Add to a patient's history", "U2",
     "Add that David Thompson is allergic to penicillin."),
    ("Search only - no patient involved", "U1",
     "What are the latest treatments for type 2 diabetes?"),
    ("Ambiguity is reported, not guessed", "U1",
     "Book a nephrologist for my brother."),
    ("Follow-up resolved from session memory", "U3",
     "Summarise Rebeca Nagle's history."),
    ("...and the turn that depends on it", "U3",
     "Book her a gynecology appointment."),
]

RULE = "=" * 78


def show(index: int, title: str, user: str, request: str, record: dict) -> None:
    print(f"\n{RULE}\n{index}. {title}\n{RULE}")
    print(f"user: {user}\nrequest: {request}\n")
    plan = record["plan"]
    print(f"PLAN ({plan['source']}): {' -> '.join(plan['tool_sequence']) or '(none)'}")
    for goal in plan["sub_goals"]:
        print(f"   {goal['index']}. [{goal['status']:7s}] {goal['tool']:20s} {goal['goal']}")
    print("\nTRACE")
    for event in record["trace"]:
        latency = f"{event['latency_ms']:.0f}ms" if event["latency_ms"] else ""
        print(f"   {event['step']:20s} {event['detail'][:88]:88s} {latency}")
    print(f"\nREPLY ({record['reply_source']})\n{'-' * 78}")
    print(record["reply"])
    print(f"{'-' * 78}")
    print(f"patient={record['patient_name']} success={record['success']} "
          f"tools={record['tools_used']} latency={record['latency_ms']:.0f}ms")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-llm", action="store_true",
                        help="force the deterministic path even if a key is set")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--no-embeddings", action="store_true",
                        help="skip the sentence-transformers download")
    parser.add_argument("--only", type=int, default=None,
                        help="run just one scenario, by number")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"No database at {args.db}. Run scripts/seed_db.py --reset first.")
        return 1

    agent = CareCompassAgent.create(use_llm=not args.no_llm, db_path=args.db,
                                    use_embeddings=not args.no_embeddings)
    print(f"CareCompass demo - mode: {agent.mode}"
          + ("" if has_api_key() else "  (no ANTHROPIC_API_KEY found)"))

    scenarios = SCENARIOS if args.only is None else [SCENARIOS[args.only - 1]]
    previous_user = None
    for index, (title, user, request) in enumerate(scenarios, start=1):
        # Session memory is per-caller: a new caller must not inherit the last
        # caller's patient. Scenario 7 deliberately keeps U3's session.
        if user != previous_user:
            agent.reset()
        previous_user = user
        show(index if args.only is None else args.only, title, user, request,
             agent.handle(request, user_id=user))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
