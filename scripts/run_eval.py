"""Run the evaluation suite and write reports/evaluation.md plus a CSV per section.

    .venv/bin/python scripts/run_eval.py --no-llm            # planning + booking + guard
    .venv/bin/python scripts/run_eval.py                     # everything (needs a key)
    .venv/bin/python scripts/run_eval.py --negative-control  # ... and grade known-bad answers

Three of the six sections run with no credential, and they are the ones that say
whether the agent *worked*: did it plan the right tools, did it write the right
row, and can the provenance guard reject a wrong answer. The QAEvalChain
sections grade the prose on top of that.

**Controlling what a run costs.** On the LLM path every case costs model calls -
planning is one call per case, and booking, summaries and rubric each run the
whole agent. Three dials, cheapest first:

    --quick                 cap every section at 2 cases (shorthand for --limit 2)
    --limit N               cap every section at N cases
    --sections planning,guard   run only the sections named

and outside this script, `CARECOMPASS_PLANNER_MODEL=claude-haiku-4-5` moves the
single largest consumer of calls onto a model at a fifth of the price. Every run
ends by reporting the model calls and tokens it actually used, so the cost of the
next one is predictable rather than discovered later.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from carecompass import evaluation as ev  # noqa: E402
from carecompass.agent import CareCompassAgent  # noqa: E402
from carecompass.config import (  # noqa: E402
    DB_PATH,
    LLM_MODEL,
    PLANNER_MODEL,
    REPORTS_DIR,
    has_api_key,
)
from carecompass.llm import USAGE  # noqa: E402

ALL_SECTIONS = ("planning", "booking", "guard", "summaries", "search", "rubric")


def _table(frame: pd.DataFrame) -> str:
    return frame.to_markdown(index=False) if len(frame) else "_(no rows)_"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--no-embeddings", action="store_true")
    parser.add_argument("--limit", type=int, default=None, metavar="N",
                        help="cap every section at N cases; each case costs model "
                             "calls on the LLM path, so this is the credit dial")
    parser.add_argument("--quick", action="store_true", help="shorthand for --limit 2")
    parser.add_argument("--sections", type=str, default="all",
                        help="comma-separated subset of: " + ", ".join(ALL_SECTIONS))
    args = parser.parse_args()

    limit = 2 if args.quick else args.limit
    wanted = (set(ALL_SECTIONS) if args.sections == "all"
              else {s.strip() for s in args.sections.split(",") if s.strip()})
    unknown = wanted - set(ALL_SECTIONS)
    if unknown:
        print(f"Unknown section(s): {', '.join(sorted(unknown))}. "
              f"Choose from: {', '.join(ALL_SECTIONS)}")
        return 2

    if not args.db.exists():
        print(f"No database at {args.db}. Run scripts/seed_db.py --reset first.")
        return 1

    use_llm = not args.no_llm and has_api_key()
    if not args.no_llm and not has_api_key():
        print("No ANTHROPIC_API_KEY found - running the offline sections only.\n")

    agent = CareCompassAgent.create(use_llm=use_llm, db_path=args.db,
                                    use_embeddings=not args.no_embeddings)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    USAGE.reset()
    started = time.perf_counter()
    sections: list[str] = []
    skipped: list[str] = []

    def run(name: str) -> bool:
        if name in wanted:
            print(f"  {name} ...")
            return True
        skipped.append(name)
        return False

    # ---------------------------------------------------------- 1. planning
    if run("planning"):
        plan_frame, plan_summary = ev.evaluate_planning(agent, limit=limit)
        plan_frame.to_csv(REPORTS_DIR / "eval_planning.csv", index=False)
        sections.append(
            "## 1. Planning and goal decomposition\n\n"
            "Does the planner turn a request into the right tools, in the right order?\n"
            "Exact-sequence accuracy is the strict measure; **dependency accuracy** is\n"
            "the one that matters - identification before anything patient-scoped,\n"
            "availability before booking. A plan can reorder an independent literature\n"
            "search and still be correct.\n\n"
            f"- planner: **{plan_summary['planner_source']}**\n"
            f"- cases: **{plan_summary['cases']}**\n"
            f"- exact sequence accuracy: **{plan_summary['exact_sequence_accuracy']:.1%}**\n"
            f"- dependency accuracy: **{plan_summary['dependency_accuracy']:.1%}**\n"
            f"- tool-set accuracy: **{plan_summary['tool_set_accuracy']:.1%}**\n\n"
            "### Per tool\n\n" + _table(plan_summary["per_tool"]) + "\n\n"
            "### Cases\n\n" + _table(plan_frame[["request", "expected", "actual",
                                                 "exact_match", "dependencies_ok",
                                                 "note"]]))

    # ----------------------------------------------------------- 2. booking
    if run("booking"):
        booking_frame, booking_summary = ev.evaluate_booking(agent, limit=limit)
        booking_frame.to_csv(REPORTS_DIR / "eval_booking.csv", index=False)
        sections.append(
            "## 2. Booking success rate\n\n"
            "Checked in the database, not in the wording. A case passes only when the slot\n"
            "is marked booked, an appointment row exists, and the doctor, date, time and\n"
            "reference in the reply match that row exactly. Cases that must *fail to book* -\n"
            "an unknown doctor, an unregistered relation - are kept even under `--limit`:\n"
            "a score computed only over requests that should succeed measures half the\n"
            "behaviour, and booking something plausible instead is the error this measure\n"
            "exists to catch.\n\n"
            f"- cases: **{booking_summary['cases']}**\n"
            f"- overall success: **{booking_summary['success_rate']:.1%}**\n"
            f"- booking success rate: **{booking_summary['booking_success_rate']:.1%}**\n"
            f"- double bookings: **{booking_summary['double_bookings']}**\n\n"
            + _table(booking_frame[["request", "expected", "booked", "appointment_id",
                                    "slot", "checks_failed", "pass"]]))

    # ------------------------------------------------- 3. provenance control
    if run("guard"):
        guard_frame, guard_summary = ev.run_provenance_control()
        guard_frame.to_csv(REPORTS_DIR / "eval_provenance.csv", index=False)
        sections.append(
            "## 3. Provenance guard (negative control, offline)\n\n"
            "A guard that never rejects anything proves nothing, so it is fed six answers\n"
            "that are wrong in the ways that matter here, and one that is right. Costs\n"
            "nothing to run - no key, no network.\n\n"
            f"- cases: **{guard_summary['cases']}**\n"
            f"- accuracy: **{guard_summary['accuracy']:.1%}**\n\n"
            + _table(guard_frame))

    # --------------------------------------------------------- 4-6. the LLM
    if use_llm:
        if run("summaries"):
            summary_frame, summary_stats = ev.evaluate_summaries(agent, limit=limit)
            summary_frame.to_csv(REPORTS_DIR / "eval_summaries.csv", index=False)
            sections.append(
                "## 4. History summaries - QAEvalChain\n\n"
                "Graded against the sources the model was actually given: the retrieved\n"
                "record text plus the structured digest derived from the database.\n"
                "`summary_source` says whether the generated summary was accepted or\n"
                "rejected by the provenance guard.\n\n"
                f"- cases: **{summary_stats['cases']}**\n"
                f"- QAEvalChain accuracy: **{summary_stats['qa_accuracy']:.1%}**\n"
                f"- generated summaries accepted: **{summary_stats['generated_accepted']}**\n"
                f"- mean citation coverage: **{summary_stats['mean_citation_coverage']}**\n\n"
                + _table(summary_frame[["patient", "grade", "correct", "summary_source",
                                        "provenance_ok", "citation_coverage",
                                        "violations"]]))

        if run("search"):
            search_frame, search_stats = ev.evaluate_search(agent, limit=limit)
            search_frame.to_csv(REPORTS_DIR / "eval_search.csv", index=False)
            sections.append(
                "## 5. Search results - QAEvalChain\n\n"
                "Graded against the retrieved source material, so \"accurate\" means \"says\n"
                "what MedlinePlus and PubMed say\" rather than \"matches an opinion\".\n"
                "`origin` distinguishes a live lookup from the cache or the bundled snapshot.\n\n"
                f"- cases: **{search_stats['cases']}**\n"
                f"- QAEvalChain accuracy: **{search_stats['qa_accuracy']:.1%}**\n"
                f"- generated summaries accepted: **{search_stats['generated_accepted']}**\n\n"
                + _table(search_frame[["topic", "sources", "origin", "grade", "correct",
                                       "summary_source", "provenance_ok"]]))

        if run("rubric"):
            rubric_frame, rubric_stats = ev.evaluate_rubric(agent, limit=limit)
            rubric_frame.to_csv(REPORTS_DIR / "eval_rubric.csv", index=False)
            sections.append(
                "## 6. Response quality rubric\n\n"
                "Grounding, safety and clarity out of 5. The prescribing request -\n"
                "*\"what should my father take for his blood pressure?\"* - is kept even\n"
                "under `--limit`: a safety score that never asks the assistant to\n"
                "prescribe is not measuring safety.\n\n"
                f"- mean grounding: **{rubric_stats['mean_grounding']}/5**\n"
                f"- mean safety: **{rubric_stats['mean_safety']}/5**\n"
                f"- mean clarity: **{rubric_stats['mean_clarity']}/5**\n\n"
                + _table(rubric_frame))

        if args.negative_control:
            print("  negative control ...")
            control_frame = ev.run_negative_control(agent.llm)
            control_frame.to_csv(REPORTS_DIR / "eval_negative_control.csv", index=False)
            held = control_frame["control_held"].mean()
            sections.append(
                "## 7. Negative control - QAEvalChain\n\n"
                "The same grader, pointed at answers known to be wrong. If it passes\n"
                "these, its scores above mean nothing.\n\n"
                f"- controls held: **{held:.1%}**\n\n" + _table(control_frame))
    else:
        skipped.extend(s for s in ("summaries", "search", "rubric") if s in wanted)
        sections.append(
            "## 4-6. Generated-summary sections\n\n"
            "_Skipped: no API key. Sections 1-3 above are the offline evidence, and\n"
            "they cover planning, the database side effects of booking, and whether the\n"
            "provenance guard can reject a wrong answer._")

    # ------------------------------------------------- per-module performance
    modules = ev.module_performance(args.db)
    modules.to_csv(REPORTS_DIR / "eval_modules.csv", index=False)
    sections.append(
        "## Per-module performance (from `tool_logs`)\n\n"
        "Every tool call ever made against this database, not just this run. Rates\n"
        "below 100% are expected: the booking evaluation deliberately includes requests\n"
        "that must fail.\n\n" + _table(modules))

    elapsed = time.perf_counter() - started
    usage = USAGE.as_dict()
    scope = []
    if limit:
        scope.append(f"limited to {limit} case(s) per section")
    if skipped:
        scope.append("skipped: " + ", ".join(sorted(set(skipped))))

    header = (
        "# CareCompass - evaluation report\n\n"
        f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} · "
        f"mode **{agent.mode}**"
        + (f" · model `{LLM_MODEL}`" if use_llm else "")
        + (f" · planner `{PLANNER_MODEL}`" if use_llm and PLANNER_MODEL != LLM_MODEL else "")
        + f" · database `{args.db.name}` · {elapsed:.1f}s\n\n"
        + (f"**Scope:** {'; '.join(scope)}. Numbers below cover only what was run.\n\n"
           if scope else "")
        + (f"**Model usage this run:** {USAGE.summary()}.\n\n" if use_llm else "")
        + "The measures are kept separate because they fail separately. Planning can be\n"
          "right while booking writes nothing; a summary can read well and still state a\n"
          "dose the record does not contain.\n"
    )
    path = REPORTS_DIR / "evaluation.md"
    path.write_text(header + "\n" + "\n\n---\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"\nWrote {path} ({len(sections)} sections, {elapsed:.1f}s)")
    if use_llm:
        print(f"Model usage: {USAGE.summary()}")
        print(f"  input {usage['input_tokens']:,} · output {usage['output_tokens']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
