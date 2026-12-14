"""CLI entrypoint for running the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langgraph.types import Command

from src.graph import build_graph


def _save_outputs(out_prefix: Path, result: dict[str, Any]) -> None:
    """Save brief JSON, brief Markdown, and any clarifying Q&A to disk."""
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    brief_json = result.get("brief_json")
    brief_md = result.get("brief_markdown") or ""

    if brief_json is not None:
        json_path = out_prefix.with_suffix(".json")
        json_path.write_text(json.dumps(brief_json, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON brief    : {json_path}")

    if brief_md:
        md_path = out_prefix.with_suffix(".md")
        md_path.write_text(brief_md, encoding="utf-8")
        print(f"Saved Markdown brief: {md_path}")

    questions = result.get("clarifying_questions") or []
    if questions:
        qa_path = out_prefix.with_name(f"{out_prefix.name}_questions.md")
        qa_lines = [
            f"# Clarifying Questions — {result.get('raw_request', '')}",
            "",
            "## Questions Asked",
            *[f"{idx}. {q}" for idx, q in enumerate(questions, start=1)],
            "",
            "## User Answer",
            result.get("clarifying_answers") or "(none)",
        ]
        qa_path.write_text("\n".join(qa_lines) + "\n", encoding="utf-8")
        print(f"Saved Clarifying Q&A: {qa_path}")


def _print_result(result: dict[str, Any]) -> None:
    """Display the final Markdown market brief (or fallback summary)."""
    brief_md = result.get("brief_markdown")
    if brief_md:
        print("\n" + "=" * 72)
        print(brief_md)
        print("=" * 72)
        return

    print("\nNo brief generated. Run notes:")
    for note in result.get("run_notes") or []:
        print(f"  - {note}")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Run the Talent Market Scout Agent.")
    parser.add_argument("request", nargs="*", help="Hiring request (e.g. 'Data Analyst, Bangalore').")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output path prefix (writes <prefix>.json and <prefix>.md).",
    )
    parser.add_argument(
        "--user-id",
        type=str,
        default="default-csm",
        help="User ID for LangGraph Store preference memory.",
    )
    parser.add_argument(
        "--currency",
        type=str,
        default=None,
        help="Optional preferred output currency (e.g. USD, INR, GBP).",
    )
    parser.add_argument(
        "--answer",
        type=str,
        default=None,
        help="Optional pre-supplied answer for clarifying questions (non-interactive runs).",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Skip the interactive search-plan approval pause.",
    )
    args = parser.parse_args()

    if args.request:
        raw_request = " ".join(args.request).strip()
    else:
        raw_request = input("Enter hiring request (e.g. 'Data Analyst, Bangalore'): ").strip()

    if not raw_request:
        print("Error: hiring request cannot be empty.")
        sys.exit(1)

    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}, "max_concurrency": 2}

    initial_state: dict[str, Any] = {
        "raw_request": raw_request,
        "user_id": args.user_id,
        "auto_approve_plan": bool(args.auto_approve),
    }
    if args.currency:
        initial_state["optional_details"] = {"currency": args.currency.strip().upper()}

    print(f"Starting run (thread_id={thread_id}) for: {raw_request!r}")
    result = graph.invoke(initial_state, config=config)

    while "__interrupt__" in result:
        interrupts = result["__interrupt__"]
        payload = interrupts[0].value if interrupts else {}
        interrupt_type = payload.get("type") if isinstance(payload, dict) else None

        if interrupt_type == "review_search_plan":
            plan = payload.get("search_plan") or {}
            print("\nReview search plan before fetching:")
            print(f"  Title variants : {', '.join(plan.get('title_variants') or [])}")
            print(f"  Location       : {plan.get('location') or '(nationwide)'}")
            print(f"  Country code   : {plan.get('country_code')}")
            print(f"  Max days old   : {plan.get('max_days_old')}")
            print(f"  Target postings: {plan.get('target_postings')}")

            if args.answer is not None:
                print("\nNon-interactive run: approving search plan automatically.")
                user_decision = "approve"
            else:
                user_decision = input(
                    "\nPress Enter to approve, or type edits (natural language or JSON): "
                ).strip() or "approve"
            result = graph.invoke(Command(resume=user_decision), config=config)
            continue

        questions = payload.get("questions") if isinstance(payload, dict) else None
        print("\nClarification needed before searching:")
        if questions:
            for idx, question in enumerate(questions, start=1):
                print(f"  {idx}. {question}")
        else:
            print(f"  {payload}")

        user_answer = (
            args.answer.strip()
            if args.answer is not None
            else input("\nYour answer: ").strip()
        )
        result = graph.invoke(Command(resume=user_answer), config=config)

    _print_result(result)
    if args.out:
        _save_outputs(Path(args.out), result)


if __name__ == "__main__":
    main()
