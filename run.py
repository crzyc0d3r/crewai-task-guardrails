"""Command-line entry point.

    python run.py --demo            # offline: canned outputs through the guardrails + fake retry loop
    python run.py                   # live: the writer crew, guardrail trips, CrewAI retries (OPENAI_API_KEY)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from guardrails.retry import GuardrailRetryError, run_with_guardrail
from guardrails.samples import CANNED_OUTPUTS, REPORT_SCHEMA, SOURCE_TEXT, words
from guardrails.validators import (
    Guardrail,
    all_of,
    validate_contains_sections,
    validate_json_schema,
    validate_no_placeholders,
    validate_summary_length,
    word_count,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI options."""
    parser = argparse.ArgumentParser(description="CrewAI task guardrails: validators, retry loop, demo crew.")
    parser.add_argument("--demo", action="store_true", help="Offline demonstration, no LLM.")
    parser.add_argument("--text", help="File with the text to summarise in live mode (default: built-in sample).")
    parser.add_argument("--target-words", type=int, default=200, help="Length the prompt asks for (live).")
    parser.add_argument("--max-words", type=int, default=150, help="Length the guardrail accepts.")
    parser.add_argument("--max-retries", type=int, default=3, help="guardrail_max_retries for the task.")
    parser.add_argument("--verbose", action="store_true", help="Verbose crew output (live).")
    return parser.parse_args(argv)


def show(name: str, guardrail: Guardrail, output: str) -> None:
    """Run one guardrail on one canned output and print the verdict."""
    ok, result = guardrail(output)
    verdict = "PASS" if ok else "FAIL"
    detail = f"validated output: {str(result)[:70]!r}" if ok else result
    print(f"  {verdict:4s} {name:<26s} <- {CANNED_LABELS.get(output, 'text')}")
    print(f"       {detail}")


CANNED_LABELS = {value: key for key, value in CANNED_OUTPUTS.items()}


def run_demo(max_words: int, max_retries: int) -> int:
    """Canned outputs through every validator, then the retry loop with a fake agent."""
    print("1. Guardrails on canned outputs\n")
    length = validate_summary_length(max_words)
    schema = validate_json_schema(REPORT_SCHEMA)
    placeholders = validate_no_placeholders()
    sections = validate_contains_sections(["Summary", "Findings", "Recommendations"])

    show(length.__name__, length, CANNED_OUTPUTS["summary_120_words"])
    show(length.__name__, length, CANNED_OUTPUTS["summary_212_words"])
    show("validate_json_schema", schema, CANNED_OUTPUTS["json_valid"])
    show("validate_json_schema", schema, CANNED_OUTPUTS["json_fenced"])
    show("validate_json_schema", schema, CANNED_OUTPUTS["json_missing_field"])
    show("validate_json_schema", schema, CANNED_OUTPUTS["json_broken"])
    show("validate_no_placeholders", placeholders, CANNED_OUTPUTS["placeholders"])
    show("validate_no_placeholders", placeholders, CANNED_OUTPUTS["clean_text"])
    show("validate_contains_sections", sections, CANNED_OUTPUTS["report_complete"])
    show("validate_contains_sections", sections, CANNED_OUTPUTS["report_missing_section"])
    chain = all_of(validate_no_placeholders(), validate_summary_length(max_words))
    show("all_of(no_placeholders, length)", chain, CANNED_OUTPUTS["placeholders"])

    print(f"\n2. Retry loop with a fake agent (limit {max_words} words, max_retries={max_retries})\n")
    lengths = iter([240, 190, 140, 120])

    def fake_agent(feedback: str | None) -> str:
        """Starts too long and shortens on every retry, like an agent reading the error."""
        n = next(lengths)
        note = "first attempt" if feedback is None else "after feedback: " + feedback.splitlines()[0][:60]
        print(f"  agent produced {n} words ({note})")
        return words(n)

    try:
        result = run_with_guardrail(fake_agent, validate_summary_length(max_words), max_retries=max_retries)
    except GuardrailRetryError as exc:
        print(f"  gave up: {exc}")
        return 1
    for attempt in result.attempts:
        print(f"  attempt {attempt.number}: {'PASS' if attempt.ok else 'FAIL - ' + attempt.message}")
    print(f"  accepted after {result.retries_used} retries: {word_count(result.validated_output)} words")

    print("\n3. Same loop with an agent that never complies (max_retries=1)\n")
    try:
        run_with_guardrail(lambda feedback: words(300), validate_summary_length(max_words), max_retries=1)
    except GuardrailRetryError as exc:
        print(f"  raised GuardrailRetryError: {exc}")
    return 0


def run_live(args: argparse.Namespace) -> int:
    """Kick off the writer crew; the guardrail trips and CrewAI retries."""
    import os

    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Use --demo for the offline path.")
    from guardrails.crew import run_guarded_summary

    text = Path(args.text).read_text(encoding="utf-8") if args.text else SOURCE_TEXT
    print(f"asking for ~{args.target_words} words, guardrail accepts {args.max_words}, max_retries={args.max_retries}\n")
    try:
        result = run_guarded_summary(
            text,
            target_words=args.target_words,
            max_words=args.max_words,
            max_retries=args.max_retries,
            verbose=args.verbose,
        )
    except Exception as exc:  # noqa: BLE001 - CrewAI raises a plain Exception when retries are exhausted
        print(f"\ncrew failed: {exc}")
        return 1
    print(f"\nfinal output ({word_count(result.raw)} words):\n{result.raw}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    load_dotenv()
    args = parse_args(argv)
    if args.demo:
        return run_demo(args.max_words, args.max_retries)
    return run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
