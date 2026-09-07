"""Validators with plain strings and with real ``TaskOutput`` objects."""

from __future__ import annotations

import json

import pytest

from guardrails.samples import CANNED_OUTPUTS, REPORT_SCHEMA, words
from guardrails.validators import (
    all_of,
    check_schema,
    output_text,
    strip_code_fence,
    validate_contains_sections,
    validate_json_schema,
    validate_no_placeholders,
    validate_summary_length,
    word_count,
)

# ----------------------------------------------------------------- helpers


def test_output_text_accepts_str_taskoutput_and_none(task_output) -> None:
    assert output_text("plain") == "plain"
    assert output_text(task_output("from task")) == "from task"
    assert output_text(None) == ""
    assert output_text(12) == "12"


def test_word_count_and_fence_stripping() -> None:
    assert word_count("one two  three\nfour") == 4
    assert strip_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fence("no fence") == "no fence"


# ----------------------------------------------------------------- summary length


def test_summary_length_passes_and_returns_stripped_text(task_output) -> None:
    guardrail = validate_summary_length(150)
    ok, result = guardrail("  " + words(120) + "  ")
    assert ok is True and result == words(120)
    ok, result = guardrail(task_output(words(150)))
    assert ok is True and word_count(result) == 150


def test_summary_length_fails_with_actionable_message(task_output) -> None:
    ok, message = validate_summary_length(150)(task_output(words(212)))
    assert ok is False
    assert "212 words" in message and "limit is 150" in message and "62 words" in message


def test_summary_length_minimum_and_validation() -> None:
    ok, message = validate_summary_length(150, min_words=50)(words(20))
    assert ok is False and "at least 50" in message
    with pytest.raises(ValueError):
        validate_summary_length(0)
    with pytest.raises(ValueError):
        validate_summary_length(10, min_words=20)


def test_summary_length_name_is_descriptive() -> None:
    assert validate_summary_length(150).__name__ == "validate_summary_length(max_words=150)"


# ----------------------------------------------------------------- json schema


def test_json_schema_passes_and_canonicalises(task_output) -> None:
    guardrail = validate_json_schema(REPORT_SCHEMA)
    ok, result = guardrail(task_output(CANNED_OUTPUTS["json_fenced"]))
    assert ok is True
    assert json.loads(result) == {"title": "RAG in one page", "word_count": 120, "tags": ["rag"]}
    assert not result.startswith("```")


def test_json_schema_reports_missing_and_wrong_types() -> None:
    guardrail = validate_json_schema(REPORT_SCHEMA)
    ok, message = guardrail(CANNED_OUTPUTS["json_missing_field"])
    assert ok is False and "word_count" in message
    ok, message = guardrail('{"title": "x", "word_count": "many"}')
    assert ok is False and "word_count" in message


def test_json_schema_rejects_broken_json() -> None:
    ok, message = validate_json_schema(REPORT_SCHEMA)(CANNED_OUTPUTS["json_broken"])
    assert ok is False and message.startswith("Output is not valid JSON")


def test_check_schema_minimal_fallback_matches_jsonschema(monkeypatch) -> None:
    import builtins

    real_import = builtins.__import__

    def no_jsonschema(name, *args, **kwargs):
        if name == "jsonschema":
            raise ImportError
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_jsonschema)
    assert check_schema({"title": "t", "word_count": 3, "tags": ["a"]}, REPORT_SCHEMA) == []
    problems = check_schema({"title": "t", "word_count": True, "tags": [1]}, REPORT_SCHEMA)
    assert any("word_count" in p for p in problems)
    assert any("tags[0]" in p for p in problems)
    assert check_schema({"title": "t"}, REPORT_SCHEMA) == ["$: missing required property 'word_count'"]
    assert check_schema([], REPORT_SCHEMA)[0].startswith("$: expected object")


# ----------------------------------------------------------------- placeholders


def test_no_placeholders_detects_common_patterns(task_output) -> None:
    ok, message = validate_no_placeholders()(task_output(CANNED_OUTPUTS["placeholders"]))
    assert ok is False
    for item in ("[Insert customer name]", "{{agent_name}}", "TODO"):
        assert item in message


@pytest.mark.parametrize(
    "text",
    ["Dear Ada, thanks.", "Use the todo list feature.", "Version 2.0 of the XX standard", "See [docs](https://x.y) for details."],
)
def test_no_placeholders_ignores_normal_text(text: str) -> None:
    ok, result = validate_no_placeholders()(text)
    assert ok is True and result == text


def test_no_placeholders_custom_patterns() -> None:
    guardrail = validate_no_placeholders([r"\bREDACTED\b"])
    assert guardrail("name: REDACTED")[0] is False
    assert guardrail("Dear [Insert name]")[0] is True  # defaults replaced, not extended


# ----------------------------------------------------------------- sections


def test_contains_sections_accepts_heading_styles() -> None:
    guardrail = validate_contains_sections(["Summary", "Findings", "Recommendations"])
    text = "# Summary\n...\n**Findings**\n...\nRecommendations:\n- do x"
    assert guardrail(text) == (True, text)


def test_contains_sections_reports_missing(task_output) -> None:
    guardrail = validate_contains_sections(["Summary", "Findings", "Recommendations"])
    ok, message = guardrail(task_output(CANNED_OUTPUTS["report_missing_section"]))
    assert ok is False
    assert message.startswith("Missing section heading(s): Recommendations")


def test_contains_sections_case_sensitivity_and_inline_mentions() -> None:
    assert validate_contains_sections(["Summary"])("## summary\ntext")[0] is True
    assert validate_contains_sections(["Summary"], case_sensitive=True)("## summary\ntext")[0] is False
    assert validate_contains_sections(["Summary"])("The summary is below but there is no heading")[0] is False
    with pytest.raises(ValueError):
        validate_contains_sections([])


# ----------------------------------------------------------------- composition


def test_all_of_chains_and_threads_validated_output() -> None:
    chain = all_of(validate_json_schema(REPORT_SCHEMA), validate_no_placeholders())
    ok, result = chain(CANNED_OUTPUTS["json_fenced"])
    assert ok is True and json.loads(result)["title"] == "RAG in one page"
    ok, message = all_of(validate_no_placeholders(), validate_summary_length(5))(CANNED_OUTPUTS["placeholders"])
    assert ok is False and "placeholder" in message
    ok, message = all_of(validate_summary_length(5), validate_no_placeholders())(CANNED_OUTPUTS["placeholders"])
    assert ok is False and "words" in message
    with pytest.raises(ValueError):
        all_of()


# ----------------------------------------------------------------- CrewAI contract


@pytest.mark.parametrize(
    "factory",
    [
        lambda: validate_summary_length(150),
        lambda: validate_json_schema(REPORT_SCHEMA),
        lambda: validate_no_placeholders(),
        lambda: validate_contains_sections(["Summary"]),
        lambda: all_of(validate_no_placeholders(), validate_summary_length(150)),
    ],
)
def test_guardrails_are_accepted_by_crewai_task(factory) -> None:
    """CrewAI validates the signature and return annotation at Task construction."""
    from crewai import Task

    task = Task(description="d", expected_output="e", guardrail=factory(), guardrail_max_retries=2)
    assert task.guardrail_max_retries == 2
    multi = Task(description="d", expected_output="e", guardrails=[factory(), validate_no_placeholders()])
    assert len(multi._guardrails) == 2


def test_deprecated_max_retries_alias_still_maps() -> None:
    from crewai import Task

    with pytest.warns(DeprecationWarning):
        task = Task(description="d", expected_output="e", guardrail=validate_summary_length(150), max_retries=4)
    assert task.guardrail_max_retries == 4


def test_crewai_process_guardrail_uses_our_tuple_contract(task_output) -> None:
    """Run CrewAI's own guardrail processor with a real TaskOutput."""
    from crewai.utilities.guardrail import process_guardrail

    failed = process_guardrail(output=task_output(words(212)), guardrail=validate_summary_length(150), retry_count=0)
    assert failed.success is False and "212 words" in failed.error
    passed = process_guardrail(output=task_output(" " + words(100)), guardrail=validate_summary_length(150), retry_count=1)
    assert passed.success is True and passed.result == words(100)
