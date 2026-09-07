"""The stand-alone retry loop and the demo crew wiring (no LLM calls)."""

from __future__ import annotations

import pytest

from guardrails.retry import FEEDBACK_TEMPLATE, GuardrailRetryError, run_with_guardrail
from guardrails.samples import SOURCE_TEXT, words
from guardrails.validators import validate_summary_length


def test_retry_loop_passes_feedback_and_stops_on_success() -> None:
    seen: list[str | None] = []
    lengths = iter([240, 190, 140])

    def agent(feedback: str | None) -> str:
        seen.append(feedback)
        return words(next(lengths))

    result = run_with_guardrail(agent, validate_summary_length(150), max_retries=3)
    assert [a.ok for a in result.attempts] == [False, False, True]
    assert result.retries_used == 2
    assert result.validated_output == words(140)
    assert seen[0] is None
    assert seen[1].startswith("### Previous attempt failed validation: Summary has 240 words")
    assert seen[1] == FEEDBACK_TEMPLATE.format(error=result.attempts[0].message, output=words(240))


def test_retry_loop_raises_after_max_retries() -> None:
    calls = {"n": 0}

    def stubborn(feedback: str | None) -> str:
        calls["n"] += 1
        return words(300)

    with pytest.raises(GuardrailRetryError, match="after 2 retries"):
        run_with_guardrail(stubborn, validate_summary_length(150), max_retries=2)
    assert calls["n"] == 3  # first attempt + 2 retries


def test_retry_loop_zero_retries_means_single_attempt() -> None:
    result = run_with_guardrail(lambda _: words(10), validate_summary_length(150), max_retries=0)
    assert result.retries_used == 0
    with pytest.raises(GuardrailRetryError):
        run_with_guardrail(lambda _: words(200), validate_summary_length(150), max_retries=0)
    with pytest.raises(ValueError):
        run_with_guardrail(lambda _: "x", validate_summary_length(150), max_retries=-1)


def test_demo_crew_is_wired_with_guardrail_and_retries() -> None:
    from crewai import LLM

    from guardrails.crew import build_crew

    crew = build_crew(SOURCE_TEXT, target_words=200, max_words=150, max_retries=3, llm=LLM(model="openai/gpt-4o-mini", api_key="dummy"))
    (task,) = crew.tasks
    assert task.guardrail_max_retries == 3
    assert callable(task.guardrail)
    assert task.guardrail.__name__ == "validate_summary_length(max_words=150)"
    assert "about 200 words" in task.description
    assert crew.agents[0].role == "Technical Writer"
    # the guardrail attached to the task really enforces the limit
    assert task.guardrail(words(200))[0] is False
    assert task.guardrail(words(150))[0] is True


def test_build_llm_requires_key(monkeypatch) -> None:
    from guardrails.crew import build_llm

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        build_llm()


def test_guardrail_logger_prints_events(task_output) -> None:
    from crewai.utilities.guardrail import process_guardrail

    from guardrails.crew import install_guardrail_logger

    from crewai.events import crewai_event_bus

    lines: list[str] = []
    install_guardrail_logger(printer=lines.append)
    process_guardrail(output=task_output(words(200)), guardrail=validate_summary_length(150), retry_count=0)
    process_guardrail(output=task_output(words(100)), guardrail=validate_summary_length(150), retry_count=1)
    crewai_event_bus.flush()  # handlers run on the bus's executor
    assert any("attempt 1: running validate_summary_length(max_words=150) (function)" in line for line in lines)
    assert any("attempt 1: FAIL" in line for line in lines)
    assert any("attempt 2: PASS" in line for line in lines)
