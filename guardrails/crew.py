"""Demo crew: one writer agent, one summarise task guarded by ``validate_summary_length``.

``run_guarded_summary`` asks for a ~200-word summary while the guardrail allows 150,
so the first attempt normally trips the guardrail and CrewAI retries with the
error message in context. Guardrail events are printed as they happen.
"""

from __future__ import annotations

import os
from typing import Any

from crewai import LLM, Agent, Crew, Process, Task
from crewai.crews.crew_output import CrewOutput
from crewai.events import crewai_event_bus
from crewai.events.types.llm_guardrail_events import LLMGuardrailCompletedEvent, LLMGuardrailStartedEvent

from guardrails.validators import validate_summary_length

DEFAULT_MODEL = "openai/gpt-4o-mini"


def build_llm() -> LLM:
    """OpenAI (or any OpenAI-compatible endpoint via ``OPENAI_API_BASE``)."""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set (use --demo for the offline path).")
    kwargs: dict[str, Any] = {"model": os.getenv("GUARDRAIL_DEMO_MODEL", DEFAULT_MODEL), "temperature": 0.7}
    if os.getenv("OPENAI_API_BASE"):
        kwargs["base_url"] = os.environ["OPENAI_API_BASE"]
    return LLM(**kwargs)


def build_writer(llm: LLM | None = None) -> Agent:
    """A writer that tends to be verbose, which is what makes the guardrail interesting."""
    return Agent(
        role="Technical Writer",
        goal="Write clear, complete summaries of technical material.",
        backstory="You write for busy engineers. You cover every important point and you follow length limits when told.",
        llm=llm or build_llm(),
        allow_delegation=False,
        verbose=False,
    )


def build_summary_task(agent: Agent, source_text: str, target_words: int = 200, max_words: int = 150, max_retries: int = 3) -> Task:
    """Ask for ``target_words`` words but only accept ``max_words``: the guardrail must trip."""
    return Task(
        name="summarize",
        description=(
            f"Write a summary of about {target_words} words of the following text. Cover every key point.\n\n"
            f"TEXT:\n{source_text}"
        ),
        expected_output=f"A prose summary of roughly {target_words} words.",
        agent=agent,
        guardrail=validate_summary_length(max_words),
        guardrail_max_retries=max_retries,  # `max_retries=` still works but is deprecated
    )


def build_crew(source_text: str, *, target_words: int = 200, max_words: int = 150, max_retries: int = 3, llm: LLM | None = None, verbose: bool = False) -> Crew:
    """Single-agent, single-task crew."""
    writer = build_writer(llm)
    return Crew(agents=[writer], tasks=[build_summary_task(writer, source_text, target_words, max_words, max_retries)], process=Process.sequential, verbose=verbose)


def install_guardrail_logger(printer=print) -> None:
    """Print guardrail start/finish events (attempt number, verdict, message)."""

    @crewai_event_bus.on(LLMGuardrailStartedEvent)
    def _started(source: Any, event: LLMGuardrailStartedEvent) -> None:  # noqa: ARG001
        printer(f"[guardrail] attempt {event.retry_count + 1}: running {event.guardrail_name} ({event.guardrail_type})")

    @crewai_event_bus.on(LLMGuardrailCompletedEvent)
    def _completed(source: Any, event: LLMGuardrailCompletedEvent) -> None:  # noqa: ARG001
        if event.success:
            printer(f"[guardrail] attempt {event.retry_count + 1}: PASS")
        else:
            printer(f"[guardrail] attempt {event.retry_count + 1}: FAIL - {event.error}")


def run_guarded_summary(source_text: str, *, target_words: int = 200, max_words: int = 150, max_retries: int = 3, verbose: bool = False) -> CrewOutput:
    """Kick off the demo crew with guardrail logging attached."""
    install_guardrail_logger()
    crew = build_crew(source_text, target_words=target_words, max_words=max_words, max_retries=max_retries, verbose=verbose)
    return crew.kickoff()
