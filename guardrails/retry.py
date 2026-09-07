"""A stand-alone re-implementation of CrewAI's guardrail retry loop.

CrewAI's ``Task`` does this internally: run the agent, call the guardrail, and on
failure send the error back to the agent and run it again, up to
``guardrail_max_retries`` extra attempts, then raise. This module reproduces the
loop with a plain callable in place of the agent so the contract can be
demonstrated and unit tested without an LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from guardrails.validators import Guardrail

# Same wording CrewAI uses when it feeds the failure back to the agent.
FEEDBACK_TEMPLATE = (
    "### Previous attempt failed validation: {error}\n\n"
    "### Previous result:\n{output}\n\n"
    "Try again, making sure to address the validation error."
)

AgentFn = Callable[[str | None], str]


class GuardrailRetryError(RuntimeError):
    """Raised when every attempt failed validation."""


@dataclass
class Attempt:
    """One agent call and its verdict."""

    number: int
    output: str
    ok: bool
    message: str


@dataclass
class RetryResult:
    """Outcome of :func:`run_with_guardrail`."""

    validated_output: Any
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def retries_used(self) -> int:
        return max(0, len(self.attempts) - 1)


def run_with_guardrail(agent: AgentFn, guardrail: Guardrail, max_retries: int = 3) -> RetryResult:
    """Call ``agent(feedback)`` until ``guardrail`` passes or retries are exhausted.

    ``agent`` receives ``None`` on the first attempt and the formatted validation
    feedback afterwards - exactly what a CrewAI agent sees in its task context.
    Raises :class:`GuardrailRetryError` after ``max_retries`` failed retries.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")
    attempts: list[Attempt] = []
    feedback: str | None = None
    for number in range(1, max_retries + 2):
        output = agent(feedback)
        ok, result = guardrail(output)
        attempts.append(Attempt(number=number, output=output, ok=ok, message="" if ok else str(result)))
        if ok:
            return RetryResult(validated_output=result, attempts=attempts)
        feedback = FEEDBACK_TEMPLATE.format(error=result, output=output)
    last = attempts[-1]
    raise GuardrailRetryError(
        f"Task failed guardrail validation after {max_retries} retries. Last error: {last.message}"
    )
