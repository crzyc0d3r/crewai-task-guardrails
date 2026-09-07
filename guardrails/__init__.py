"""Code-based task guardrails for CrewAI.

A guardrail is a callable that receives the task output and returns
``(True, validated_output)`` or ``(False, "error message")``. CrewAI feeds the
error message back to the agent and retries the task up to ``guardrail_max_retries``
times before raising.
"""

from guardrails.validators import (
    Guardrail,
    all_of,
    output_text,
    validate_contains_sections,
    validate_json_schema,
    validate_no_placeholders,
    validate_summary_length,
)

__all__ = [
    "Guardrail",
    "all_of",
    "output_text",
    "validate_contains_sections",
    "validate_json_schema",
    "validate_no_placeholders",
    "validate_summary_length",
]
