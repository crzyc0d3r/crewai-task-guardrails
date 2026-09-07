"""Guardrail factories compatible with ``Task(guardrail=...)`` / ``Task(guardrails=[...])``.

Each factory returns a closure ``guardrail(output) -> tuple[bool, Any]``:

* ``output`` is whatever CrewAI hands over - a ``TaskOutput`` (``.raw`` holds the
  text), a ``LiteAgentOutput``, or a plain ``str`` when you call the guardrail
  yourself. :func:`output_text` normalises all of them.
* On success the second element is the validated (possibly cleaned) text; CrewAI
  writes a string result back into ``task_output.raw``.
* On failure the second element is an actionable message; CrewAI appends it to the
  agent's next attempt as "Previous attempt failed validation: ...".

CrewAI validates the callable at ``Task`` construction: exactly one parameter without
a default, and if a return annotation is present it must be ``tuple[bool, Any]``
(inspected at runtime, so this module deliberately does not use
``from __future__ import annotations``, which would turn the annotation into a string).
"""

import json
import re
from typing import Any, Callable, Iterable, Sequence

Guardrail = Callable[[Any], tuple[bool, Any]]

# Patterns are compiled without flags; use inline ``(?i)`` where case should not matter.
# ``TODO`` / ``TBD`` / ``XXX`` are matched in upper case only so ordinary prose
# ("the todo list feature") does not trip the check.
DEFAULT_PLACEHOLDER_PATTERNS: tuple[str, ...] = (
    r"(?i)\[(?:insert|add|your|company|name|date|placeholder|todo|tbd)[^\]]*\]",  # [Insert name], [Your Company]
    r"\{\{[^}]*\}\}",  # {{ variable }}
    r"(?i)<(?:insert|placeholder|your|name|date)[^>]*>",  # <insert title>
    r"\bTODO\b",
    r"\bTBD\b",
    r"\bXXX+\b",
    r"(?i)lorem ipsum",
    r"\[\.\.\.\]",
)

_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n(.*?)\n```\s*$", re.DOTALL)


# --------------------------------------------------------------------------- helpers


def output_text(output: Any) -> str:
    """Text of a task output, whether it is a ``TaskOutput``, ``LiteAgentOutput`` or ``str``."""
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    raw = getattr(output, "raw", None)
    if isinstance(raw, str):
        return raw
    return str(output)


def word_count(text: str) -> int:
    """Whitespace-delimited word count."""
    return len(text.split())


def strip_code_fence(text: str) -> str:
    """Return the body of a single fenced block, or the text unchanged."""
    match = _FENCE_RE.match(text.strip())
    return match.group(1) if match else text


def _named(guardrail: Guardrail, name: str) -> Guardrail:
    """Give the closure a readable ``__name__`` (CrewAI reports it in guardrail events)."""
    guardrail.__name__ = name
    guardrail.__qualname__ = name
    return guardrail


# --------------------------------------------------------------------------- factories


def validate_summary_length(max_words: int = 150, min_words: int = 0) -> Guardrail:
    """Fail when the output has more than ``max_words`` (or fewer than ``min_words``) words."""
    if max_words <= 0 or min_words < 0 or min_words > max_words:
        raise ValueError("need 0 <= min_words <= max_words and max_words > 0")

    def guardrail(output: Any) -> tuple[bool, Any]:
        text = output_text(output).strip()
        count = word_count(text)
        if count > max_words:
            return False, (
                f"Summary has {count} words; the limit is {max_words}. "
                f"Cut at least {count - max_words} words and keep only the essential points."
            )
        if count < min_words:
            return False, f"Summary has {count} words; at least {min_words} are required. Add the missing detail."
        return True, text

    return _named(guardrail, f"validate_summary_length(max_words={max_words})")


def validate_json_schema(schema: dict[str, Any]) -> Guardrail:
    """Fail unless the output parses as JSON and satisfies ``schema`` (JSON Schema).

    Uses the ``jsonschema`` package when installed; otherwise a minimal checker that
    understands ``type`` (object/array/string/number/integer/boolean), ``required``,
    ``properties`` and ``items``. The validated output is the canonical JSON text
    (code fences removed), so downstream ``output_json`` parsing gets clean input.
    """

    def guardrail(output: Any) -> tuple[bool, Any]:
        text = strip_code_fence(output_text(output)).strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            return False, f"Output is not valid JSON ({exc.msg} at line {exc.lineno}). Return only a JSON document."
        problems = check_schema(data, schema)
        if problems:
            return False, "JSON does not match the schema: " + "; ".join(problems[:5]) + "."
        return True, json.dumps(data, ensure_ascii=False)

    return _named(guardrail, "validate_json_schema")


def validate_no_placeholders(patterns: Iterable[str] = DEFAULT_PLACEHOLDER_PATTERNS) -> Guardrail:
    """Fail when template placeholders such as ``[Insert name]``, ``{{var}}``, ``TODO`` remain.

    ``patterns`` replaces the default list; add ``(?i)`` inside a pattern for
    case-insensitive matching.
    """
    compiled = [re.compile(pattern) for pattern in patterns]

    def guardrail(output: Any) -> tuple[bool, Any]:
        text = output_text(output)
        found: list[str] = []
        for pattern in compiled:
            found.extend(match.group(0) for match in pattern.finditer(text))
        if found:
            unique = list(dict.fromkeys(found))
            shown = ", ".join(repr(item) for item in unique[:5])
            return False, f"Output still contains placeholder text: {shown}. Replace every placeholder with real content."
        return True, text

    return _named(guardrail, "validate_no_placeholders")


def validate_contains_sections(sections: Sequence[str], case_sensitive: bool = False) -> Guardrail:
    """Fail unless every section heading in ``sections`` appears as a heading line.

    A heading line is a Markdown heading (``## Title``), a bold line (``**Title**``),
    or a line that starts with the title followed by a colon (``Title:``).
    """
    if not sections:
        raise ValueError("sections must not be empty")
    flags = 0 if case_sensitive else re.IGNORECASE
    matchers = {
        section: re.compile(
            rf"^\s*(?:#{{1,6}}\s*|\*\*|__)?\s*{re.escape(section)}\s*(?:\*\*|__)?\s*:?\s*$",
            flags | re.MULTILINE,
        )
        for section in sections
    }

    def guardrail(output: Any) -> tuple[bool, Any]:
        text = output_text(output)
        missing = [section for section, matcher in matchers.items() if not matcher.search(text)]
        if missing:
            return False, (
                f"Missing section heading(s): {', '.join(missing)}. "
                f"Use exactly these headings: {', '.join(sections)}."
            )
        return True, text

    return _named(guardrail, f"validate_contains_sections({list(sections)})")


def all_of(*guardrails: Guardrail) -> Guardrail:
    """Run guardrails in order, passing each one's validated output to the next.

    Equivalent to ``Task(guardrails=[...])`` but packaged as a single callable, useful
    when only ``guardrail=`` is available or for testing chains in isolation.
    """
    if not guardrails:
        raise ValueError("all_of needs at least one guardrail")

    def guardrail(output: Any) -> tuple[bool, Any]:
        current: Any = output
        for check in guardrails:
            ok, result = check(current)
            if not ok:
                return False, result
            current = result
        return True, current

    return _named(guardrail, "all_of(" + ", ".join(getattr(g, "__name__", "guardrail") for g in guardrails) + ")")


# --------------------------------------------------------------------------- schema checking

_TYPE_MAP: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "null": (type(None),),
}


def check_schema(data: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Return a list of human-readable schema violations (empty when valid)."""
    try:
        import jsonschema  # type: ignore
    except ImportError:
        return _minimal_check(data, schema, path)
    validator = jsonschema.Draft202012Validator(schema)
    problems = []
    for error in sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path)):
        location = "$" + "".join(f"[{p!r}]" if isinstance(p, int) else f".{p}" for p in error.absolute_path)
        problems.append(f"{location}: {error.message}")
    return problems


def _is_type(value: Any, name: str) -> bool:
    """JSON-Schema type test (``bool`` is not an ``integer``/``number`` here, unlike in Python)."""
    if name == "boolean":
        return isinstance(value, bool)
    if name in ("integer", "number"):
        return isinstance(value, _TYPE_MAP[name]) and not isinstance(value, bool)
    return isinstance(value, _TYPE_MAP.get(name, ()))


def _minimal_check(data: Any, schema: dict[str, Any], path: str) -> list[str]:
    problems: list[str] = []
    expected = schema.get("type")
    if expected:
        names = [expected] if isinstance(expected, str) else list(expected)
        if not any(_is_type(data, name) for name in names):
            problems.append(f"{path}: expected {expected}, got {type(data).__name__}")
            return problems
    if isinstance(data, dict):
        for key in schema.get("required", []):
            if key not in data:
                problems.append(f"{path}: missing required property '{key}'")
        for key, sub_schema in (schema.get("properties") or {}).items():
            if key in data:
                problems.extend(_minimal_check(data[key], sub_schema, f"{path}.{key}"))
    if isinstance(data, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(data):
            problems.extend(_minimal_check(item, schema["items"], f"{path}[{index}]"))
    return problems
