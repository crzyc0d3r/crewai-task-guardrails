"""Telemetry off, package importable, a TaskOutput factory."""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def task_output():
    """Build a real ``crewai.TaskOutput`` around some raw text."""
    from crewai.tasks.output_format import OutputFormat
    from crewai.tasks.task_output import TaskOutput

    def _make(raw: str) -> TaskOutput:
        return TaskOutput(description="test task", raw=raw, agent="tester", output_format=OutputFormat.RAW)

    return _make
