"""Independent DuckDB-vs-Pandas numeric verification module."""

from __future__ import annotations

from datavora.verification.engine import (
    verify_chart_visual,
    verify_copilot_answer,
    verify_kpi_template,
)
from datavora.verification.models import VerificationResult

__all__ = [
    "VerificationResult",
    "verify_chart_visual",
    "verify_copilot_answer",
    "verify_kpi_template",
]
