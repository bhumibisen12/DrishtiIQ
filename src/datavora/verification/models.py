"""Pydantic v2 result model for DuckDB-vs-Pandas numeric verification."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class VerificationResult(BaseModel):
    """Comparison outcome between DuckDB execution and an independent Pandas calculation."""

    model_config = ConfigDict(extra="forbid")

    matches: bool = Field(..., description="True if DuckDB and Pandas agree within tolerance.")
    expected: Any = Field(default=None, description="Independent plain-Pandas expected value(s).")
    actual: Any = Field(default=None, description="DuckDB SQL execution value(s).")
    tolerance: float = Field(default=1e-4, ge=0.0, description="Numeric comparison tolerance.")
    reason: str = Field(..., min_length=1, description="Human-readable pass/mismatch summary.")
    sql_used: str | None = Field(default=None, description="Validated SQL executed for check.")
    checked_count: int = Field(default=0, ge=0, description="Number of values/rows verified.")
    max_abs_diff: float = Field(default=0.0, ge=0.0, description="Maximum observed numeric delta.")
