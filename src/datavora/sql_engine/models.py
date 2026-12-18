"""Pydantic v2 models and exceptions for validated DuckDB SQL query plans."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class SQLValidationError(ValueError):
    """Raised when candidate SQL fails sqlglot security or allowlist validation."""


class SQLExecutionError(RuntimeError):
    """Raised when DuckDB query execution fails."""


class SQLTimeoutError(SQLExecutionError):
    """Raised when a DuckDB query exceeds the configured execution timeout."""


class QuerySpec(BaseModel):
    """Single analytical SQL query planned for validation and execution."""

    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(..., min_length=1, description="Unique identifier for the query.")
    purpose: str = Field(..., min_length=1, description="Analytical question answered by the SQL.")
    sql: str = Field(..., min_length=1, description="Candidate SELECT-only SQL statement.")
    source_tables: list[str] = Field(
        default_factory=list, description="Allowlisted table names referenced by the query."
    )
    expected_columns: list[str] = Field(
        default_factory=list, description="Expected output column names."
    )
    row_limit: int = Field(
        default=1000, ge=1, le=100_000, description="Maximum number of rows allowed."
    )


class QueryPlan(BaseModel):
    """Collection of SQL queries planned for a dataset analytics workflow."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(..., min_length=1, description="Target dataset identifier.")
    queries: list[QuerySpec] = Field(
        default_factory=list, description="Analytical queries to validate and run on DuckDB."
    )


class GeneratedSQL(BaseModel):
    """Structured LLM output containing a candidate DuckDB SELECT query."""

    model_config = ConfigDict(extra="forbid")

    sql: str = Field(..., min_length=1, description="Candidate DuckDB SELECT/WITH statement.")
    explanation: str = Field(
        ..., min_length=1, description="Brief explanation of how the SQL answers the question."
    )
    source_tables: list[str] = Field(
        default_factory=list, description="Analytics table names referenced by the query."
    )


class QueryResult(BaseModel):
    """Execution output returned by the DuckDB SQL engine."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    dataframe: pd.DataFrame
    executed_sql: str = Field(..., min_length=1)
    execution_time_ms: float = Field(..., ge=0.0)
    row_count: int = Field(..., ge=0)
    repaired: bool = Field(default=False)
    attempts: int = Field(default=1, ge=1)
    source: Literal["template", "llm", "direct"] = Field(default="direct")


class AuditLogEntry(BaseModel):
    """Audit record persisted in SQLite for every attempted SQL query."""

    model_config = ConfigDict(extra="forbid")

    audit_id: int | None = None
    timestamp: str
    dataset_id: str | None = None
    user_question: str | None = None
    source: Literal["template", "llm", "direct"]
    raw_sql: str
    executed_sql: str | None = None
    status: Literal["success", "validation_failed", "execution_failed"]
    row_count: int | None = None
    execution_time_ms: float | None = None
    error_message: str | None = None
