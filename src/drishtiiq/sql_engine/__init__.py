"""Validated DuckDB SQL analytics engine package."""

from __future__ import annotations

from drishtiiq.sql_engine.audit import QueryAuditLogger
from drishtiiq.sql_engine.executor import SQLEngine, execute_sql
from drishtiiq.sql_engine.models import (
    AuditLogEntry,
    GeneratedSQL,
    QueryPlan,
    QueryResult,
    QuerySpec,
    SQLExecutionError,
    SQLTimeoutError,
    SQLValidationError,
)
from drishtiiq.sql_engine.templates import (
    avg_kpi_sql,
    count_distinct_kpi_sql,
    growth_pct_kpi_sql,
    mom_kpi_sql,
    sum_kpi_sql,
    top_n_kpi_sql,
    trend_by_date_grain_sql,
    yoy_kpi_sql,
)
from drishtiiq.sql_engine.validator import normalize_allowlist, validate_sql

__all__ = [
    "AuditLogEntry",
    "GeneratedSQL",
    "QueryAuditLogger",
    "QueryPlan",
    "QueryResult",
    "QuerySpec",
    "SQLEngine",
    "SQLExecutionError",
    "SQLTimeoutError",
    "SQLValidationError",
    "avg_kpi_sql",
    "count_distinct_kpi_sql",
    "execute_sql",
    "growth_pct_kpi_sql",
    "mom_kpi_sql",
    "normalize_allowlist",
    "sum_kpi_sql",
    "top_n_kpi_sql",
    "trend_by_date_grain_sql",
    "validate_sql",
    "yoy_kpi_sql",
]
