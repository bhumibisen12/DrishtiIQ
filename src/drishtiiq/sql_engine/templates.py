"""Prebuilt deterministic KPI SQL templates (no LLM dependency)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Set
from typing import Literal

from drishtiiq.sql_engine.models import SQLValidationError
from drishtiiq.sql_engine.validator import normalize_allowlist, validate_sql

_IDENTIFIER_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_VALID_GRAINS = {"day", "week", "month", "quarter", "year"}
_VALID_AGGS = {"sum", "avg", "count", "count_distinct", "min", "max"}


def _quote_ident(name: str) -> str:
    """Validate and double-quote a SQL identifier safely."""
    cleaned = name.strip()
    if not _IDENTIFIER_RE.match(cleaned):
        raise SQLValidationError(f"Unsafe SQL identifier: '{name}'.")
    return f'"{cleaned}"'


def _assert_known(
    table: str,
    columns: list[str],
    allowed_tables: Mapping[str, Set[str]] | None,
) -> None:
    """Validate table and column names against `allowed_tables` if supplied."""
    if allowed_tables is None:
        return
    norm = normalize_allowlist(allowed_tables)
    t_key = table.strip().lower()
    if t_key not in norm:
        raise SQLValidationError(f"Table '{table}' is not in the allowlist.")
    for col in columns:
        if col.strip().lower() not in norm[t_key]:
            raise SQLValidationError(f"Column '{col}' is not in allowlist for table '{table}'.")


def _finalize_sql(
    sql: str,
    allowed_tables: Mapping[str, Set[str]] | None,
    max_rows: int,
) -> str:
    """Run final sqlglot validation when `allowed_tables` is provided."""
    if allowed_tables is not None:
        return validate_sql(sql, allowed_tables=allowed_tables, max_rows=max_rows)
    return sql


def sum_kpi_sql(
    table: str,
    column: str,
    *,
    alias: str = "total_value",
    group_by: list[str] | None = None,
    limit: int = 1000,
    allowed_tables: Mapping[str, Set[str]] | None = None,
) -> str:
    """Build a deterministic SUM KPI query."""
    groups = group_by or []
    _assert_known(table, [column, *groups], allowed_tables)
    t_q = _quote_ident(table)
    c_q = _quote_ident(column)
    a_q = _quote_ident(alias)

    if groups:
        g_cols = ", ".join(_quote_ident(g) for g in groups)
        sql = f"SELECT {g_cols}, SUM({c_q}) AS {a_q} FROM {t_q} GROUP BY {g_cols} LIMIT {limit}"
    else:
        sql = f"SELECT SUM({c_q}) AS {a_q} FROM {t_q} LIMIT {limit}"
    return _finalize_sql(sql, allowed_tables, limit)


def avg_kpi_sql(
    table: str,
    column: str,
    *,
    alias: str = "avg_value",
    group_by: list[str] | None = None,
    limit: int = 1000,
    allowed_tables: Mapping[str, Set[str]] | None = None,
) -> str:
    """Build a deterministic AVG KPI query."""
    groups = group_by or []
    _assert_known(table, [column, *groups], allowed_tables)
    t_q = _quote_ident(table)
    c_q = _quote_ident(column)
    a_q = _quote_ident(alias)

    if groups:
        g_cols = ", ".join(_quote_ident(g) for g in groups)
        sql = f"SELECT {g_cols}, AVG({c_q}) AS {a_q} FROM {t_q} GROUP BY {g_cols} LIMIT {limit}"
    else:
        sql = f"SELECT AVG({c_q}) AS {a_q} FROM {t_q} LIMIT {limit}"
    return _finalize_sql(sql, allowed_tables, limit)


def count_distinct_kpi_sql(
    table: str,
    column: str,
    *,
    alias: str = "distinct_count",
    group_by: list[str] | None = None,
    limit: int = 1000,
    allowed_tables: Mapping[str, Set[str]] | None = None,
) -> str:
    """Build a deterministic COUNT(DISTINCT ...) KPI query."""
    groups = group_by or []
    _assert_known(table, [column, *groups], allowed_tables)
    t_q = _quote_ident(table)
    c_q = _quote_ident(column)
    a_q = _quote_ident(alias)

    if groups:
        g_cols = ", ".join(_quote_ident(g) for g in groups)
        sql = (
            f"SELECT {g_cols}, COUNT(DISTINCT {c_q}) AS {a_q} "
            f"FROM {t_q} GROUP BY {g_cols} LIMIT {limit}"
        )
    else:
        sql = f"SELECT COUNT(DISTINCT {c_q}) AS {a_q} FROM {t_q} LIMIT {limit}"
    return _finalize_sql(sql, allowed_tables, limit)


def growth_pct_kpi_sql(
    table: str,
    date_column: str,
    metric_column: str,
    *,
    grain: Literal["day", "week", "month", "quarter", "year"] = "month",
    limit: int = 1000,
    allowed_tables: Mapping[str, Set[str]] | None = None,
) -> str:
    """Build a period-over-period growth percentage query using LAG()."""
    if grain not in _VALID_GRAINS:
        raise SQLValidationError(f"Unsupported date grain: '{grain}'.")
    _assert_known(table, [date_column, metric_column], allowed_tables)
    t_q = _quote_ident(table)
    d_q = _quote_ident(date_column)
    m_q = _quote_ident(metric_column)

    sql = (
        f"WITH period_totals AS ("
        f"SELECT DATE_TRUNC('{grain}', CAST({d_q} AS TIMESTAMP)) AS period, "
        f"SUM({m_q}) AS current_value "
        f"FROM {t_q} GROUP BY 1"
        f"), lagged AS ("
        f"SELECT period, current_value, "
        f"LAG(current_value) OVER (ORDER BY period) AS previous_value "
        f"FROM period_totals"
        f") "
        f"SELECT period, current_value, previous_value, "
        f"ROUND((current_value - previous_value) * 100.0 / NULLIF(previous_value, 0), 2) "
        f"AS growth_pct "
        f"FROM lagged ORDER BY period ASC LIMIT {limit}"
    )
    return _finalize_sql(sql, allowed_tables, limit)


def mom_kpi_sql(
    table: str,
    date_column: str,
    metric_column: str,
    *,
    limit: int = 1000,
    allowed_tables: Mapping[str, Set[str]] | None = None,
) -> str:
    """Build a Month-over-Month (MoM) growth SQL query."""
    return growth_pct_kpi_sql(
        table,
        date_column,
        metric_column,
        grain="month",
        limit=limit,
        allowed_tables=allowed_tables,
    )


def yoy_kpi_sql(
    table: str,
    date_column: str,
    metric_column: str,
    *,
    grain: Literal["month", "quarter", "year"] = "month",
    limit: int = 1000,
    allowed_tables: Mapping[str, Set[str]] | None = None,
) -> str:
    """Build a Year-over-Year (YoY) comparison SQL query using seasonal LAG offset."""
    offsets = {"month": 12, "quarter": 4, "year": 1}
    if grain not in offsets:
        raise SQLValidationError(f"YoY grain must be one of {sorted(offsets.keys())}.")
    _assert_known(table, [date_column, metric_column], allowed_tables)

    offset = offsets[grain]
    t_q = _quote_ident(table)
    d_q = _quote_ident(date_column)
    m_q = _quote_ident(metric_column)

    sql = (
        f"WITH period_totals AS ("
        f"SELECT DATE_TRUNC('{grain}', CAST({d_q} AS TIMESTAMP)) AS period, "
        f"SUM({m_q}) AS current_value "
        f"FROM {t_q} GROUP BY 1"
        f"), lagged AS ("
        f"SELECT period, current_value, "
        f"LAG(current_value, {offset}) OVER (ORDER BY period) AS prior_year_value "
        f"FROM period_totals"
        f") "
        f"SELECT period, current_value, prior_year_value, "
        f"ROUND((current_value - prior_year_value) * 100.0 / NULLIF(prior_year_value, 0), 2) "
        f"AS yoy_pct "
        f"FROM lagged ORDER BY period ASC LIMIT {limit}"
    )
    return _finalize_sql(sql, allowed_tables, limit)


def top_n_kpi_sql(
    table: str,
    group_column: str,
    metric_column: str,
    *,
    agg: Literal["sum", "avg", "count", "count_distinct", "min", "max"] = "sum",
    n: int = 10,
    descending: bool = True,
    allowed_tables: Mapping[str, Set[str]] | None = None,
) -> str:
    """Build a Top-N ranked breakdown query."""
    if agg not in _VALID_AGGS:
        raise SQLValidationError(f"Unsupported aggregation: '{agg}'.")
    if n < 1:
        raise SQLValidationError("Top-N limit 'n' must be >= 1.")
    _assert_known(table, [group_column, metric_column], allowed_tables)

    t_q = _quote_ident(table)
    g_q = _quote_ident(group_column)
    m_q = _quote_ident(metric_column)
    agg_expr = f"COUNT(DISTINCT {m_q})" if agg == "count_distinct" else f"{agg.upper()}({m_q})"
    direction = "DESC" if descending else "ASC"

    sql = (
        f"SELECT {g_q}, {agg_expr} AS metric_value "
        f"FROM {t_q} GROUP BY {g_q} ORDER BY metric_value {direction} LIMIT {n}"
    )
    return _finalize_sql(sql, allowed_tables, n)


def trend_by_date_grain_sql(
    table: str,
    date_column: str,
    metric_column: str,
    *,
    grain: Literal["day", "week", "month", "quarter", "year"] = "month",
    agg: Literal["sum", "avg", "count", "count_distinct", "min", "max"] = "sum",
    limit: int = 1000,
    allowed_tables: Mapping[str, Set[str]] | None = None,
) -> str:
    """Build a time-series trend query aggregated by date grain."""
    if grain not in _VALID_GRAINS:
        raise SQLValidationError(f"Unsupported date grain: '{grain}'.")
    if agg not in _VALID_AGGS:
        raise SQLValidationError(f"Unsupported aggregation: '{agg}'.")
    _assert_known(table, [date_column, metric_column], allowed_tables)

    t_q = _quote_ident(table)
    d_q = _quote_ident(date_column)
    m_q = _quote_ident(metric_column)
    agg_expr = f"COUNT(DISTINCT {m_q})" if agg == "count_distinct" else f"{agg.upper()}({m_q})"

    sql = (
        f"SELECT DATE_TRUNC('{grain}', CAST({d_q} AS TIMESTAMP)) AS period, "
        f"{agg_expr} AS metric_value "
        f"FROM {t_q} GROUP BY 1 ORDER BY 1 ASC LIMIT {limit}"
    )
    return _finalize_sql(sql, allowed_tables, limit)
