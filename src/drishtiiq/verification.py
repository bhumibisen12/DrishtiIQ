"""Independent plain-Pandas numeric verification against DuckDB SQL execution."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any, Literal

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from drishtiiq.ai.copilot_models import ExplainOp
from drishtiiq.report.filter_engine import FilterState
from drishtiiq.report.models import VisualSpec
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
from drishtiiq.sql_engine.validator import validate_sql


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


_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _q(ident: str) -> str:
    if not _IDENT_RE.match(ident):
        raise ValueError(f"Unsafe SQL identifier: '{ident}'")
    return f'"{ident}"'


def _lit(val: Any) -> str:
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, int | float):
        return str(val)
    return "'" + str(val).replace("'", "''") + "'"


def _in_str_set(series: pd.Series, val_set: set[str]) -> np.ndarray:
    return series.map(
        lambda v, allowed=val_set: False if pd.isna(v) else str(v) in allowed
    ).to_numpy()


def _independent_pandas_filter(
    df: pd.DataFrame,
    state: FilterState | None,
    *,
    exclude_visual_id: str | None = None,
) -> pd.DataFrame:
    """Filter `df` using direct boolean indexing without calling `filter_engine`."""
    if state is None or df.empty:
        return df.copy()

    keep = np.ones(len(df), dtype=bool)
    for col, (lo_s, hi_s) in state.date_ranges.items():
        if col in df.columns:
            dt = pd.to_datetime(df[col], errors="coerce").dt.normalize()
            lo_d = pd.Timestamp(lo_s).normalize()
            hi_d = pd.Timestamp(hi_s).normalize()
            keep &= dt.notna().to_numpy() & (dt >= lo_d).to_numpy() & (dt <= hi_d).to_numpy()

    for col, vals in state.categories.items():
        if col in df.columns and vals:
            keep &= _in_str_set(df[col], set(map(str, vals)))

    for col, (lo, hi) in state.numeric_ranges.items():
        if col in df.columns:
            nums = pd.to_numeric(df[col], errors="coerce")
            keep &= (
                nums.notna().to_numpy()
                & (nums >= float(lo)).to_numpy()
                & (nums <= float(hi)).to_numpy()
            )

    q = state.search_query.strip().lower()
    if q:
        str_cols = [
            c
            for c in df.columns
            if pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_object_dtype(df[c])
        ]
        if str_cols:
            hit = np.zeros(len(df), dtype=bool)
            for c in str_cols:
                hit |= df[c].map(lambda v: False if pd.isna(v) else q in str(v).lower()).to_numpy()
            keep &= hit

    for src_vid, (col, vals) in state.cross_filters.items():
        if src_vid == exclude_visual_id or not vals or col not in df.columns:
            continue
        dt_series = pd.to_datetime(df[col], errors="coerce")
        if any(re.fullmatch(r"\d{4}-\d{2}", str(v)) for v in vals) and dt_series.notna().any():
            periods = dt_series.dt.strftime("%Y-%m")
            keep &= periods.isin(set(vals)).to_numpy()
        elif any(re.fullmatch(r"\d{4}-Q[1-4]", str(v)) for v in vals) and dt_series.notna().any():
            quarters = (
                dt_series.dt.year.astype("Int64").astype(str)
                + "-Q"
                + dt_series.dt.quarter.astype("Int64").astype(str)
            )
            keep &= quarters.isin(set(vals)).to_numpy()
        elif any(re.fullmatch(r"\d{4}", str(v)) for v in vals) and dt_series.notna().any():
            years = dt_series.dt.strftime("%Y")
            keep &= years.isin(set(vals)).to_numpy()
        else:
            keep &= _in_str_set(df[col], set(map(str, vals)))

    return df.iloc[keep].copy()


def _compare_numeric_frames(
    expected_df: pd.DataFrame,
    actual_df: pd.DataFrame,
    *,
    key_cols: Sequence[str],
    val_col: str,
    tolerance: float,
    sql_used: str | None = None,
) -> VerificationResult:
    """Compare aligned scalar or grouped numeric columns between Pandas and DuckDB."""
    if expected_df.empty and actual_df.empty:
        return VerificationResult(
            matches=True,
            expected=0,
            actual=0,
            tolerance=tolerance,
            reason="Verified against Pandas: both queries returned 0 rows.",
            sql_used=sql_used,
            checked_count=0,
            max_abs_diff=0.0,
        )

    if not key_cols:
        exp_val = float(pd.to_numeric(expected_df[val_col], errors="coerce").iloc[0])
        act_val = float(pd.to_numeric(actual_df[val_col], errors="coerce").iloc[0])
        if math.isnan(exp_val) and math.isnan(act_val):
            diff = 0.0
            ok = True
        else:
            diff = abs(exp_val - act_val)
            ok = diff <= tolerance
        return VerificationResult(
            matches=ok,
            expected=round(exp_val, 6) if not math.isnan(exp_val) else None,
            actual=round(act_val, 6) if not math.isnan(act_val) else None,
            tolerance=tolerance,
            reason=(
                f"Verified against Pandas (delta={diff:.6g} <= {tolerance})."
                if ok
                else f"Numeric mismatch: expected {exp_val}, got {act_val} (delta={diff:.6g})."
            ),
            sql_used=sql_used,
            checked_count=1,
            max_abs_diff=diff if not math.isnan(diff) else 0.0,
        )

    exp_norm = expected_df.copy()
    act_norm = actual_df.copy()
    for k in key_cols:
        if pd.api.types.is_datetime64_any_dtype(
            exp_norm[k]
        ) or pd.api.types.is_datetime64_any_dtype(act_norm[k]):
            exp_norm[k] = pd.to_datetime(exp_norm[k], errors="coerce").dt.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            act_norm[k] = pd.to_datetime(act_norm[k], errors="coerce").dt.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        else:
            exp_norm[k] = exp_norm[k].fillna("<NA>").astype(str)
            act_norm[k] = act_norm[k].fillna("<NA>").astype(str)

    merged = exp_norm.merge(
        act_norm,
        on=list(key_cols),
        how="outer",
        suffixes=("_exp", "_act"),
    )
    e_col = f"{val_col}_exp"
    a_col = f"{val_col}_act"
    max_diff = 0.0
    mismatches: list[str] = []

    for _, row in merged.iterrows():
        ev = row[e_col]
        av = row[a_col]
        ev_na = pd.isna(ev)
        av_na = pd.isna(av)
        if ev_na and av_na:
            continue
        if ev_na != av_na:
            key_lbl = {k: row[k] for k in key_cols}
            mismatches.append(f"{key_lbl}: expected={ev}, actual={av}")
            max_diff = max(max_diff, float("inf"))
            continue
        diff = abs(float(ev) - float(av))
        max_diff = max(max_diff, diff)
        if diff > tolerance:
            key_lbl = {k: row[k] for k in key_cols}
            mismatches.append(f"{key_lbl}: expected={ev}, actual={av} (diff={diff:.6g})")

    if max_diff == float("inf"):
        max_diff = tolerance + 1.0

    ok = len(mismatches) == 0
    exp_summary = {
        str(tuple(row[k] for k in key_cols)): (
            None if pd.isna(row[val_col]) else float(row[val_col])
        )
        for _, row in exp_norm.head(10).iterrows()
    }
    act_summary = {
        str(tuple(row[k] for k in key_cols)): (
            None if pd.isna(row[val_col]) else float(row[val_col])
        )
        for _, row in act_norm.head(10).iterrows()
    }
    reason = (
        f"Verified against Pandas across {len(merged)} group(s) (max delta={max_diff:.6g})."
        if ok
        else f"Found {len(mismatches)} mismatch(es): {mismatches[0]}"
    )
    return VerificationResult(
        matches=ok,
        expected=exp_summary,
        actual=act_summary,
        tolerance=tolerance,
        reason=reason,
        sql_used=sql_used,
        checked_count=len(merged),
        max_abs_diff=max_diff,
    )


def _run_duckdb_sql(df: pd.DataFrame, table_name: str, sql: str) -> pd.DataFrame:
    allow = {table_name: {str(c) for c in df.columns}}
    safe_sql = validate_sql(sql, allowed_tables=allow, max_rows=10_000)
    conn = duckdb.connect(":memory:")
    try:
        conn.register(table_name, df)
        return conn.execute(safe_sql).fetchdf()
    finally:
        conn.close()


def _bucket_period_start(series: pd.Series, grain: str) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    if grain == "day":
        return dt.dt.floor("D")
    if grain == "week":
        return dt.dt.to_period("W-SUN").dt.start_time
    if grain == "month":
        return dt.dt.to_period("M").dt.start_time
    if grain == "quarter":
        return dt.dt.to_period("Q").dt.start_time
    if grain == "year":
        return dt.dt.to_period("Y").dt.start_time
    return dt


def verify_kpi_template(
    template_name: Literal[
        "sum",
        "avg",
        "count_distinct",
        "growth_pct",
        "mom",
        "yoy",
        "top_n",
        "trend_by_date_grain",
    ],
    df: pd.DataFrame,
    *,
    metric_column: str,
    group_by: list[str] | None = None,
    date_column: str | None = None,
    grain: Literal["day", "week", "month", "quarter", "year"] = "month",
    agg: Literal["sum", "avg", "count", "count_distinct", "min", "max"] = "sum",
    n: int = 10,
    descending: bool = True,
    tolerance: float = 1e-4,
    table_name: str = "analytics_data",
) -> VerificationResult:
    """Verify any KPI SQL template against an independent plain-Pandas computation."""
    allow = {table_name: {str(c) for c in df.columns}}
    work = df.copy()
    groups = group_by or []

    if template_name in {"sum", "avg", "count_distinct"}:
        builder = {
            "sum": sum_kpi_sql,
            "avg": avg_kpi_sql,
            "count_distinct": count_distinct_kpi_sql,
        }[template_name]
        alias = {
            "sum": "total_value",
            "avg": "avg_value",
            "count_distinct": "distinct_count",
        }[template_name]
        sql = builder(
            table_name,
            metric_column,
            alias=alias,
            group_by=groups or None,
            allowed_tables=allow,
        )
        actual_df = _run_duckdb_sql(work, table_name, sql)

        pd_fn = {"sum": "sum", "avg": "mean", "count_distinct": "nunique"}[template_name]
        if groups:
            if pd_fn == "nunique":
                exp_df = work.groupby(groups, dropna=False, as_index=False)[metric_column].nunique()
                exp_df = exp_df.rename(columns={metric_column: alias})
            else:
                work[metric_column] = pd.to_numeric(work[metric_column], errors="coerce")
                exp_df = work.groupby(groups, dropna=False, as_index=False)[metric_column].agg(
                    pd_fn
                )
                exp_df = exp_df.rename(columns={metric_column: alias})
        else:
            if pd_fn == "nunique":
                val = float(work[metric_column].dropna().nunique())
            else:
                val = float(pd.to_numeric(work[metric_column], errors="coerce").dropna().agg(pd_fn))
            exp_df = pd.DataFrame([{alias: val}])

        return _compare_numeric_frames(
            exp_df, actual_df, key_cols=groups, val_col=alias, tolerance=tolerance, sql_used=sql
        )

    if template_name in {"growth_pct", "mom", "yoy"}:
        assert date_column is not None
        if template_name == "mom":
            sql = mom_kpi_sql(table_name, date_column, metric_column, allowed_tables=allow)
            eff_grain = "month"
            lag_steps = 1
            val_col = "growth_pct"
        elif template_name == "growth_pct":
            sql = growth_pct_kpi_sql(
                table_name, date_column, metric_column, grain=grain, allowed_tables=allow
            )
            eff_grain = grain
            lag_steps = 1
            val_col = "growth_pct"
        else:
            yoy_grain: Literal["month", "quarter", "year"] = (
                grain if grain in {"month", "quarter", "year"} else "month"
            )
            sql = yoy_kpi_sql(
                table_name, date_column, metric_column, grain=yoy_grain, allowed_tables=allow
            )
            eff_grain = yoy_grain
            lag_steps = {"month": 12, "quarter": 4, "year": 1}[yoy_grain]
            val_col = "yoy_pct"

        actual_df = _run_duckdb_sql(work, table_name, sql)
        work["period"] = _bucket_period_start(work[date_column], eff_grain)
        work[metric_column] = pd.to_numeric(work[metric_column], errors="coerce")
        grouped = (
            work.groupby("period", dropna=False, as_index=False)[metric_column]
            .sum()
            .sort_values("period")
            .reset_index(drop=True)
        )
        prev = grouped[metric_column].shift(lag_steps)
        grouped[val_col] = [
            np.nan if pd.isna(p) or p == 0 else round(((c - p) * 100.0) / p, 2)
            for c, p in zip(grouped[metric_column], prev, strict=True)
        ]
        exp_df = grouped[["period", val_col]]
        return _compare_numeric_frames(
            exp_df,
            actual_df[["period", val_col]],
            key_cols=["period"],
            val_col=val_col,
            tolerance=max(tolerance, 0.01),
            sql_used=sql,
        )

    if template_name == "top_n":
        assert groups
        g_col = groups[0]
        sql = top_n_kpi_sql(
            table_name,
            g_col,
            metric_column,
            agg=agg,
            n=n,
            descending=descending,
            allowed_tables=allow,
        )
        actual_df = _run_duckdb_sql(work, table_name, sql)

        if agg == "count_distinct":
            exp_all = work.groupby(g_col, dropna=False, as_index=False)[metric_column].nunique()
        elif agg == "count":
            exp_all = work.groupby(g_col, dropna=False, as_index=False)[metric_column].count()
        else:
            pd_fn = "mean" if agg == "avg" else agg
            work[metric_column] = pd.to_numeric(work[metric_column], errors="coerce")
            exp_all = work.groupby(g_col, dropna=False, as_index=False)[metric_column].agg(pd_fn)
        exp_all = exp_all.rename(columns={metric_column: "metric_value"})
        exp_sorted = exp_all.sort_values("metric_value", ascending=not descending).reset_index(
            drop=True
        )
        exp_top = exp_sorted.head(n)
        if len(actual_df) != len(exp_top):
            return _compare_numeric_frames(
                exp_top,
                actual_df,
                key_cols=[g_col],
                val_col="metric_value",
                tolerance=tolerance,
                sql_used=sql,
            )
        # Filter exp_all to the exact keys returned by DuckDB so ties at cutoff compare cleanly
        actual_keys = set(actual_df[g_col].fillna("<NA>").astype(str))
        exp_matched = exp_all[exp_all[g_col].fillna("<NA>").astype(str).isin(actual_keys)]
        res = _compare_numeric_frames(
            exp_matched,
            actual_df,
            key_cols=[g_col],
            val_col="metric_value",
            tolerance=tolerance,
            sql_used=sql,
        )
        if res.matches:
            exp_vals = sorted(exp_top["metric_value"].astype(float).tolist(), reverse=descending)
            act_vals = sorted(actual_df["metric_value"].astype(float).tolist(), reverse=descending)
            val_diffs = [abs(a - b) for a, b in zip(exp_vals, act_vals, strict=True)]
            if any(d > tolerance for d in val_diffs):
                return res.model_copy(
                    update={
                        "matches": False,
                        "reason": "Top-N cutoff values differ between DuckDB and Pandas.",
                        "max_abs_diff": max(val_diffs),
                    }
                )
        return res

    # trend_by_date_grain
    assert date_column is not None
    sql = trend_by_date_grain_sql(
        table_name,
        date_column,
        metric_column,
        grain=grain,
        agg=agg,
        allowed_tables=allow,
    )
    actual_df = _run_duckdb_sql(work, table_name, sql)
    work["period"] = _bucket_period_start(work[date_column], grain)
    if agg == "count_distinct":
        exp_df = work.groupby("period", dropna=False, as_index=False)[metric_column].nunique()
    elif agg == "count":
        exp_df = work.groupby("period", dropna=False, as_index=False)[metric_column].count()
    else:
        pd_fn = "mean" if agg == "avg" else agg
        work[metric_column] = pd.to_numeric(work[metric_column], errors="coerce")
        exp_df = work.groupby("period", dropna=False, as_index=False)[metric_column].agg(pd_fn)
    exp_df = exp_df.rename(columns={metric_column: "metric_value"}).sort_values("period")
    return _compare_numeric_frames(
        exp_df,
        actual_df,
        key_cols=["period"],
        val_col="metric_value",
        tolerance=tolerance,
        sql_used=sql,
    )


def _build_duckdb_where_sql(
    columns: Sequence[str],
    state: FilterState | None,
    *,
    exclude_visual_id: str | None = None,
) -> str:
    if state is None:
        return ""
    col_set = set(columns)
    clauses: list[str] = []

    for col, (lo_s, hi_s) in state.date_ranges.items():
        if col in col_set:
            clauses.append(
                f"CAST({_q(col)} AS DATE) BETWEEN DATE {_lit(lo_s)} AND DATE {_lit(hi_s)}"
            )
    for col, vals in state.categories.items():
        if col in col_set and vals:
            in_vals = ", ".join(_lit(v) for v in vals)
            clauses.append(f"CAST({_q(col)} AS VARCHAR) IN ({in_vals})")
    for col, (lo, hi) in state.numeric_ranges.items():
        if col in col_set:
            clauses.append(f"{_q(col)} BETWEEN {float(lo)} AND {float(hi)}")
    q = state.search_query.strip().lower()
    if q and columns:
        like_v = _lit(f"%{q}%")
        or_parts = [f"LOWER(CAST({_q(c)} AS VARCHAR)) LIKE {like_v}" for c in columns[:10]]
        clauses.append(f"({' OR '.join(or_parts)})")
    for src_vid, (col, vals) in state.cross_filters.items():
        if src_vid == exclude_visual_id or not vals or col not in col_set:
            continue
        per_val: list[str] = []
        for raw in vals:
            v = str(raw)
            if re.fullmatch(r"\d{4}-\d{2}", v):
                per_val.append(f"strftime(CAST({_q(col)} AS DATE), '%Y-%m') = {_lit(v)}")
            elif re.fullmatch(r"\d{4}-Q[1-4]", v):
                per_val.append(
                    f"(strftime(CAST({_q(col)} AS DATE), '%Y') || '-Q' || "
                    f"CAST(quarter(CAST({_q(col)} AS DATE)) AS VARCHAR)) = {_lit(v)}"
                )
            elif re.fullmatch(r"\d{4}", v):
                per_val.append(f"strftime(CAST({_q(col)} AS DATE), '%Y') = {_lit(v)}")
            else:
                per_val.append(f"CAST({_q(col)} AS VARCHAR) = {_lit(v)}")
        if per_val:
            clauses.append(f"({' OR '.join(per_val)})")
    return f" WHERE {' AND '.join(clauses)}" if clauses else ""


def verify_chart_visual(
    visual: VisualSpec,
    df: pd.DataFrame,
    filter_state: FilterState | None = None,
    *,
    tolerance: float = 1e-4,
    table_name: str = "analytics_data",
) -> VerificationResult:
    """Verify a dashboard visual's filtered numbers between DuckDB SQL and plain Pandas."""
    cols = [str(c) for c in df.columns]
    where_sql = _build_duckdb_where_sql(cols, filter_state, exclude_visual_id=visual.visual_id)
    scoped_pd = _independent_pandas_filter(df, filter_state, exclude_visual_id=visual.visual_id)

    agg = (visual.aggregation or "sum").lower()
    if agg == "avg":
        sql_agg = "AVG"
        pd_agg = "mean"
    elif agg == "count_distinct":
        sql_agg = "COUNT_DISTINCT"
        pd_agg = "nunique"
    elif agg in {"sum", "count", "min", "max"}:
        sql_agg = agg.upper()
        pd_agg = agg
    else:
        sql_agg = "SUM"
        pd_agg = "sum"

    if not visual.y_columns or visual.y_columns[0] not in cols:
        sql = f"SELECT COUNT(*) AS row_count FROM {_q(table_name)}{where_sql} LIMIT 1"
        actual_df = _run_duckdb_sql(df, table_name, sql)
        exp_df = pd.DataFrame([{"row_count": float(len(scoped_pd))}])
        return _compare_numeric_frames(
            exp_df, actual_df, key_cols=[], val_col="row_count", tolerance=tolerance, sql_used=sql
        )

    y_col = visual.y_columns[0]
    agg_expr = (
        f"COUNT(DISTINCT {_q(y_col)})" if sql_agg == "COUNT_DISTINCT" else f"{sql_agg}({_q(y_col)})"
    )

    if (
        visual.chart_type in {"card", "kpi_card", "gauge", "multi_row_card"}
        or not visual.x_column
        or visual.x_column not in cols
    ):
        sql = f"SELECT {agg_expr} AS metric_value FROM {_q(table_name)}{where_sql} LIMIT 1"
        actual_df = _run_duckdb_sql(df, table_name, sql)
        if scoped_pd.empty:
            exp_val = 0.0
            act_raw = actual_df["metric_value"].iloc[0]
            act_val = 0.0 if pd.isna(act_raw) else float(act_raw)
            actual_df = pd.DataFrame([{"metric_value": act_val}])
        elif pd_agg == "count":
            exp_val = float(scoped_pd[y_col].notna().sum())
        elif pd_agg == "nunique":
            exp_val = float(scoped_pd[y_col].dropna().nunique())
        else:
            exp_val = float(pd.to_numeric(scoped_pd[y_col], errors="coerce").dropna().agg(pd_agg))
        exp_df = pd.DataFrame([{"metric_value": exp_val}])
        return _compare_numeric_frames(
            exp_df,
            actual_df,
            key_cols=[],
            val_col="metric_value",
            tolerance=tolerance,
            sql_used=sql,
        )

    x_col = visual.x_column
    group_cols = [x_col]
    if visual.color_column and visual.color_column in cols and visual.color_column != x_col:
        group_cols.append(visual.color_column)

    if visual.date_grain:
        x_select = (
            f"DATE_TRUNC('{visual.date_grain}', CAST({_q(x_col)} AS TIMESTAMP)) AS {_q(x_col)}"
        )
        group_exprs = [f"DATE_TRUNC('{visual.date_grain}', CAST({_q(x_col)} AS TIMESTAMP))"] + [
            _q(g) for g in group_cols[1:]
        ]
    else:
        x_select = _q(x_col)
        group_exprs = [_q(g) for g in group_cols]

    other_select = (", " + ", ".join(_q(g) for g in group_cols[1:])) if len(group_cols) > 1 else ""
    order_clause = ""
    if visual.sort in {"asc", "desc"}:
        ord_col = (
            _q(x_col)
            if visual.chart_type in {"line", "area", "stacked_area", "combo"}
            else "metric_value"
        )
        order_clause = f" ORDER BY {ord_col} {visual.sort.upper()}"
    limit_n = visual.top_n if (visual.top_n and not visual.group_other) else 1000

    sql = (
        f"SELECT {x_select}{other_select}, {agg_expr} AS metric_value "
        f"FROM {_q(table_name)}{where_sql} "
        f"GROUP BY {', '.join(group_exprs)}{order_clause} LIMIT {limit_n}"
    )
    actual_df = _run_duckdb_sql(df, table_name, sql)

    work_pd = scoped_pd.copy()
    if visual.date_grain and not work_pd.empty:
        work_pd[x_col] = _bucket_period_start(work_pd[x_col], visual.date_grain)

    if work_pd.empty:
        return _compare_numeric_frames(
            pd.DataFrame(columns=[*group_cols, "metric_value"]),
            actual_df,
            key_cols=group_cols,
            val_col="metric_value",
            tolerance=tolerance,
            sql_used=sql,
        )

    if pd_agg == "count":
        exp_df = work_pd.groupby(group_cols, dropna=False, as_index=False)[y_col].count()
    elif pd_agg == "nunique":
        exp_df = work_pd.groupby(group_cols, dropna=False, as_index=False)[y_col].nunique()
    else:
        work_pd[y_col] = pd.to_numeric(work_pd[y_col], errors="coerce")
        exp_df = work_pd.groupby(group_cols, dropna=False, as_index=False)[y_col].agg(pd_agg)
    exp_df = exp_df.rename(columns={y_col: "metric_value"})

    if visual.sort in {"asc", "desc"}:
        sort_by = (
            x_col
            if visual.chart_type in {"line", "area", "stacked_area", "combo"}
            else "metric_value"
        )
        exp_df = exp_df.sort_values(sort_by, ascending=(visual.sort == "asc"), kind="mergesort")
    if visual.top_n and not visual.group_other:
        exp_df = exp_df.head(visual.top_n)

    return _compare_numeric_frames(
        exp_df,
        actual_df,
        key_cols=group_cols,
        val_col="metric_value",
        tolerance=tolerance,
        sql_used=sql,
    )


def verify_copilot_answer(
    op: ExplainOp,
    df: pd.DataFrame,
    actual_df: pd.DataFrame,
    filter_state: FilterState | None = None,
    *,
    sql_used: str | None = None,
    tolerance: float = 1e-4,
) -> VerificationResult:
    """Verify a simple Copilot `ExplainOp` aggregation against plain Pandas."""
    scoped = _independent_pandas_filter(df, filter_state)
    cols = [str(c) for c in scoped.columns]
    metric = (
        op.metric_column
        if op.metric_column in cols
        else next((c for c in cols if pd.api.types.is_numeric_dtype(scoped[c])), cols[0])
    )
    group = op.group_column if op.group_column in cols else None
    pd_agg = "mean" if op.aggregation == "avg" else op.aggregation

    if group:
        if pd_agg == "count":
            exp_df = scoped.groupby(group, dropna=False, as_index=False)[metric].count()
        else:
            scoped[metric] = pd.to_numeric(scoped[metric], errors="coerce")
            exp_df = scoped.groupby(group, dropna=False, as_index=False)[metric].agg(pd_agg)
        exp_df = exp_df.rename(columns={group: "category", metric: "metric_value"})
        q_lower = op.question.lower()
        asc = any(w in q_lower for w in ("lowest", "min", "bottom", "least"))
        exp_df = exp_df.sort_values("metric_value", ascending=asc).head(10)
        return _compare_numeric_frames(
            exp_df,
            actual_df,
            key_cols=["category"],
            val_col="metric_value",
            tolerance=tolerance,
            sql_used=sql_used,
        )

    if pd_agg == "count":
        val = float(len(scoped))
    else:
        val = float(pd.to_numeric(scoped[metric], errors="coerce").dropna().agg(pd_agg))
    exp_df = pd.DataFrame([{"metric_value": val}])
    return _compare_numeric_frames(
        exp_df,
        actual_df,
        key_cols=[],
        val_col="metric_value",
        tolerance=tolerance,
        sql_used=sql_used,
    )
