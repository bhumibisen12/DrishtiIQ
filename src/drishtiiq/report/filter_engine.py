"""Central deterministic filter engine, chip state, DuckDB SQL builder, and KPI deltas."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from drishtiiq.report.models import VisualSpec
from drishtiiq.sql_engine.validator import validate_sql

_IDENTIFIER_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
DATE_DRILL_HIERARCHY: tuple[Literal["year", "quarter", "month", "day"], ...] = (
    "year",
    "quarter",
    "month",
    "day",
)


class FilterChip(BaseModel):
    """Single removable active-filter badge rendered above the dashboard."""

    model_config = ConfigDict(extra="forbid")

    chip_id: str
    kind: Literal["date_range", "category", "numeric_range", "search", "cross_filter"]
    key: str
    label: str


class FilterState(BaseModel):
    """Unified filter state combining global slicers, search, and visual cross-filters."""

    model_config = ConfigDict(extra="forbid")

    date_ranges: dict[str, tuple[str, str]] = Field(default_factory=dict)
    categories: dict[str, list[str]] = Field(default_factory=dict)
    numeric_ranges: dict[str, tuple[float, float]] = Field(default_factory=dict)
    search_query: str = Field(default="")
    cross_filters: dict[str, tuple[str, list[str]]] = Field(default_factory=dict)

    def canonical_hash(self) -> str:
        """Return a deterministic short SHA-256 digest for `@st.cache_data` keying."""
        normalized = {
            "date_ranges": dict(sorted(self.date_ranges.items())),
            "categories": {k: sorted(v) for k, v in sorted(self.categories.items())},
            "numeric_ranges": dict(sorted(self.numeric_ranges.items())),
            "search_query": self.search_query.strip().lower(),
            "cross_filters": {
                k: [v[0], sorted(v[1])] for k, v in sorted(self.cross_filters.items())
            },
        }
        payload = json.dumps(normalized, separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_active_chips(self) -> list[FilterChip]:
        """Build user-friendly active-filter chips for every active constraint."""
        chips: list[FilterChip] = []
        for col, (start_s, end_s) in sorted(self.date_ranges.items()):
            chips.append(
                FilterChip(
                    chip_id=f"date_{col}",
                    kind="date_range",
                    key=col,
                    label=f"{col}: {start_s} to {end_s}",
                )
            )
        for col, vals in sorted(self.categories.items()):
            if vals:
                preview = ", ".join(vals[:3]) + ("..." if len(vals) > 3 else "")
                chips.append(
                    FilterChip(
                        chip_id=f"cat_{col}",
                        kind="category",
                        key=col,
                        label=f"{col}: {preview}",
                    )
                )
        for col, (lo, hi) in sorted(self.numeric_ranges.items()):
            chips.append(
                FilterChip(
                    chip_id=f"num_{col}",
                    kind="numeric_range",
                    key=col,
                    label=f"{col}: {lo:g} - {hi:g}",
                )
            )
        if self.search_query.strip():
            chips.append(
                FilterChip(
                    chip_id="search_global",
                    kind="search",
                    key="search",
                    label=f'Search: "{self.search_query.strip()}"',
                )
            )
        for vis_id, (col, vals) in sorted(self.cross_filters.items()):
            if vals:
                preview = ", ".join(vals[:3]) + ("..." if len(vals) > 3 else "")
                chips.append(
                    FilterChip(
                        chip_id=f"xflt_{vis_id}",
                        kind="cross_filter",
                        key=vis_id,
                        label=f"{col} (click): {preview}",
                    )
                )
        return chips

    def remove_chip(self, chip: FilterChip) -> FilterState:
        """Return a new `FilterState` with the specified chip removed."""
        updated = self.model_copy(deep=True)
        if chip.kind == "date_range":
            updated.date_ranges.pop(chip.key, None)
        elif chip.kind == "category":
            updated.categories.pop(chip.key, None)
        elif chip.kind == "numeric_range":
            updated.numeric_ranges.pop(chip.key, None)
        elif chip.kind == "search":
            updated.search_query = ""
        elif chip.kind == "cross_filter":
            updated.cross_filters.pop(chip.key, None)
        return updated

    def clear_all(self) -> FilterState:
        """Return a clean empty `FilterState`."""
        return FilterState()


_YEAR_RE = re.compile(r"^\d{4}$")
_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")
_QUARTER_RE = re.compile(r"^\d{4}-Q[1-4]$")
_DATE_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def _matches_cross_filter_series(series: pd.Series, selected_vals: Sequence[str]) -> pd.Series:
    """Match a Series against cross-filter selection values (handles date bins & numerics)."""
    vals = [str(v) for v in selected_vals if v is not None]
    if not vals:
        return pd.Series(True, index=series.index)

    is_dt_or_period = pd.api.types.is_datetime64_any_dtype(series) or any(
        _MONTH_RE.match(v) or _QUARTER_RE.match(v) or _YEAR_RE.match(v) or _DATE_PREFIX_RE.match(v)
        for v in vals
    )
    if is_dt_or_period:
        parsed = pd.to_datetime(series, errors="coerce")
        if parsed.notna().any():
            dt_mask = pd.Series(False, index=series.index)
            for v in vals:
                if _MONTH_RE.match(v):
                    dt_mask |= parsed.dt.strftime("%Y-%m") == v
                elif _QUARTER_RE.match(v):
                    yr, qtr = v.split("-Q")
                    dt_mask |= (parsed.dt.year == int(yr)) & (parsed.dt.quarter == int(qtr))
                elif _YEAR_RE.match(v):
                    dt_mask |= parsed.dt.strftime("%Y") == v
                elif _DATE_PREFIX_RE.match(v):
                    target_date = pd.to_datetime(v, errors="coerce")
                    if pd.notna(target_date):
                        dt_mask |= parsed.dt.date == target_date.date()
                    else:
                        dt_mask |= series.astype(str) == v
                else:
                    dt_mask |= series.astype(str) == v
            return dt_mask

    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        parsed_nums: list[float] = []
        all_num = True
        for v in vals:
            try:
                parsed_nums.append(float(v))
            except ValueError:
                all_num = False
                break
        if all_num:
            return pd.to_numeric(series, errors="coerce").isin(parsed_nums)

    return series.astype(str).isin(vals)


def apply_filter_state(
    df: pd.DataFrame,
    state: FilterState,
    *,
    exclude_source_visual_id: str | None = None,
) -> pd.DataFrame:
    """Apply all slicers, global search, and sibling cross-filters deterministically."""
    if df.empty:
        return df.copy()

    mask = pd.Series(True, index=df.index)

    for col, (start_s, end_s) in state.date_ranges.items():
        if col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce").dt.date
            start_d = pd.to_datetime(start_s).date()
            end_d = pd.to_datetime(end_s).date()
            mask &= parsed.notna() & (parsed >= start_d) & (parsed <= end_d)

    for col, selected_vals in state.categories.items():
        if col in df.columns and selected_vals:
            mask &= df[col].astype(str).isin(selected_vals)

    for col, (lo, hi) in state.numeric_ranges.items():
        if col in df.columns:
            nums = pd.to_numeric(df[col], errors="coerce")
            mask &= nums.notna() & (nums >= lo) & (nums <= hi)

    query = state.search_query.strip().lower()
    if query:
        text_cols = [
            c
            for c in df.columns
            if pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_object_dtype(df[c])
        ]
        if text_cols:
            search_mask = pd.Series(False, index=df.index)
            for col in text_cols:
                search_mask |= (
                    df[col].astype(str).str.lower().str.contains(query, na=False, regex=False)
                )
            mask &= search_mask

    for source_vid, (col, selected_vals) in state.cross_filters.items():
        if source_vid == exclude_source_visual_id or not selected_vals or col not in df.columns:
            continue
        mask &= _matches_cross_filter_series(df[col], selected_vals)

    return df.loc[mask].copy()


def extract_selection_values(selection_event: Any, visual: VisualSpec) -> list[str]:
    """Extract selected x/label/location string values from a Streamlit Plotly selection."""
    if selection_event is None or visual.chart_type == "correlation_heatmap":
        return []

    selection = getattr(selection_event, "selection", None)
    if selection is None and isinstance(selection_event, Mapping):
        selection = selection_event.get("selection", selection_event)
    if selection is None:
        return []

    points = getattr(selection, "points", None)
    if points is None and isinstance(selection, Mapping):
        points = selection.get("points", [])
    if not points:
        return []

    values: list[str] = []
    for pt in points:
        if not isinstance(pt, Mapping):
            continue
        raw = None
        if visual.chart_type in {"pie", "donut", "treemap", "sunburst"}:
            raw = pt.get("label") if pt.get("label") is not None else pt.get("x")
        elif visual.chart_type == "funnel":
            raw = pt.get("y") if pt.get("y") is not None else pt.get("label")
        elif visual.chart_type == "map":
            raw = pt.get("location") if pt.get("location") is not None else pt.get("hovertext")
        elif (
            visual.chart_type == "bar"
            and visual.top_n is not None
            and not visual.group_other
            and not visual.color_column
            and isinstance(pt.get("x"), int | float)
            and pt.get("y") is not None
        ):
            raw = pt.get("y")
        else:
            raw = pt.get("x") if pt.get("x") is not None else pt.get("label")

        if raw is not None and str(raw) != "Other":
            text = str(raw)
            if text not in values:
                values.append(text)
    return values


def _sql_literal(value: Any) -> str:
    """Escape a Python scalar into a safe SQL single-quoted or numeric literal."""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int | float):
        return str(value)
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


def _quote_col(col: str) -> str:
    if not _IDENTIFIER_RE.match(col):
        raise ValueError(f"Unsafe column identifier: '{col}'")
    return f'"{col}"'


def build_filtered_duckdb_sql(
    table_name: str,
    columns: Sequence[str],
    state: FilterState,
    *,
    exclude_source_visual_id: str | None = None,
    limit: int = 10_000,
) -> str:
    """Build and validate a DuckDB SELECT query reflecting `FilterState`."""
    if not _IDENTIFIER_RE.match(table_name):
        raise ValueError(f"Unsafe table identifier: '{table_name}'")

    col_set = set(columns)
    clauses: list[str] = []

    for col, (start_s, end_s) in state.date_ranges.items():
        if col in col_set:
            c_q = _quote_col(col)
            clauses.append(
                f"CAST({c_q} AS DATE) BETWEEN DATE {_sql_literal(start_s)} "
                f"AND DATE {_sql_literal(end_s)}"
            )

    for col, vals in state.categories.items():
        if col in col_set and vals:
            in_list = ", ".join(_sql_literal(v) for v in vals)
            clauses.append(f"CAST({_quote_col(col)} AS VARCHAR) IN ({in_list})")

    for col, (lo, hi) in state.numeric_ranges.items():
        if col in col_set:
            c_q = _quote_col(col)
            clauses.append(f"{c_q} BETWEEN {float(lo)} AND {float(hi)}")

    query = state.search_query.strip()
    if query and columns:
        like_lit = _sql_literal(f"%{query.lower()}%")
        or_parts = [
            f"LOWER(CAST({_quote_col(c)} AS VARCHAR)) LIKE {like_lit}" for c in columns[:10]
        ]
        clauses.append(f"({' OR '.join(or_parts)})")

    for source_vid, (col, vals) in state.cross_filters.items():
        if source_vid == exclude_source_visual_id or not vals or col not in col_set:
            continue
        c_q = _quote_col(col)
        per_val_clauses: list[str] = []
        for raw_v in vals:
            v = str(raw_v)
            if _MONTH_RE.match(v):
                per_val_clauses.append(
                    f"strftime(CAST({c_q} AS DATE), '%Y-%m') = {_sql_literal(v)}"
                )
            elif _QUARTER_RE.match(v):
                per_val_clauses.append(
                    f"(strftime(CAST({c_q} AS DATE), '%Y') || '-Q' || "
                    f"CAST(quarter(CAST({c_q} AS DATE)) AS VARCHAR)) = {_sql_literal(v)}"
                )
            elif _YEAR_RE.match(v):
                per_val_clauses.append(f"strftime(CAST({c_q} AS DATE), '%Y') = {_sql_literal(v)}")
            elif _DATE_PREFIX_RE.match(v):
                per_val_clauses.append(f"CAST({c_q} AS DATE) = DATE {_sql_literal(v[:10])}")
            else:
                per_val_clauses.append(f"CAST({c_q} AS VARCHAR) = {_sql_literal(v)}")
        if per_val_clauses:
            clauses.append(f"({' OR '.join(per_val_clauses)})")

    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    raw_sql = f'SELECT * FROM "{table_name}"{where_sql} LIMIT {int(limit)}'
    return validate_sql(raw_sql, allowed_tables={table_name: set(columns)}, max_rows=limit)


def build_visual_sql(
    visual: VisualSpec,
    table_name: str,
    columns: Sequence[str],
    state: FilterState,
) -> str:
    """Build a readable, validated DuckDB SQL query representing a visual + active filters."""
    base_sql = build_filtered_duckdb_sql(
        table_name,
        columns,
        state,
        exclude_source_visual_id=visual.visual_id,
        limit=10_000,
    )
    if not visual.x_column or not visual.y_columns or visual.x_column not in columns:
        return base_sql

    agg = (visual.aggregation or "sum").upper()
    if agg == "COUNT_DISTINCT":
        agg_expr = f'COUNT(DISTINCT "{visual.y_columns[0]}")'
    elif agg in {"SUM", "AVG", "COUNT", "MIN", "MAX"}:
        agg_expr = f'{agg}("{visual.y_columns[0]}")'
    else:
        agg_expr = f'SUM("{visual.y_columns[0]}")'

    where_part = ""
    if " WHERE " in base_sql:
        where_part = " WHERE " + base_sql.split(" WHERE ", 1)[1].rsplit(" LIMIT ", 1)[0]

    x_col = visual.x_column
    limit_val = visual.top_n or 1000
    order_dir = "ASC" if visual.sort == "asc" else "DESC"
    candidate = (
        f'SELECT "{x_col}", {agg_expr} AS metric_value '
        f'FROM "{table_name}"{where_part} '
        f'GROUP BY "{x_col}" ORDER BY metric_value {order_dir} LIMIT {limit_val}'
    )
    return validate_sql(candidate, allowed_tables={table_name: set(columns)}, max_rows=limit_val)


def compute_kpi_period_delta(
    df: pd.DataFrame,
    visual: VisualSpec,
    *,
    date_col: str | None = None,
) -> tuple[float, float | None, float | None]:
    """Compute `(current_value, previous_value, delta_pct)` split over the date axis."""
    if df.empty or not visual.y_columns or visual.y_columns[0] not in df.columns:
        return 0.0, None, None

    col = visual.y_columns[0]
    agg = (visual.aggregation or "sum").lower()

    def _agg_series(frame: pd.DataFrame) -> float:
        if frame.empty:
            return 0.0
        if agg == "count":
            return float(frame[col].notna().sum())
        if agg in {"count_distinct", "nunique"}:
            return float(frame[col].nunique(dropna=True))
        nums = pd.to_numeric(frame[col], errors="coerce").dropna()
        if nums.empty:
            return 0.0
        method = "mean" if agg == "avg" else agg
        return float(getattr(nums, method if hasattr(nums, method) else "sum")())

    overall = _agg_series(df)
    if not date_col or date_col not in df.columns or len(df) < 2:
        return overall, None, None

    parsed = pd.to_datetime(df[date_col], errors="coerce")
    valid = df.loc[parsed.notna()].copy()
    if len(valid) < 2:
        return overall, None, None

    valid["_dt"] = parsed.loc[parsed.notna()]
    valid = valid.sort_values("_dt")
    midpoint = valid["_dt"].min() + (valid["_dt"].max() - valid["_dt"].min()) / 2
    prior_df = valid.loc[valid["_dt"] <= midpoint]
    curr_df = valid.loc[valid["_dt"] > midpoint]
    if prior_df.empty or curr_df.empty:
        return overall, None, None

    curr_val = _agg_series(curr_df)
    prev_val = _agg_series(prior_df)
    if prev_val == 0:
        return overall, prev_val, None
    delta_pct = round(((curr_val - prev_val) / abs(prev_val)) * 100.0, 1)
    return overall, prev_val, delta_pct


def compatible_chart_types(visual: VisualSpec, df: pd.DataFrame) -> list[str]:
    """Return chart types compatible with a visual's current `x`/`y`/`color` columns."""
    ctype = visual.chart_type
    if ctype in {"card", "kpi_card", "gauge", "multi_row_card"}:
        return list(dict.fromkeys([ctype, "card", "gauge", "multi_row_card", "table"]))
    if ctype in {"correlation_heatmap"}:
        return ["correlation_heatmap", "table"]
    if ctype in {"scatter", "bubble"}:
        return ["scatter", "bubble", "table"]
    if ctype in {"histogram", "box", "violin"}:
        return ["histogram", "box", "violin", "table"]
    if visual.x_column and visual.x_column in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[visual.x_column]) or (
            "date" in visual.x_column.lower() or "month" in visual.x_column.lower()
        ):
            base = ["line", "area", "bar", "calendar_heatmap", "table"]
            if visual.color_column:
                base.extend(["stacked_area", "stacked_bar"])
            return list(dict.fromkeys(base))

        uniq = int(df[visual.x_column].nunique(dropna=True))
        options = ["bar", "treemap", "funnel", "waterfall", "pareto", "table"]
        if uniq <= 12:
            options.extend(["donut", "pie"])
        if visual.color_column:
            options.extend(["stacked_bar", "stacked_bar_100", "heatmap", "matrix", "sunburst"])
        return list(dict.fromkeys(options))

    return [ctype, "bar", "line", "table"]
