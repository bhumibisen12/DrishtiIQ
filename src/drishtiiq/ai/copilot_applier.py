"""Deterministic Dashboard Copilot operation applier with validation and SQL QA."""

from __future__ import annotations

import difflib
import re
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

import duckdb
import pandas as pd

from drishtiiq.ai.copilot_models import (
    AddFilterOp,
    AddPageOp,
    AddVisualOp,
    ChangeChartTypeOp,
    ClearFiltersOp,
    CopilotExecutionResult,
    CopilotPlan,
    ExplainOp,
    MoveVisualOp,
    RedoOp,
    RemoveFilterOp,
    RemoveVisualOp,
    ResizeVisualOp,
    SetAggregationOp,
    SetDateGrainOp,
    SetSortOp,
    SetTemplateOp,
    SetThemeOp,
    SetTitleOp,
    SetTopNOp,
    UndoOp,
    UpdateVisualOp,
)
from drishtiiq.data import DatasetProfile, profile_dataframe
from drishtiiq.logging_setup import get_logger
from drishtiiq.report.filter_engine import FilterState, apply_filter_state, compatible_chart_types
from drishtiiq.report.models import (
    DashboardSpec,
    ReportPage,
    ReportValidationError,
    VisualPosition,
    VisualSpec,
)
from drishtiiq.report.templates import SUPPORTED_TEMPLATE_IDS, apply_template
from drishtiiq.report.themes import SUPPORTED_THEME_IDS, is_supported_theme_id
from drishtiiq.report.validator import validate_dashboard_spec
from drishtiiq.sql_engine import SQLEngine, SQLExecutionError, SQLValidationError, validate_sql

logger = get_logger(__name__)

_WIDTH_PRESETS: dict[str, tuple[int, str, str]] = {
    "sm": (4, "sm", "third"),
    "md": (6, "md", "half"),
    "lg": (8, "lg", "half"),
    "full": (12, "full", "full"),
}
_ORDERED_WIDTHS = [4, 6, 8, 12]


class _CopilotApplyError(ValueError):
    """Internal validation error carrying optional column suggestions."""

    def __init__(self, message: str, suggested_columns: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.suggested_columns = list(suggested_columns)


def _match_column_or_suggest(col: str, available_columns: Sequence[str]) -> str:
    if col in available_columns:
        return col
    lower_map = {c.lower(): c for c in available_columns}
    if col.lower() in lower_map:
        return lower_map[col.lower()]
    suggestions = difflib.get_close_matches(col, list(available_columns), n=3, cutoff=0.4)
    hint = f" Closest match: {', '.join(suggestions)}." if suggestions else ""
    raise _CopilotApplyError(
        f"Column '{col}' does not exist in dataset.{hint}",
        suggested_columns=suggestions,
    )


def _find_target_visual(
    spec: DashboardSpec,
    *,
    visual_id: str | None = None,
    target_hint: str | None = None,
    preferred_chart_types: Sequence[str] | None = None,
) -> VisualSpec:
    if not spec.visuals:
        raise _CopilotApplyError("The dashboard has no visuals to modify.")

    if visual_id:
        for vis in spec.visuals:
            if vis.visual_id == visual_id:
                return vis

    if target_hint:
        hint_l = target_hint.lower().strip()
        for vis in spec.visuals:
            if vis.visual_id.lower() == hint_l:
                return vis
        for vis in spec.visuals:
            if hint_l in vis.title.lower():
                return vis
        for vis in spec.visuals:
            if hint_l in vis.chart_type.lower() or (
                hint_l == "card" and vis.chart_type in {"card", "kpi_card"}
            ):
                return vis
        for vis in spec.visuals:
            if (vis.x_column and hint_l in vis.x_column.lower()) or any(
                hint_l in y.lower() for y in vis.y_columns
            ):
                return vis
        raise _CopilotApplyError(f"No visual matched '{target_hint}'.")

    if preferred_chart_types:
        for vis in spec.visuals:
            if vis.chart_type in preferred_chart_types:
                return vis

    for vis in spec.visuals:
        if vis.chart_type not in {"card", "kpi_card"}:
            return vis
    return spec.visuals[0]


def _replace_visual(spec: DashboardSpec, updated: VisualSpec) -> None:
    for idx, vis in enumerate(spec.visuals):
        if vis.visual_id == updated.visual_id:
            spec.visuals[idx] = updated
            return
    raise _CopilotApplyError(f"Visual '{updated.visual_id}' not found.")


def _next_row_position(spec: DashboardSpec, size: str) -> VisualPosition:
    next_row = max((v.position.row + 1 for v in spec.visuals), default=0)
    width, _, _ = _WIDTH_PRESETS.get(size, (6, "md", "half"))
    height = 2 if size == "sm" else 4
    return VisualPosition(row=next_row, col=0, width=width, height=height)


def _quote_ident(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise _CopilotApplyError(f"Invalid SQL identifier: '{name}'.")
    return f'"{name}"'


def _execute_explain_sql(
    op: ExplainOp,
    df: pd.DataFrame,
    filter_state: FilterState,
    *,
    sql_engine: SQLEngine | None = None,
    analytics_table: str | None = None,
    dataset_id: str | None = None,
) -> tuple[str, str, pd.DataFrame]:
    """Answer an `ExplainOp` using validated SELECT-only DuckDB SQL."""
    cols = [str(c) for c in df.columns]
    metric = (
        _match_column_or_suggest(op.metric_column, cols)
        if op.metric_column
        else next(
            (c for c in cols if pd.api.types.is_numeric_dtype(df[c])),
            cols[0],
        )
    )
    group = (
        _match_column_or_suggest(op.group_column, cols)
        if op.group_column
        else next(
            (c for c in cols if c != metric and not pd.api.types.is_numeric_dtype(df[c])),
            None,
        )
    )

    agg_sql = {"sum": "SUM", "avg": "AVG", "count": "COUNT", "min": "MIN", "max": "MAX"}[
        op.aggregation
    ]
    q_lower = op.question.lower()
    order_dir = "ASC" if any(w in q_lower for w in ("lowest", "min", "bottom", "least")) else "DESC"

    table_name = analytics_table or "dashboard_data"
    allowlist = {table_name: set(cols)}

    metric_expr = f"{agg_sql}({_quote_ident(metric)})" if agg_sql != "COUNT" else "COUNT(*)"
    if group:
        raw_sql = (
            f"SELECT {_quote_ident(group)} AS category, {metric_expr} AS metric_value "
            f"FROM {_quote_ident(table_name)} "
            f"GROUP BY {_quote_ident(group)} "
            f"ORDER BY metric_value {order_dir} LIMIT 10"
        )
    else:
        raw_sql = f"SELECT {metric_expr} AS metric_value FROM {_quote_ident(table_name)}"

    # Always validate through DrishtiIQ's sqlglot guardrails before running anything
    safe_sql = validate_sql(raw_sql, allowed_tables=allowlist, max_rows=100)

    if sql_engine is not None and analytics_table and sql_engine.duckdb_path.exists():
        res = sql_engine.execute_sql(
            safe_sql,
            allowed_tables=allowlist,
            dataset_id=dataset_id,
            user_question=op.question,
            source="copilot",
        )
        res_df = res.dataframe
        executed_sql = res.executed_sql
    else:
        scoped = apply_filter_state(df, filter_state)
        conn = duckdb.connect(":memory:")
        try:
            conn.register(table_name, scoped)
            res_df = conn.execute(safe_sql).fetchdf()
        finally:
            conn.close()
        executed_sql = safe_sql

    if res_df.empty:
        answer = "No matching rows returned for your question under the current filters."
    elif group and "category" in res_df.columns:
        top_cat = res_df.iloc[0]["category"]
        top_val = res_df.iloc[0]["metric_value"]
        formatted = f"{float(top_val):,.2f}" if isinstance(top_val, int | float) else str(top_val)
        qualifier = "lowest" if order_dir == "ASC" else "highest"
        answer = (
            f"**{top_cat}** has the {qualifier} {op.aggregation} of `{metric}` at **{formatted}**."
        )
    else:
        val = res_df.iloc[0]["metric_value"]
        formatted = f"{float(val):,.2f}" if isinstance(val, int | float) else str(val)
        answer = f"{op.aggregation.upper()} of `{metric}` is **{formatted}**."

    return answer, executed_sql, res_df


def apply_copilot_plan(
    plan: CopilotPlan,
    spec: DashboardSpec,
    filter_state: FilterState,
    df: pd.DataFrame,
    *,
    profile: DatasetProfile | None = None,
    query_data: Mapping[str, pd.DataFrame] | None = None,
    sql_engine: SQLEngine | None = None,
    analytics_table: str | None = None,
    dataset_id: str | None = None,
) -> CopilotExecutionResult:
    """Deterministically apply `CopilotPlan` to copies of `DashboardSpec` & `FilterState`."""
    if plan.status == "clarify":
        return CopilotExecutionResult(
            applied=False,
            summary=plan.summary or (plan.clarifying_question or "Clarification needed."),
            clarifying_question=plan.clarifying_question,
            suggested_columns=plan.suggested_columns,
            new_spec=spec,
            new_filter_state=filter_state,
        )

    if plan.status == "invalid" or not plan.operations:
        return CopilotExecutionResult(
            applied=False,
            summary=plan.summary or "No valid dashboard operations to apply.",
            suggested_columns=plan.suggested_columns,
            new_spec=spec,
            new_filter_state=filter_state,
            errors=[plan.summary] if plan.summary else ["No valid operations produced."],
        )

    working_spec = spec.model_copy(deep=True)
    working_filters = filter_state.model_copy(deep=True)
    columns = [str(c) for c in df.columns]
    q_data: dict[str, pd.DataFrame] = {"main": df, **(dict(query_data) if query_data else {})}

    spec_mutated = False
    filters_mutated = False
    undo_req = False
    redo_req = False
    explanation_text: str | None = None
    executed_sql: str | None = None
    result_df: pd.DataFrame | None = None
    summaries: list[str] = []
    executed_ops: list[dict[str, Any]] = []

    try:
        for op in plan.operations:
            executed_ops.append(op.model_dump())

            if isinstance(op, UndoOp):
                undo_req = True
                summaries.append("Reverted last dashboard change.")
            elif isinstance(op, RedoOp):
                redo_req = True
                summaries.append("Re-applied undone dashboard change.")
            elif isinstance(op, ExplainOp):
                explanation_text, executed_sql, result_df = _execute_explain_sql(
                    op,
                    df,
                    working_filters,
                    sql_engine=sql_engine,
                    analytics_table=analytics_table,
                    dataset_id=dataset_id,
                )
                summaries.append(explanation_text)
            elif isinstance(op, SetTitleOp):
                working_spec.title = op.title
                if op.subtitle is not None:
                    working_spec.subtitle = op.subtitle
                spec_mutated = True
                summaries.append(f"Updated dashboard title to '{op.title}'.")
            elif isinstance(op, SetThemeOp):
                if op.theme_id:
                    if not is_supported_theme_id(op.theme_id):
                        supported_t = ", ".join(SUPPORTED_THEME_IDS)
                        raise _CopilotApplyError(
                            f"Unknown theme '{op.theme_id}'. Supported: {supported_t}."
                        )
                    working_spec.theme_id = op.theme_id
                if op.density:
                    working_spec.density = op.density
                if op.font_family:
                    working_spec.font_family = op.font_family
                spec_mutated = True
                summaries.append(f"Updated appearance (theme='{working_spec.theme_id}').")
            elif isinstance(op, SetTemplateOp):
                if op.template_id not in SUPPORTED_TEMPLATE_IDS:
                    supported_tpl = ", ".join(SUPPORTED_TEMPLATE_IDS)
                    raise _CopilotApplyError(
                        f"Unknown template '{op.template_id}'. Supported: {supported_tpl}."
                    )
                resolved_profile = profile or profile_dataframe(df, dataset_name=spec.dataset_name)
                working_spec = apply_template(
                    op.template_id,
                    resolved_profile,
                    current_spec=working_spec,
                )
                spec_mutated = True
                summaries.append(f"Applied template '{op.template_id}'.")
            elif isinstance(op, AddPageOp):
                pid = op.page_id or f"page_{uuid.uuid4().hex[:5]}"
                if any(p.page_id == pid for p in working_spec.pages):
                    pid = f"{pid}_{uuid.uuid4().hex[:3]}"
                working_spec.pages.append(
                    ReportPage(
                        page_id=pid,
                        title=op.title,
                        description=op.description,
                        visual_ids=list(op.visual_ids),
                    )
                )
                spec_mutated = True
                summaries.append(f"Added page '{op.title}'.")
            elif isinstance(op, AddVisualOp):
                x_col = _match_column_or_suggest(op.x_column, columns) if op.x_column else None
                y_cols = [_match_column_or_suggest(y, columns) for y in op.y_columns]
                color_col = (
                    _match_column_or_suggest(op.color_column, columns) if op.color_column else None
                )
                vid = op.visual_id or f"copilot_{uuid.uuid4().hex[:6]}"
                width, size_preset, lw_preset = _WIDTH_PRESETS.get(op.size, (6, "md", "half"))
                pos = _next_row_position(working_spec, size_preset)
                pos = pos.model_copy(update={"width": width})
                default_title = op.title or (
                    f"{', '.join(y_cols)} by {x_col}"
                    if x_col and y_cols
                    else f"{op.chart_type.title()} Visual"
                )
                new_vis = VisualSpec(
                    visual_id=vid,
                    title=default_title,
                    chart_type=op.chart_type,
                    query_id="main",
                    x_column=x_col,
                    y_columns=y_cols,
                    color_column=color_col,
                    aggregation=op.aggregation,
                    sort=op.sort,
                    top_n=op.top_n,
                    date_grain=op.date_grain,
                    size=size_preset,  # type: ignore[arg-type]
                    layout_width=lw_preset,  # type: ignore[arg-type]
                    position=pos,
                )
                working_spec.visuals.append(new_vis)
                if working_spec.pages:
                    target_page = (
                        next(
                            (p for p in working_spec.pages if p.page_id == op.page_id),
                            working_spec.pages[0],
                        )
                        if op.page_id
                        else working_spec.pages[0]
                    )
                    target_page.visual_ids.append(vid)
                spec_mutated = True
                summaries.append(f"Added {op.chart_type} '{default_title}'.")
            elif isinstance(op, RemoveVisualOp):
                target = _find_target_visual(
                    working_spec, visual_id=op.visual_id, target_hint=op.target_hint
                )
                if len(working_spec.visuals) <= 1:
                    raise _CopilotApplyError(
                        "Cannot remove the last remaining visual on the dashboard."
                    )
                working_spec.visuals = [
                    v for v in working_spec.visuals if v.visual_id != target.visual_id
                ]
                for page in working_spec.pages:
                    page.visual_ids = [vid for vid in page.visual_ids if vid != target.visual_id]
                spec_mutated = True
                summaries.append(f"Removed '{target.title}'.")
            elif isinstance(op, UpdateVisualOp):
                target = _find_target_visual(
                    working_spec, visual_id=op.visual_id, target_hint=op.target_hint
                )
                updates: dict[str, Any] = {}
                if op.title is not None:
                    updates["title"] = op.title
                if op.x_column is not None:
                    updates["x_column"] = _match_column_or_suggest(op.x_column, columns)
                if op.y_columns is not None:
                    updates["y_columns"] = [
                        _match_column_or_suggest(y, columns) for y in op.y_columns
                    ]
                if op.color_column is not None:
                    updates["color_column"] = _match_column_or_suggest(op.color_column, columns)
                if op.aggregation is not None:
                    updates["aggregation"] = op.aggregation
                if op.sort is not None:
                    updates["sort"] = op.sort
                if op.top_n is not None:
                    updates["top_n"] = op.top_n
                if op.date_grain is not None:
                    updates["date_grain"] = op.date_grain
                if op.description is not None:
                    updates["description"] = op.description
                updated = target.model_copy(update=updates)
                _replace_visual(working_spec, updated)
                spec_mutated = True
                summaries.append(f"Updated '{updated.title}'.")
            elif isinstance(op, ChangeChartTypeOp):
                target = _find_target_visual(
                    working_spec, visual_id=op.visual_id, target_hint=op.target_hint
                )
                compat = compatible_chart_types(target, df)
                if op.chart_type not in compat and op.chart_type not in {
                    "bar",
                    "line",
                    "area",
                    "table",
                }:
                    raise _CopilotApplyError(
                        f"Chart type '{op.chart_type}' is not compatible with '{target.title}'. "
                        f"Compatible: {', '.join(compat)}."
                    )
                updated = target.model_copy(update={"chart_type": op.chart_type})
                _replace_visual(working_spec, updated)
                spec_mutated = True
                summaries.append(f"Changed '{target.title}' to {op.chart_type}.")
            elif isinstance(op, ResizeVisualOp):
                target = _find_target_visual(
                    working_spec, visual_id=op.visual_id, target_hint=op.target_hint
                )
                pos = target.position.model_copy(deep=True)
                new_size = target.size
                new_lw = target.layout_width
                if op.size and op.size in _WIDTH_PRESETS:
                    w, s_lbl, lw_lbl = _WIDTH_PRESETS[op.size]
                    pos.width = w
                    new_size = s_lbl  # type: ignore[assignment]
                    new_lw = lw_lbl  # type: ignore[assignment]
                elif op.scale_direction == "bigger":
                    cur_idx = (
                        _ORDERED_WIDTHS.index(pos.width) if pos.width in _ORDERED_WIDTHS else 1
                    )
                    pos.width = _ORDERED_WIDTHS[min(len(_ORDERED_WIDTHS) - 1, cur_idx + 1)]
                    pos.height = min(10, pos.height + 1)
                    new_size = "full" if pos.width == 12 else ("lg" if pos.width >= 8 else "md")
                elif op.scale_direction == "smaller":
                    cur_idx = (
                        _ORDERED_WIDTHS.index(pos.width) if pos.width in _ORDERED_WIDTHS else 1
                    )
                    pos.width = _ORDERED_WIDTHS[max(0, cur_idx - 1)]
                    pos.height = max(2, pos.height - 1)
                    new_size = "sm" if pos.width <= 4 else "md"
                if op.width is not None:
                    pos.width = op.width
                if op.height is not None:
                    pos.height = op.height
                updated = target.model_copy(
                    update={"position": pos, "size": new_size, "layout_width": new_lw}
                )
                _replace_visual(working_spec, updated)
                spec_mutated = True
                summaries.append(f"Resized '{target.title}' (width={pos.width}/12).")
            elif isinstance(op, MoveVisualOp):
                target = _find_target_visual(
                    working_spec, visual_id=op.visual_id, target_hint=op.target_hint
                )
                pos = target.position.model_copy(deep=True)
                if op.row is not None:
                    pos.row = op.row
                if op.col is not None:
                    pos.col = op.col
                updated = target.model_copy(update={"position": pos})
                _replace_visual(working_spec, updated)
                if op.page_id and working_spec.pages:
                    for page in working_spec.pages:
                        page.visual_ids = [v for v in page.visual_ids if v != target.visual_id]
                        if page.page_id == op.page_id:
                            page.visual_ids.append(target.visual_id)
                spec_mutated = True
                summaries.append(f"Moved '{target.title}' to row {pos.row}.")
            elif isinstance(op, SetTopNOp):
                try:
                    target = _find_target_visual(
                        working_spec,
                        visual_id=op.visual_id,
                        target_hint=op.target_hint,
                        preferred_chart_types=("bar", "pie", "donut", "treemap", "table"),
                    )
                    updated = target.model_copy(update={"top_n": op.top_n, "sort": op.sort})
                except _CopilotApplyError:
                    target = _find_target_visual(
                        working_spec,
                        preferred_chart_types=("bar", "pie", "donut", "treemap", "table"),
                    )
                    col_override = (
                        _match_column_or_suggest(op.target_hint, columns)
                        if op.target_hint and op.target_hint in columns
                        else target.x_column
                    )
                    updated = target.model_copy(
                        update={"top_n": op.top_n, "sort": op.sort, "x_column": col_override}
                    )
                _replace_visual(working_spec, updated)
                spec_mutated = True
                summaries.append(f"Set Top {op.top_n} on '{target.title}'.")
            elif isinstance(op, SetSortOp):
                target = _find_target_visual(
                    working_spec, visual_id=op.visual_id, target_hint=op.target_hint
                )
                updated = target.model_copy(update={"sort": op.sort})
                _replace_visual(working_spec, updated)
                spec_mutated = True
                summaries.append(f"Sorted '{target.title}' ({op.sort}).")
            elif isinstance(op, SetAggregationOp):
                target = _find_target_visual(
                    working_spec, visual_id=op.visual_id, target_hint=op.target_hint
                )
                agg = "avg" if op.aggregation == "mean" else op.aggregation
                updated = target.model_copy(update={"aggregation": agg})
                _replace_visual(working_spec, updated)
                spec_mutated = True
                summaries.append(f"Set aggregation to '{agg}' on '{target.title}'.")
            elif isinstance(op, SetDateGrainOp):
                target = _find_target_visual(
                    working_spec,
                    visual_id=op.visual_id,
                    target_hint=op.target_hint,
                    preferred_chart_types=("line", "area", "stacked_area", "bar", "combo"),
                )
                updated = target.model_copy(update={"date_grain": op.date_grain})
                _replace_visual(working_spec, updated)
                spec_mutated = True
                summaries.append(f"Set date grain to '{op.date_grain}' on '{target.title}'.")
            elif isinstance(op, AddFilterOp):
                if op.filter_kind == "search" and op.search_query is not None:
                    working_filters.search_query = op.search_query.strip()
                    filters_mutated = True
                    summaries.append(f"Applied search filter '{working_filters.search_query}'.")
                elif op.filter_kind == "date_range" and op.column:
                    col = _match_column_or_suggest(op.column, columns)
                    start_s = op.date_start or "1900-01-01"
                    end_s = op.date_end or "2100-12-31"
                    working_filters.date_ranges[col] = (start_s, end_s)
                    filters_mutated = True
                    summaries.append(f"Filtered '{col}' to {start_s}..{end_s}.")
                elif op.filter_kind == "numeric_range" and op.column:
                    col = _match_column_or_suggest(op.column, columns)
                    nums = pd.to_numeric(df[col], errors="coerce").dropna()
                    lo = op.min_value if op.min_value is not None else float(nums.min())
                    hi = op.max_value if op.max_value is not None else float(nums.max())
                    working_filters.numeric_ranges[col] = (lo, hi)
                    filters_mutated = True
                    summaries.append(f"Filtered '{col}' between {lo:g} and {hi:g}.")
                elif op.column:
                    col = _match_column_or_suggest(op.column, columns)
                    canon_map = {
                        str(val).lower(): str(val) for val in df[col].dropna().unique().tolist()
                    }
                    normalized_vals = [canon_map.get(str(v).lower(), str(v)) for v in op.values]
                    working_filters.categories[col] = normalized_vals
                    filters_mutated = True
                    summaries.append(f"Filtered '{col}' to {', '.join(normalized_vals)}.")
            elif isinstance(op, RemoveFilterOp):
                if op.filter_kind == "all":
                    working_filters = FilterState()
                    filters_mutated = True
                    summaries.append("Removed all filters.")
                elif op.filter_kind == "search":
                    working_filters.search_query = ""
                    filters_mutated = True
                    summaries.append("Cleared search filter.")
                elif op.column:
                    col = _match_column_or_suggest(op.column, columns)
                    working_filters.categories.pop(col, None)
                    working_filters.date_ranges.pop(col, None)
                    working_filters.numeric_ranges.pop(col, None)
                    filters_mutated = True
                    summaries.append(f"Removed filter on '{col}'.")
            elif isinstance(op, ClearFiltersOp):
                working_filters = FilterState()
                filters_mutated = True
                summaries.append("Cleared all active filters.")

        if spec_mutated:
            working_spec = validate_dashboard_spec(working_spec, q_data)

    except (
        _CopilotApplyError,
        ReportValidationError,
        SQLValidationError,
        SQLExecutionError,
    ) as exc:
        logger.warning(f"Copilot operation aborted safely: {exc}")
        suggested = getattr(exc, "suggested_columns", [])
        return CopilotExecutionResult(
            applied=False,
            summary=str(exc),
            suggested_columns=suggested,
            new_spec=spec,
            new_filter_state=filter_state,
            errors=[str(exc)],
            operations_executed=executed_ops,
        )

    final_summary = " ".join(summaries) if summaries else (plan.summary or "Applied Copilot edits.")
    return CopilotExecutionResult(
        applied=bool(spec_mutated or filters_mutated or undo_req or redo_req or explanation_text),
        summary=final_summary,
        new_spec=working_spec if spec_mutated else spec,
        new_filter_state=working_filters if filters_mutated else filter_state,
        undo_requested=undo_req,
        redo_requested=redo_req,
        explanation_text=explanation_text,
        executed_sql=executed_sql,
        result_df=result_df,
        operations_executed=executed_ops,
    )
