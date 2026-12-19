"""DashboardSpec validation, grid layout assignment, and deterministic fallback builder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from drishtiiq.ai.models import KPI, SuggestedKPI
from drishtiiq.logging_setup import get_logger
from drishtiiq.report.models import (
    DashboardSpec,
    DashboardValidationError,
    GlobalFilterSpec,
    QueryResultMetadata,
    ReportPage,
    VisualPosition,
    VisualSpec,
    extract_query_metadata,
)
from drishtiiq.report.themes import SUPPORTED_THEME_IDS, is_supported_theme_id

logger = get_logger(__name__)

_LAYOUT_PRIORITY: dict[str, int] = {
    "card": 0,
    "kpi_card": 0,
    "multi_row_card": 0,
    "gauge": 0,
    "line": 1,
    "area": 1,
    "stacked_area": 1,
    "combo": 1,
    "calendar_heatmap": 1,
    "bar": 2,
    "stacked_bar": 2,
    "stacked_bar_100": 2,
    "pie": 2,
    "donut": 2,
    "treemap": 2,
    "sunburst": 2,
    "funnel": 2,
    "waterfall": 2,
    "pareto": 2,
    "scatter": 2,
    "bubble": 2,
    "heatmap": 2,
    "correlation_heatmap": 2,
    "histogram": 2,
    "box": 2,
    "violin": 2,
    "map": 2,
    "radar": 2,
    "sankey": 2,
    "table": 3,
    "matrix": 3,
}


def _is_numeric_dtype_str(dtype_str: str) -> bool:
    """Return True when a pandas/DuckDB dtype string represents a non-boolean number."""
    lowered = dtype_str.lower()
    if "bool" in lowered:
        return False
    return any(tok in lowered for tok in ("int", "float", "double", "decimal", "number"))


def _is_datetime_dtype_str(dtype_str: str) -> bool:
    """Return True when a dtype string represents a date or timestamp."""
    lowered = dtype_str.lower()
    return any(tok in lowered for tok in ("datetime", "timestamp", "date"))


def _normalize_metadata_map(
    query_data: Mapping[str, pd.DataFrame | QueryResultMetadata],
) -> dict[str, QueryResultMetadata]:
    """Convert a mapping of DataFrames or QueryResultMetadata into metadata objects."""
    result: dict[str, QueryResultMetadata] = {}
    for qid, obj in query_data.items():
        if isinstance(obj, QueryResultMetadata):
            result[qid] = obj
        elif isinstance(obj, pd.DataFrame):
            result[qid] = extract_query_metadata(qid, obj)
        else:
            raise TypeError(f"Unsupported query_data entry for '{qid}': {type(obj).__name__}")
    return result


def enforce_layout_order(visuals: Sequence[VisualSpec]) -> list[VisualSpec]:
    """Order visuals: KPI cards -> trend charts -> breakdown charts -> detail tables."""
    return sorted(visuals, key=lambda vis: _LAYOUT_PRIORITY.get(vis.chart_type, 2))


def assign_grid_positions(visuals: Sequence[VisualSpec]) -> list[VisualSpec]:
    """Assign deterministic 12-column `(row, col, width, height)` positions in layout order."""
    ordered = enforce_layout_order(visuals)
    positioned: list[VisualSpec] = []
    current_row = 0
    current_col = 0

    for vis in ordered:
        ctype = vis.chart_type
        if ctype in {"card", "kpi_card", "multi_row_card", "gauge"}:
            width, height, size, l_width = 4, 2, "sm", "third"
        elif ctype in {"line", "area", "stacked_area", "combo", "calendar_heatmap"}:
            width, height, size, l_width = 12, 4, "full", "full"
        elif ctype in {"table", "matrix"}:
            width, height, size, l_width = 12, 5, "full", "full"
        elif vis.layout_width == "full" or vis.size == "full":
            width, height, size, l_width = 12, 4, "full", "full"
        else:
            width, height, size, l_width = 6, 4, "md", "half"

        if current_col + width > 12:
            current_row += 1
            current_col = 0

        pos = VisualPosition(row=current_row, col=current_col, width=width, height=height)
        positioned.append(
            vis.model_copy(
                update={
                    "position": pos,
                    "size": size,
                    "layout_width": l_width,
                }
            )
        )
        current_col += width
        if current_col >= 12:
            current_row += 1
            current_col = 0

    return positioned


def _validate_single_visual(
    vis: VisualSpec,
    meta: QueryResultMetadata,
    *,
    max_pie_categories: int,
    max_heatmap_categories: int,
) -> list[str]:
    """Return validation error messages for a single `VisualSpec`."""
    errors: list[str] = []
    cols = set(meta.columns)

    # 1. Field existence checks (x, y, color/group_by, and drill_path)
    if vis.x_column and vis.x_column not in cols:
        errors.append(
            f"Visual '{vis.visual_id}': x column '{vis.x_column}' missing in '{meta.query_id}'."
        )
    for y_col in vis.y_columns:
        if y_col not in cols:
            errors.append(
                f"Visual '{vis.visual_id}': y column '{y_col}' missing in '{meta.query_id}'."
            )
    if vis.color_column and vis.color_column not in cols:
        errors.append(
            f"Visual '{vis.visual_id}': group_by column '{vis.color_column}' "
            f"missing in '{meta.query_id}'."
        )
    for drill_col in vis.interactions.drill_path:
        if drill_col not in cols:
            errors.append(
                f"Visual '{vis.visual_id}': drill_path column '{drill_col}' "
                f"missing in '{meta.query_id}'."
            )

    if errors:
        return errors

    def _is_num(col: str) -> bool:
        return _is_numeric_dtype_str(meta.dtypes.get(col, ""))

    ctype = vis.chart_type

    # 2. Chart-type suitability checks
    if ctype in {"card", "kpi_card", "multi_row_card", "gauge"}:
        if not vis.y_columns:
            errors.append(f"Visual '{vis.visual_id}' ({ctype}): requires at least one y column.")
        elif not _is_num(vis.y_columns[0]) and vis.aggregation not in {"count", "count_distinct"}:
            errors.append(
                f"Visual '{vis.visual_id}' ({ctype}): metric '{vis.y_columns[0]}' must be numeric "
                "unless using count/count_distinct aggregation."
            )

    elif ctype in {"line", "area", "stacked_area", "combo", "calendar_heatmap"}:
        if not vis.x_column:
            errors.append(f"Visual '{vis.visual_id}' ({ctype}): requires an x column.")
        if not vis.y_columns:
            errors.append(f"Visual '{vis.visual_id}' ({ctype}): requires at least one y column.")
        for y_col in vis.y_columns:
            if not _is_num(y_col):
                errors.append(
                    f"Visual '{vis.visual_id}' ({ctype}): y column '{y_col}' must be numeric."
                )
        if ctype == "stacked_area" and not vis.color_column and len(vis.y_columns) < 2:
            errors.append(
                f"Visual '{vis.visual_id}' (stacked_area): requires group_by or 2+ y columns."
            )

    elif ctype in {"bar", "stacked_bar", "stacked_bar_100", "funnel", "waterfall", "pareto"}:
        if not vis.x_column:
            errors.append(f"Visual '{vis.visual_id}' ({ctype}): requires an x column.")
        if not vis.y_columns:
            errors.append(f"Visual '{vis.visual_id}' ({ctype}): requires at least one y column.")
        for y_col in vis.y_columns:
            if not _is_num(y_col):
                errors.append(
                    f"Visual '{vis.visual_id}' ({ctype}): y column '{y_col}' must be numeric."
                )
        if ctype in {"stacked_bar", "stacked_bar_100"} and (
            not vis.color_column and len(vis.y_columns) < 2
        ):
            errors.append(f"Visual '{vis.visual_id}' ({ctype}): requires group_by or 2+ y columns.")

    elif ctype in {"pie", "donut"}:
        if not vis.x_column:
            errors.append(f"Visual '{vis.visual_id}' ({ctype}): requires an x category column.")
        if len(vis.y_columns) != 1:
            errors.append(
                f"Visual '{vis.visual_id}' ({ctype}): requires exactly 1 y metric column."
            )
        elif not _is_num(vis.y_columns[0]):
            errors.append(
                f"Visual '{vis.visual_id}' ({ctype}): y column '{vis.y_columns[0]}' "
                "must be numeric."
            )
        if vis.x_column:
            if _is_numeric_dtype_str(meta.dtypes.get(vis.x_column, "")):
                errors.append(
                    f"Visual '{vis.visual_id}' ({ctype}): x column '{vis.x_column}' "
                    "should be categorical, not numeric."
                )
            raw_card = meta.cardinality.get(vis.x_column, 0)
            effective_card = min(raw_card, vis.top_n) if vis.top_n is not None else raw_card
            if effective_card > max_pie_categories:
                errors.append(
                    f"Visual '{vis.visual_id}' ({ctype}): x column '{vis.x_column}' has "
                    f"{effective_card} categories (max {max_pie_categories})."
                )

    elif ctype in {"treemap", "sunburst"}:
        if not vis.x_column or len(vis.y_columns) != 1 or not _is_num(vis.y_columns[0]):
            errors.append(
                f"Visual '{vis.visual_id}' ({ctype}): requires x category and 1 numeric y column."
            )

    elif ctype == "scatter":
        if not vis.x_column or not vis.y_columns:
            errors.append(f"Visual '{vis.visual_id}' (scatter): requires x and y columns.")
        else:
            if not _is_num(vis.x_column):
                errors.append(
                    f"Visual '{vis.visual_id}' (scatter): x column '{vis.x_column}' "
                    "must be numeric."
                )
            if not _is_num(vis.y_columns[0]):
                errors.append(
                    f"Visual '{vis.visual_id}' (scatter): y column '{vis.y_columns[0]}' "
                    "must be numeric."
                )

    elif ctype == "bubble":
        if not vis.x_column or len(vis.y_columns) < 2:
            errors.append(
                f"Visual '{vis.visual_id}' (bubble): requires numeric x and 2 numeric y columns."
            )
        else:
            for col in (vis.x_column, vis.y_columns[0], vis.y_columns[1]):
                if not _is_num(col):
                    errors.append(
                        f"Visual '{vis.visual_id}' (bubble): column '{col}' must be numeric."
                    )

    elif ctype == "histogram":
        target = vis.x_column or (vis.y_columns[0] if vis.y_columns else None)
        if not target or not _is_num(target):
            errors.append(f"Visual '{vis.visual_id}' (histogram): requires a numeric column.")

    elif ctype in {"box", "violin"}:
        if not vis.y_columns or not _is_num(vis.y_columns[0]):
            errors.append(f"Visual '{vis.visual_id}' ({ctype}): requires a numeric y column.")

    elif ctype == "correlation_heatmap":
        if len(vis.y_columns) < 2 or not all(_is_num(c) for c in vis.y_columns):
            errors.append(
                f"Visual '{vis.visual_id}' (correlation_heatmap): requires 2+ numeric y columns."
            )

    elif ctype in {"heatmap", "matrix", "sankey"}:
        if not vis.x_column or not vis.color_column or not vis.y_columns:
            errors.append(
                f"Visual '{vis.visual_id}' ({ctype}): requires x, group_by, and y columns."
            )
        else:
            if not _is_num(vis.y_columns[0]):
                errors.append(
                    f"Visual '{vis.visual_id}' ({ctype}): y column '{vis.y_columns[0]}' "
                    "must be numeric."
                )
            x_card = meta.cardinality.get(vis.x_column, 0)
            g_card = meta.cardinality.get(vis.color_column, 0)
            if x_card > max_heatmap_categories or g_card > max_heatmap_categories:
                errors.append(
                    f"Visual '{vis.visual_id}' ({ctype}): dimension cardinality exceeds "
                    f"{max_heatmap_categories}."
                )

    elif ctype == "map":
        if not vis.x_column or not vis.y_columns:
            errors.append(f"Visual '{vis.visual_id}' (map): requires x geo column and y metric.")
        elif not _is_num(vis.y_columns[0]):
            errors.append(f"Visual '{vis.visual_id}' (map): y column must be numeric.")

    elif ctype == "radar" and (not vis.y_columns or not all(_is_num(c) for c in vis.y_columns)):
        errors.append(f"Visual '{vis.visual_id}' (radar): requires numeric y columns.")

    return errors


def collect_report_validation_errors(
    spec: DashboardSpec,
    query_data: Mapping[str, pd.DataFrame | QueryResultMetadata],
    *,
    max_pie_categories: int = 12,
    max_heatmap_categories: int = 30,
) -> list[str]:
    """Validate every field, filter, theme, and chart-type mapping in `DashboardSpec`."""
    metadata_map = _normalize_metadata_map(query_data)
    if not metadata_map:
        return ["No query metadata provided for dashboard validation."]

    errors: list[str] = []
    if not is_supported_theme_id(spec.theme_id):
        errors.append(f"Unsupported theme_id '{spec.theme_id}'. Supported: {SUPPORTED_THEME_IDS}.")
    if not spec.visuals:
        errors.append("DashboardSpec must contain at least one visual.")

    all_columns: dict[str, str] = {}
    for meta in metadata_map.values():
        for col in meta.columns:
            all_columns[col] = meta.dtypes.get(col, "")

    for flt in spec.global_filters:
        if flt.column not in all_columns:
            errors.append(f"Filter column '{flt.column}' does not exist in any query dataset.")
        elif flt.filter_type == "date_range" and _is_numeric_dtype_str(all_columns[flt.column]):
            errors.append(
                f"Date range filter '{flt.column}' cannot target numeric column "
                f"({all_columns[flt.column]})."
            )

    visual_ids = {v.visual_id for v in spec.visuals}
    for page in spec.pages:
        for vid in page.visual_ids:
            if vid not in visual_ids:
                errors.append(f"Page '{page.page_id}' references unknown visual_id '{vid}'.")

    default_qid = next(iter(metadata_map.keys())) if len(metadata_map) == 1 else None
    for vis in spec.visuals:
        meta = metadata_map.get(vis.query_id)
        if meta is None and vis.query_id == "default" and default_qid is not None:
            meta = metadata_map[default_qid]
        if meta is None:
            errors.append(f"Visual '{vis.visual_id}' references unknown query_id '{vis.query_id}'.")
            continue

        errors.extend(
            _validate_single_visual(
                vis,
                meta,
                max_pie_categories=max_pie_categories,
                max_heatmap_categories=max_heatmap_categories,
            )
        )

    return errors


def validate_dashboard_spec(
    spec: DashboardSpec,
    query_data: Mapping[str, pd.DataFrame | QueryResultMetadata],
    *,
    max_pie_categories: int = 12,
    max_heatmap_categories: int = 30,
) -> DashboardSpec:
    """Validate `DashboardSpec` and return a copy with layout ordering enforced."""
    errors = collect_report_validation_errors(
        spec,
        query_data,
        max_pie_categories=max_pie_categories,
        max_heatmap_categories=max_heatmap_categories,
    )
    if errors:
        raise DashboardValidationError("; ".join(errors))

    has_custom_positions = any(v.position != VisualPosition() for v in spec.visuals)
    ordered_visuals = (
        enforce_layout_order(spec.visuals)
        if has_custom_positions
        else assign_grid_positions(spec.visuals)
    )
    return spec.model_copy(update={"visuals": ordered_visuals})


validate_report_spec = validate_dashboard_spec


def build_fallback_dashboard_spec(
    kpis: Sequence[KPI | SuggestedKPI],
    query_data: Mapping[str, pd.DataFrame | QueryResultMetadata],
    user_goal: str,
    *,
    dataset_name: str = "dataset",
    theme_id: str = "powerbi_classic",
    template_id: str = "executive_summary",
) -> DashboardSpec:
    """Construct a deterministic, guaranteed-valid fallback `DashboardSpec` layout."""
    metadata_map = _normalize_metadata_map(query_data)
    if not metadata_map:
        raise DashboardValidationError("Cannot build fallback DashboardSpec without metadata.")

    primary_qid = next(iter(metadata_map.keys()))
    meta = metadata_map[primary_qid]

    raw_numeric_cols = [c for c in meta.columns if _is_numeric_dtype_str(meta.dtypes.get(c, ""))]
    numeric_cols = [
        c
        for c in raw_numeric_cols
        if not c.lower().endswith("_id")
        and c.lower() not in {"id", "idx", "index", "column_0", "rowid", "row_id"}
        and not c.lower().startswith("unnamed")
    ] or raw_numeric_cols
    date_cols = [
        c
        for c in meta.columns
        if _is_datetime_dtype_str(meta.dtypes.get(c, ""))
        or ("date" in c.lower() or "month" in c.lower() or "time" in c.lower())
    ]
    cat_cols = [
        c
        for c in meta.columns
        if c not in raw_numeric_cols
        and c not in date_cols
        and 1 <= meta.cardinality.get(c, 0) <= 30
    ]

    def _metric_agg_and_prefix(col_name: str) -> tuple[str, str]:
        low = col_name.lower()
        avg_tokens = ("price", "mrp", "rate", "rating", "score", "discount", "pct", "salary", "age")
        return ("avg", "Average") if any(t in low for t in avg_tokens) else ("sum", "Total")

    visuals: list[VisualSpec] = []

    # 1. KPI Cards on top (data-analyst aggregation + business titles)
    for idx, col in enumerate(numeric_cols[:3], start=1):
        m_agg, m_prefix = _metric_agg_and_prefix(col)
        clean_col = col.replace("_", " ").title()
        kpi_title = f"{m_prefix} {clean_col}"
        if idx - 1 < len(kpis):
            kpi_obj = kpis[idx - 1]
            kpi_title = getattr(kpi_obj, "label", None) or kpi_obj.name
            formula_low = str(getattr(kpi_obj, "formula", "")).lower()
            if any(w in formula_low for w in ("mean", "avg", "average")):
                m_agg = "avg"
        visuals.append(
            VisualSpec(
                visual_id=f"card_{idx}",
                title=kpi_title,
                chart_type="card",
                query_id=primary_qid,
                y_columns=[col],
                aggregation=m_agg,
                size="sm",
                layout_width="third",
            )
        )
    if not visuals and meta.columns:
        visuals.append(
            VisualSpec(
                visual_id="card_1",
                title="Total Records",
                chart_type="card",
                query_id=primary_qid,
                y_columns=[meta.columns[0]],
                aggregation="count",
                size="sm",
                layout_width="third",
            )
        )

    # 2. Trend chart next
    if date_cols and numeric_cols:
        t_agg, t_prefix = _metric_agg_and_prefix(numeric_cols[0])
        visuals.append(
            VisualSpec(
                visual_id="trend_1",
                title=f"{t_prefix} {numeric_cols[0].replace('_', ' ').title()} Over Time",
                chart_type="line",
                query_id=primary_qid,
                x_column=date_cols[0],
                y_columns=[numeric_cols[0]],
                aggregation=t_agg,
                sort="asc",
                size="full",
                layout_width="full",
            )
        )

    # 3. Breakdown charts
    if cat_cols and numeric_cols:
        b_agg, b_prefix = _metric_agg_and_prefix(numeric_cols[0])
        num_label = numeric_cols[0].replace("_", " ").title()
        cat_label = cat_cols[0].replace("_", " ").title()
        drill = cat_cols[:2] if len(cat_cols) >= 2 else []
        visuals.append(
            VisualSpec(
                visual_id="breakdown_bar_1",
                title=f"{b_prefix} {num_label} by {cat_label}",
                chart_type="bar",
                query_id=primary_qid,
                x_column=cat_cols[0],
                y_columns=[numeric_cols[0]],
                aggregation=b_agg,
                sort="desc",
                top_n=10,
                size="md",
                layout_width="half",
                interactions={"cross_filter": True, "drill_path": drill},
            )
        )
        if meta.cardinality.get(cat_cols[0], 99) <= 8:
            visuals.append(
                VisualSpec(
                    visual_id="breakdown_pie_1",
                    title=f"{num_label} Share by {cat_label}",
                    chart_type="pie",
                    query_id=primary_qid,
                    x_column=cat_cols[0],
                    y_columns=[numeric_cols[0]],
                    aggregation="sum",
                    top_n=8,
                    size="md",
                    layout_width="half",
                    interactions={"cross_filter": True, "drill_path": []},
                )
            )

    # 4. Summary table (named cleanly; stripped in A4 executive dashboard UI)
    summary_cols = [c for c in meta.columns if c.lower() not in {"column_0"}][:8]
    visuals.append(
        VisualSpec(
            visual_id="detail_table",
            title=f"{dataset_name.replace('_', ' ').title()} Summary Snapshot",
            chart_type="table",
            query_id=primary_qid,
            y_columns=summary_cols or meta.columns[:8],
            top_n=25,
            size="full",
            layout_width="full",
        )
    )

    ordered = assign_grid_positions(visuals)
    global_filters: list[GlobalFilterSpec] = [
        GlobalFilterSpec(column=c, filter_type="date_range") for c in date_cols[:1]
    ] + [GlobalFilterSpec(column=c, filter_type="multiselect") for c in cat_cols[:2]]

    page = ReportPage(
        page_id="overview",
        title="Overview",
        visual_ids=[v.visual_id for v in ordered],
        description=f"Deterministic fallback layout for: {user_goal}",
    )

    converted_kpis: list[Any] = [k for k in kpis if isinstance(k, KPI)]
    return DashboardSpec(
        report_id="rep_fallback",
        title=f"{dataset_name.replace('_', ' ').title()} Analytics Dashboard",
        subtitle=user_goal.strip()[:120] if user_goal.strip() else None,
        dataset_name=dataset_name,
        summary="Deterministic dashboard layout generated from validated dataset metadata.",
        theme_id=theme_id if is_supported_theme_id(theme_id) else "powerbi_classic",
        template_id=template_id,
        kpis=converted_kpis,
        pages=[page],
        global_filters=global_filters,
        visuals=ordered,
    )


build_fallback_report_spec = build_fallback_dashboard_spec
