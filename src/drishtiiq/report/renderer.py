"""Deterministic renderer converting validated `DashboardSpec` visuals to Plotly figures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pydantic import BaseModel, ConfigDict, Field, field_validator

from drishtiiq.logging_setup import get_logger
from drishtiiq.report.filter_engine import (
    FilterChip,
    FilterState,
    apply_filter_state,
    compute_kpi_period_delta,
)
from drishtiiq.report.models import DashboardSpec, ReportPage, ReportValidationError, VisualSpec
from drishtiiq.report.themes import get_dashboard_theme
from drishtiiq.report.validator import enforce_layout_order
from drishtiiq.settings import get_settings

logger = get_logger(__name__)


@dataclass(frozen=True)
class RenderedVisual:
    """Pair of a validated `VisualSpec` and its rendered Plotly `Figure`."""

    spec: VisualSpec
    figure: go.Figure


class SnapshotKPIValue(BaseModel):
    """Formatted KPI card metric and period delta shared by dashboard and exports."""

    model_config = ConfigDict(extra="forbid")

    value: float
    previous_value: float | None = None
    delta_pct: float | None = None
    formatted_value: str
    delta_display: str | None = None


class ReportSnapshot(BaseModel):
    """Single source of truth capturing dashboard spec, filters, drill state, and theme."""

    model_config = ConfigDict(extra="forbid")

    spec: DashboardSpec
    filter_state: FilterState = Field(default_factory=FilterState)
    filter_chips: list[FilterChip] = Field(default_factory=list)
    filter_summary: str = Field(default="No active filters (showing all rows)")
    drill_levels: dict[str, int] = Field(default_factory=dict)
    dataset_name: str = Field(default="dataset", min_length=1)
    dataset_description: str | None = Field(default=None)
    dataset_link: str | None = Field(default=None)
    dataset_link_label: str | None = Field(default=None)
    single_page_a4: bool = Field(default=True)
    source_row_count: int = Field(default=0, ge=0)
    filtered_row_count: int = Field(default=0, ge=0)
    generated_at: str = Field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    )
    page_ids: list[str] = Field(default_factory=list)
    include_data_tables: bool = Field(default=True)
    table_preview_limit: int = Field(default=100, ge=1)

    @field_validator("dataset_link")
    @classmethod
    def _validate_dataset_link(cls, value: str | None) -> str | None:
        return sanitize_dataset_link(value)


@dataclass(frozen=True)
class RenderedSnapshotVisual:
    """Rendered visual item inside a `RenderedSnapshotPage`."""

    spec: VisualSpec
    effective_spec: VisualSpec
    page_id: str
    figure: go.Figure | None = None
    kpi_card: SnapshotKPIValue | None = None
    table_df: pd.DataFrame | None = None
    total_rows: int = 0
    is_empty: bool = False
    description: str = ""


@dataclass(frozen=True)
class RenderedSnapshotPage:
    """Ordered page containing rendered grid visuals for dashboard or export."""

    page: ReportPage
    visuals: list[RenderedSnapshotVisual]


def format_kpi_value(value: float) -> str:
    """Format a KPI numeric value consistently across UI cards, HTML, and PDF."""
    return f"{value:,.2f}" if not float(value).is_integer() else f"{int(value):,}"


def format_kpi_delta(delta_pct: float | None) -> str | None:
    """Format a KPI period-over-period delta badge consistently across dashboard and exports."""
    if delta_pct is None:
        return None
    return f"{delta_pct:+.1f}% vs prior"


_ACRONYM_TOKENS: frozenset[str] = frozenset(
    {"hr", "ai", "it", "us", "uk", "eu", "id", "kpi", "kpis", "sql", "bi", "roi", "csv"}
)


def format_dataset_report_heading(dataset_name: str) -> str:
    """Build a clean report heading directly from `dataset_name`."""
    raw = str(dataset_name or "dataset").strip()
    stem = Path(raw).stem if "." in raw else raw
    tokens = [tok for tok in stem.replace("-", " ").replace("_", " ").split() if tok]
    if not tokens:
        return "Dataset Analytics Report"
    formatted = " ".join(
        tok.upper() if tok.lower() in _ACRONYM_TOKENS else tok.title() for tok in tokens
    )
    lowered = formatted.lower()
    if lowered.endswith("report"):
        return formatted
    if "analytics" in lowered:
        return f"{formatted} Report"
    return f"{formatted} Analytics Report"


def sanitize_dataset_link(raw_link: str | None) -> str | None:
    """Sanitize an optional dataset link so HTML/PDF exports only emit safe clickable hrefs."""
    if not raw_link:
        return None
    cleaned = raw_link.strip()
    if not cleaned:
        return None
    lowered = cleaned.lower()
    if lowered.startswith(("javascript:", "vbscript:", "data:")):
        raise ValueError("Unsafe URL scheme rejected for dataset_link.")
    if lowered.startswith(("http://", "https://", "file://", "#")):
        return cleaned
    candidate = Path(cleaned)
    if candidate.is_absolute() or candidate.exists():
        return candidate.resolve().as_uri()
    return cleaned


def build_dataset_description(
    profile: Any | None = None,
    understanding: Any | None = None,
    dataset_name: str = "dataset",
) -> str:
    """Build a concise dataset description from AI understanding or deterministic profile."""
    summary = str(getattr(understanding, "business_summary", "") or "").strip()
    if summary and not summary.lower().startswith("offline demo interpretation"):
        return summary

    context = str(getattr(profile, "business_context", "") or "").strip()
    if context:
        return context

    if profile is not None:
        ds_name = str(getattr(profile, "dataset_name", dataset_name) or dataset_name)
        src_type = str(getattr(profile, "source_type", "dataset") or "dataset").upper()
        row_count = int(getattr(profile, "row_count", 0) or 0)
        col_count = int(getattr(profile, "column_count", 0) or 0)
        cols = [str(getattr(c, "name", c)) for c in (getattr(profile, "columns", None) or [])]
        preview = ", ".join(cols[:6]) + ("..." if len(cols) > 6 else "")
        fields_note = f" covering {preview}" if preview else ""
        return (
            f"{src_type} dataset '{ds_name}' containing {row_count:,} records across "
            f"{col_count} columns{fields_note}."
        )

    return f"Executive analytical overview for the '{dataset_name}' dataset."


def _clean_field_label(name: str | None) -> str:
    """Format a column identifier as readable prose label."""
    if not name:
        return "records"
    return str(name).replace("_", " ").strip().title()


def build_visual_description(
    visual: VisualSpec,
    *,
    kpi_card: SnapshotKPIValue | None = None,
    data_df: pd.DataFrame | None = None,
    is_empty: bool = False,
) -> str:
    """Build a clear analytical explanation of what a KPI, chart, or summary visual represents."""
    explicit = (visual.description or "").strip()
    if explicit:
        return explicit
    if is_empty:
        return (
            "No records match the currently active filters, so this visual currently "
            "displays an empty state."
        )

    ctype = visual.chart_type
    agg_raw = (visual.aggregation or "sum").lower().strip()
    agg_word = {
        "sum": "Total",
        "avg": "Average",
        "mean": "Average",
        "count": "Count of",
        "count_distinct": "Distinct count of",
        "nunique": "Distinct count of",
        "min": "Minimum",
        "max": "Maximum",
    }.get(agg_raw, "Aggregated")
    y_col = visual.y_columns[0] if visual.y_columns else None
    y_label = _clean_field_label(y_col)
    x_label = _clean_field_label(visual.x_column) if visual.x_column else ""
    group_label = _clean_field_label(visual.group_by) if visual.group_by else ""

    if ctype in {"card", "kpi_card"}:
        val_note = f" (current value: {kpi_card.formatted_value})" if kpi_card else ""
        delta_note = (
            f", showing {kpi_card.delta_display} vs prior period"
            if kpi_card and kpi_card.delta_display
            else ""
        )
        return (
            f"Represents the {agg_word.lower()} {y_label} across active records"
            f"{val_note}{delta_note}, summarizing headline performance."
        )

    if ctype == "gauge":
        return (
            f"Represents {agg_word.lower()} {y_label} tracked against "
            "target performance thresholds."
        )

    if ctype == "multi_row_card":
        if visual.x_column:
            metrics = ", ".join(_clean_field_label(c) for c in visual.y_columns[:2])
            return (
                f"Represents a ranked {x_label} scorecard comparing {metrics} and relative share "
                "across top-performing segments."
            )
        return (
            "Represents an executive multi-metric summary comparing core dataset KPIs side by side."
        )

    if ctype in {"table", "matrix"}:
        return (
            f"Represents a summarized {x_label or y_label} breakdown across key analytical "
            "measures for detailed comparison."
        )

    if ctype in {"line", "area", "stacked_area", "combo", "calendar_heatmap"}:
        grain_note = f" at a {visual.date_grain} grain" if visual.date_grain else ""
        series_note = f" grouped by {group_label}" if group_label else ""
        if data_df is not None and not data_df.empty and y_col and y_col in data_df.columns:
            num_s = pd.to_numeric(data_df[y_col], errors="coerce").dropna()
            if not num_s.empty:
                peak = format_kpi_value(float(num_s.max()))
                return (
                    f"Represents the {agg_word.lower()} {y_label} trend over {x_label}{grain_note}"
                    f"{series_note}, reaching a peak of {peak}."
                )
        return (
            f"Represents how {agg_word.lower()} {y_label} changes over {x_label}"
            f"{grain_note}{series_note}."
        )

    if ctype in {
        "bar",
        "stacked_bar",
        "stacked_bar_100",
        "pie",
        "donut",
        "treemap",
        "sunburst",
        "funnel",
        "waterfall",
        "pareto",
    }:
        series_note = f" segmented by {group_label}" if group_label else ""
        share_or_comp = (
            "proportional share of"
            if ctype in {"pie", "donut", "treemap", "sunburst", "stacked_bar_100"}
            else "comparison of"
        )
        if (
            data_df is not None
            and not data_df.empty
            and visual.x_column
            and visual.x_column in data_df.columns
            and y_col
            and y_col in data_df.columns
        ):
            ranked = data_df.sort_values(by=y_col, ascending=False, kind="mergesort")
            top_name = str(ranked.iloc[0][visual.x_column])
            top_val = pd.to_numeric(ranked.iloc[0][y_col], errors="coerce")
            if pd.notna(top_val):
                return (
                    f"Represents the {share_or_comp} {agg_word.lower()} {y_label} across {x_label}"
                    f"{series_note}; {top_name} leads at {format_kpi_value(float(top_val))}."
                )
        return (
            f"Represents the {share_or_comp} {agg_word.lower()} {y_label} across "
            f"{x_label}{series_note}."
        )

    if ctype in {"scatter", "bubble"}:
        size_note = f" (sized by {group_label})" if group_label else ""
        return (
            f"Represents the relationship and potential correlation between {x_label} and {y_label}"
            f"{size_note}."
        )

    if ctype in {"histogram", "box", "violin"}:
        return (
            f"Represents the statistical distribution, spread, and concentration of "
            f"{x_label or y_label}."
        )

    if ctype in {"heatmap", "correlation_heatmap"}:
        return f"Represents intensity and correlation patterns across {x_label or y_label}."

    if ctype == "map":
        return (
            f"Represents the geographic distribution of {agg_word.lower()} {y_label} "
            f"across {x_label}."
        )

    return (
        f"Represents {agg_word.lower()} {y_label} broken down across "
        f"{x_label or 'dataset records'}."
    )


def format_filter_summary(filter_state: FilterState) -> str:
    """Build a human-readable single-line summary of active slicers and cross-filters."""
    chips = filter_state.to_active_chips()
    if not chips:
        return "No active filters (showing all rows)"
    return " | ".join(chip.label for chip in chips)


def apply_drill_to_visual(
    visual: VisualSpec,
    available_columns: Sequence[str] | set[str],
    drill_levels: Mapping[str, int] | None = None,
) -> VisualSpec:
    """Apply active categorical `drill_path` level to `visual.x_column` deterministically."""
    cols = set(available_columns)
    valid_cat_drill = [c for c in visual.interactions.drill_path if c in cols]
    if len(valid_cat_drill) >= 2 and visual.x_column and visual.x_column in valid_cat_drill:
        default_lvl = valid_cat_drill.index(visual.x_column)
        raw_lvl = (drill_levels or {}).get(visual.visual_id, default_lvl)
        lvl = max(0, min(int(raw_lvl), len(valid_cat_drill) - 1))
        return visual.model_copy(update={"x_column": valid_cat_drill[lvl]})
    return visual


def resolve_snapshot_pages(
    spec: DashboardSpec,
    page_ids: Sequence[str] | None = None,
) -> list[ReportPage]:
    """Resolve ordered `ReportPage` objects from `DashboardSpec`, optionally filtered."""
    selected = {pid for pid in (page_ids or []) if pid}
    if spec.pages:
        pages: list[ReportPage] = []
        for page in spec.pages:
            if selected and page.page_id not in selected:
                continue
            if len(spec.pages) == 1 and not page.visual_ids:
                pages.append(
                    page.model_copy(update={"visual_ids": [v.visual_id for v in spec.visuals]})
                )
            else:
                pages.append(page)
        if pages:
            return pages
    return [
        ReportPage(
            page_id="page_1",
            title=spec.title,
            visual_ids=[v.visual_id for v in spec.visuals],
        )
    ]


def resolve_page_visuals(spec: DashboardSpec, page: ReportPage) -> list[VisualSpec]:
    """Return a page's `VisualSpec`s sorted by 12-column grid `(row, col)` order."""
    by_id = {v.visual_id: v for v in spec.visuals}
    if page.visual_ids:
        page_visuals = [by_id[vid] for vid in page.visual_ids if vid in by_id]
    else:
        page_visuals = list(spec.visuals)
    return sorted(page_visuals, key=lambda v: (v.position.row, v.position.col))


def build_report_snapshot(
    spec: DashboardSpec,
    *,
    filter_state: FilterState | None = None,
    drill_levels: Mapping[str, int] | None = None,
    dataset_name: str | None = None,
    dataset_description: str | None = None,
    dataset_link: str | None = None,
    dataset_link_label: str | None = None,
    single_page_a4: bool | None = None,
    source_row_count: int | None = None,
    filtered_row_count: int | None = None,
    df: pd.DataFrame | None = None,
    page_ids: Sequence[str] | None = None,
    include_data_tables: bool = True,
    table_preview_limit: int | None = None,
    generated_at: str | None = None,
) -> ReportSnapshot:
    """Create a validated `ReportSnapshot` capturing live dashboard state for rendering/export."""
    fs = filter_state.model_copy(deep=True) if filter_state is not None else FilterState()
    chips = fs.to_active_chips()
    src_count = (
        source_row_count if source_row_count is not None else (len(df) if df is not None else 0)
    )
    if filtered_row_count is not None:
        flt_count = filtered_row_count
    elif df is not None:
        flt_count = len(apply_filter_state(df, fs))
    else:
        flt_count = src_count

    resolved_name = dataset_name or spec.dataset_name or "dataset"
    resolved_page_ids = (
        list(page_ids) if page_ids else [p.page_id for p in resolve_snapshot_pages(spec)]
    )
    resolved_a4 = single_page_a4 if single_page_a4 is not None else (len(spec.pages) <= 1)
    resolved_desc = (
        dataset_description.strip()
        if isinstance(dataset_description, str) and dataset_description.strip()
        else (
            f"Analytical report for dataset '{resolved_name}' ({src_count:,} rows)."
            if src_count > 0
            else f"Analytical report for dataset '{resolved_name}'."
        )
    )
    preview_cap = (
        table_preview_limit if table_preview_limit is not None else get_settings().ui_preview_rows
    )
    return ReportSnapshot(
        spec=spec.model_copy(deep=True),
        filter_state=fs,
        filter_chips=chips,
        filter_summary=format_filter_summary(fs),
        drill_levels=dict(drill_levels or {}),
        dataset_name=resolved_name,
        dataset_description=resolved_desc,
        dataset_link=dataset_link,
        dataset_link_label=dataset_link_label,
        single_page_a4=resolved_a4,
        source_row_count=max(0, int(src_count)),
        filtered_row_count=max(0, int(flt_count)),
        generated_at=generated_at or datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        page_ids=resolved_page_ids,
        include_data_tables=include_data_tables,
        table_preview_limit=max(1, int(preview_cap)),
    )


def _resolve_agg_func(agg: str | None) -> str:
    """Map supported aggregation aliases to pandas aggregation names."""
    if not agg:
        return "sum"
    lowered = agg.lower().strip()
    if lowered == "avg":
        return "mean"
    if lowered == "count_distinct":
        return "nunique"
    if lowered in {"sum", "mean", "count", "nunique", "min", "max"}:
        return lowered
    return "sum"


def _apply_date_grain(series: pd.Series, grain: str) -> pd.Series:
    """Bucket datetime values to the requested date grain."""
    dt = pd.to_datetime(series, errors="coerce")
    if grain == "day":
        return dt.dt.floor("D")
    if grain == "week":
        return dt.dt.to_period("W").dt.start_time
    if grain == "month":
        return dt.dt.to_period("M").dt.start_time
    if grain == "quarter":
        return dt.dt.to_period("Q").dt.start_time
    if grain == "year":
        return dt.dt.to_period("Y").dt.start_time
    return dt


def _aggregate_for_chart(df: pd.DataFrame, visual: VisualSpec) -> pd.DataFrame:
    """Apply deterministic date bucketing, grouping, sorting, and top-N/+Other slicing."""
    working = df.copy()
    if not visual.x_column or not visual.y_columns:
        return working

    if visual.date_grain:
        working[visual.x_column] = _apply_date_grain(working[visual.x_column], visual.date_grain)

    group_cols = [visual.x_column]
    if visual.color_column and visual.color_column != visual.x_column:
        group_cols.append(visual.color_column)

    agg_func = _resolve_agg_func(visual.aggregation)
    if (
        visual.aggregation
        or visual.date_grain
        or len(working) > working[visual.x_column].nunique(dropna=False)
    ):
        agg_dict = {col: agg_func for col in visual.y_columns}
        working = working.groupby(group_cols, dropna=False, as_index=False).agg(agg_dict)

    if visual.sort != "none":
        ascending = visual.sort == "asc"
        sort_col = (
            visual.x_column
            if visual.chart_type in {"line", "area", "stacked_area", "combo"}
            else visual.y_columns[0]
        )
        working = working.sort_values(by=sort_col, ascending=ascending, kind="mergesort")

    if visual.top_n is not None and len(working) > visual.top_n:
        if visual.group_other and not visual.color_column:
            top_part = working.iloc[: visual.top_n].copy()
            rest = working.iloc[visual.top_n :]
            other_row: dict[str, object] = {visual.x_column: "Other"}
            for y_col in visual.y_columns:
                rest_vals = pd.to_numeric(rest[y_col], errors="coerce").dropna()
                if rest_vals.empty:
                    other_row[y_col] = 0.0
                elif agg_func == "mean":
                    other_row[y_col] = float(rest_vals.mean())
                elif agg_func == "min":
                    other_row[y_col] = float(rest_vals.min())
                elif agg_func == "max":
                    other_row[y_col] = float(rest_vals.max())
                else:
                    other_row[y_col] = float(rest_vals.sum())
            working = pd.concat([top_part, pd.DataFrame([other_row])], ignore_index=True)
        else:
            working = working.head(visual.top_n)

    return working.reset_index(drop=True)


def _compute_scalar_metric(df: pd.DataFrame, col: str, agg: str) -> float:
    """Compute a scalar aggregate metric from a column safely."""
    if df.empty or col not in df.columns:
        return 0.0
    if agg == "count":
        return float(df[col].notna().sum())
    if agg == "nunique":
        return float(df[col].nunique(dropna=True))
    numeric = pd.to_numeric(df[col], errors="coerce").dropna()
    return float(getattr(numeric, agg)()) if not numeric.empty else 0.0


def _render_card(visual: VisualSpec, df: pd.DataFrame) -> go.Figure:
    """Render a KPI metric card using `plotly.graph_objects.Indicator`."""
    agg = _resolve_agg_func(visual.aggregation)
    value = _compute_scalar_metric(df, visual.y_columns[0], agg)
    fig = go.Figure(go.Indicator(mode="number", value=value, title={"text": visual.title}))
    fig.update_layout(margin={"l": 16, "r": 16, "t": 48, "b": 16})
    return fig


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert a `#RRGGBB` hex color into a translucent `rgba(r, g, b, a)` string."""
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return f"rgba(0, 180, 216, {alpha})"
    try:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
        return f"rgba({r}, {g}, {b}, {alpha})"
    except ValueError:
        return f"rgba(0, 180, 216, {alpha})"


def _render_multi_row_card(
    visual: VisualSpec,
    df: pd.DataFrame,
    header_color: str,
    *,
    card_bg: str = "#FFFFFF",
    text_color: str = "#1F2937",
) -> go.Figure:
    """Render an aggregated category performance scorecard or multi-KPI summary table."""
    agg = _resolve_agg_func(visual.aggregation)
    is_dark_card = card_bg.lower() in {"#0e3b50", "#1e293b", "#0f172a", "#111827"} or (
        card_bg.startswith("#") and len(card_bg) == 7 and int(card_bg[1:3], 16) < 80
    )
    alt_bg = "rgba(255, 255, 255, 0.05)" if is_dark_card else "#F8FAFC"
    total_bg = _hex_to_rgba(header_color, 0.24)
    line_col = "rgba(186, 230, 253, 0.18)" if is_dark_card else "#E2E8F0"

    if visual.x_column and visual.x_column in df.columns and visual.y_columns:
        grouped = _aggregate_for_chart(
            df,
            visual.model_copy(update={"top_n": visual.top_n or 7, "sort": "desc"}),
        )
        cat_col = visual.x_column
        y_cols = [c for c in visual.y_columns if c in grouped.columns][:2]
        if not grouped.empty and y_cols:
            primary_y = y_cols[0]
            grand_total = float(grouped[primary_y].sum())
            headers = [cat_col.replace("_", " ").title()]
            headers.extend(c.replace("_", " ").title() for c in y_cols)
            headers.append("% Share")

            cat_vals = [*grouped[cat_col].astype(str).tolist(), "Total"]
            cell_cols: list[list[str]] = [cat_vals]
            for yc in y_cols:
                vals = [
                    f"{float(v):,.2f}" if not float(v).is_integer() else f"{int(v):,}"
                    for v in grouped[yc].tolist()
                ]
                col_total = float(grouped[yc].sum()) if agg != "mean" else float(grouped[yc].mean())
                vals.append(
                    f"{col_total:,.2f}" if not col_total.is_integer() else f"{int(col_total):,}"
                )
                cell_cols.append(vals)

            shares = [
                f"{(float(v) / grand_total * 100.0):.1f}%" if grand_total else "0.0%"
                for v in grouped[primary_y].tolist()
            ]
            shares.append("100.0%" if grand_total else "0.0%")
            cell_cols.append(shares)

            n_rows = len(cat_vals)
            row_fills = [
                total_bg if i == n_rows - 1 else (alt_bg if i % 2 == 1 else card_bg)
                for i in range(n_rows)
            ]
            fig = go.Figure(
                data=[
                    go.Table(
                        header={
                            "values": headers,
                            "align": ["left"] + ["right"] * (len(headers) - 1),
                            "fill_color": _hex_to_rgba(header_color, 0.85),
                            "line_color": line_col,
                            "font": {"color": "#FFFFFF", "size": 11},
                            "height": 26,
                        },
                        cells={
                            "values": cell_cols,
                            "align": ["left"] + ["right"] * (len(headers) - 1),
                            "fill_color": [row_fills] * len(headers),
                            "line_color": line_col,
                            "font": {"color": text_color, "size": 11},
                            "height": 23,
                        },
                    )
                ]
            )
            fig.update_layout(title=visual.title, margin={"l": 6, "r": 6, "t": 36, "b": 6})
            return fig

    metrics = []
    values = []
    for col in visual.y_columns:
        metrics.append(col.replace("_", " ").title())
        val = _compute_scalar_metric(df, col, agg)
        values.append(f"{val:,.2f}" if not val.is_integer() else f"{int(val):,}")

    fig = go.Figure(
        data=[
            go.Table(
                header={
                    "values": ["Metric", "Value"],
                    "align": ["left", "right"],
                    "fill_color": _hex_to_rgba(header_color, 0.85),
                    "line_color": line_col,
                    "font": {"color": "#FFFFFF", "size": 11},
                    "height": 26,
                },
                cells={
                    "values": [metrics, values],
                    "align": ["left", "right"],
                    "fill_color": card_bg,
                    "line_color": line_col,
                    "font": {"color": text_color, "size": 11},
                    "height": 24,
                },
            )
        ]
    )
    fig.update_layout(title=visual.title, margin={"l": 8, "r": 8, "t": 36, "b": 8})
    return fig


def _render_gauge(visual: VisualSpec, df: pd.DataFrame, accent_color: str) -> go.Figure:
    """Render a KPI gauge indicator against a deterministic max/target range."""
    col = visual.y_columns[0]
    agg = _resolve_agg_func(visual.aggregation)
    value = _compute_scalar_metric(df, col, agg)
    max_range = max(100.0, abs(value) * 1.25) if value > 0 else 100.0
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            title={"text": visual.title},
            gauge={"axis": {"range": [0, max_range]}, "bar": {"color": accent_color}},
        )
    )
    fig.update_layout(margin={"l": 16, "r": 16, "t": 48, "b": 16})
    return fig


def _render_table(visual: VisualSpec, df: pd.DataFrame, header_color: str) -> go.Figure:
    """Render a detail data table using `plotly.graph_objects.Table`."""
    cols = visual.y_columns if visual.y_columns else list(df.columns)
    subset = df[cols]
    if visual.top_n is not None:
        subset = subset.head(visual.top_n)

    fig = go.Figure(
        data=[
            go.Table(
                header={
                    "values": list(subset.columns),
                    "align": "left",
                    "fill_color": header_color,
                    "font": {"color": "white"},
                },
                cells={
                    "values": [subset[c].astype(str).tolist() for c in subset.columns],
                    "align": "left",
                },
            )
        ]
    )
    fig.update_layout(title=visual.title, margin={"l": 8, "r": 8, "t": 40, "b": 8})
    return fig


def _render_matrix(visual: VisualSpec, df: pd.DataFrame, header_color: str) -> go.Figure:
    """Render a pivot matrix table."""
    assert visual.x_column is not None and visual.color_column is not None
    agg = _resolve_agg_func(visual.aggregation)
    pivot = df.pivot_table(
        index=visual.x_column,
        columns=visual.color_column,
        values=visual.y_columns[0],
        aggfunc=agg,
        fill_value=0,
    ).reset_index()

    headers = [str(c) for c in pivot.columns]
    cells = [
        pivot[c].round(2).astype(str).tolist()
        if c != visual.x_column
        else pivot[c].astype(str).tolist()
        for c in pivot.columns
    ]
    fig = go.Figure(
        data=[
            go.Table(
                header={
                    "values": headers,
                    "align": "left",
                    "fill_color": header_color,
                    "font": {"color": "white"},
                },
                cells={"values": cells, "align": "left"},
            )
        ]
    )
    fig.update_layout(title=visual.title, margin={"l": 8, "r": 8, "t": 40, "b": 8})
    return fig


def _render_heatmap(visual: VisualSpec, df: pd.DataFrame) -> go.Figure:
    """Render a pivoted 2D category x category heatmap figure."""
    assert visual.x_column is not None and visual.color_column is not None
    agg = _resolve_agg_func(visual.aggregation)
    pivot = df.pivot_table(
        index=visual.color_column,
        columns=visual.x_column,
        values=visual.y_columns[0],
        aggfunc=agg,
        fill_value=0,
    )
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values.tolist(),
            x=[str(c) for c in pivot.columns],
            y=[str(idx) for idx in pivot.index],
            colorscale="Blues",
        )
    )
    fig.update_layout(
        title=visual.title, xaxis_title=visual.x_column, yaxis_title=visual.color_column
    )
    return fig


def _render_correlation_heatmap(visual: VisualSpec, df: pd.DataFrame) -> go.Figure:
    """Render a numeric correlation matrix heatmap."""
    numeric_df = df[visual.y_columns].apply(pd.to_numeric, errors="coerce")
    corr = numeric_df.corr().fillna(0.0).round(3)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values.tolist(),
            x=list(corr.columns),
            y=list(corr.index),
            zmin=-1.0,
            zmax=1.0,
            colorscale="RdBu",
        )
    )
    fig.update_layout(title=visual.title)
    return fig


def _render_calendar_heatmap(visual: VisualSpec, df: pd.DataFrame) -> go.Figure:
    """Render a weekday x ISO-week calendar heatmap."""
    assert visual.x_column is not None
    working = df[[visual.x_column, visual.y_columns[0]]].copy()
    dt = pd.to_datetime(working[visual.x_column], errors="coerce")
    working = working.loc[dt.notna()].copy()
    dt = dt.loc[dt.notna()]
    working["_weekday"] = dt.dt.day_name().str[:3]
    working["_week"] = dt.dt.strftime("%Y-W%W")
    agg = _resolve_agg_func(visual.aggregation)
    pivot = working.pivot_table(
        index="_weekday",
        columns="_week",
        values=visual.y_columns[0],
        aggfunc=agg,
        fill_value=0,
    )
    day_order = [d for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] if d in pivot.index]
    if day_order:
        pivot = pivot.reindex(day_order)
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values.tolist(),
            x=[str(c) for c in pivot.columns],
            y=[str(idx) for idx in pivot.index],
            colorscale="YlGnBu",
        )
    )
    fig.update_layout(title=visual.title, xaxis_title="Week", yaxis_title="Day")
    return fig


def _render_combo(visual: VisualSpec, agg_df: pd.DataFrame, colorway: list[str]) -> go.Figure:
    """Render a bar + line dual-axis combination chart."""
    assert visual.x_column is not None
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    y1 = visual.y_columns[0]
    y2 = visual.y_columns[1] if len(visual.y_columns) > 1 else visual.y_columns[0]
    fig.add_trace(
        go.Bar(x=agg_df[visual.x_column], y=agg_df[y1], name=y1, marker_color=colorway[0]),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=agg_df[visual.x_column],
            y=agg_df[y2],
            name=y2,
            mode="lines+markers",
            line={"color": colorway[1] if len(colorway) > 1 else "#EF4444"},
        ),
        secondary_y=True,
    )
    fig.update_layout(title=visual.title)
    return fig


def _render_pareto(visual: VisualSpec, agg_df: pd.DataFrame, colorway: list[str]) -> go.Figure:
    """Render a Pareto chart (descending bar + cumulative percentage line)."""
    assert visual.x_column is not None
    y_col = visual.y_columns[0]
    sorted_df = agg_df.sort_values(by=y_col, ascending=False, kind="mergesort").reset_index(
        drop=True
    )
    total = float(sorted_df[y_col].sum()) or 1.0
    cum_pct = (sorted_df[y_col].cumsum() / total) * 100.0

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=sorted_df[visual.x_column], y=sorted_df[y_col], name=y_col, marker_color=colorway[0]
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=sorted_df[visual.x_column],
            y=cum_pct,
            name="Cumulative %",
            mode="lines+markers",
            line={"color": "#EF4444"},
        ),
        secondary_y=True,
    )
    fig.update_yaxes(range=[0, 105], secondary_y=True, title_text="Cumulative %")
    fig.update_layout(title=visual.title)
    return fig


def _prepare_hierarchy_df(
    df: pd.DataFrame,
    path: list[str],
    value_col: str,
) -> pd.DataFrame:
    """Normalize hierarchy path labels and aggregate positive leaf values for treemap/sunburst."""
    clean = df[[*path, value_col]].copy()
    for col in path:
        series = clean[col].astype("string").fillna("(Missing)").str.strip()
        clean[col] = series.replace("", "(Missing)")
    clean[value_col] = pd.to_numeric(clean[value_col], errors="coerce").fillna(0.0)
    clean = clean.loc[clean[value_col] > 0.0]
    if clean.empty:
        return clean
    return clean.groupby(path, as_index=False, sort=False)[value_col].sum()


def _render_waterfall(visual: VisualSpec, agg_df: pd.DataFrame) -> go.Figure:
    """Render a contribution waterfall chart with a final total bar."""
    assert visual.x_column is not None
    y_col = visual.y_columns[0]
    labels = [*agg_df[visual.x_column].astype(str).tolist(), "Total"]
    values = [*agg_df[y_col].tolist(), 0]
    measures = [*["relative"] * len(agg_df), "total"]
    fig = go.Figure(go.Waterfall(x=labels, y=values, measure=measures))
    fig.update_layout(title=visual.title)
    return fig


def _render_map(visual: VisualSpec, df: pd.DataFrame, colorway: list[str]) -> go.Figure:
    """Render a geographic scatter/choropleth map offline via `plotly.express`."""
    assert visual.x_column is not None
    y_col = visual.y_columns[0]
    x_lower = visual.x_column.lower()

    if visual.color_column and any(t in x_lower for t in ("lat", "latitude")):
        return px.scatter_geo(
            df,
            lat=visual.x_column,
            lon=visual.color_column,
            size=y_col,
            color=y_col,
            title=visual.title,
        )

    agg_df = _aggregate_for_chart(df, visual)
    if "country" in x_lower:
        return px.choropleth(
            agg_df,
            locations=visual.x_column,
            locationmode="country names",
            color=y_col,
            title=visual.title,
        )
    return px.scatter_geo(
        agg_df,
        locations=visual.x_column,
        locationmode="country names",
        size=y_col,
        title=visual.title,
        color_discrete_sequence=colorway,
    )


def _render_radar(visual: VisualSpec, df: pd.DataFrame, colorway: list[str]) -> go.Figure:
    """Render a multi-measure radar/polar chart across categories."""
    fig = go.Figure()
    metrics = visual.y_columns
    if visual.x_column and visual.x_column in df.columns:
        grouped = df.groupby(visual.x_column, as_index=False)[metrics].mean()
        for idx, row in grouped.head(6).iterrows():
            vals = [float(row[m]) for m in metrics]
            fig.add_trace(
                go.Scatterpolar(
                    r=[*vals, vals[0]],
                    theta=[*metrics, metrics[0]],
                    fill="toself",
                    name=str(row[visual.x_column]),
                    line_color=colorway[int(idx) % len(colorway)],
                )
            )
    else:
        means = [float(pd.to_numeric(df[m], errors="coerce").mean() or 0.0) for m in metrics]
        fig.add_trace(
            go.Scatterpolar(r=[*means, means[0]], theta=[*metrics, metrics[0]], fill="toself")
        )
    fig.update_layout(title=visual.title)
    return fig


def _render_sankey(visual: VisualSpec, df: pd.DataFrame) -> go.Figure:
    """Render a flow Sankey diagram from `x_column` -> `color_column` weighted by `y[0]`."""
    assert visual.x_column is not None and visual.color_column is not None
    y_col = visual.y_columns[0]
    grouped = df.groupby([visual.x_column, visual.color_column], as_index=False)[y_col].sum()
    src_labels = [f"{visual.x_column}: {v}" for v in grouped[visual.x_column].astype(str)]
    dst_labels = [f"{visual.color_column}: {v}" for v in grouped[visual.color_column].astype(str)]

    all_nodes = list(dict.fromkeys([*src_labels, *dst_labels]))
    node_idx = {label: idx for idx, label in enumerate(all_nodes)}

    fig = go.Figure(
        go.Sankey(
            node={"label": all_nodes, "pad": 15, "thickness": 18},
            link={
                "source": [node_idx[s] for s in src_labels],
                "target": [node_idx[d] for d in dst_labels],
                "value": grouped[y_col].clip(lower=0).tolist(),
            },
        )
    )
    fig.update_layout(title=visual.title)
    return fig


def _apply_cross_highlight(
    fig: go.Figure,
    highlight_values: Sequence[str] | None,
) -> None:
    """Dim unselected bars/slices/points when cross-highlight values are active."""
    if not highlight_values:
        return
    selected = {str(v) for v in highlight_values}
    for trace in fig.data:
        trace_type = getattr(trace, "type", "")
        is_horiz = getattr(trace, "orientation", "v") == "h"
        if trace_type in {"bar", "scatter"}:
            axis_vals = getattr(trace, "y" if is_horiz else "x", None)
            if axis_vals is not None:
                vals = [str(v) for v in axis_vals]
                opacities = [1.0 if x in selected else 0.3 for x in vals]
                if hasattr(trace, "marker"):
                    trace.marker.opacity = opacities
        elif trace_type == "pie" and getattr(trace, "labels", None) is not None:
            labels = [str(v) for v in trace.labels]
            pulls = [0.06 if lbl in selected else 0.0 for lbl in labels]
            trace.pull = pulls


def prepare_visual_data(visual: VisualSpec, df: pd.DataFrame) -> pd.DataFrame:
    """Return the exact deterministic DataFrame used to render `visual`."""
    ctype = visual.chart_type
    if ctype in {
        "line",
        "area",
        "stacked_area",
        "combo",
        "bar",
        "stacked_bar",
        "stacked_bar_100",
        "pie",
        "donut",
        "treemap",
        "sunburst",
        "funnel",
        "waterfall",
        "pareto",
    }:
        return _aggregate_for_chart(df, visual)
    if ctype == "multi_row_card" and visual.x_column and visual.x_column in df.columns:
        return _aggregate_for_chart(
            df,
            visual.model_copy(update={"top_n": visual.top_n or 7, "sort": "desc"}),
        )
    if ctype == "table":
        cols = visual.y_columns if visual.y_columns else list(df.columns)
        valid_cols = [c for c in cols if c in df.columns]
        subset = df[valid_cols] if valid_cols else df
        return subset.head(visual.top_n) if visual.top_n else subset
    return df.head(visual.top_n) if visual.top_n else df


def _render_empty_figure(
    visual: VisualSpec,
    *,
    theme_id: str = "powerbi_classic",
    font_family: str | None = None,
    density: str = "comfortable",
) -> go.Figure:
    """Build a themed placeholder figure when active filters yield zero matching rows."""
    theme = get_dashboard_theme(theme_id)
    effective_font = font_family or theme.font_family
    row_px = 72 if density == "compact" else 90
    pixel_height = max(210, min(680, visual.position.height * row_px))
    fig = go.Figure()
    fig.add_annotation(
        text="No data matches the active filters.",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"family": effective_font, "size": 14, "color": theme.text_color},
    )
    fig.update_layout(
        title=visual.title,
        height=pixel_height,
        template=theme.plotly_template,
        paper_bgcolor=theme.card_background,
        plot_bgcolor=theme.card_background,
        font={"family": effective_font, "color": theme.text_color},
        xaxis={"visible": False},
        yaxis={"visible": False},
        margin={"l": 24, "r": 24, "t": 48, "b": 24},
    )
    return fig


def render_visual(
    visual: VisualSpec,
    df: pd.DataFrame,
    *,
    theme_id: str = "powerbi_classic",
    font_family: str | None = None,
    custom_palette: Sequence[str] | None = None,
    density: str = "comfortable",
    highlight_values: Sequence[str] | None = None,
    height_override: int | None = None,
) -> go.Figure:
    """Convert a single validated `VisualSpec` and DataFrame into a themed Plotly `Figure`."""
    if df.empty and visual.chart_type not in {"card", "kpi_card"}:
        fig = _render_empty_figure(
            visual,
            theme_id=theme_id,
            font_family=font_family,
            density=density,
        )
        if height_override is not None:
            fig.update_layout(height=max(120, int(height_override)))
        return fig

    theme = get_dashboard_theme(theme_id)
    effective_palette = list(custom_palette) if custom_palette else list(theme.color_palette)
    effective_font = font_family or theme.font_family
    ctype = visual.chart_type
    row_px = 72 if density == "compact" else 90
    pixel_height = (
        max(120, int(height_override))
        if height_override is not None
        else max(210, min(680, visual.position.height * row_px))
    )

    if ctype in {"card", "kpi_card"}:
        fig = _render_card(visual, df)
    elif ctype == "multi_row_card":
        fig = _render_multi_row_card(
            visual,
            df,
            header_color=theme.accent_color,
            card_bg=theme.card_background,
            text_color=theme.text_color,
        )
    elif ctype == "gauge":
        fig = _render_gauge(visual, df, accent_color=theme.accent_color)
    elif ctype == "table":
        fig = _render_table(visual, df, header_color=theme.accent_color)
    elif ctype == "matrix":
        fig = _render_matrix(visual, df, header_color=theme.accent_color)
    elif ctype == "heatmap":
        fig = _render_heatmap(visual, df)
    elif ctype == "correlation_heatmap":
        fig = _render_correlation_heatmap(visual, df)
    elif ctype == "calendar_heatmap":
        fig = _render_calendar_heatmap(visual, df)
    elif ctype == "map":
        fig = _render_map(visual, df, effective_palette)
    elif ctype == "radar":
        fig = _render_radar(visual, df, effective_palette)
    elif ctype == "sankey":
        fig = _render_sankey(visual, df)
    elif ctype == "scatter":
        plot_df = df.head(visual.top_n) if visual.top_n else df
        fig = px.scatter(
            plot_df,
            x=visual.x_column,
            y=visual.y_columns[0],
            color=visual.color_column,
            title=visual.title,
            color_discrete_sequence=effective_palette,
            template=theme.plotly_template,
        )
    elif ctype == "bubble":
        plot_df = df.dropna(
            subset=[visual.x_column, visual.y_columns[0], visual.y_columns[1]]
        ).copy()
        size_series = pd.to_numeric(plot_df[visual.y_columns[1]], errors="coerce").abs().fillna(1.0)
        plot_df["_bubble_size"] = size_series.clip(lower=0.1)
        fig = px.scatter(
            plot_df,
            x=visual.x_column,
            y=visual.y_columns[0],
            size="_bubble_size",
            color=visual.color_column,
            title=visual.title,
            color_discrete_sequence=effective_palette,
            template=theme.plotly_template,
        )
    elif ctype == "histogram":
        fig = px.histogram(
            df,
            x=visual.x_column or visual.y_columns[0],
            color=visual.color_column,
            title=visual.title,
            color_discrete_sequence=effective_palette,
            template=theme.plotly_template,
        )
    elif ctype == "box":
        fig = px.box(
            df,
            x=visual.x_column,
            y=visual.y_columns[0],
            color=visual.color_column,
            title=visual.title,
            color_discrete_sequence=effective_palette,
            template=theme.plotly_template,
        )
    elif ctype == "violin":
        fig = px.violin(
            df,
            x=visual.x_column,
            y=visual.y_columns[0],
            color=visual.color_column,
            box=True,
            title=visual.title,
            color_discrete_sequence=effective_palette,
            template=theme.plotly_template,
        )
    else:
        agg_df = _aggregate_for_chart(df, visual)
        y_arg: str | list[str] = (
            visual.y_columns[0] if len(visual.y_columns) == 1 else visual.y_columns
        )
        if ctype == "line":
            fig = px.line(
                agg_df,
                x=visual.x_column,
                y=y_arg,
                color=visual.color_column,
                title=visual.title,
                markers=True,
                color_discrete_sequence=effective_palette,
                template=theme.plotly_template,
            )
            fig.update_traces(line={"width": 2.5}, marker={"size": 5})
            fig.update_xaxes(title_text=None)
            fig.update_yaxes(title_text=None, tickformat="~s")
        elif ctype in {"area", "stacked_area"}:
            fig = px.area(
                agg_df,
                x=visual.x_column,
                y=y_arg,
                color=visual.color_column,
                title=visual.title,
                color_discrete_sequence=effective_palette,
                template=theme.plotly_template,
            )
            if not visual.color_column and len(visual.y_columns) == 1:
                fig.update_traces(
                    line={"width": 2.5, "color": effective_palette[0]},
                    fillcolor=_hex_to_rgba(effective_palette[0], 0.30),
                )
            fig.update_xaxes(title_text=None)
            fig.update_yaxes(title_text=None, tickformat="~s")
        elif ctype == "combo":
            fig = _render_combo(visual, agg_df, effective_palette)
        elif ctype == "bar":
            x_series = agg_df[visual.x_column] if visual.x_column in agg_df.columns else None
            is_date_axis = x_series is not None and (
                pd.api.types.is_datetime64_any_dtype(x_series)
                or str(x_series.dtype).startswith("period")
            )
            use_horizontal = (
                visual.top_n is not None
                and not visual.group_other
                and visual.color_column is None
                and not is_date_axis
            )
            if use_horizontal:
                fig = px.bar(
                    agg_df,
                    x=y_arg,
                    y=visual.x_column,
                    orientation="h",
                    title=visual.title,
                    color_discrete_sequence=effective_palette,
                    template=theme.plotly_template,
                )
                fig.update_traces(
                    texttemplate="%{x:,.2s}",
                    textposition="auto",
                    cliponaxis=False,
                    marker_line_width=0,
                )
                fig.update_yaxes(autorange="reversed", title_text=None)
                fig.update_xaxes(title_text=None, tickformat="~s")
            else:
                fig = px.bar(
                    agg_df,
                    x=visual.x_column,
                    y=y_arg,
                    color=visual.color_column,
                    title=visual.title,
                    barmode="group",
                    color_discrete_sequence=effective_palette,
                    template=theme.plotly_template,
                )
                if visual.color_column is None and len(agg_df) <= 10:
                    fig.update_traces(
                        texttemplate="%{y:,.2s}",
                        textposition="auto",
                        cliponaxis=False,
                    )
                fig.update_xaxes(title_text=None)
                fig.update_yaxes(title_text=None, tickformat="~s")
        elif ctype == "stacked_bar":
            fig = px.bar(
                agg_df,
                x=visual.x_column,
                y=y_arg,
                color=visual.color_column,
                title=visual.title,
                barmode="stack",
                color_discrete_sequence=effective_palette,
                template=theme.plotly_template,
            )
        elif ctype == "stacked_bar_100":
            fig = px.bar(
                agg_df,
                x=visual.x_column,
                y=y_arg,
                color=visual.color_column,
                title=visual.title,
                barmode="stack",
                color_discrete_sequence=effective_palette,
                template=theme.plotly_template,
            )
            fig.update_layout(barnorm="percent")
        elif ctype == "pie":
            fig = px.pie(
                agg_df,
                names=visual.x_column,
                values=visual.y_columns[0],
                title=visual.title,
                color_discrete_sequence=effective_palette,
                template=theme.plotly_template,
            )
        elif ctype == "donut":
            fig = px.pie(
                agg_df,
                names=visual.x_column,
                values=visual.y_columns[0],
                hole=0.52,
                title=visual.title,
                color_discrete_sequence=effective_palette,
                template=theme.plotly_template,
            )
            fig.update_traces(textinfo="percent+label", textposition="inside")
        elif ctype == "treemap":
            path = [visual.x_column]
            if visual.color_column and visual.color_column != visual.x_column:
                path.append(visual.color_column)
            hier_df = _prepare_hierarchy_df(agg_df, path, visual.y_columns[0])
            if hier_df.empty:
                return _render_empty_figure(
                    visual,
                    theme_id=theme_id,
                    font_family=font_family,
                    density=density,
                )
            fig = px.treemap(
                hier_df,
                path=path,
                values=visual.y_columns[0],
                title=visual.title,
                color_discrete_sequence=effective_palette,
                template=theme.plotly_template,
            )
        elif ctype == "sunburst":
            path = [visual.x_column]
            if visual.color_column and visual.color_column != visual.x_column:
                path.append(visual.color_column)
            hier_df = _prepare_hierarchy_df(agg_df, path, visual.y_columns[0])
            if hier_df.empty:
                return _render_empty_figure(
                    visual,
                    theme_id=theme_id,
                    font_family=font_family,
                    density=density,
                )
            fig = px.sunburst(
                hier_df,
                path=path,
                values=visual.y_columns[0],
                title=visual.title,
                color_discrete_sequence=effective_palette,
                template=theme.plotly_template,
            )
        elif ctype == "funnel":
            fig = px.funnel(
                agg_df,
                x=visual.y_columns[0],
                y=visual.x_column,
                title=visual.title,
                color_discrete_sequence=effective_palette,
                template=theme.plotly_template,
            )
        elif ctype == "waterfall":
            fig = _render_waterfall(visual, agg_df)
        elif ctype == "pareto":
            fig = _render_pareto(visual, agg_df, effective_palette)
        else:
            raise ReportValidationError(f"Unsupported chart type for rendering: '{ctype}'.")

    if ctype == "gauge":
        fig.update_layout(
            height=max(165, min(280, pixel_height)),
            template=theme.plotly_template,
            colorway=effective_palette,
            paper_bgcolor=theme.card_background,
            plot_bgcolor=theme.card_background,
            font={"family": effective_font, "color": theme.text_color},
            margin={"l": 16, "r": 16, "t": 40, "b": 12},
        )
    elif ctype not in {"card", "kpi_card"}:
        hover_mode = (
            "x unified" if ctype in {"line", "area", "stacked_area", "combo"} else "closest"
        )
        title_size = theme.font_sizes.get("card_title", 15)
        body_size = theme.font_sizes.get("body", 13)
        margin_cfg = (
            {"l": 28, "r": 16, "t": 40, "b": 28}
            if density == "compact"
            else {"l": 44, "r": 24, "t": 52, "b": 40}
        )
        fig.update_layout(
            height=pixel_height,
            template=theme.plotly_template,
            colorway=effective_palette,
            paper_bgcolor=theme.card_background,
            plot_bgcolor=theme.card_background,
            font={"family": effective_font, "size": body_size, "color": theme.text_color},
            title={"font": {"size": title_size, "color": theme.text_color}},
            margin=margin_cfg,
            hovermode=hover_mode,
            dragmode="zoom",
            bargap=0.28,
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.01,
                "xanchor": "left",
                "x": 0,
                "itemclick": "toggle",
                "itemdoubleclick": "toggleothers",
            },
        )
        if theme.gridline_style:
            show_g = bool(theme.gridline_style.get("showgrid", True))
            g_col = str(theme.gridline_style.get("gridcolor", "#E5E7EB"))
            fig.update_xaxes(showgrid=show_g, gridcolor=g_col)
            fig.update_yaxes(showgrid=show_g, gridcolor=g_col)
        _apply_cross_highlight(fig, highlight_values)
    return fig


def partition_bento_visuals(
    visuals: Sequence[VisualSpec],
) -> tuple[list[VisualSpec], list[VisualSpec]]:
    """Split visuals into `(left_rail_visuals, main_grid_visuals)` for the 16:9 Bento canvas."""
    ordered = list(visuals)
    if len(ordered) < 7:
        return [], ordered

    left_rail: list[VisualSpec] = []
    main_grid: list[VisualSpec] = []

    kpi_cards = [v for v in ordered if v.chart_type in {"card", "kpi_card"}]
    gauges = [v for v in ordered if v.chart_type == "gauge"]

    if gauges:
        left_rail.append(gauges[0])
    for extra_kpi in kpi_cards[3:]:
        if len(left_rail) < 2:
            left_rail.append(extra_kpi)

    left_ids = {v.visual_id for v in left_rail}
    for vis in ordered:
        if vis.visual_id not in left_ids:
            main_grid.append(vis)

    # If the main grid still has more than 5 non-KPI charts, dock up to 2 compactly on the left rail
    main_non_kpis = [v for v in main_grid if v.chart_type not in {"card", "kpi_card"}]
    while len(main_non_kpis) > 5 and len(left_rail) < 2:
        candidate = main_non_kpis.pop(-1)
        left_rail.append(candidate)
        main_grid = [v for v in main_grid if v.visual_id != candidate.visual_id]

    return left_rail, main_grid


def render_snapshot(
    snapshot: ReportSnapshot,
    query_data: Mapping[str, pd.DataFrame],
    *,
    scoped_frames: Mapping[str, pd.DataFrame] | None = None,
    primary_date_col: str | None = None,
) -> list[RenderedSnapshotPage]:
    """Render every selected page and grid visual of `ReportSnapshot` cleanly without Streamlit."""
    spec = snapshot.spec
    default_qid = next(iter(query_data.keys())) if len(query_data) == 1 else None
    fallback_df = query_data.get("main")
    if fallback_df is None and query_data:
        fallback_df = next(iter(query_data.values()))

    resolved_date_col = primary_date_col
    if resolved_date_col is None and fallback_df is not None:
        resolved_date_col = next(
            (
                str(c)
                for c in fallback_df.columns
                if pd.api.types.is_datetime64_any_dtype(fallback_df[c]) or "date" in str(c).lower()
            ),
            None,
        )

    rendered_pages: list[RenderedSnapshotPage] = []
    for page in resolve_snapshot_pages(spec, snapshot.page_ids):
        page_items: list[RenderedSnapshotVisual] = []
        for vis in resolve_page_visuals(spec, page):
            if not snapshot.include_data_tables and vis.chart_type in {"table", "matrix"}:
                continue

            if scoped_frames is not None and vis.visual_id in scoped_frames:
                scoped_df = scoped_frames[vis.visual_id]
            else:
                base_df = query_data.get(vis.query_id)
                if base_df is None and vis.query_id in {"default", "main"}:
                    base_df = fallback_df
                if base_df is None and default_qid is not None:
                    base_df = query_data[default_qid]
                if base_df is None:
                    raise ReportValidationError(
                        f"Cannot render visual '{vis.visual_id}': "
                        f"missing query_id '{vis.query_id}'."
                    )
                scoped_df = apply_filter_state(
                    base_df,
                    snapshot.filter_state,
                    exclude_source_visual_id=vis.visual_id,
                )

            effective_vis = apply_drill_to_visual(vis, scoped_df.columns, snapshot.drill_levels)
            is_empty = scoped_df.empty

            if vis.chart_type in {"card", "kpi_card"}:
                val, prev_val, delta_pct = compute_kpi_period_delta(
                    scoped_df,
                    effective_vis,
                    date_col=resolved_date_col,
                )
                kpi_val = SnapshotKPIValue(
                    value=float(val),
                    previous_value=prev_val,
                    delta_pct=delta_pct,
                    formatted_value=format_kpi_value(val),
                    delta_display=format_kpi_delta(delta_pct),
                )
                fig = render_visual(
                    effective_vis,
                    scoped_df,
                    theme_id=spec.theme_id,
                    font_family=spec.font_family,
                    custom_palette=spec.custom_palette,
                    density=spec.density,
                )
                page_items.append(
                    RenderedSnapshotVisual(
                        spec=vis,
                        effective_spec=effective_vis,
                        page_id=page.page_id,
                        figure=fig,
                        kpi_card=kpi_val,
                        is_empty=is_empty,
                        description=build_visual_description(
                            effective_vis,
                            kpi_card=kpi_val,
                            is_empty=is_empty,
                        ),
                    )
                )
                continue

            active_highlight = (
                snapshot.filter_state.cross_filters[vis.visual_id][1]
                if vis.visual_id in snapshot.filter_state.cross_filters
                else None
            )
            fig = render_visual(
                effective_vis,
                scoped_df,
                theme_id=spec.theme_id,
                font_family=spec.font_family,
                custom_palette=spec.custom_palette,
                density=spec.density,
                highlight_values=active_highlight,
            )

            full_vis_df = (
                prepare_visual_data(effective_vis, scoped_df) if not is_empty else scoped_df.head(0)
            )
            total_rows = len(full_vis_df)
            preview_df = (
                full_vis_df.head(snapshot.table_preview_limit)
                if vis.chart_type in {"table", "matrix"}
                else None
            )
            page_items.append(
                RenderedSnapshotVisual(
                    spec=vis,
                    effective_spec=effective_vis,
                    page_id=page.page_id,
                    figure=fig,
                    table_df=preview_df,
                    total_rows=total_rows,
                    is_empty=is_empty,
                    description=build_visual_description(
                        effective_vis,
                        data_df=full_vis_df,
                        is_empty=is_empty,
                    ),
                )
            )
        rendered_pages.append(RenderedSnapshotPage(page=page, visuals=page_items))

    logger.debug(
        f"Rendered snapshot '{spec.title}' across {len(rendered_pages)} page(s) "
        f"(theme={spec.theme_id})"
    )
    return rendered_pages


def render_dashboard(
    spec: DashboardSpec,
    query_data: Mapping[str, pd.DataFrame],
) -> list[RenderedVisual]:
    """Render all visuals in `DashboardSpec` in layout order using `spec` theme & density."""
    ordered = enforce_layout_order(spec.visuals)
    default_qid = next(iter(query_data.keys())) if len(query_data) == 1 else None
    rendered: list[RenderedVisual] = []

    for vis in ordered:
        df = query_data.get(vis.query_id)
        if df is None and vis.query_id == "default" and default_qid is not None:
            df = query_data[default_qid]
        if df is None:
            raise ReportValidationError(
                f"Cannot render visual '{vis.visual_id}': missing query_id '{vis.query_id}'."
            )
        fig = render_visual(
            vis,
            df,
            theme_id=spec.theme_id,
            font_family=spec.font_family,
            custom_palette=spec.custom_palette,
            density=spec.density,
        )
        rendered.append(RenderedVisual(spec=vis, figure=fig))

    logger.debug(
        f"Rendered {len(rendered)} visual(s) for DashboardSpec '{spec.title}' "
        f"(theme={spec.theme_id})"
    )
    return rendered


render_report = render_dashboard
