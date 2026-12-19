"""Deterministic Power BI-style chart recommender driven by `DatasetProfile`."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from drishtiiq.data.models import ColumnProfile, DatasetProfile
from drishtiiq.logging_setup import get_logger
from drishtiiq.report.models import (
    DashboardSpec,
    GlobalFilterSpec,
    ReportPage,
    VisualInteractions,
    VisualSpec,
)
from drishtiiq.report.validator import assign_grid_positions

logger = get_logger(__name__)


class ChartRecommendation(BaseModel):
    """Single deterministic chart recommendation with usefulness score (0-100)."""

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str = Field(..., min_length=1)
    visual: VisualSpec
    score: int = Field(..., ge=0, le=100)
    category: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)
    selected_by_default: bool = Field(default=False)


_INDEX_CODE_NAMES: frozenset[str] = frozenset(
    {
        "id",
        "idx",
        "index",
        "rowid",
        "row_id",
        "s_no",
        "sr_no",
        "sl_no",
        "row_num",
        "column_0",
        "postal_code",
        "zip",
        "zipcode",
        "pin_code",
        "phone",
    }
)

_AVG_METRIC_TOKENS: tuple[str, ...] = (
    "price",
    "mrp",
    "rate",
    "rating",
    "score",
    "discount",
    "pct",
    "percent",
    "ratio",
    "margin",
    "age",
    "tenure",
    "duration",
    "latency",
    "bmi",
    "salary",
    "wage",
    "bounce",
    "unit_cost",
    "cost_per",
)


def is_index_or_code_column(col_name: str) -> bool:
    """Return True when `col_name` represents a row index, ID, or postal/phone code."""
    low = col_name.strip().lower()
    return (
        low in _INDEX_CODE_NAMES
        or low.endswith("_id")
        or low.startswith("unnamed")
        or low == "year"
    )


def infer_analyst_aggregation(col_name: str) -> tuple[str, str]:
    """Return `(agg_op, title_prefix)` chosen as a data analyst for `col_name`."""
    low = col_name.strip().lower()
    if any(tok in low for tok in _AVG_METRIC_TOKENS):
        return "avg", "Average"
    return "sum", "Total"


def format_business_title(name: str) -> str:
    """Convert raw snake_case / camelCase identifiers into clean business display names."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name.strip())
    spaced = re.sub(r"[_\-]+", " ", spaced)
    return re.sub(r"\s+", " ", spaced).strip().title()


def _is_non_negative(col: ColumnProfile) -> bool:
    """Return True when the profiled numeric minimum is >= 0 (or unknown)."""
    if col.min_value is None:
        return True
    try:
        return float(col.min_value) >= 0.0
    except (TypeError, ValueError):
        return False


def _infer_date_grain(
    date_col: ColumnProfile,
) -> Literal["day", "week", "month", "quarter", "year"]:
    """Select an appropriate aggregation grain from the column's observed date span."""
    if not date_col.date_min or not date_col.date_max:
        return "month"
    try:
        start = datetime.fromisoformat(date_col.date_min)
        end = datetime.fromisoformat(date_col.date_max)
        span_days = max(0, (end - start).days)
    except ValueError:
        return "month"

    if span_days <= 45:
        return "day"
    if span_days <= 180:
        return "week"
    if span_days <= 730:
        return "month"
    if span_days <= 1825:
        return "quarter"
    return "year"


def _add_candidate(
    candidates: list[ChartRecommendation],
    seen_keys: set[tuple[str, str | None, tuple[str, ...], str | None]],
    *,
    visual: VisualSpec,
    score: int,
    category: str,
    reason: str,
) -> None:
    """Append a deduplicated recommendation with clamped 0-100 score."""
    dedup_key = (
        visual.chart_type,
        visual.x_column,
        tuple(visual.y_columns),
        visual.color_column,
        visual.aggregation or "",
    )
    if dedup_key in seen_keys:
        return
    seen_keys.add(dedup_key)
    bounded_score = max(0, min(100, int(score)))
    candidates.append(
        ChartRecommendation(
            recommendation_id=f"rec_{len(candidates) + 1:03d}_{visual.chart_type}",
            visual=visual,
            score=bounded_score,
            category=category,
            reason=reason,
        )
    )


def recommend_charts(
    profile: DatasetProfile,
    *,
    query_id: str = "main",
    default_selected_count: int = 12,
    max_recommendations: int | None = None,
) -> list[ChartRecommendation]:
    """Deterministically generate and rank every sensible chart for `DatasetProfile`."""
    if profile.row_count == 0 or not profile.columns:
        return []

    non_constant = [
        c
        for c in profile.columns
        if (c.unique_count is None or c.unique_count > 1 or profile.row_count <= 1)
    ]
    dates = [c for c in non_constant if c.semantic_type == "date"]
    raw_measures = [c for c in non_constant if c.semantic_type == "measure"]
    business_measures = [c for c in raw_measures if not is_index_or_code_column(c.name)]
    measures = business_measures if business_measures else raw_measures
    geos = [c for c in non_constant if c.semantic_type == "geo"]
    categories = [c for c in non_constant if c.semantic_type == "category"]

    low_cats = [c for c in categories if 2 <= (c.unique_count or 0) <= 15]
    high_cats = [c for c in categories if (c.unique_count or 0) > 15]

    candidates: list[ChartRecommendation] = []
    seen: set[tuple[str, str | None, tuple[str, ...], str | None]] = set()

    # 1. KPI Cards, Multi-Row Card & Gauge (data-analyst aggregation & clean business names)
    for idx, m in enumerate(measures[:3]):
        kpi_agg, kpi_prefix = infer_analyst_aggregation(m.name)
        clean_m = format_business_title(m.name)
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_card_{m.name}",
                title=f"{kpi_prefix} {clean_m}",
                chart_type="card",
                query_id=query_id,
                y_columns=[m.name],
                aggregation=kpi_agg,
                size="sm",
                layout_width="third",
            ),
            score=96 - idx * 4,
            category="kpi",
            reason=f"Analyst {kpi_agg.upper()} KPI for '{clean_m}'.",
        )

    if len(measures) == 1:
        sole_m = measures[0]
        clean_sm = format_business_title(sole_m.name)
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_card_max_{sole_m.name}",
                title=f"Peak {clean_sm}",
                chart_type="card",
                query_id=query_id,
                y_columns=[sole_m.name],
                aggregation="max",
                size="sm",
                layout_width="third",
            ),
            score=88,
            category="kpi",
            reason=f"Maximum observed '{clean_sm}' KPI.",
        )
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_card_min_{sole_m.name}",
                title=f"Lowest {clean_sm}",
                chart_type="card",
                query_id=query_id,
                y_columns=[sole_m.name],
                aggregation="min",
                size="sm",
                layout_width="third",
            ),
            score=86,
            category="kpi",
            reason=f"Minimum observed '{clean_sm}' KPI.",
        )

    if len(measures) < 3:
        count_dim = (
            high_cats[0]
            if high_cats
            else (low_cats[0] if low_cats else (dates[0] if dates else None))
        )
        if count_dim is not None:
            clean_d = format_business_title(count_dim.name)
            if (count_dim.unique_count or 0) > 1:
                _add_candidate(
                    candidates,
                    seen,
                    visual=VisualSpec(
                        visual_id=f"rec_card_uniq_{count_dim.name}",
                        title=f"Unique {clean_d} Count",
                        chart_type="card",
                        query_id=query_id,
                        y_columns=[count_dim.name],
                        aggregation="count_distinct",
                        size="sm",
                        layout_width="third",
                    ),
                    score=87,
                    category="kpi",
                    reason=f"Distinct '{clean_d}' count KPI.",
                )
            _add_candidate(
                candidates,
                seen,
                visual=VisualSpec(
                    visual_id=f"rec_card_count_{count_dim.name}",
                    title=f"Total {clean_d} Records",
                    chart_type="card",
                    query_id=query_id,
                    y_columns=[count_dim.name],
                    aggregation="count",
                    size="sm",
                    layout_width="third",
                ),
                score=83,
                category="kpi",
                reason=f"Record volume KPI across '{clean_d}'.",
            )

    scorecard_cats = high_cats if high_cats else low_cats
    if measures and scorecard_cats:
        sc_cat = scorecard_cats[0]
        sc_agg, _ = infer_analyst_aggregation(measures[0].name)
        clean_sc_cat = format_business_title(sc_cat.name)
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_scorecard_{sc_cat.name}_{measures[0].name}",
                title=f"{clean_sc_cat} Performance Summary",
                chart_type="multi_row_card",
                query_id=query_id,
                x_column=sc_cat.name,
                y_columns=[m.name for m in measures[:2]],
                aggregation=sc_agg,
                sort="desc",
                top_n=7,
                size="md",
                layout_width="third",
            ),
            score=89,
            category="breakdown",
            reason=f"Executive aggregated performance summary grouped by '{clean_sc_cat}'.",
        )

    if len(measures) >= 2:
        primary_agg, _ = infer_analyst_aggregation(measures[0].name)
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id="rec_multi_row_card",
                title="Key Metrics Snapshot",
                chart_type="multi_row_card",
                query_id=query_id,
                y_columns=[m.name for m in measures[:5]],
                aggregation=primary_agg,
                size="sm",
                layout_width="half",
            ),
            score=82,
            category="kpi",
            reason="Compact multi-metric executive summary.",
        )

    if measures:
        g_agg, g_prefix = infer_analyst_aggregation(measures[0].name)
        clean_g = format_business_title(measures[0].name)
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_gauge_{measures[0].name}",
                title=f"{g_prefix} {clean_g} Gauge",
                chart_type="gauge",
                query_id=query_id,
                y_columns=[measures[0].name],
                aggregation=g_agg,
                size="sm",
                layout_width="third",
            ),
            score=77,
            category="kpi",
            reason=f"Target-tracking gauge for '{clean_g}'.",
        )

    # 2. Measure + Date -> Line, Area, Column, Combo, Calendar Heatmap
    if dates and measures:
        d_col = dates[0]
        grain = _infer_date_grain(d_col)
        grain_label = grain.title()

        for idx, m in enumerate(measures[:2]):
            _add_candidate(
                candidates,
                seen,
                visual=VisualSpec(
                    visual_id=f"rec_line_{d_col.name}_{m.name}",
                    title=f"{m.name.replace('_', ' ').title()} Trend ({grain_label})",
                    chart_type="line",
                    query_id=query_id,
                    x_column=d_col.name,
                    y_columns=[m.name],
                    aggregation="sum",
                    sort="asc",
                    date_grain=grain,
                    size="full",
                    layout_width="full",
                ),
                score=95 - idx * 8,
                category="trend",
                reason=f"Time-series trend over '{d_col.name}' using {grain} grain.",
            )

        primary_m = measures[0]
        p_agg, p_prefix = infer_analyst_aggregation(primary_m.name)
        clean_pm = format_business_title(primary_m.name)
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_area_{d_col.name}_{primary_m.name}",
                title=f"{p_prefix} {clean_pm} Trend ({grain_label})",
                chart_type="area",
                query_id=query_id,
                x_column=d_col.name,
                y_columns=[primary_m.name],
                aggregation=p_agg,
                sort="asc",
                date_grain=grain,
                size="lg",
                layout_width="full",
            ),
            score=92,
            category="trend",
            reason=f"Filled executive trend view of '{clean_pm}' over '{d_col.name}'.",
        )
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_col_trend_{d_col.name}_{primary_m.name}",
                title=f"{clean_pm} by {grain_label}",
                chart_type="bar",
                query_id=query_id,
                x_column=d_col.name,
                y_columns=[primary_m.name],
                aggregation=p_agg,
                sort="asc",
                date_grain=grain,
                size="md",
                layout_width="half",
            ),
            score=85,
            category="trend",
            reason=f"Period-by-period column comparison over '{d_col.name}'.",
        )
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_cal_heat_{d_col.name}_{primary_m.name}",
                title=f"{primary_m.name.replace('_', ' ').title()} Calendar Heatmap",
                chart_type="calendar_heatmap",
                query_id=query_id,
                x_column=d_col.name,
                y_columns=[primary_m.name],
                aggregation="sum",
                size="lg",
                layout_width="full",
            ),
            score=75,
            category="trend",
            reason=f"Day-of-week seasonality heatmap on '{d_col.name}'.",
        )

        if len(measures) >= 2:
            _add_candidate(
                candidates,
                seen,
                visual=VisualSpec(
                    visual_id=f"rec_combo_{d_col.name}",
                    title=f"{measures[0].name.title()} & {measures[1].name.title()} Combo",
                    chart_type="combo",
                    query_id=query_id,
                    x_column=d_col.name,
                    y_columns=[measures[0].name, measures[1].name],
                    aggregation="sum",
                    sort="asc",
                    date_grain=grain,
                    size="lg",
                    layout_width="full",
                ),
                score=81,
                category="trend",
                reason="Dual-axis bar + line combo comparing two metrics over time.",
            )

    # 3. Measure + Category (<= 15 values) -> Bar, Donut, Pie, Treemap, Waterfall, Funnel
    if measures and low_cats:
        for c_idx, cat in enumerate(low_cats[:3]):
            m = measures[0]
            uniq = cat.unique_count or 0
            other_cat = next((c.name for c in low_cats if c.name != cat.name), None)
            drill = [cat.name, other_cat] if other_cat else []

            b_agg, b_prefix = infer_analyst_aggregation(m.name)
            clean_m = format_business_title(m.name)
            clean_c = format_business_title(cat.name)
            use_top7 = uniq >= 5
            _add_candidate(
                candidates,
                seen,
                visual=VisualSpec(
                    visual_id=f"rec_bar_{cat.name}_{m.name}",
                    title=(
                        f"Top 7 {clean_c} by {clean_m}"
                        if use_top7
                        else f"{b_prefix} {clean_m} by {clean_c}"
                    ),
                    chart_type="bar",
                    query_id=query_id,
                    x_column=cat.name,
                    y_columns=[m.name],
                    aggregation=b_agg,
                    sort="desc",
                    top_n=7 if use_top7 else None,
                    size="md",
                    layout_width="half",
                    interactions=VisualInteractions(cross_filter=True, drill_path=drill),
                ),
                score=91 - c_idx * 5,
                category="breakdown",
                reason=f"Category breakdown of '{clean_m}' across {uniq} '{clean_c}' values.",
            )

            if _is_non_negative(m):
                if uniq <= 12:
                    _add_candidate(
                        candidates,
                        seen,
                        visual=VisualSpec(
                            visual_id=f"rec_donut_{cat.name}_{m.name}",
                            title=f"{m.name.title()} Share by {cat.name.title()} (Donut)",
                            chart_type="donut",
                            query_id=query_id,
                            x_column=cat.name,
                            y_columns=[m.name],
                            aggregation="sum",
                            sort="desc",
                            size="md",
                            layout_width="half",
                            interactions=VisualInteractions(cross_filter=True),
                        ),
                        score=85 - c_idx * 4,
                        category="breakdown",
                        reason=f"Part-to-whole donut chart ({uniq} <= 12 categories).",
                    )
                if uniq <= 8:
                    _add_candidate(
                        candidates,
                        seen,
                        visual=VisualSpec(
                            visual_id=f"rec_pie_{cat.name}_{m.name}",
                            title=f"{m.name.title()} Share by {cat.name.title()} (Pie)",
                            chart_type="pie",
                            query_id=query_id,
                            x_column=cat.name,
                            y_columns=[m.name],
                            aggregation="sum",
                            sort="desc",
                            size="md",
                            layout_width="half",
                        ),
                        score=78 - c_idx * 3,
                        category="breakdown",
                        reason=(
                            f"Compact pie chart for low-cardinality '{cat.name}' ({uniq} slices)."
                        ),
                    )

                _add_candidate(
                    candidates,
                    seen,
                    visual=VisualSpec(
                        visual_id=f"rec_treemap_{cat.name}_{m.name}",
                        title=f"{m.name.title()} Treemap by {cat.name.title()}",
                        chart_type="treemap",
                        query_id=query_id,
                        x_column=cat.name,
                        y_columns=[m.name],
                        aggregation="sum",
                        size="md",
                        layout_width="half",
                    ),
                    score=82 - c_idx * 4,
                    category="hierarchy",
                    reason=f"Proportional treemap across '{cat.name}'.",
                )

                if uniq <= 10 and c_idx == 0:
                    _add_candidate(
                        candidates,
                        seen,
                        visual=VisualSpec(
                            visual_id=f"rec_funnel_{cat.name}_{m.name}",
                            title=f"{m.name.title()} Funnel by {cat.name.title()}",
                            chart_type="funnel",
                            query_id=query_id,
                            x_column=cat.name,
                            y_columns=[m.name],
                            aggregation="sum",
                            sort="desc",
                            size="md",
                            layout_width="half",
                        ),
                        score=74,
                        category="breakdown",
                        reason=f"Ranked funnel view across '{cat.name}'.",
                    )

            if uniq <= 12 and c_idx == 0:
                _add_candidate(
                    candidates,
                    seen,
                    visual=VisualSpec(
                        visual_id=f"rec_waterfall_{cat.name}_{m.name}",
                        title=f"{m.name.title()} Contribution Waterfall",
                        chart_type="waterfall",
                        query_id=query_id,
                        x_column=cat.name,
                        y_columns=[m.name],
                        aggregation="sum",
                        sort="desc",
                        size="md",
                        layout_width="half",
                    ),
                    score=76,
                    category="breakdown",
                    reason=f"Contribution bridge showing '{cat.name}' impact on total '{m.name}'.",
                )

    # 4. Measure + High-Cardinality Category (> 15 values) -> Top-N + "Other", Pareto
    if measures and high_cats:
        m = measures[0]
        h_agg, _ = infer_analyst_aggregation(m.name)
        clean_hm = format_business_title(m.name)
        for idx, cat in enumerate(high_cats[:2]):
            clean_hc = format_business_title(cat.name)
            _add_candidate(
                candidates,
                seen,
                visual=VisualSpec(
                    visual_id=f"rec_topn_{cat.name}_{m.name}",
                    title=f"Top 10 {clean_hc} + Other by {clean_hm}",
                    chart_type="bar",
                    query_id=query_id,
                    x_column=cat.name,
                    y_columns=[m.name],
                    aggregation=h_agg,
                    sort="desc",
                    top_n=10,
                    group_other=True,
                    size="md",
                    layout_width="half",
                    interactions=VisualInteractions(cross_filter=True),
                ),
                score=91 - idx * 4,
                category="breakdown",
                reason=(
                    f"Top-10 + 'Other' ranked horizontal bar chart for high-cardinality "
                    f"'{cat.name}' ({cat.unique_count} values)."
                ),
            )
            if _is_non_negative(m):
                _add_candidate(
                    candidates,
                    seen,
                    visual=VisualSpec(
                        visual_id=f"rec_pareto_{cat.name}_{m.name}",
                        title=f"Pareto (80/20) {cat.name.title()} by {m.name.title()}",
                        chart_type="pareto",
                        query_id=query_id,
                        x_column=cat.name,
                        y_columns=[m.name],
                        aggregation="sum",
                        sort="desc",
                        top_n=12,
                        size="lg",
                        layout_width="full",
                    ),
                    score=84 - idx * 3,
                    category="breakdown",
                    reason=f"Pareto concentration chart for top '{cat.name}' contributors.",
                )

    # 5. Date + Category + Measure -> Stacked Area, Stacked Column, Heatmap
    if dates and low_cats and measures:
        d_col = dates[0]
        cat = next((c for c in low_cats if (c.unique_count or 0) <= 10), low_cats[0])
        m = measures[0]
        grain = _infer_date_grain(d_col)
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_stacked_area_{d_col.name}_{cat.name}",
                title=f"{m.name.title()} Stacked Area by {cat.name.title()}",
                chart_type="stacked_area",
                query_id=query_id,
                x_column=d_col.name,
                y_columns=[m.name],
                color_column=cat.name,
                aggregation="sum",
                sort="asc",
                date_grain=grain,
                size="lg",
                layout_width="full",
            ),
            score=83,
            category="trend",
            reason=f"Time trend of '{m.name}' segmented by '{cat.name}'.",
        )
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_stacked_col_date_{d_col.name}_{cat.name}",
                title=f"{m.name.title()} Stacked Column over {d_col.name.title()}",
                chart_type="stacked_bar",
                query_id=query_id,
                x_column=d_col.name,
                y_columns=[m.name],
                color_column=cat.name,
                aggregation="sum",
                sort="asc",
                date_grain=grain,
                size="md",
                layout_width="half",
            ),
            score=84,
            category="trend",
            reason=f"Periodic stacked column breakdown by '{cat.name}'.",
        )

    # 6. Two Categories + Measure -> Stacked Bar, 100% Stacked, Heatmap, Matrix, Sunburst, Sankey
    if len(low_cats) >= 2 and measures:
        c1, c2 = low_cats[0], low_cats[1]
        m = measures[0]
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_stacked_{c1.name}_{c2.name}",
                title=f"{m.name.title()} by {c1.name.title()} & {c2.name.title()}",
                chart_type="stacked_bar",
                query_id=query_id,
                x_column=c1.name,
                y_columns=[m.name],
                color_column=c2.name,
                aggregation="sum",
                sort="desc",
                size="md",
                layout_width="half",
            ),
            score=85,
            category="breakdown",
            reason=f"Two-dimensional stacked breakdown across '{c1.name}' and '{c2.name}'.",
        )
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_stacked100_{c1.name}_{c2.name}",
                title=f"100% Mix: {c1.name.title()} by {c2.name.title()}",
                chart_type="stacked_bar_100",
                query_id=query_id,
                x_column=c1.name,
                y_columns=[m.name],
                color_column=c2.name,
                aggregation="sum",
                size="md",
                layout_width="half",
            ),
            score=79,
            category="breakdown",
            reason=f"Normalized composition mix across '{c1.name}' and '{c2.name}'.",
        )
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_heatmap_{c1.name}_{c2.name}",
                title=f"{c1.name.title()} x {c2.name.title()} Heatmap",
                chart_type="heatmap",
                query_id=query_id,
                x_column=c1.name,
                y_columns=[m.name],
                color_column=c2.name,
                aggregation="sum",
                size="md",
                layout_width="half",
            ),
            score=80,
            category="relationship",
            reason=f"Cross-tabulation intensity heatmap for '{c1.name}' x '{c2.name}'.",
        )
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_matrix_{c1.name}_{c2.name}",
                title=f"{c1.name.title()} x {c2.name.title()} Pivot Matrix",
                chart_type="matrix",
                query_id=query_id,
                x_column=c1.name,
                y_columns=[m.name],
                color_column=c2.name,
                aggregation="sum",
                size="lg",
                layout_width="full",
            ),
            score=78,
            category="table",
            reason=f"Pivot matrix summarizing '{m.name}' across '{c1.name}' and '{c2.name}'.",
        )
        if _is_non_negative(m):
            _add_candidate(
                candidates,
                seen,
                visual=VisualSpec(
                    visual_id=f"rec_sunburst_{c1.name}_{c2.name}",
                    title=f"{c1.name.title()} -> {c2.name.title()} Sunburst",
                    chart_type="sunburst",
                    query_id=query_id,
                    x_column=c1.name,
                    y_columns=[m.name],
                    color_column=c2.name,
                    aggregation="sum",
                    size="md",
                    layout_width="half",
                ),
                score=76,
                category="hierarchy",
                reason=f"Multi-level hierarchy sunburst from '{c1.name}' to '{c2.name}'.",
            )
            u1, u2 = c1.unique_count or 0, c2.unique_count or 0
            if 2 <= u1 <= 10 and 2 <= u2 <= 10 and (u1 + u2) <= 18:
                _add_candidate(
                    candidates,
                    seen,
                    visual=VisualSpec(
                        visual_id=f"rec_sankey_{c1.name}_{c2.name}",
                        title=f"{c1.name.title()} -> {c2.name.title()} Flow (Sankey)",
                        chart_type="sankey",
                        query_id=query_id,
                        x_column=c1.name,
                        y_columns=[m.name],
                        color_column=c2.name,
                        aggregation="sum",
                        size="lg",
                        layout_width="full",
                    ),
                    score=73,
                    category="flow",
                    reason=f"Flow distribution between '{c1.name}' and '{c2.name}'.",
                )

    # 7. 2 Measures -> Scatter; 3+ Measures -> Bubble; Multiple -> Correlation Heatmap
    if len(measures) >= 2:
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_scatter_{measures[0].name}_{measures[1].name}",
                title=f"{measures[0].name.title()} vs {measures[1].name.title()}",
                chart_type="scatter",
                query_id=query_id,
                x_column=measures[0].name,
                y_columns=[measures[1].name],
                color_column=low_cats[0].name if low_cats else None,
                size="md",
                layout_width="half",
            ),
            score=83,
            category="relationship",
            reason=f"Correlation scatter between '{measures[0].name}' and '{measures[1].name}'.",
        )
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id="rec_corr_heatmap",
                title="Numeric Correlation Matrix",
                chart_type="correlation_heatmap",
                query_id=query_id,
                y_columns=[m.name for m in measures[:8]],
                size="md",
                layout_width="half",
            ),
            score=86 if len(measures) >= 3 else 77,
            category="relationship",
            reason="Pairwise Pearson correlation across numeric measures.",
        )

    if len(measures) >= 3:
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_bubble_{measures[0].name}_{measures[1].name}_{measures[2].name}",
                title=(
                    f"{measures[0].name.title()} vs {measures[1].name.title()} "
                    f"(Size: {measures[2].name.title()})"
                ),
                chart_type="bubble",
                query_id=query_id,
                x_column=measures[0].name,
                y_columns=[measures[1].name, measures[2].name],
                color_column=low_cats[0].name if low_cats else None,
                size="md",
                layout_width="half",
            ),
            score=81,
            category="relationship",
            reason="Three-measure bubble plot encoding magnitude via bubble area.",
        )

    # 8. Measure Distributions -> Histogram, Box Plot, Violin
    for idx, m in enumerate(measures[:2]):
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_hist_{m.name}",
                title=f"{m.name.replace('_', ' ').title()} Distribution",
                chart_type="histogram",
                query_id=query_id,
                x_column=m.name,
                y_columns=[m.name],
                size="md",
                layout_width="half",
            ),
            score=80 - idx * 6,
            category="distribution",
            reason=f"Frequency distribution of numeric measure '{m.name}'.",
        )
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_box_{m.name}",
                title=f"{m.name.replace('_', ' ').title()} Box Plot"
                + (f" by {low_cats[0].name.title()}" if low_cats else ""),
                chart_type="box",
                query_id=query_id,
                x_column=low_cats[0].name if low_cats else None,
                y_columns=[m.name],
                size="md",
                layout_width="half",
            ),
            score=78 - idx * 5,
            category="distribution",
            reason=f"Quartile & outlier spread for '{m.name}'.",
        )
    if measures and profile.row_count >= 15:
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_violin_{measures[0].name}",
                title=f"{measures[0].name.replace('_', ' ').title()} Violin Plot",
                chart_type="violin",
                query_id=query_id,
                x_column=low_cats[0].name if low_cats else None,
                y_columns=[measures[0].name],
                size="md",
                layout_width="half",
            ),
            score=72,
            category="distribution",
            reason=f"Density & distribution shape for '{measures[0].name}'.",
        )

    # 9. Geo Map (only when lat/lon or geo columns exist)
    if geos and measures:
        lat_col = next((g for g in geos if g.name.lower() in {"lat", "latitude"}), None)
        lon_col = next((g for g in geos if g.name.lower() in {"lon", "lng", "longitude"}), None)
        if lat_col and lon_col:
            _add_candidate(
                candidates,
                seen,
                visual=VisualSpec(
                    visual_id=f"rec_map_{lat_col.name}_{lon_col.name}",
                    title=f"Geographic Distribution of {measures[0].name.title()}",
                    chart_type="map",
                    query_id=query_id,
                    x_column=lat_col.name,
                    y_columns=[measures[0].name],
                    color_column=lon_col.name,
                    size="lg",
                    layout_width="full",
                ),
                score=89,
                category="geo",
                reason=f"Coordinate map using '{lat_col.name}' and '{lon_col.name}'.",
            )
        else:
            geo_col = geos[0]
            _add_candidate(
                candidates,
                seen,
                visual=VisualSpec(
                    visual_id=f"rec_map_{geo_col.name}",
                    title=f"{measures[0].name.title()} by {geo_col.name.title()} Map",
                    chart_type="map",
                    query_id=query_id,
                    x_column=geo_col.name,
                    y_columns=[measures[0].name],
                    aggregation="sum",
                    size="lg",
                    layout_width="full",
                ),
                score=89,
                category="geo",
                reason=f"Geographic map over '{geo_col.name}'.",
            )

    # 10. Radar (only when >= 3 measures and a low-card category with 2..6 slices)
    if len(measures) >= 3 and any(2 <= (c.unique_count or 0) <= 6 for c in low_cats):
        radar_cat = next(c for c in low_cats if 2 <= (c.unique_count or 0) <= 6)
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id=f"rec_radar_{radar_cat.name}",
                title=f"Multi-Metric Profile by {radar_cat.name.title()}",
                chart_type="radar",
                query_id=query_id,
                x_column=radar_cat.name,
                y_columns=[m.name for m in measures[:5]],
                size="md",
                layout_width="half",
            ),
            score=71,
            category="relationship",
            reason=f"Multi-dimensional radar profile across '{radar_cat.name}'.",
        )

    # 11. Optional Raw Data Table (low priority so it is never auto-added over analyst visuals)
    table_cols = [c.name for c in profile.columns if not is_index_or_code_column(c.name)][:8]
    if not table_cols:
        table_cols = [c.name for c in profile.columns[:8]]
    if table_cols:
        _add_candidate(
            candidates,
            seen,
            visual=VisualSpec(
                visual_id="rec_detail_table",
                title=f"{format_business_title(profile.dataset_name)} Data Snapshot",
                chart_type="table",
                query_id=query_id,
                y_columns=table_cols,
                top_n=25,
                size="full",
                layout_width="full",
            ),
            score=42,
            category="table",
            reason="Optional snapshot table (disabled by default in executive A4 dashboards).",
        )

    # Sort descending by score (deterministic tie-break) and mark top 12 selected
    ranked = sorted(
        candidates,
        key=lambda rec: (-rec.score, rec.visual.chart_type, rec.visual.title),
    )
    if max_recommendations is not None:
        ranked = ranked[:max_recommendations]

    final_list = [
        rec.model_copy(update={"selected_by_default": idx < default_selected_count})
        for idx, rec in enumerate(ranked)
    ]
    logger.info(
        f"Recommended {len(final_list)} charts for '{profile.dataset_name}' "
        f"(default_selected={min(default_selected_count, len(final_list))})"
    )
    return final_list


def build_dashboard_from_recommendations(
    selected_visuals: Sequence[VisualSpec],
    profile: DatasetProfile,
    *,
    title: str | None = None,
    theme_id: str = "clean_light",
    template_id: str = "executive_overview",
) -> DashboardSpec:
    """Assemble a positioned, validated `DashboardSpec` from chosen gallery visuals."""
    positioned = assign_grid_positions(selected_visuals)
    date_cols = [c.name for c in profile.columns if c.semantic_type == "date"]
    cat_cols = [
        c.name
        for c in profile.columns
        if c.semantic_type in {"category", "geo"} and 2 <= (c.unique_count or 0) <= 30
    ]

    global_filters = [
        GlobalFilterSpec(column=c, filter_type="date_range") for c in date_cols[:1]
    ] + [GlobalFilterSpec(column=c, filter_type="multiselect") for c in cat_cols[:2]]

    page = ReportPage(
        page_id="overview",
        title="Overview",
        visual_ids=[v.visual_id for v in positioned],
        description="Auto-built from Visual Gallery selections.",
    )
    return DashboardSpec(
        report_id=f"dash_{profile.dataset_name[:20]}",
        title=title or f"{profile.dataset_name.replace('_', ' ').title()} Dashboard",
        subtitle="Built from Visual Gallery deterministic recommendations",
        dataset_name=profile.dataset_name,
        theme_id=theme_id,
        template_id=template_id,
        pages=[page],
        global_filters=global_filters,
        visuals=positioned,
    )
