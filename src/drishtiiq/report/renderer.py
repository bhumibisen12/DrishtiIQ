"""Deterministic renderer converting validated `DashboardSpec` visuals to Plotly figures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from drishtiiq.logging_setup import get_logger
from drishtiiq.report.models import DashboardSpec, ReportValidationError, VisualSpec
from drishtiiq.report.themes import get_dashboard_theme
from drishtiiq.report.validator import enforce_layout_order

logger = get_logger(__name__)


@dataclass(frozen=True)
class RenderedVisual:
    """Pair of a validated `VisualSpec` and its rendered Plotly `Figure`."""

    spec: VisualSpec
    figure: go.Figure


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
                other_row[y_col] = float(pd.to_numeric(rest[y_col], errors="coerce").sum())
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


def _render_multi_row_card(visual: VisualSpec, df: pd.DataFrame, header_color: str) -> go.Figure:
    """Render a compact multi-KPI summary card table."""
    agg = _resolve_agg_func(visual.aggregation)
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
                    "align": "left",
                    "fill_color": header_color,
                    "font": {"color": "white"},
                },
                cells={"values": [metrics, values], "align": "left"},
            )
        ]
    )
    fig.update_layout(title=visual.title, margin={"l": 8, "r": 8, "t": 40, "b": 8})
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
        if trace_type in {"bar", "scatter"} and getattr(trace, "x", None) is not None:
            xs = [str(v) for v in trace.x]
            opacities = [1.0 if x in selected else 0.3 for x in xs]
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
    if ctype == "table":
        cols = visual.y_columns if visual.y_columns else list(df.columns)
        valid_cols = [c for c in cols if c in df.columns]
        subset = df[valid_cols] if valid_cols else df
        return subset.head(visual.top_n) if visual.top_n else subset
    return df.head(visual.top_n) if visual.top_n else df


def render_visual(
    visual: VisualSpec,
    df: pd.DataFrame,
    *,
    theme_id: str = "powerbi_classic",
    font_family: str | None = None,
    custom_palette: Sequence[str] | None = None,
    density: str = "comfortable",
    highlight_values: Sequence[str] | None = None,
) -> go.Figure:
    """Convert a single validated `VisualSpec` and DataFrame into a themed Plotly `Figure`."""
    theme = get_dashboard_theme(theme_id)
    effective_palette = list(custom_palette) if custom_palette else list(theme.color_palette)
    effective_font = font_family or theme.font_family
    ctype = visual.chart_type
    row_px = 72 if density == "compact" else 90
    pixel_height = max(210, min(680, visual.position.height * row_px))

    if ctype in {"card", "kpi_card"}:
        fig = _render_card(visual, df)
    elif ctype == "multi_row_card":
        fig = _render_multi_row_card(visual, df, header_color=theme.accent_color)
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
        elif ctype == "combo":
            fig = _render_combo(visual, agg_df, effective_palette)
        elif ctype == "bar":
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
                hole=0.45,
                title=visual.title,
                color_discrete_sequence=effective_palette,
                template=theme.plotly_template,
            )
        elif ctype == "treemap":
            path = [visual.x_column]
            if visual.color_column and visual.color_column != visual.x_column:
                path.append(visual.color_column)
            fig = px.treemap(
                agg_df,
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
            fig = px.sunburst(
                agg_df,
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

    if ctype not in {"card", "kpi_card", "gauge"}:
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
            legend={"itemclick": "toggle", "itemdoubleclick": "toggleothers"},
        )
        if theme.gridline_style:
            show_g = bool(theme.gridline_style.get("showgrid", True))
            g_col = str(theme.gridline_style.get("gridcolor", "#E5E7EB"))
            fig.update_xaxes(showgrid=show_g, gridcolor=g_col)
            fig.update_yaxes(showgrid=show_g, gridcolor=g_col)
        _apply_cross_highlight(fig, highlight_values)
    return fig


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
