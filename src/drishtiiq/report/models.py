"""Pydantic v2 models and exceptions for `DashboardSpec`-driven reports and visuals."""

from __future__ import annotations

import uuid
from typing import Any, Literal

import pandas as pd
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from drishtiiq.ai.models import KPI

VisualChartType = Literal[
    "card",
    "kpi_card",
    "multi_row_card",
    "gauge",
    "line",
    "bar",
    "stacked_bar",
    "stacked_bar_100",
    "area",
    "stacked_area",
    "combo",
    "pie",
    "donut",
    "treemap",
    "sunburst",
    "funnel",
    "waterfall",
    "pareto",
    "table",
    "matrix",
    "scatter",
    "bubble",
    "heatmap",
    "correlation_heatmap",
    "calendar_heatmap",
    "histogram",
    "box",
    "violin",
    "map",
    "radar",
    "sankey",
]


class ReportValidationError(ValueError):
    """Raised when a DashboardSpec / ReportSpec fails field or chart-suitability validation."""


DashboardValidationError = ReportValidationError


class QueryResultMetadata(BaseModel):
    """Compact metadata describing a query result table without sending full rows to LLM."""

    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(..., min_length=1)
    row_count: int = Field(..., ge=0)
    columns: list[str] = Field(default_factory=list)
    dtypes: dict[str, str] = Field(default_factory=dict)
    cardinality: dict[str, int] = Field(default_factory=dict)


class ReportPage(BaseModel):
    """Logical dashboard page grouping ordered visual IDs."""

    model_config = ConfigDict(extra="forbid")

    page_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    visual_ids: list[str] = Field(default_factory=list)
    description: str | None = Field(default=None)


DashboardPage = ReportPage


class VisualPosition(BaseModel):
    """12-column grid position and size coordinates for a visual."""

    model_config = ConfigDict(extra="forbid")

    row: int = Field(default=0, ge=0, description="Zero-based dashboard grid row.")
    col: int = Field(default=0, ge=0, le=11, description="Zero-based 12-col start offset.")
    width: int = Field(default=6, ge=1, le=12, description="Column span on 12-column grid.")
    height: int = Field(default=4, ge=1, le=24, description="Relative grid height units.")


class VisualInteractions(BaseModel):
    """Interactive behaviors supported by a visual."""

    model_config = ConfigDict(extra="forbid")

    cross_filter: bool = Field(
        default=False, description="Whether selecting values filters sibling visuals."
    )
    drill_path: list[str] = Field(
        default_factory=list,
        description="Ordered column hierarchy for drill-down exploration.",
    )


class GlobalFilterSpec(BaseModel):
    """Declarative global dashboard filter bound to a dataset column."""

    model_config = ConfigDict(extra="forbid")

    column: str = Field(..., min_length=1, description="Target column name.")
    filter_type: Literal["date_range", "multiselect", "select"] = Field(
        default="multiselect", description="UI widget type rendered for this filter."
    )
    label: str | None = Field(default=None, description="Optional display label.")
    default_values: list[Any] = Field(
        default_factory=list, description="Optional pre-selected filter values."
    )


class VisualSpec(BaseModel):
    """Declarative specification for a single dashboard chart, KPI card, or table."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    visual_id: str = Field(
        default_factory=lambda: f"vis_{uuid.uuid4().hex[:6]}",
        validation_alias=AliasChoices("visual_id", "id"),
        min_length=1,
        description="Unique identifier for the visual.",
    )
    title: str = Field(..., min_length=1, description="Display title rendered on the visual.")
    chart_type: VisualChartType = Field(
        ...,
        validation_alias=AliasChoices("chart_type", "type"),
        description="Supported chart, card, or table visualization type.",
    )
    query_id: str = Field(
        default="default",
        min_length=1,
        description="ID of the QuerySpec or dataset backing this visual.",
    )
    x_column: str | None = Field(
        default=None,
        validation_alias=AliasChoices("x_column", "x"),
        description="Column mapped to the X axis (or category/names).",
    )
    y_columns: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("y_columns", "y"),
        description="One or more columns mapped to the Y axis (or metric values).",
    )
    color_column: str | None = Field(
        default=None,
        validation_alias=AliasChoices("color_column", "color", "group_by"),
        description="Optional grouping column for color or series encoding.",
    )
    aggregation: str | None = Field(
        default=None, description="Aggregation applied (e.g., sum, avg, count, count_distinct)."
    )
    sort: Literal["asc", "desc", "none"] = Field(
        default="none", description="Optional sort order applied before rendering."
    )
    top_n: int | None = Field(
        default=None, ge=1, description="Optional cap on top categories/rows rendered."
    )
    group_other: bool = Field(
        default=False,
        description="Bucket categories beyond `top_n` into an 'Other' slice/bar.",
    )
    date_grain: Literal["day", "week", "month", "quarter", "year"] | None = Field(
        default=None,
        description="Optional date aggregation grain applied to date X axes.",
    )
    size: Literal["sm", "md", "lg", "full"] = Field(
        default="md", description="Relative visual size preset."
    )
    position: VisualPosition = Field(
        default_factory=VisualPosition,
        description="Explicit 12-column grid position (row, col, width, height).",
    )
    interactions: VisualInteractions = Field(
        default_factory=VisualInteractions,
        description="Cross-filtering and drill-down interaction configuration.",
    )
    description: str | None = Field(
        default=None, description="Analytical caption or takeaway for this visual."
    )
    layout_width: Literal["full", "half", "third"] = Field(
        default="half", description="Legacy width hint kept in sync with `position.width`."
    )

    @field_validator("y_columns", mode="before")
    @classmethod
    def _coerce_y_columns(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return list(value)

    @property
    def id(self) -> str:
        """Alias for `visual_id`."""
        return self.visual_id

    @property
    def type(self) -> str:
        """Alias for `chart_type`."""
        return self.chart_type

    @property
    def x(self) -> str | None:
        """Alias for `x_column`."""
        return self.x_column

    @property
    def y(self) -> list[str]:
        """Alias for `y_columns`."""
        return self.y_columns

    @property
    def color(self) -> str | None:
        """Alias for `color_column`."""
        return self.color_column

    @property
    def group_by(self) -> str | None:
        """Alias for `color_column`."""
        return self.color_column


class DashboardSpec(BaseModel):
    """Single authoritative Pydantic v2 specification driving the entire dashboard."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    report_id: str = Field(
        default_factory=lambda: f"dash_{uuid.uuid4().hex[:6]}",
        validation_alias=AliasChoices("report_id", "dashboard_id"),
        min_length=1,
        description="Unique identifier for the dashboard.",
    )
    title: str = Field(..., min_length=1, description="Dashboard title.")
    subtitle: str | None = Field(default=None, description="Optional dashboard subtitle.")
    dataset_name: str = Field(
        default="dataset", min_length=1, description="Source dataset identifier."
    )
    summary: str | None = Field(
        default=None, description="Executive narrative summary for the dashboard."
    )
    theme_id: str = Field(
        default="powerbi_classic",
        min_length=1,
        description="Theme identifier controlling styling.",
    )
    template_id: str = Field(
        default="executive_summary",
        min_length=1,
        description="Layout template preset identifier.",
    )
    density: Literal["compact", "comfortable"] = Field(
        default="comfortable",
        description="Dashboard card/chart spacing density.",
    )
    font_family: str | None = Field(
        default=None,
        description="Optional font family override over the active theme.",
    )
    custom_palette: list[str] = Field(
        default_factory=list,
        description="Optional user-customized color palette overriding the theme palette.",
    )
    kpis: list[KPI] = Field(default_factory=list, description="Top-level KPIs featured.")
    pages: list[ReportPage] = Field(
        default_factory=list, description="Ordered multi-page organization of visuals."
    )
    global_filters: list[GlobalFilterSpec] = Field(
        default_factory=list,
        validation_alias=AliasChoices("global_filters", "filters"),
        description="Global dashboard filter definitions.",
    )
    visuals: list[VisualSpec] = Field(
        default_factory=list, description="Ordered list of dashboard visuals."
    )

    @field_validator("global_filters", mode="before")
    @classmethod
    def _coerce_global_filters(cls, value: Any) -> list[GlobalFilterSpec]:
        if value is None:
            return []
        result: list[GlobalFilterSpec] = []
        for item in value:
            if isinstance(item, str):
                result.append(GlobalFilterSpec(column=item))
            elif isinstance(item, GlobalFilterSpec):
                result.append(item)
            elif isinstance(item, dict):
                result.append(GlobalFilterSpec.model_validate(item))
            else:
                result.append(item)
        return result

    @property
    def dashboard_id(self) -> str:
        """Alias for `report_id`."""
        return self.report_id

    @property
    def filters(self) -> list[str]:
        """Return plain column names from `global_filters` for compatibility."""
        return [f.column for f in self.global_filters]


ReportSpec = DashboardSpec


def extract_query_metadata(query_id: str, df: pd.DataFrame) -> QueryResultMetadata:
    """Summarize DataFrame schema, dtypes, and column cardinalities without exposing rows."""
    return QueryResultMetadata(
        query_id=query_id,
        row_count=int(len(df)),
        columns=[str(c) for c in df.columns],
        dtypes={str(c): str(df[c].dtype) for c in df.columns},
        cardinality={str(c): int(df[c].nunique(dropna=True)) for c in df.columns},
    )
