"""Pydantic v2 discriminated-union operations and result models for Dashboard Copilot."""

from __future__ import annotations

from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from drishtiiq.report.filter_engine import FilterState
from drishtiiq.report.models import DashboardSpec, VisualChartType


class AddVisualOp(BaseModel):
    """Add a new visual chart, KPI card, or table to the dashboard."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["add_visual"] = "add_visual"
    visual_id: str | None = None
    title: str | None = None
    chart_type: VisualChartType = "bar"
    x_column: str | None = None
    y_columns: list[str] = Field(default_factory=list)
    color_column: str | None = None
    aggregation: str | None = "sum"
    sort: Literal["asc", "desc", "none"] = "desc"
    top_n: int | None = Field(default=None, ge=1)
    date_grain: Literal["day", "week", "month", "quarter", "year"] | None = None
    size: Literal["sm", "md", "lg", "full"] = "md"
    page_id: str | None = None


class RemoveVisualOp(BaseModel):
    """Remove an existing visual from the dashboard by ID, title, or chart type."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["remove_visual"] = "remove_visual"
    visual_id: str | None = None
    target_hint: str | None = None


class UpdateVisualOp(BaseModel):
    """Update fields (title, axes, grouping, aggregation, sort, top_n, grain) on a visual."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["update_visual"] = "update_visual"
    visual_id: str | None = None
    target_hint: str | None = None
    title: str | None = None
    x_column: str | None = None
    y_columns: list[str] | None = None
    color_column: str | None = None
    aggregation: str | None = None
    sort: Literal["asc", "desc", "none"] | None = None
    top_n: int | None = Field(default=None, ge=1)
    date_grain: Literal["day", "week", "month", "quarter", "year"] | None = None
    description: str | None = None


class ChangeChartTypeOp(BaseModel):
    """Switch the chart type of an existing visual to a compatible visual type."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["change_chart_type"] = "change_chart_type"
    visual_id: str | None = None
    target_hint: str | None = None
    chart_type: VisualChartType


class MoveVisualOp(BaseModel):
    """Move a visual to a target grid row, column offset, or page."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["move_visual"] = "move_visual"
    visual_id: str | None = None
    target_hint: str | None = None
    row: int | None = Field(default=None, ge=0)
    col: int | None = Field(default=None, ge=0, le=11)
    page_id: str | None = None


class ResizeVisualOp(BaseModel):
    """Resize a visual using preset size, relative step (bigger/smaller), or explicit spans."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["resize_visual"] = "resize_visual"
    visual_id: str | None = None
    target_hint: str | None = None
    size: Literal["sm", "md", "lg", "full"] | None = None
    scale_direction: Literal["bigger", "smaller"] | None = None
    width: int | None = Field(default=None, ge=1, le=12)
    height: int | None = Field(default=None, ge=1, le=24)


class SetTitleOp(BaseModel):
    """Update the dashboard title and/or subtitle."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["set_title"] = "set_title"
    title: str = Field(..., min_length=1)
    subtitle: str | None = None


class SetThemeOp(BaseModel):
    """Switch active dashboard theme, layout density, or font family."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["set_theme"] = "set_theme"
    theme_id: str | None = None
    density: Literal["compact", "comfortable"] | None = None
    font_family: str | None = None


class SetTemplateOp(BaseModel):
    """Apply a named dashboard layout template."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["set_template"] = "set_template"
    template_id: str = Field(..., min_length=1)


class AddFilterOp(BaseModel):
    """Add or update an active date, category, numeric, or search filter."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["add_filter"] = "add_filter"
    column: str | None = None
    filter_kind: Literal["date_range", "category", "numeric_range", "search"] = "category"
    values: list[str] = Field(default_factory=list)
    date_start: str | None = None
    date_end: str | None = None
    min_value: float | None = None
    max_value: float | None = None
    search_query: str | None = None


class RemoveFilterOp(BaseModel):
    """Remove an active filter by column name or search filter."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["remove_filter"] = "remove_filter"
    column: str | None = None
    filter_kind: Literal["date_range", "category", "numeric_range", "search", "all"] | None = None


class ClearFiltersOp(BaseModel):
    """Clear all active global, cross, and search filters."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["clear_filters"] = "clear_filters"


class SetTopNOp(BaseModel):
    """Limit a visual (or matching category chart) to top-N items."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["set_top_n"] = "set_top_n"
    visual_id: str | None = None
    target_hint: str | None = None
    top_n: int = Field(..., ge=1, le=500)
    sort: Literal["asc", "desc"] = "desc"


class SetSortOp(BaseModel):
    """Set sort order on a visual."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["set_sort"] = "set_sort"
    visual_id: str | None = None
    target_hint: str | None = None
    sort: Literal["asc", "desc", "none"] = "desc"


class SetAggregationOp(BaseModel):
    """Change aggregation function on a visual."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["set_aggregation"] = "set_aggregation"
    visual_id: str | None = None
    target_hint: str | None = None
    aggregation: Literal["sum", "avg", "mean", "count", "count_distinct", "min", "max", "none"]


class SetDateGrainOp(BaseModel):
    """Change date axis granularity on a visual."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["set_date_grain"] = "set_date_grain"
    visual_id: str | None = None
    target_hint: str | None = None
    date_grain: Literal["day", "week", "month", "quarter", "year"]


class AddPageOp(BaseModel):
    """Create a new logical page in `DashboardSpec.pages`."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["add_page"] = "add_page"
    page_id: str | None = None
    title: str = Field(..., min_length=1)
    description: str | None = None
    visual_ids: list[str] = Field(default_factory=list)


class UndoOp(BaseModel):
    """Undo the last dashboard change."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["undo"] = "undo"


class RedoOp(BaseModel):
    """Redo the next undone dashboard change."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["redo"] = "redo"


class ExplainOp(BaseModel):
    """Answer an analytical data question via the validated SELECT-only SQL engine."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["explain"] = "explain"
    question: str = Field(..., min_length=1)
    metric_column: str | None = None
    group_column: str | None = None
    aggregation: Literal["sum", "avg", "count", "min", "max"] = "sum"


CopilotOperation = Annotated[
    AddVisualOp
    | RemoveVisualOp
    | UpdateVisualOp
    | ChangeChartTypeOp
    | MoveVisualOp
    | ResizeVisualOp
    | SetTitleOp
    | SetThemeOp
    | SetTemplateOp
    | AddFilterOp
    | RemoveFilterOp
    | ClearFiltersOp
    | SetTopNOp
    | SetSortOp
    | SetAggregationOp
    | SetDateGrainOp
    | AddPageOp
    | UndoOp
    | RedoOp
    | ExplainOp,
    Field(discriminator="op"),
]


class CopilotPlan(BaseModel):
    """Structured LLM response containing validated dashboard operations or clarification."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready", "clarify", "invalid"] = "ready"
    operations: list[CopilotOperation] = Field(default_factory=list)
    clarifying_question: str | None = None
    suggested_columns: list[str] = Field(default_factory=list)
    summary: str = Field(default="")


class CopilotExecutionResult(BaseModel):
    """Deterministic result after applying a `CopilotPlan` to the dashboard state."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    applied: bool = False
    summary: str
    clarifying_question: str | None = None
    suggested_columns: list[str] = Field(default_factory=list)
    new_spec: DashboardSpec | None = None
    new_filter_state: FilterState | None = None
    undo_requested: bool = False
    redo_requested: bool = False
    explanation_text: str | None = None
    executed_sql: str | None = None
    result_df: pd.DataFrame | None = None
    errors: list[str] = Field(default_factory=list)
    operations_executed: list[dict[str, Any]] = Field(default_factory=list)


class CopilotChatTurn(BaseModel):
    """Single chat message stored in `st.session_state['copilot_history']`."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    role: Literal["user", "assistant"]
    message: str
    summary: str | None = None
    applied: bool = False
    can_undo: bool = False
    clarifying_question: str | None = None
    executed_sql: str | None = None
    result_df: pd.DataFrame | None = None
