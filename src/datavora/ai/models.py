"""Pydantic v2 models for AI-planned KPIs and dataset understanding."""

from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class KPI(BaseModel):
    """Key Performance Indicator planned from dataset context and user goals."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, description="Machine-readable KPI identifier.")
    label: str = Field(..., min_length=1, description="Human-readable display title.")
    description: str = Field(..., min_length=1, description="Business definition of the KPI.")
    formula: str = Field(..., min_length=1, description="Logical expression or SQL formula.")
    target_column: str | None = Field(
        default=None, description="Primary column aggregated by this KPI."
    )
    aggregation: Literal[
        "sum", "avg", "count", "count_distinct", "min", "max", "ratio", "custom"
    ] = Field(default="sum", description="Aggregation method used to compute the KPI.")
    unit: str | None = Field(default=None, description="Measurement unit (e.g., USD, %, orders).")
    format_hint: str | None = Field(
        default=None, description="Display formatting hint (e.g., '$,.2f', '.1%')."
    )


class ColumnDescription(BaseModel):
    """Semantic meaning inferred for a single dataset column."""

    model_config = ConfigDict(extra="forbid")

    column_name: str = Field(..., min_length=1, description="Exact column name in the dataset.")
    description: str = Field(..., min_length=1, description="Plain-language column meaning.")


class SuggestedKPI(BaseModel):
    """Human-reviewable KPI proposal generated during dataset understanding."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, description="Short KPI name.")
    formula: str = Field(..., min_length=1, description="Calculation formula in plain words.")
    required_columns: list[str] = Field(
        default_factory=list, description="Dataset columns needed to compute the KPI."
    )
    grain: str = Field(
        ..., min_length=1, description="Analytical grain (e.g., overall, daily, per order)."
    )
    description: str | None = Field(
        default=None, description="Optional business rationale for tracking this KPI."
    )
    unit: str | None = Field(default=None, description="Optional unit (e.g., USD, %, orders).")
    approved: bool = Field(
        default=True, description="Whether the user has approved this KPI for downstream steps."
    )


class KPIEdit(BaseModel):
    """User review action to approve, reject, edit, or add a KPI before proceeding."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "reject", "edit", "add"] = Field(
        ..., description="Review action applied to a suggested KPI list."
    )
    target_name: str | None = Field(
        default=None, description="Existing KPI name for approve/reject/edit actions."
    )
    name: str | None = Field(default=None, description="New or updated KPI name.")
    formula: str | None = Field(default=None, description="New or updated plain-word formula.")
    required_columns: list[str] | None = Field(
        default=None, description="New or updated required column list."
    )
    grain: str | None = Field(default=None, description="New or updated analytical grain.")
    description: str | None = Field(default=None, description="Optional updated description.")
    unit: str | None = Field(default=None, description="Optional updated unit.")


class DatasetUnderstanding(BaseModel):
    """Structured AI interpretation of a dataset profile and user prompt."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    business_domain: str = Field(..., min_length=1, description="Inferred business domain.")
    business_summary: str | None = Field(
        default=None, description="Concise summary of what the dataset represents."
    )
    column_descriptions: list[ColumnDescription] = Field(
        default_factory=list, description="Inferred semantic descriptions per column."
    )
    suggested_kpis: list[SuggestedKPI] = Field(
        default_factory=list,
        validation_alias=AliasChoices("suggested_kpis", "suggested_KPIs"),
        description="Suggested KPIs awaiting user approval or edits.",
    )
    recommended_dimensions: list[str] = Field(
        default_factory=list, description="Columns suited for slicing and grouping."
    )
    recommended_date_column: str | None = Field(
        default=None, description="Primary datetime column for time-series analysis."
    )
    data_quality_warnings: list[str] = Field(
        default_factory=list, description="Quality concerns observed in the profile."
    )
    clarifying_questions: list[str] = Field(
        default_factory=list, description="Questions to resolve ambiguity with the user."
    )
