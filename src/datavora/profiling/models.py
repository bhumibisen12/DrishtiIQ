"""Pydantic v2 models for dataset profiling metadata."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ColumnProfile(BaseModel):
    """Profile metadata and deterministic statistics for a single dataset column."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, description="Column name in the source dataset.")
    dtype: str = Field(..., min_length=1, description="Inferred logical or physical data type.")
    semantic_type: Literal["id", "date", "category", "measure", "geo", "text"] = Field(
        default="text", description="Deterministic semantic classification of the column."
    )
    nullable: bool = Field(default=True, description="Whether null values are permitted.")
    null_count: int = Field(default=0, ge=0, description="Observed count of null values.")
    null_pct: float = Field(
        default=0.0, ge=0.0, le=100.0, description="Percentage of rows that are null."
    )
    unique_count: int | None = Field(
        default=None, ge=0, description="Observed count of distinct non-null values."
    )
    min_value: Any = Field(default=None, description="Minimum observed non-null value.")
    max_value: Any = Field(default=None, description="Maximum observed non-null value.")
    mean: float | None = Field(default=None, description="Arithmetic mean for measure columns.")
    std: float | None = Field(
        default=None, description="Sample standard deviation for measure columns."
    )
    date_min: str | None = Field(
        default=None, description="Earliest ISO-8601 timestamp for date columns."
    )
    date_max: str | None = Field(
        default=None, description="Latest ISO-8601 timestamp for date columns."
    )
    outlier_count: int = Field(
        default=0, ge=0, description="Number of IQR outlier candidates in numeric columns."
    )
    outlier_bounds: dict[str, float] | None = Field(
        default=None, description="IQR lower and upper fences when outliers are evaluated."
    )
    quantiles: dict[str, Any] | None = Field(
        default=None, description="Summary quantiles (p25, p50, p75) for numeric/date columns."
    )
    pii_type: str | None = Field(
        default=None,
        description="Detected PII/sensitive class when detected by heuristics or regex.",
    )
    top_values: list[dict[str, Any]] = Field(
        default_factory=list, description="Most frequent non-null values with counts."
    )
    sample_values: list[Any] = Field(
        default_factory=list, description="Representative non-null sample values."
    )
    description: str | None = Field(
        default=None, description="AI-generated or user-supplied semantic meaning."
    )


class DatasetProfile(BaseModel):
    """Structured profile describing an ingested dataset and its business context."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(..., min_length=1, description="Logical dataset identifier.")
    source_type: Literal["csv", "excel", "parquet", "database"] = Field(
        ..., description="Origin type of the ingested dataset."
    )
    row_count: int = Field(..., ge=0, description="Total number of rows profiled.")
    column_count: int = Field(..., ge=0, description="Total number of columns profiled.")
    duplicate_row_count: int = Field(default=0, ge=0, description="Count of exact duplicate rows.")
    duplicate_row_pct: float = Field(
        default=0.0, ge=0.0, le=100.0, description="Percentage of rows that are exact duplicates."
    )
    candidate_primary_keys: list[str] = Field(
        default_factory=list,
        description="Columns with zero nulls and 100% unique values suitable as primary keys.",
    )
    outlier_columns: list[str] = Field(
        default_factory=list, description="Columns containing one or more IQR outlier candidates."
    )
    duplicate_row_count: int = Field(default=0, ge=0, description="Count of exact duplicate rows.")
    duplicate_row_pct: float = Field(
        default=0.0, ge=0.0, le=100.0, description="Percentage of rows that are exact duplicates."
    )
    candidate_primary_keys: list[str] = Field(
        default_factory=list,
        description="Columns with zero nulls and 100% unique values suitable as primary keys.",
    )
    outlier_columns: list[str] = Field(
        default_factory=list, description="Columns containing one or more IQR outlier candidates."
    )
    columns: list[ColumnProfile] = Field(
        default_factory=list, description="Per-column profile definitions."
    )
    business_context: str | None = Field(
        default=None, description="AI-inferred business summary of the dataset."
    )
    detected_domain: str | None = Field(
        default=None, description="Inferred business domain (e.g., retail, finance, SaaS)."
    )
