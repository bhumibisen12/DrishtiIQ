"""Pydantic v2 models and exceptions for deterministic ETL transformation plans."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ALLOWED_TRANSFORM_OPERATIONS: tuple[str, ...] = (
    "drop_duplicates",
    "fill_nulls",
    "cast_type",
    "parse_date",
    "rename_column",
    "trim_text",
    "standardize_category",
    "filter_rows",
    "derive_column",
    "aggregate",
)

TransformOperation = Literal[
    "drop_duplicates",
    "fill_nulls",
    "cast_type",
    "parse_date",
    "rename_column",
    "trim_text",
    "standardize_category",
    "filter_rows",
    "derive_column",
    "aggregate",
]


class ETLError(ValueError):
    """Raised when an ETL step or pipeline operation fails."""


class ETLValidationError(ETLError):
    """Raised when Pandera post-transform validation fails."""


class TransformStep(BaseModel):
    """Single deterministic cleaning or transformation operation."""

    model_config = ConfigDict(extra="forbid")

    step_id: str = Field(..., min_length=1, description="Unique identifier for the step.")
    operation: TransformOperation = Field(
        ..., description="Supported deterministic ETL operation name."
    )
    target_columns: list[str] = Field(
        default_factory=list, description="Columns targeted by this transformation step."
    )
    parameters: dict[str, Any] = Field(
        default_factory=dict, description="Operation-specific deterministic parameters."
    )
    rationale: str | None = Field(
        default=None, description="Explanation of why this step is recommended."
    )


class TransformPlan(BaseModel):
    """Ordered sequence of deterministic ETL steps for a dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(..., min_length=1, description="Target dataset identifier.")
    steps: list[TransformStep] = Field(
        default_factory=list, description="Ordered list of transformation steps to execute."
    )
    notes: str | None = Field(
        default=None, description="High-level summary of planned transformations."
    )


class TransformStepLog(BaseModel):
    """Audit record capturing row and column counts before/after a step."""

    model_config = ConfigDict(extra="forbid")

    step_id: str = Field(..., min_length=1)
    operation: str = Field(..., min_length=1)
    layer: Literal["clean", "analytics"] = Field(default="clean")
    rows_before: int = Field(..., ge=0)
    rows_after: int = Field(..., ge=0)
    cols_before: int = Field(..., ge=0)
    cols_after: int = Field(..., ge=0)
    details: str = Field(default="")


class ValidationRuleConfig(BaseModel):
    """Declarative validation thresholds enforced via Pandera after ETL transforms."""

    model_config = ConfigDict(extra="forbid")

    required_columns: list[str] = Field(
        default_factory=list, description="Columns that must exist after transforms."
    )
    dtypes: dict[str, Literal["int", "float", "str", "bool", "datetime"]] = Field(
        default_factory=dict, description="Expected logical data types per column."
    )
    max_null_pct: dict[str, float] = Field(
        default_factory=dict, description="Maximum allowed null percentage (0-100) per column."
    )
    non_negative_columns: list[str] = Field(
        default_factory=list, description="Numeric columns that must contain values >= 0."
    )
    unique_key_columns: list[str] = Field(
        default_factory=list, description="Primary key columns that must be non-null and unique."
    )


class ETLResult(BaseModel):
    """Artifacts and execution audit log returned by `run_pipeline()`."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1)
    raw_parquet_path: Path
    clean_parquet_path: Path
    analytics_parquet_path: Path
    duckdb_path: Path
    duckdb_tables: dict[str, str]
    transform_plan_path: Path
    transformation_log: list[TransformStepLog] = Field(default_factory=list)
    validation_passed: bool = True
