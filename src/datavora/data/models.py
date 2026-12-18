"""Pydantic v2 models and exceptions for data ingestion, profiling, and ETL."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Ingestion models
# ---------------------------------------------------------------------------


class IngestionError(ValueError):
    """Raised when ingestion validation, parsing, or persistence fails."""


class IngestionResult(BaseModel):
    """Metadata describing an immutable raw ingestion under `data/raw/<dataset_id>/`."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1, description="Unique dataset identifier.")
    source_type: Literal["csv", "excel", "parquet", "database"] = Field(
        ..., description="Type of ingested data source."
    )
    source_name: str = Field(..., min_length=1, description="Original filename or DB label.")
    raw_dir: Path = Field(..., description="Immutable directory storing raw Parquet files.")
    tables: dict[str, Path] = Field(
        default_factory=dict,
        description="Mapping of logical table or sheet names to raw Parquet paths.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Detected encoding, delimiter, header rows, and row/column counts.",
    )


# ---------------------------------------------------------------------------
# Profiling models
# ---------------------------------------------------------------------------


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
    columns: list[ColumnProfile] = Field(
        default_factory=list, description="Per-column profile definitions."
    )
    business_context: str | None = Field(
        default=None, description="AI-inferred business summary of the dataset."
    )
    detected_domain: str | None = Field(
        default=None, description="Inferred business domain (e.g., retail, finance, SaaS)."
    )


# ---------------------------------------------------------------------------
# ETL models
# ---------------------------------------------------------------------------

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

