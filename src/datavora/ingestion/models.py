"""Pydantic v2 models and exceptions for data ingestion."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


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
