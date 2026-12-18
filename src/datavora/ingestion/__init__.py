"""Data ingestion package for CSV, Excel, Parquet, and SQLAlchemy sources."""

from __future__ import annotations

from datavora.ingestion.loader import ingest_database, ingest_file
from datavora.ingestion.models import IngestionError, IngestionResult

__all__ = [
    "IngestionError",
    "IngestionResult",
    "ingest_database",
    "ingest_file",
]
