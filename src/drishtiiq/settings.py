"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    """Typed runtime configuration for DrishtiIQ."""

    model_config = ConfigDict(extra="forbid")

    llm_provider: str = Field(default="openai")
    llm_model: str = Field(default="gpt-4o-mini")
    llm_api_key: str | None = Field(default=None, repr=False)
    llm_base_url: str | None = Field(default=None)
    llm_timeout_seconds: int = Field(default=30, ge=1)
    llm_max_retries: int = Field(default=2, ge=0)
    llm_sample_values: Literal["masked", "none", "raw"] = Field(default="masked")

    raw_data_dir: Path = Field(default=Path("data/raw"))
    clean_data_dir: Path = Field(default=Path("data/clean"))
    analytics_data_dir: Path = Field(default=Path("data/analytics"))
    dashboards_dir: Path = Field(default=Path("data/dashboards"))
    duckdb_path: Path = Field(default=Path("data/drishtiiq.duckdb"))
    audit_db_path: Path = Field(default=Path("data/audit.db"))
    max_file_size_mb: int = Field(default=100, ge=1)
    allowed_extensions: tuple[str, ...] = Field(default=(".csv", ".xlsx", ".parquet"))

    sql_max_rows: int = Field(default=10_000, ge=1)
    sql_timeout_seconds: int = Field(default=15, ge=1)
    ui_preview_rows: int = Field(default=100, ge=1)

    log_level: str = Field(default="INFO")
    export_dir: Path = Field(default=Path("exports"))

    @property
    def max_file_size_bytes(self) -> int:
        """Return the configured upload size limit in bytes."""
        return self.max_file_size_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load environment variables from `.env` and return cached `Settings`."""
    load_dotenv(override=False)
    sample_mode = (
        os.getenv("LLM_SAMPLE_VALUES") or os.getenv("DRISHTIIQ_LLM_SAMPLE_VALUES") or "masked"
    )
    sample_mode = sample_mode.strip().lower()
    if sample_mode not in {"masked", "none", "raw"}:
        sample_mode = "masked"
    return Settings(
        llm_provider=os.getenv("DRISHTIIQ_LLM_PROVIDER", "openai"),
        llm_model=os.getenv("DRISHTIIQ_LLM_MODEL", "gpt-4o-mini"),
        llm_api_key=os.getenv("DRISHTIIQ_LLM_API_KEY") or None,
        llm_base_url=os.getenv("DRISHTIIQ_LLM_BASE_URL") or None,
        llm_timeout_seconds=int(os.getenv("DRISHTIIQ_LLM_TIMEOUT_SECONDS", "30")),
        llm_max_retries=int(os.getenv("DRISHTIIQ_LLM_MAX_RETRIES", "2")),
        llm_sample_values=sample_mode,  # type: ignore[arg-type]
        raw_data_dir=Path(os.getenv("DRISHTIIQ_RAW_DATA_DIR", "data/raw")),
        clean_data_dir=Path(os.getenv("DRISHTIIQ_CLEAN_DATA_DIR", "data/clean")),
        analytics_data_dir=Path(os.getenv("DRISHTIIQ_ANALYTICS_DATA_DIR", "data/analytics")),
        dashboards_dir=Path(os.getenv("DRISHTIIQ_DASHBOARDS_DIR", "data/dashboards")),
        duckdb_path=Path(os.getenv("DRISHTIIQ_DUCKDB_PATH", "data/drishtiiq.duckdb")),
        audit_db_path=Path(os.getenv("DRISHTIIQ_AUDIT_DB_PATH", "data/audit.db")),
        max_file_size_mb=int(os.getenv("DRISHTIIQ_MAX_FILE_SIZE_MB", "100")),
        sql_max_rows=int(os.getenv("DRISHTIIQ_SQL_MAX_ROWS", "10000")),
        sql_timeout_seconds=int(os.getenv("DRISHTIIQ_SQL_TIMEOUT_SECONDS", "15")),
        ui_preview_rows=int(
            os.getenv("UI_PREVIEW_ROWS") or os.getenv("DRISHTIIQ_UI_PREVIEW_ROWS") or "100"
        ),
        log_level=os.getenv("DRISHTIIQ_LOG_LEVEL", "INFO").upper(),
        export_dir=Path(os.getenv("DRISHTIIQ_EXPORT_DIR", "exports")),
    )
