"""Idempotent ETL pipeline orchestrating raw -> clean -> analytics Parquet and DuckDB."""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import pandas as pd

from drishtiiq.data.models import (
    ETLError,
    ETLResult,
    TransformPlan,
    ValidationRuleConfig,
)
from drishtiiq.data.transformer import apply_transform_plan
from drishtiiq.data.validator import validate_dataframe
from drishtiiq.logging_setup import get_logger
from drishtiiq.settings import get_settings

logger = get_logger(__name__)


def _sanitize_sql_identifier(name: str, fallback: str = "dataset") -> str:
    """Restrict identifiers to safe alphanumeric/underscore characters."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"{fallback}_{cleaned}" if cleaned else fallback
    return cleaned.lower()


def _resolve_transform_plan(transform_plan: TransformPlan | str | Path) -> TransformPlan:
    """Load a `TransformPlan` from an instance, JSON string, or JSON file path."""
    if isinstance(transform_plan, TransformPlan):
        return transform_plan
    if isinstance(transform_plan, Path) or (
        isinstance(transform_plan, str) and not transform_plan.lstrip().startswith("{")
    ):
        plan_path = Path(transform_plan)
        if not plan_path.is_file():
            raise ETLError(f"TransformPlan JSON file not found: {plan_path}")
        return TransformPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    return TransformPlan.model_validate_json(transform_plan)


def _load_layers_into_duckdb(
    duckdb_path: Path,
    dataset_id: str,
    layer_paths: dict[str, Path],
) -> dict[str, str]:
    """Idempotently load raw, clean, and analytics Parquet files into DuckDB tables."""
    duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    safe_ds = _sanitize_sql_identifier(dataset_id, fallback="dataset")
    table_names: dict[str, str] = {}

    conn = duckdb.connect(str(duckdb_path))
    try:
        for layer, parquet_path in layer_paths.items():
            table_name = f"{layer}_{safe_ds}"
            conn.execute(
                f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM read_parquet(?)',
                [str(parquet_path.resolve())],
            )
            table_names[layer] = table_name
    finally:
        conn.close()

    return table_names


def run_pipeline(
    dataset_id: str,
    raw_parquet_path: str | Path,
    transform_plan: TransformPlan | str | Path,
    *,
    clean_validation: ValidationRuleConfig | None = None,
    analytics_validation: ValidationRuleConfig | None = None,
    clean_root: Path | None = None,
    analytics_root: Path | None = None,
    duckdb_path: Path | None = None,
    table_name: str = "data",
) -> ETLResult:
    """Run an idempotent `raw -> clean -> analytics` ETL pipeline and load DuckDB."""
    settings = get_settings()
    raw_path = Path(raw_parquet_path)
    if not raw_path.is_file():
        raise ETLError(f"Raw Parquet file not found: {raw_path}")

    plan = _resolve_transform_plan(transform_plan)
    safe_ds = _sanitize_sql_identifier(dataset_id, fallback="dataset")
    safe_table = _sanitize_sql_identifier(table_name, fallback="data")

    resolved_clean_root = (clean_root or settings.clean_data_dir).resolve()
    resolved_analytics_root = (analytics_root or settings.analytics_data_dir).resolve()
    clean_dir = (resolved_clean_root / safe_ds).resolve()
    analytics_dir = (resolved_analytics_root / safe_ds).resolve()
    if not clean_dir.is_relative_to(resolved_clean_root) or not analytics_dir.is_relative_to(
        resolved_analytics_root
    ):
        raise ETLError("Resolved ETL output directory escaped configured storage root.")
    clean_dir.mkdir(parents=True, exist_ok=True)
    analytics_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Running ETL pipeline for dataset '{safe_ds}' ({len(plan.steps)} steps)")
    raw_df = pd.read_parquet(raw_path, engine="pyarrow")
    clean_df, analytics_df, step_logs = apply_transform_plan(raw_df, plan)

    if clean_validation is not None:
        clean_df = validate_dataframe(clean_df, clean_validation)
    if analytics_validation is not None:
        analytics_df = validate_dataframe(analytics_df, analytics_validation)

    clean_parquet = (clean_dir / f"{safe_table}.parquet").resolve()
    analytics_parquet = (analytics_dir / f"{safe_table}.parquet").resolve()
    clean_df.to_parquet(clean_parquet, index=False, engine="pyarrow")
    analytics_df.to_parquet(analytics_parquet, index=False, engine="pyarrow")

    plan_path = (analytics_dir / "transform_plan.json").resolve()
    plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

    target_duckdb = (duckdb_path or settings.duckdb_path).resolve()
    duckdb_tables = _load_layers_into_duckdb(
        duckdb_path=target_duckdb,
        dataset_id=safe_ds,
        layer_paths={
            "raw": raw_path.resolve(),
            "clean": clean_parquet,
            "analytics": analytics_parquet,
        },
    )

    return ETLResult(
        dataset_id=safe_ds,
        raw_parquet_path=raw_path.resolve(),
        clean_parquet_path=clean_parquet,
        analytics_parquet_path=analytics_parquet,
        duckdb_path=target_duckdb,
        duckdb_tables=duckdb_tables,
        transform_plan_path=plan_path,
        transformation_log=step_logs,
        validation_passed=True,
    )


def reproduce_from_plan_json(
    plan_json_path: str | Path,
    raw_parquet_path: str | Path,
    dataset_id: str,
    *,
    clean_validation: ValidationRuleConfig | None = None,
    analytics_validation: ValidationRuleConfig | None = None,
    clean_root: Path | None = None,
    analytics_root: Path | None = None,
    duckdb_path: Path | None = None,
    table_name: str = "data",
) -> ETLResult:
    """Reproduce an ETL run deterministically from a persisted `transform_plan.json`."""
    return run_pipeline(
        dataset_id=dataset_id,
        raw_parquet_path=raw_parquet_path,
        transform_plan=Path(plan_json_path),
        clean_validation=clean_validation,
        analytics_validation=analytics_validation,
        clean_root=clean_root,
        analytics_root=analytics_root,
        duckdb_path=duckdb_path,
        table_name=table_name,
    )
