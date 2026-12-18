"""Deterministic dataset profiling routines (no LLM calls)."""

from __future__ import annotations

import json
import math
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from datavora.profiling.models import ColumnProfile, DatasetProfile
from datavora.utils.logging import get_logger

logger = get_logger(__name__)

_ID_NAME_PATTERN = re.compile(
    r"(^|_)(id|key|uuid|guid|sku|code|no|num)$|^(id|uuid|sku)_",
    re.IGNORECASE,
)
_GEO_NAME_PATTERN = re.compile(
    r"(^|_)(country|state|province|city|county|continent|lat|latitude|lon|lng|longitude|"
    r"postal_code|zip_code|zipcode|geo)$",
    re.IGNORECASE,
)
_PURE_NUMERIC_STR_PATTERN = re.compile(r"^[+-]?\d+(\.\d+)?$")


def _to_json_safe(value: Any) -> Any:
    """Convert numpy/pandas scalars and timestamps into JSON-serializable Python values."""
    if value is None:
        return None
    if isinstance(value, pd.Timestamp | datetime | date):
        return value.isoformat()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "item"):
        scalar = value.item()
        if isinstance(scalar, float) and (math.isnan(scalar) or math.isinf(scalar)):
            return None
        return scalar
    return value


def _try_parse_dates(series: pd.Series) -> pd.Series | None:
    """Attempt deterministic date parsing for datetime or date-like string columns."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series

    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return None

    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if non_null.empty:
        return None

    sample = non_null.head(100)
    if sample.str.match(_PURE_NUMERIC_STR_PATTERN).all():
        return None

    parsed_sample = pd.to_datetime(sample, errors="coerce", format="mixed")
    valid_ratio = float(parsed_sample.notna().mean())
    if valid_ratio < 0.8:
        return None

    return pd.to_datetime(series, errors="coerce", format="mixed")


def _is_primary_key_candidate(series: pd.Series, row_count: int, null_count: int) -> bool:
    """Return True if column has no nulls, unique values for every row, and non-float type."""
    if row_count == 0 or null_count > 0:
        return False
    if pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_float_dtype(series):
        non_null = series.dropna()
        if not (non_null % 1 == 0).all():
            return False
    return int(series.nunique(dropna=True)) == row_count


def _infer_semantic_type(
    col_name: str,
    series: pd.Series,
    parsed_dates: pd.Series | None,
    row_count: int,
    unique_count: int,
) -> Literal["id", "date", "category", "measure", "geo", "text"]:
    """Heuristically guess a column's semantic type without using an LLM."""
    if parsed_dates is not None:
        return "date"

    non_null_count = int(series.notna().sum())
    if pd.api.types.is_bool_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype):
        return "category"

    uniqueness_ratio = (unique_count / non_null_count) if non_null_count > 0 else 0.0
    is_float_with_decimals = pd.api.types.is_float_dtype(series) and not (
        series.dropna().empty or (series.dropna() % 1 == 0).all()
    )
    if (
        _ID_NAME_PATTERN.search(col_name)
        and non_null_count > 0
        and uniqueness_ratio >= 0.9
        and not is_float_with_decimals
    ):
        return "id"

    if _GEO_NAME_PATTERN.search(col_name) and non_null_count > 0:
        return "geo"

    if pd.api.types.is_numeric_dtype(series):
        return "measure"

    if non_null_count == 0:
        return "text"

    avg_len = float(series.dropna().astype(str).str.len().mean())
    is_repeated_category = (non_null_count < 3 or uniqueness_ratio < 0.85) and (
        unique_count <= 20
        or (row_count > 0 and uniqueness_ratio <= 0.65 and unique_count <= 50 and avg_len <= 32)
    )
    if is_repeated_category and avg_len <= 64:
        return "category"

    return "text"


def _compute_numeric_stats(series: pd.Series) -> dict[str, Any]:
    """Compute min, max, mean, std, and IQR outlier bounds/counts for numeric series."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {}

    min_val = _to_json_safe(clean.min())
    max_val = _to_json_safe(clean.max())
    mean_val = round(float(clean.mean()), 4)
    std_val = round(float(clean.std()), 4) if len(clean) > 1 else 0.0

    outlier_count = 0
    outlier_bounds: dict[str, float] | None = None
    if len(clean) >= 4:
        q1 = float(clean.quantile(0.25))
        q3 = float(clean.quantile(0.75))
        iqr = q3 - q1
        if iqr > 0:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_count = int(((clean < lower) | (clean > upper)).sum())
            outlier_bounds = {"lower": round(lower, 4), "upper": round(upper, 4)}

    return {
        "min_value": min_val,
        "max_value": max_val,
        "mean": mean_val,
        "std": std_val,
        "outlier_count": outlier_count,
        "outlier_bounds": outlier_bounds,
    }


def _compute_top_values(series: pd.Series, top_n: int = 5) -> list[dict[str, Any]]:
    """Return the most frequent non-null values and their counts."""
    clean = series.dropna()
    if clean.empty:
        return []
    counts = clean.value_counts().head(top_n)
    return [{"value": _to_json_safe(val), "count": int(cnt)} for val, cnt in counts.items()]


def _profile_column(series: pd.Series, row_count: int, sample_size: int = 5) -> ColumnProfile:
    """Build a deterministic `ColumnProfile` for a single pandas Series."""
    col_name = str(series.name)
    null_count = int(series.isna().sum())
    null_pct = round((null_count / row_count) * 100.0, 2) if row_count > 0 else 0.0
    unique_count = int(series.nunique(dropna=True))

    parsed_dates = _try_parse_dates(series)
    semantic_type = _infer_semantic_type(
        col_name=col_name,
        series=series,
        parsed_dates=parsed_dates,
        row_count=row_count,
        unique_count=unique_count,
    )

    inferred_dtype = "datetime64[ns]" if parsed_dates is not None else str(series.dtype)
    sample_values = [_to_json_safe(v) for v in series.dropna().head(sample_size).tolist()]
    top_values = _compute_top_values(series)

    numeric_stats: dict[str, Any] = {}
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        numeric_stats = _compute_numeric_stats(series)

    date_min: str | None = None
    date_max: str | None = None
    if parsed_dates is not None:
        valid_dates = parsed_dates.dropna()
        if not valid_dates.empty:
            date_min = _to_json_safe(valid_dates.min())
            date_max = _to_json_safe(valid_dates.max())

    min_value = numeric_stats.get("min_value", date_min)
    max_value = numeric_stats.get("max_value", date_max)

    return ColumnProfile(
        name=col_name,
        dtype=inferred_dtype,
        semantic_type=semantic_type,
        nullable=null_count > 0,
        null_count=null_count,
        null_pct=null_pct,
        unique_count=unique_count,
        min_value=min_value,
        max_value=max_value,
        mean=numeric_stats.get("mean"),
        std=numeric_stats.get("std"),
        date_min=date_min,
        date_max=date_max,
        outlier_count=numeric_stats.get("outlier_count", 0),
        outlier_bounds=numeric_stats.get("outlier_bounds"),
        top_values=top_values,
        sample_values=sample_values,
    )


def profile_dataframe(
    df: pd.DataFrame,
    dataset_name: str,
    source_type: Literal["csv", "excel", "parquet", "database"] = "csv",
) -> DatasetProfile:
    """Compute a deterministic `DatasetProfile` from an in-memory DataFrame."""
    row_count = int(len(df))
    column_count = int(len(df.columns))
    duplicate_row_count = int(df.duplicated().sum()) if row_count > 0 else 0
    duplicate_row_pct = (
        round((duplicate_row_count / row_count) * 100.0, 2) if row_count > 0 else 0.0
    )

    logger.info(f"Profiling dataset '{dataset_name}' ({row_count} rows, {column_count} cols)")

    columns: list[ColumnProfile] = []
    candidate_pks: list[str] = []
    outlier_cols: list[str] = []

    for col in df.columns:
        series = df[col]
        col_profile = _profile_column(series, row_count=row_count)
        columns.append(col_profile)

        if _is_primary_key_candidate(
            series, row_count=row_count, null_count=col_profile.null_count
        ):
            candidate_pks.append(col_profile.name)
        if col_profile.outlier_count > 0:
            outlier_cols.append(col_profile.name)

    return DatasetProfile(
        dataset_name=dataset_name,
        source_type=source_type,
        row_count=row_count,
        column_count=column_count,
        duplicate_row_count=duplicate_row_count,
        duplicate_row_pct=duplicate_row_pct,
        candidate_primary_keys=candidate_pks,
        outlier_columns=outlier_cols,
        columns=columns,
    )


def profile_parquet(
    parquet_path: str | Path,
    dataset_name: str,
    source_type: Literal["csv", "excel", "parquet", "database"] = "parquet",
) -> DatasetProfile:
    """Load a raw Parquet file and return its deterministic `DatasetProfile`."""
    df = pd.read_parquet(Path(parquet_path), engine="pyarrow")
    return profile_dataframe(df, dataset_name=dataset_name, source_type=source_type)


def build_llm_summary(profile: DatasetProfile, max_samples: int = 3) -> str:
    """Serialize a compact, token-efficient JSON summary of a `DatasetProfile` for LLM use."""
    compact_columns: list[dict[str, Any]] = []
    for col in profile.columns:
        entry: dict[str, Any] = {
            "name": col.name,
            "dtype": col.dtype,
            "semantic": col.semantic_type,
            "null_pct": col.null_pct,
            "unique": col.unique_count,
        }
        if col.mean is not None:
            entry["stats"] = {
                "min": col.min_value,
                "max": col.max_value,
                "mean": col.mean,
                "std": col.std,
            }
        if col.date_min is not None or col.date_max is not None:
            entry["date_range"] = [col.date_min, col.date_max]
        if col.outlier_count > 0:
            entry["outliers"] = col.outlier_count
        if col.top_values and col.semantic_type in {"category", "text"}:
            entry["top"] = col.top_values[:3]
        if col.sample_values:
            entry["samples"] = col.sample_values[:max_samples]
        compact_columns.append(entry)

    payload: dict[str, Any] = {
        "dataset": profile.dataset_name,
        "source": profile.source_type,
        "rows": profile.row_count,
        "cols": profile.column_count,
        "dup_rows": profile.duplicate_row_count,
        "candidate_pks": profile.candidate_primary_keys,
        "outlier_cols": profile.outlier_columns,
        "columns": compact_columns,
    }
    return json.dumps(payload, separators=(",", ":"), default=str)
