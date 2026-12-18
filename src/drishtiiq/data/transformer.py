"""Deterministic ETL execution powered by pandas."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pandas as pd

from drishtiiq.data.models import (
    ALLOWED_TRANSFORM_OPERATIONS,
    ETLError,
    TransformPlan,
    TransformStep,
    TransformStepLog,
)
from drishtiiq.logging_setup import get_logger

logger = get_logger(__name__)

_ALLOWED_AGGS = {"sum", "mean", "avg", "count", "nunique", "min", "max"}
_BOOL_TRUE = {"true", "1", "yes", "y", "t"}
_BOOL_FALSE = {"false", "0", "no", "n", "f"}


def _require_columns(df: pd.DataFrame, columns: list[str], step_id: str) -> None:
    """Verify all referenced columns exist on `df`."""
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ETLError(f"Step '{step_id}' references missing columns: {missing}")


def _require_targets(step: TransformStep, df: pd.DataFrame) -> list[str]:
    """Ensure `step.target_columns` is non-empty and present on `df`."""
    if not step.target_columns:
        raise ETLError(f"Step '{step.step_id}' ({step.operation}) requires target_columns.")
    _require_columns(df, step.target_columns, step.step_id)
    return step.target_columns


def _step_drop_duplicates(df: pd.DataFrame, step: TransformStep) -> tuple[pd.DataFrame, str]:
    subset = step.parameters.get("subset") or step.target_columns or None
    keep = step.parameters.get("keep", "first")
    if keep not in {"first", "last", False}:
        raise ETLError(f"Step '{step.step_id}': invalid keep='{keep}'.")
    if subset is not None:
        _require_columns(df, list(subset), step.step_id)
    result = df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
    return result, f"subset={subset}, keep={keep}"


def _step_fill_nulls(df: pd.DataFrame, step: TransformStep) -> tuple[pd.DataFrame, str]:
    targets = _require_targets(step, df)
    strategy = step.parameters.get("strategy", "constant")
    result = df.copy()

    for col in targets:
        if strategy == "constant":
            if "value" not in step.parameters:
                raise ETLError(f"Step '{step.step_id}': fill_nulls 'constant' requires 'value'.")
            result[col] = result[col].fillna(step.parameters["value"])
        elif strategy == "mean":
            if not pd.api.types.is_numeric_dtype(result[col]):
                raise ETLError(f"Step '{step.step_id}': mean fill requires numeric column '{col}'.")
            result[col] = result[col].fillna(result[col].mean())
        elif strategy == "median":
            if not pd.api.types.is_numeric_dtype(result[col]):
                raise ETLError(
                    f"Step '{step.step_id}': median fill requires numeric column '{col}'."
                )
            result[col] = result[col].fillna(result[col].median())
        elif strategy == "mode":
            modes = result[col].dropna().mode()
            if not modes.empty:
                result[col] = result[col].fillna(modes.iloc[0])
        elif strategy == "ffill":
            result[col] = result[col].ffill()
        elif strategy == "bfill":
            result[col] = result[col].bfill()
        else:
            raise ETLError(f"Step '{step.step_id}': unsupported fill_nulls strategy '{strategy}'.")

    return result, f"strategy={strategy}, columns={targets}"


def _cast_series_to_bool(series: pd.Series, errors: str, step_id: str) -> pd.Series:
    """Deterministically convert a Series to nullable boolean dtype."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")

    def _parse_val(val: Any) -> Any:
        if pd.isna(val):
            return pd.NA
        if isinstance(val, bool):
            return val
        if isinstance(val, int | float) and val in {0, 1}:
            return bool(val)
        token = str(val).strip().lower()
        if token in _BOOL_TRUE:
            return True
        if token in _BOOL_FALSE:
            return False
        if errors == "coerce":
            return pd.NA
        raise ETLError(f"Step '{step_id}': cannot cast '{val}' to bool.")

    return pd.Series([_parse_val(v) for v in series], index=series.index, dtype="boolean")


def _step_cast_type(df: pd.DataFrame, step: TransformStep) -> tuple[pd.DataFrame, str]:
    targets = _require_targets(step, df)
    target_type = step.parameters.get("target_type") or step.parameters.get("dtype")
    errors = step.parameters.get("errors", "raise")
    if target_type not in {"int", "float", "str", "bool", "datetime"}:
        raise ETLError(f"Step '{step.step_id}': unsupported target_type '{target_type}'.")
    if errors not in {"raise", "coerce"}:
        raise ETLError(f"Step '{step.step_id}': errors must be 'raise' or 'coerce'.")

    result = df.copy()
    for col in targets:
        try:
            if target_type == "int":
                numeric = pd.to_numeric(result[col], errors=errors)
                result[col] = numeric.astype("Int64" if numeric.isna().any() else "int64")
            elif target_type == "float":
                result[col] = pd.to_numeric(result[col], errors=errors).astype("float64")
            elif target_type == "str":
                result[col] = result[col].astype("string")
            elif target_type == "bool":
                result[col] = _cast_series_to_bool(result[col], errors=errors, step_id=step.step_id)
            elif target_type == "datetime":
                result[col] = pd.to_datetime(result[col], errors=errors)
        except ETLError:
            raise
        except Exception as exc:
            raise ETLError(
                f"Step '{step.step_id}': failed casting '{col}' to {target_type}: {exc}"
            ) from exc

    return result, f"target_type={target_type}, columns={targets}"


def _step_parse_date(df: pd.DataFrame, step: TransformStep) -> tuple[pd.DataFrame, str]:
    targets = _require_targets(step, df)
    fmt = step.parameters.get("format")
    utc = bool(step.parameters.get("utc", False))
    errors = step.parameters.get("errors", "coerce")
    if errors not in {"raise", "coerce"}:
        raise ETLError(f"Step '{step.step_id}': errors must be 'raise' or 'coerce'.")

    result = df.copy()
    for col in targets:
        try:
            result[col] = pd.to_datetime(result[col], format=fmt, utc=utc, errors=errors)
        except Exception as exc:
            raise ETLError(f"Step '{step.step_id}': parse_date failed on '{col}': {exc}") from exc

    return result, f"columns={targets}, format={fmt}"


def _step_rename_column(df: pd.DataFrame, step: TransformStep) -> tuple[pd.DataFrame, str]:
    mapping = step.parameters.get("mapping")
    if mapping is None and len(step.target_columns) == 1 and "new_name" in step.parameters:
        mapping = {step.target_columns[0]: step.parameters["new_name"]}

    if not isinstance(mapping, dict) or not mapping:
        raise ETLError(
            f"Step '{step.step_id}': rename_column requires 'mapping' or target_columns + new_name."
        )

    _require_columns(df, list(mapping.keys()), step.step_id)
    for new_name in mapping.values():
        if not isinstance(new_name, str) or not new_name.strip():
            raise ETLError(f"Step '{step.step_id}': renamed column must be a non-empty string.")

    clean_map = {str(k): str(v).strip() for k, v in mapping.items()}
    result = df.rename(columns=clean_map)
    return result, f"mapping={clean_map}"


def _normalize_text_series(
    series: pd.Series,
    *,
    strip: bool,
    collapse_spaces: bool,
    case: str,
) -> pd.Series:
    """Normalize text values while preserving missing entries."""
    if case not in {"none", "lower", "upper", "title"}:
        raise ETLError(f"Unsupported text case option: '{case}'.")

    str_series = series.astype("string")
    if strip:
        str_series = str_series.str.strip()
    if collapse_spaces:
        str_series = str_series.str.replace(r"\s+", " ", regex=True)
    if case == "lower":
        str_series = str_series.str.lower()
    elif case == "upper":
        str_series = str_series.str.upper()
    elif case == "title":
        str_series = str_series.str.title()
    return str_series


def _step_trim_text(df: pd.DataFrame, step: TransformStep) -> tuple[pd.DataFrame, str]:
    targets = _require_targets(step, df)
    case = str(step.parameters.get("case", "none"))
    collapse_spaces = bool(step.parameters.get("collapse_spaces", True))

    result = df.copy()
    for col in targets:
        result[col] = _normalize_text_series(
            result[col], strip=True, collapse_spaces=collapse_spaces, case=case
        )
    return result, f"columns={targets}, case={case}"


def _step_standardize_category(df: pd.DataFrame, step: TransformStep) -> tuple[pd.DataFrame, str]:
    targets = _require_targets(step, df)
    mapping = step.parameters.get("mapping", {})
    if not isinstance(mapping, dict):
        raise ETLError(f"Step '{step.step_id}': 'mapping' must be a dict.")

    case = str(step.parameters.get("case", "none"))
    strip = bool(step.parameters.get("strip", True))
    lower_map = {str(k).strip().lower(): v for k, v in mapping.items()}

    result = df.copy()
    for col in targets:
        normalized = _normalize_text_series(
            result[col], strip=strip, collapse_spaces=True, case="none"
        )
        if mapping:
            normalized = normalized.map(
                lambda v: mapping.get(v, lower_map.get(str(v).lower(), v)) if pd.notna(v) else pd.NA
            )
        result[col] = _normalize_text_series(
            normalized, strip=False, collapse_spaces=False, case=case
        )
    return result, f"columns={targets}, mapped_keys={len(mapping)}"


def _step_filter_rows(df: pd.DataFrame, step: TransformStep) -> tuple[pd.DataFrame, str]:
    column = step.parameters.get("column") or (
        step.target_columns[0] if step.target_columns else None
    )
    operator = step.parameters.get("operator")
    value = step.parameters.get("value")

    if not column:
        raise ETLError(f"Step '{step.step_id}': filter_rows requires 'column'.")
    _require_columns(df, [str(column)], step.step_id)

    series = df[column]
    if operator == "eq":
        mask = series == value
    elif operator == "ne":
        mask = series != value
    elif operator == "gt":
        mask = series > value
    elif operator == "gte":
        mask = series >= value
    elif operator == "lt":
        mask = series < value
    elif operator == "lte":
        mask = series <= value
    elif operator == "in":
        mask = series.isin(list(value or ()))
    elif operator == "not_in":
        mask = ~series.isin(list(value or ()))
    elif operator == "not_null":
        mask = series.notna()
    elif operator == "is_null":
        mask = series.isna()
    elif operator == "contains":
        mask = series.astype("string").str.contains(str(value), na=False, regex=False)
    else:
        raise ETLError(f"Step '{step.step_id}': unsupported filter operator '{operator}'.")

    result = df.loc[mask].reset_index(drop=True)
    return result, f"{column} {operator} {value}"


def _step_derive_column(df: pd.DataFrame, step: TransformStep) -> tuple[pd.DataFrame, str]:
    params = step.parameters
    new_column = params.get("new_column") or (
        step.target_columns[0] if step.target_columns else None
    )
    if not isinstance(new_column, str) or not new_column.strip():
        raise ETLError(f"Step '{step.step_id}': derive_column requires 'new_column'.")

    expr_type = params.get("expression_type", "arithmetic")
    result = df.copy()

    if expr_type == "arithmetic":
        left_col = params.get("left_column")
        op = params.get("operator")
        right_col = params.get("right_column")
        right_val = params.get("right_value")
        if not left_col or op not in {"add", "sub", "mul", "div"}:
            raise ETLError(
                f"Step '{step.step_id}': arithmetic derive requires left_column and valid operator."
            )
        _require_columns(df, [str(left_col)], step.step_id)
        left = pd.to_numeric(result[left_col], errors="coerce")
        if right_col is not None:
            _require_columns(df, [str(right_col)], step.step_id)
            right: Any = pd.to_numeric(result[right_col], errors="coerce")
        elif right_val is not None:
            right = float(right_val)
        else:
            raise ETLError(
                f"Step '{step.step_id}': arithmetic derive requires right_column or right_value."
            )

        if op == "add":
            result[new_column] = left + right
        elif op == "sub":
            result[new_column] = left - right
        elif op == "mul":
            result[new_column] = left * right
        elif op == "div":
            denom = (
                right.replace(0, np.nan)
                if isinstance(right, pd.Series)
                else (np.nan if right == 0 else right)
            )
            result[new_column] = left / denom

    elif expr_type == "date_part":
        src_col = params.get("source_column")
        part = params.get("part")
        if not src_col or part not in {"year", "month", "day", "quarter", "dayofweek"}:
            raise ETLError(
                f"Step '{step.step_id}': date_part requires source_column and valid part."
            )
        _require_columns(df, [str(src_col)], step.step_id)
        dt_series = pd.to_datetime(result[src_col], errors="coerce")
        result[new_column] = getattr(dt_series.dt, part)

    elif expr_type == "concat":
        cols = params.get("columns") or []
        sep = str(params.get("separator", " "))
        if not cols:
            raise ETLError(f"Step '{step.step_id}': concat requires non-empty 'columns'.")
        _require_columns(df, list(cols), step.step_id)
        combined = result[cols[0]].astype("string").fillna("")
        for col in cols[1:]:
            combined = combined + sep + result[col].astype("string").fillna("")
        result[new_column] = combined
    else:
        raise ETLError(f"Step '{step.step_id}': unsupported expression_type '{expr_type}'.")

    return result, f"new_column={new_column}, expression_type={expr_type}"


def _step_aggregate(df: pd.DataFrame, step: TransformStep) -> tuple[pd.DataFrame, str]:
    params = step.parameters
    group_by = list(params.get("group_by") or [])
    aggs = params.get("aggregations")

    if group_by:
        _require_columns(df, group_by, step.step_id)
    if not aggs:
        raise ETLError(f"Step '{step.step_id}': aggregate requires 'aggregations'.")

    agg_specs: list[tuple[str, str, str]] = []
    if isinstance(aggs, dict):
        for key, val in aggs.items():
            if isinstance(val, dict):
                col = str(val["column"])
                func = str(val["agg"]).lower()
                alias = str(key)
            else:
                col = str(key)
                func = str(val).lower()
                alias = f"{col}_{func}"
            agg_specs.append((alias, col, func))
    elif isinstance(aggs, list):
        for item in aggs:
            col = str(item["column"])
            func = str(item["agg"]).lower()
            alias = str(item.get("alias") or f"{col}_{func}")
            agg_specs.append((alias, col, func))
    else:
        raise ETLError(f"Step '{step.step_id}': 'aggregations' must be a list or dict.")

    named_aggs: dict[str, tuple[str, str]] = {}
    for alias, col, func in agg_specs:
        _require_columns(df, [col], step.step_id)
        if func not in _ALLOWED_AGGS:
            raise ETLError(f"Step '{step.step_id}': unsupported aggregation '{func}'.")
        pandas_func = "mean" if func == "avg" else func
        named_aggs[alias] = (col, pandas_func)

    if group_by:
        result = df.groupby(group_by, dropna=False, as_index=False).agg(**named_aggs)
    else:
        summary_row = {alias: getattr(df[col], func)() for alias, (col, func) in named_aggs.items()}
        result = pd.DataFrame([summary_row])

    return result, f"group_by={group_by}, aggs={list(named_aggs.keys())}"


_STEP_HANDLERS: dict[str, Callable[[pd.DataFrame, TransformStep], tuple[pd.DataFrame, str]]] = {
    "drop_duplicates": _step_drop_duplicates,
    "fill_nulls": _step_fill_nulls,
    "cast_type": _step_cast_type,
    "parse_date": _step_parse_date,
    "rename_column": _step_rename_column,
    "trim_text": _step_trim_text,
    "standardize_category": _step_standardize_category,
    "filter_rows": _step_filter_rows,
    "derive_column": _step_derive_column,
    "aggregate": _step_aggregate,
}


def apply_step(
    df: pd.DataFrame,
    step: TransformStep,
    *,
    layer: Literal["clean", "analytics"] = "clean",
) -> tuple[pd.DataFrame, TransformStepLog]:
    """Execute one typed ETL step deterministically and emit its audit log entry."""
    if step.operation not in ALLOWED_TRANSFORM_OPERATIONS or step.operation not in _STEP_HANDLERS:
        raise ETLError(f"Unknown ETL step operation: '{step.operation}'")

    rows_before, cols_before = df.shape
    handler = _STEP_HANDLERS[step.operation]
    transformed_df, details = handler(df, step)
    rows_after, cols_after = transformed_df.shape

    log_entry = TransformStepLog(
        step_id=step.step_id,
        operation=step.operation,
        layer=layer,
        rows_before=int(rows_before),
        rows_after=int(rows_after),
        cols_before=int(cols_before),
        cols_after=int(cols_after),
        details=details,
    )
    logger.info(
        f"ETL step '{step.step_id}' ({step.operation}) [{layer}]: "
        f"{rows_before}->{rows_after} rows, {cols_before}->{cols_after} cols"
    )
    return transformed_df, log_entry


def apply_transform_plan(
    df: pd.DataFrame,
    plan: TransformPlan,
) -> tuple[pd.DataFrame, pd.DataFrame, list[TransformStepLog]]:
    """Execute all steps in `TransformPlan` returning `(clean_df, analytics_df, logs)`."""
    clean_df = df.copy()
    analytics_df: pd.DataFrame | None = None
    logs: list[TransformStepLog] = []
    in_analytics = False

    for step in plan.steps:
        if step.operation == "aggregate" and not in_analytics:
            analytics_df = clean_df.copy()
            in_analytics = True

        if in_analytics:
            assert analytics_df is not None
            analytics_df, step_log = apply_step(analytics_df, step, layer="analytics")
        else:
            clean_df, step_log = apply_step(clean_df, step, layer="clean")
        logs.append(step_log)

    if analytics_df is None:
        analytics_df = clean_df.copy()

    return clean_df, analytics_df, logs
