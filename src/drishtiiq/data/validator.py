"""Pandera post-transform validation for DrishtiIQ ETL layers."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaError, SchemaErrors

from drishtiiq.data.models import ETLValidationError, ValidationRuleConfig
from drishtiiq.logging_setup import get_logger

logger = get_logger(__name__)


def _dtype_check(expected_dtype: str) -> pa.Check:
    """Build a Pandera series-level dtype check for logical types."""
    if expected_dtype == "int":
        return pa.Check(
            lambda s: pd.api.types.is_integer_dtype(s),
            element_wise=False,
            error="Expected integer dtype.",
        )
    if expected_dtype == "float":
        return pa.Check(
            lambda s: pd.api.types.is_float_dtype(s),
            element_wise=False,
            error="Expected float dtype.",
        )
    if expected_dtype == "str":
        return pa.Check(
            lambda s: pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s),
            element_wise=False,
            error="Expected string dtype.",
        )
    if expected_dtype == "bool":
        return pa.Check(
            lambda s: pd.api.types.is_bool_dtype(s),
            element_wise=False,
            error="Expected boolean dtype.",
        )
    if expected_dtype == "datetime":
        return pa.Check(
            lambda s: pd.api.types.is_datetime64_any_dtype(s),
            element_wise=False,
            error="Expected datetime dtype.",
        )
    raise ETLValidationError(f"Unsupported validation dtype '{expected_dtype}'.")


def validate_dataframe(df: pd.DataFrame, rules: ValidationRuleConfig) -> pd.DataFrame:
    """Validate a transformed DataFrame against `ValidationRuleConfig` using Pandera."""
    all_columns = (
        set(rules.required_columns)
        | set(rules.dtypes.keys())
        | set(rules.max_null_pct.keys())
        | set(rules.non_negative_columns)
        | set(rules.unique_key_columns)
    )

    if not all_columns:
        return df

    column_schemas: dict[str, pa.Column] = {}
    for col in sorted(all_columns):
        checks: list[pa.Check] = []
        is_unique_key = col in rules.unique_key_columns
        nullable = not is_unique_key

        if col in rules.dtypes:
            checks.append(_dtype_check(rules.dtypes[col]))

        if col in rules.max_null_pct:
            threshold = float(rules.max_null_pct[col])
            checks.append(
                pa.Check(
                    lambda s, max_pct=threshold: (
                        (float(s.isna().mean()) * 100.0) <= max_pct if len(s) > 0 else True
                    ),
                    element_wise=False,
                    error=f"Null percentage in '{col}' exceeds {threshold}%.",
                )
            )

        if col in rules.non_negative_columns:
            checks.append(
                pa.Check(
                    lambda s: pd.api.types.is_numeric_dtype(s)
                    and not pd.api.types.is_bool_dtype(s),
                    element_wise=False,
                    error=f"Non-negative check requires numeric column '{col}'.",
                )
            )
            checks.append(pa.Check.ge(0, ignore_na=True))

        column_schemas[col] = pa.Column(
            checks=checks,
            nullable=nullable,
            unique=is_unique_key,
            required=True,
        )

    schema = pa.DataFrameSchema(columns=column_schemas, strict=False, coerce=False)
    try:
        validated = schema.validate(df, lazy=True)
    except (SchemaError, SchemaErrors) as exc:
        logger.error(f"Pandera validation failed: {exc}")
        raise ETLValidationError(f"Post-transform validation failed: {exc}") from exc

    logger.info(f"Pandera validation passed ({len(validated)} rows, {len(validated.columns)} cols)")
    return validated
