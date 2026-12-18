"""Tests for Datavora's deterministic ETL pipeline, Pandera validation, and AI planner."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest
from pydantic import ValidationError

from datavora.ai import plan_transforms
from datavora.etl import (
    ETLError,
    ETLValidationError,
    TransformPlan,
    TransformStep,
    ValidationRuleConfig,
    apply_step,
    apply_transform_plan,
    reproduce_from_plan_json,
    run_pipeline,
)
from datavora.llm import MockLLM
from datavora.profiling import profile_dataframe


def _messy_etl_df() -> pd.DataFrame:
    """Create a small DataFrame exercising all 10 ETL step types."""
    return pd.DataFrame(
        {
            "order_id": [" 1 ", " 2 ", " 2 ", " 3 ", " 4 "],
            "order_dt": [
                "2026-01-01",
                "2026-01-02",
                "2026-01-02",
                "2026-01-03",
                "2026-01-04",
            ],
            "country_raw": ["  usa ", "u.s.", "u.s.", "  Canada  ", None],
            "unit_price": ["10.0", "25.5", "25.5", "0.0", "15.0"],
            "qty": ["2", "4", "4", "1", "-5"],
        }
    )


def test_all_ten_etl_step_types_and_transformation_log() -> None:
    """Every allowed ETL step executes deterministically and logs row/col counts."""
    df = _messy_etl_df()
    plan = TransformPlan(
        dataset_name="orders",
        steps=[
            TransformStep(
                step_id="s1",
                operation="drop_duplicates",
                target_columns=["order_id"],
                parameters={"keep": "first"},
            ),
            TransformStep(
                step_id="s2",
                operation="trim_text",
                target_columns=["order_id", "country_raw"],
                parameters={"case": "none", "collapse_spaces": True},
            ),
            TransformStep(
                step_id="s3",
                operation="fill_nulls",
                target_columns=["country_raw"],
                parameters={"strategy": "constant", "value": "Unknown"},
            ),
            TransformStep(
                step_id="s4",
                operation="standardize_category",
                target_columns=["country_raw"],
                parameters={"mapping": {"usa": "US", "u.s.": "US", "Canada": "CA"}},
            ),
            TransformStep(
                step_id="s5",
                operation="cast_type",
                target_columns=["order_id", "qty"],
                parameters={"target_type": "int"},
            ),
            TransformStep(
                step_id="s6",
                operation="cast_type",
                target_columns=["unit_price"],
                parameters={"target_type": "float"},
            ),
            TransformStep(
                step_id="s7",
                operation="parse_date",
                target_columns=["order_dt"],
                parameters={"format": "%Y-%m-%d"},
            ),
            TransformStep(
                step_id="s8",
                operation="rename_column",
                parameters={"mapping": {"country_raw": "country", "order_dt": "order_date"}},
            ),
            TransformStep(
                step_id="s9",
                operation="filter_rows",
                parameters={"column": "qty", "operator": "gt", "value": 0},
            ),
            TransformStep(
                step_id="s10",
                operation="derive_column",
                parameters={
                    "new_column": "revenue",
                    "expression_type": "arithmetic",
                    "left_column": "unit_price",
                    "operator": "mul",
                    "right_column": "qty",
                },
            ),
            TransformStep(
                step_id="s11",
                operation="aggregate",
                parameters={
                    "group_by": ["country"],
                    "aggregations": [
                        {"column": "revenue", "agg": "sum", "alias": "total_revenue"},
                        {"column": "order_id", "agg": "count", "alias": "order_count"},
                    ],
                },
            ),
        ],
    )

    clean_df, analytics_df, logs = apply_transform_plan(df, plan)

    assert len(logs) == 11
    assert logs[0].operation == "drop_duplicates"
    assert logs[0].rows_before == 5
    assert logs[0].rows_after == 4
    assert logs[8].operation == "filter_rows"
    assert logs[8].rows_before == 4
    assert logs[8].rows_after == 3
    assert logs[10].layer == "analytics"

    assert list(clean_df.columns) == [
        "order_id",
        "order_date",
        "country",
        "unit_price",
        "qty",
        "revenue",
    ]
    assert len(clean_df) == 3
    assert pd.api.types.is_datetime64_any_dtype(clean_df["order_date"])
    assert set(analytics_df["country"]) == {"US", "CA"}
    us_rev = float(analytics_df.loc[analytics_df["country"] == "US", "total_revenue"].iloc[0])
    assert us_rev == pytest.approx(122.0)


def test_reject_unknown_step_type() -> None:
    """Unknown ETL step types are rejected by Pydantic and runtime executor."""
    with pytest.raises(ValidationError):
        TransformStep(step_id="bad", operation="execute_python")  # type: ignore[arg-type]

    unvalidated_step = TransformStep.model_construct(
        step_id="bad_runtime",
        operation="execute_python",
        target_columns=[],
        parameters={},
    )
    with pytest.raises(ETLError, match="Unknown ETL step operation"):
        apply_step(pd.DataFrame({"a": [1]}), unvalidated_step)


def test_pipeline_layers_duckdb_idempotency_and_reproducibility(tmp_path: Path) -> None:
    """Pipeline writes raw->clean->analytics Parquet, loads DuckDB, and reproduces from JSON."""
    raw_dir = tmp_path / "raw" / "ds_1"
    raw_dir.mkdir(parents=True)
    raw_parquet = raw_dir / "data.parquet"
    _messy_etl_df().to_parquet(raw_parquet, index=False)

    plan = TransformPlan(
        dataset_name="ds_1",
        steps=[
            TransformStep(
                step_id="dedup",
                operation="drop_duplicates",
                target_columns=["order_id"],
            ),
            TransformStep(
                step_id="trim",
                operation="trim_text",
                target_columns=["order_id", "country_raw"],
            ),
            TransformStep(
                step_id="cast_qty",
                operation="cast_type",
                target_columns=["qty"],
                parameters={"target_type": "int"},
            ),
            TransformStep(
                step_id="filter_neg",
                operation="filter_rows",
                parameters={"column": "qty", "operator": "gte", "value": 0},
            ),
            TransformStep(
                step_id="cast_price",
                operation="cast_type",
                target_columns=["unit_price"],
                parameters={"target_type": "float"},
            ),
            TransformStep(
                step_id="agg",
                operation="aggregate",
                parameters={
                    "group_by": [],
                    "aggregations": [{"column": "unit_price", "agg": "sum", "alias": "sum_price"}],
                },
            ),
        ],
    )

    clean_rules = ValidationRuleConfig(
        required_columns=["order_id", "unit_price", "qty"],
        dtypes={"order_id": "str", "unit_price": "float", "qty": "int"},
        max_null_pct={"order_id": 0.0, "country_raw": 50.0},
        non_negative_columns=["unit_price", "qty"],
        unique_key_columns=["order_id"],
    )

    db_path = tmp_path / "datavora.duckdb"
    result_1 = run_pipeline(
        dataset_id="ds_1",
        raw_parquet_path=raw_parquet,
        transform_plan=plan,
        clean_validation=clean_rules,
        clean_root=tmp_path / "clean",
        analytics_root=tmp_path / "analytics",
        duckdb_path=db_path,
    )

    assert result_1.validation_passed is True
    assert result_1.clean_parquet_path.exists()
    assert result_1.analytics_parquet_path.exists()
    assert result_1.transform_plan_path.exists()

    # Reproduce from persisted JSON (idempotency check)
    result_2 = reproduce_from_plan_json(
        plan_json_path=result_1.transform_plan_path,
        raw_parquet_path=raw_parquet,
        dataset_id="ds_1",
        clean_validation=clean_rules,
        clean_root=tmp_path / "clean",
        analytics_root=tmp_path / "analytics",
        duckdb_path=db_path,
    )

    assert result_2.transformation_log == result_1.transformation_log
    pd.testing.assert_frame_equal(
        pd.read_parquet(result_1.clean_parquet_path),
        pd.read_parquet(result_2.clean_parquet_path),
    )

    conn = duckdb.connect(str(db_path))
    try:
        raw_cnt = conn.execute(f'SELECT COUNT(*) FROM "{result_2.duckdb_tables["raw"]}"').fetchone()
        clean_cnt = conn.execute(
            f'SELECT COUNT(*) FROM "{result_2.duckdb_tables["clean"]}"'
        ).fetchone()
        analytics_sum = conn.execute(
            f'SELECT sum_price FROM "{result_2.duckdb_tables["analytics"]}"'
        ).fetchone()
    finally:
        conn.close()

    assert raw_cnt == (5,)
    assert clean_cnt == (3,)
    assert analytics_sum is not None and analytics_sum[0] == pytest.approx(35.5)


def test_pandera_validation_fails_on_negative_measure_and_duplicate_key(tmp_path: Path) -> None:
    """Failing Pandera checks raise ETLValidationError cleanly."""
    raw_dir = tmp_path / "raw" / "bad_ds"
    raw_dir.mkdir(parents=True)
    raw_parquet = raw_dir / "data.parquet"
    pd.DataFrame(
        {
            "id": [1, 1],
            "amount": [50.0, -10.0],
        }
    ).to_parquet(raw_parquet, index=False)

    empty_plan = TransformPlan(dataset_name="bad_ds", steps=[])
    strict_rules = ValidationRuleConfig(
        required_columns=["id", "amount"],
        dtypes={"id": "int", "amount": "float"},
        max_null_pct={"amount": 0.0},
        non_negative_columns=["amount"],
        unique_key_columns=["id"],
    )

    with pytest.raises(ETLValidationError, match="Post-transform validation failed"):
        run_pipeline(
            dataset_id="bad_ds",
            raw_parquet_path=raw_parquet,
            transform_plan=empty_plan,
            clean_validation=strict_rules,
            clean_root=tmp_path / "clean",
            analytics_root=tmp_path / "analytics",
            duckdb_path=tmp_path / "datavora.duckdb",
        )


def test_ai_plan_transforms_with_mock_llm() -> None:
    """plan_transforms generates a valid TransformPlan in MockLLM demo mode."""
    df = _messy_etl_df()
    profile = profile_dataframe(df, dataset_name="orders", source_type="csv")
    plan = plan_transforms(profile, llm_client=MockLLM())

    assert isinstance(plan, TransformPlan)
    assert plan.dataset_name == "orders"
    assert any(step.operation == "drop_duplicates" for step in plan.steps)
