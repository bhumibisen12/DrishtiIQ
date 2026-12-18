"""Targeted coverage tests for home_upload UI, ETL transformer errors, and secret-redacting logs."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from datavora.config.settings import get_settings
from datavora.etl import ETLError, TransformStep, apply_step
from datavora.profiling import profile_dataframe
from datavora.utils import logging as datavora_logging


def _set_tmp_storage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATAVORA_RAW_DATA_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("DATAVORA_CLEAN_DATA_DIR", str(tmp_path / "clean"))
    monkeypatch.setenv("DATAVORA_ANALYTICS_DATA_DIR", str(tmp_path / "analytics"))
    monkeypatch.setenv("DATAVORA_DASHBOARDS_DIR", str(tmp_path / "dashboards"))
    monkeypatch.setenv("DATAVORA_DUCKDB_PATH", str(tmp_path / "datavora.duckdb"))
    monkeypatch.setenv("DATAVORA_AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    get_settings.cache_clear()


# ---------------------------------------------------------------------------
# 1. utils/logging.py secret redaction & adapter fallback
# ---------------------------------------------------------------------------


def test_redact_secrets_masks_api_keys_tokens_and_db_passwords() -> None:
    """redact_secrets masks OpenAI keys, bearer tokens, passwords, and DB URIs."""
    raw = (
        "Connecting with postgresql+psycopg2://admin:SuperSecret99@db.host:5432/prod "
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig "
        "key=sk-proj_1234567890abcdef api_key='my_secret_key' password=hunter2"
    )
    cleaned = datavora_logging.redact_secrets(raw)
    assert "SuperSecret99" not in cleaned
    assert "eyJhbGciOiJIUzI1NiJ9" not in cleaned
    assert "sk-proj_1234567890abcdef" not in cleaned
    assert "my_secret_key" not in cleaned
    assert "hunter2" not in cleaned
    assert "***REDACTED***" in cleaned
    assert "postgresql+psycopg2://admin:***REDACTED***@db.host:5432/prod" in cleaned

    safe = "Loaded dataset sales_2026 with 120 rows."
    assert datavora_logging.redact_secrets(safe) == safe


def test_logging_configure_and_stdlib_fallback_redact_secrets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both loguru and stdlib logger adapter redact secrets before emitting logs."""
    # Loguru path via custom sink
    captured: list[str] = []
    datavora_logging.configure_logging("INFO")
    log = datavora_logging.get_logger("datavora.test_sec")
    sink_id = datavora_logging._loguru_logger.add(
        lambda msg: captured.append(str(msg)), level="INFO"
    )
    try:
        log.info("Using token=top_secret_val and sk-abcd1234567890")
    finally:
        datavora_logging._loguru_logger.remove(sink_id)
    assert captured
    assert "top_secret_val" not in captured[0]
    assert "sk-abcd1234567890" not in captured[0]
    assert "***REDACTED***" in captured[0]

    # Stdlib fallback path
    monkeypatch.setattr(datavora_logging, "_loguru_logger", None)
    datavora_logging.configure_logging("DEBUG")
    capsys.readouterr()
    adapter = datavora_logging.get_logger("datavora.fallback").bind(module="datavora.bound")
    adapter.debug("dbg password=secret_pw")
    adapter.info("inf Bearer abcdef123456")
    adapter.warning("warn api_key=key_xyz")
    adapter.error("err token=tok_999")
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        adapter.exception("exc sk-xyz1234567890")

    joined = capsys.readouterr().err
    for leaked in ("secret_pw", "abcdef123456", "key_xyz", "tok_999", "sk-xyz1234567890"):
        assert leaked not in joined
    assert "[datavora.bound]" in joined
    assert "***REDACTED***" in joined


# ---------------------------------------------------------------------------
# 2. etl/transformer.py error branches & untested operators
# ---------------------------------------------------------------------------


def test_etl_transformer_error_branches() -> None:
    """All invalid step configurations fail deterministically with ETLError."""
    df = pd.DataFrame(
        {
            "id": ["1", "2", "3"],
            "name": ["  alice ", "BOB", None],
            "amount": [10.0, 20.0, 0.0],
            "flag": ["yes", "no", "invalid_bool"],
            "dt": ["2026-01-01", "not-a-date", "2026-01-03"],
        }
    )

    bad_steps = [
        # Missing columns / targets
        TransformStep(step_id="e1", operation="trim_text", target_columns=[]),
        TransformStep(step_id="e2", operation="trim_text", target_columns=["nonexistent"]),
        # drop_duplicates invalid keep
        TransformStep(step_id="e3", operation="drop_duplicates", parameters={"keep": "middle"}),
        # fill_nulls errors
        TransformStep(
            step_id="e4",
            operation="fill_nulls",
            target_columns=["name"],
            parameters={"strategy": "constant"},
        ),
        TransformStep(
            step_id="e5",
            operation="fill_nulls",
            target_columns=["name"],
            parameters={"strategy": "mean"},
        ),
        TransformStep(
            step_id="e6",
            operation="fill_nulls",
            target_columns=["name"],
            parameters={"strategy": "median"},
        ),
        TransformStep(
            step_id="e7",
            operation="fill_nulls",
            target_columns=["name"],
            parameters={"strategy": "unknown_strat"},
        ),
        # cast_type errors
        TransformStep(
            step_id="e8",
            operation="cast_type",
            target_columns=["id"],
            parameters={"target_type": "complex128"},
        ),
        TransformStep(
            step_id="e9",
            operation="cast_type",
            target_columns=["id"],
            parameters={"target_type": "int", "errors": "ignore"},
        ),
        TransformStep(
            step_id="e10",
            operation="cast_type",
            target_columns=["flag"],
            parameters={"target_type": "bool", "errors": "raise"},
        ),
        TransformStep(
            step_id="e11",
            operation="cast_type",
            target_columns=["name"],
            parameters={"target_type": "float", "errors": "raise"},
        ),
        # parse_date errors
        TransformStep(
            step_id="e12",
            operation="parse_date",
            target_columns=["dt"],
            parameters={"errors": "ignore"},
        ),
        TransformStep(
            step_id="e13",
            operation="parse_date",
            target_columns=["dt"],
            parameters={"errors": "raise"},
        ),
        # rename_column errors
        TransformStep(step_id="e14", operation="rename_column", parameters={}),
        TransformStep(
            step_id="e15",
            operation="rename_column",
            parameters={"mapping": {"id": "   "}},
        ),
        # trim_text & standardize_category errors
        TransformStep(
            step_id="e16",
            operation="trim_text",
            target_columns=["name"],
            parameters={"case": "camel"},
        ),
        TransformStep(
            step_id="e17",
            operation="standardize_category",
            target_columns=["name"],
            parameters={"mapping": ["not", "a", "dict"]},
        ),
        # filter_rows errors
        TransformStep(step_id="e18", operation="filter_rows", parameters={"operator": "eq"}),
        TransformStep(
            step_id="e19",
            operation="filter_rows",
            parameters={"column": "amount", "operator": "regex_magic", "value": 1},
        ),
        # derive_column errors
        TransformStep(step_id="e20", operation="derive_column", parameters={}),
        TransformStep(
            step_id="e21",
            operation="derive_column",
            parameters={
                "new_column": "x",
                "expression_type": "arithmetic",
                "left_column": "amount",
                "operator": "pow",
            },
        ),
        TransformStep(
            step_id="e22",
            operation="derive_column",
            parameters={
                "new_column": "x",
                "expression_type": "arithmetic",
                "left_column": "amount",
                "operator": "add",
            },
        ),
        TransformStep(
            step_id="e23",
            operation="derive_column",
            parameters={
                "new_column": "x",
                "expression_type": "date_part",
                "source_column": "dt",
                "part": "century",
            },
        ),
        TransformStep(
            step_id="e24",
            operation="derive_column",
            parameters={"new_column": "x", "expression_type": "concat", "columns": []},
        ),
        TransformStep(
            step_id="e25",
            operation="derive_column",
            parameters={"new_column": "x", "expression_type": "python_eval"},
        ),
        # aggregate errors
        TransformStep(step_id="e26", operation="aggregate", parameters={}),
        TransformStep(
            step_id="e27",
            operation="aggregate",
            parameters={"aggregations": "sum(amount)"},
        ),
        TransformStep(
            step_id="e28",
            operation="aggregate",
            parameters={"aggregations": {"bad": {"column": "amount", "agg": "median_weird"}}},
        ),
    ]

    for bad in bad_steps:
        with pytest.raises(ETLError):
            apply_step(df, bad)


def test_etl_transformer_additional_valid_branches() -> None:
    """Exercise bool coercion, fill strategies, filter ops, div-by-zero, concat, and aggregate."""
    df = pd.DataFrame(
        {
            "grp": ["A", "A", "B", "B"],
            "val": [10.0, None, 20.0, 0.0],
            "b": [1, 0, "true", "bad"],
            "txt": ["hello world", "foo bar", "hello", None],
            "dt": ["2026-01-10", "2026-02-10", "2026-03-10", "2026-04-10"],
        }
    )

    out, _ = apply_step(
        df,
        TransformStep(
            step_id="v1",
            operation="cast_type",
            target_columns=["b"],
            parameters={"target_type": "bool", "errors": "coerce"},
        ),
    )
    assert out["b"].isna().sum() == 1

    for strat in ("mode", "ffill", "bfill"):
        filled, _ = apply_step(
            df,
            TransformStep(
                step_id="v_fill",
                operation="fill_nulls",
                target_columns=["val"],
                parameters={"strategy": strat},
            ),
        )
        assert filled["val"].isna().sum() == 0

    for op, val in (
        ("ne", "B"),
        ("in", ["A"]),
        ("not_in", ["B"]),
        ("not_null", None),
        ("is_null", None),
        ("contains", "hello"),
    ):
        col = "txt" if op in {"not_null", "is_null", "contains"} else "grp"
        filtered, _ = apply_step(
            df,
            TransformStep(
                step_id=f"f_{op}",
                operation="filter_rows",
                parameters={"column": col, "operator": op, "value": val},
            ),
        )
        assert isinstance(filtered, pd.DataFrame)

    div_df, _ = apply_step(
        df.fillna({"val": 5.0}),
        TransformStep(
            step_id="d1",
            operation="derive_column",
            parameters={
                "new_column": "ratio",
                "expression_type": "arithmetic",
                "left_column": "val",
                "operator": "div",
                "right_value": 0,
            },
        ),
    )
    assert np.isnan(div_df["ratio"].iloc[0])

    concat_df, _ = apply_step(
        df,
        TransformStep(
            step_id="c1",
            operation="derive_column",
            parameters={
                "new_column": "label",
                "expression_type": "concat",
                "columns": ["grp", "txt"],
            },
        ),
    )
    assert concat_df["label"].iloc[0] == "A hello world"

    agg_global, _ = apply_step(
        df.dropna(subset=["val"]),
        TransformStep(
            step_id="ag1",
            operation="aggregate",
            parameters={
                "group_by": [],
                "aggregations": {"total_val": {"column": "val", "agg": "sum"}},
            },
        ),
    )
    assert float(agg_global["total_val"].iloc[0]) == 30.0


# ---------------------------------------------------------------------------
# 3. ui/pages/home_upload.py database form, multi-table selector, & gallery
# ---------------------------------------------------------------------------


def test_home_upload_database_form_and_table_switcher(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Submitting the DB form validates errors, ingests SQLite tables, and switches tables."""
    _set_tmp_storage(monkeypatch, tmp_path)
    db_file = tmp_path / "sample.db"
    conn = sqlite3.connect(str(db_file))
    try:
        pd.DataFrame({"order_id": [1, 2], "revenue": [100.0, 200.0]}).to_sql(
            "orders", conn, index=False, if_exists="replace"
        )
        pd.DataFrame({"customer_id": ["C1", "C2"], "tier": ["Gold", "Silver"]}).to_sql(
            "customers", conn, index=False, if_exists="replace"
        )
    finally:
        conn.close()

    at = AppTest.from_string(
        """
from datavora.ui.state import init_session_state
from datavora.ui.pages.home_upload import render_home_page
init_session_state()
render_home_page()
        """,
        default_timeout=25,
    ).run()
    assert not at.exception

    # 1. Blank URL shows validation error
    next(b for b in at.button if b.label == "Connect & Ingest").click().run()
    assert any("valid SQLAlchemy URL" in e.value for e in at.error)

    # 2. Bad URL handles IngestionError cleanly
    next(t for t in at.text_input if t.label == "SQLAlchemy Connection URL").set_value(
        "not_a_valid_url"
    )
    next(b for b in at.button if b.label == "Connect & Ingest").click().run()
    assert any("Database ingestion failed" in e.value for e in at.error)

    # 3. Valid SQLite URL ingests both tables and loads first table
    next(t for t in at.text_input if t.label == "SQLAlchemy Connection URL").set_value(
        f"sqlite:///{db_file.as_posix()}"
    )
    next(b for b in at.button if b.label == "Connect & Ingest").click().run()
    assert not at.exception
    assert at.session_state["ingestion_result"] is not None
    assert set(at.session_state["ingestion_result"].tables.keys()) == {"orders", "customers"}

    # 4. Switch active sheet/table selectbox to the other table
    first_table = at.session_state["active_table_name"]
    other_table = "customers" if first_table == "orders" else "orders"
    tbl_sel = next(s for s in at.selectbox if s.label == "Select sheet / table")
    tbl_sel.set_value(other_table).run()
    assert not at.exception
    assert at.session_state["active_table_name"] == other_table


def test_home_upload_visual_gallery_selection_and_autobuild(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Visual Gallery supports adding selected charts, merging updates, and auto-build."""
    _set_tmp_storage(monkeypatch, tmp_path)
    df = pd.DataFrame(
        {
            "order_date": ["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"],
            "region": ["North", "South", "North", "East"],
            "category": ["Software", "Electronics", "Software", "Services"],
            "revenue": [100.0, 200.0, 150.0, 250.0],
        }
    )
    profile = profile_dataframe(df, dataset_name="gallery_ui")

    at = AppTest.from_string(
        """
from datavora.ui.state import init_session_state
from datavora.ui.pages.home_upload import render_home_page
init_session_state()
render_home_page()
        """,
        default_timeout=25,
    )
    at.session_state["profile"] = profile
    at.session_state["raw_df"] = df
    at.run()
    assert not at.exception

    # Deselect all gallery checkboxes -> clicking Add selected warns user
    for chk in at.checkbox:
        if (chk.key or "").startswith("gallery_chk_"):
            chk.set_value(False)
    next(b for b in at.button if b.key == "btn_gallery_add_selected").click().run()
    assert any("Select at least one chart" in w.value for w in at.warning)
    assert at.session_state["dashboard_spec"] is None

    # Select first chart -> creates DashboardSpec; then select second -> merges into DashboardSpec
    gallery_chks = [c for c in at.checkbox if (c.key or "").startswith("gallery_chk_")]
    gallery_chks[0].set_value(True)
    next(b for b in at.button if b.key == "btn_gallery_add_selected").click().run()
    assert not at.exception
    first_spec = at.session_state["dashboard_spec"]
    assert first_spec is not None and len(first_spec.visuals) >= 1

    gallery_chks = [c for c in at.checkbox if (c.key or "").startswith("gallery_chk_")]
    gallery_chks[1].set_value(True)
    next(b for b in at.button if b.key == "btn_gallery_add_selected").click().run()
    assert not at.exception
    assert len(at.session_state["dashboard_spec"].visuals) >= 2

    # Auto-build dashboard replaces/builds a validated DashboardSpec
    next(b for b in at.button if b.key == "btn_gallery_auto_build").click().run()
    assert not at.exception
    assert at.session_state["dashboard_spec"] is not None
