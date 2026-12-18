"""Deterministic DuckDB SQL query executor with validation, timeout, audit, and repair."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Mapping, Sequence, Set
from pathlib import Path
from typing import Any, Literal

import duckdb

from datavora.ai.models import KPI, SuggestedKPI
from datavora.ai.understanding import load_prompt_template
from datavora.config.settings import get_settings
from datavora.llm.client import LLMClient, create_llm_client
from datavora.sql_engine.audit import QueryAuditLogger
from datavora.sql_engine.models import (
    GeneratedSQL,
    QueryResult,
    SQLExecutionError,
    SQLTimeoutError,
    SQLValidationError,
)
from datavora.sql_engine.validator import validate_sql
from datavora.utils.logging import get_logger

logger = get_logger(__name__)

_MAX_REPAIR_ATTEMPTS = 2


class SQLEngine:
    """Validated DuckDB analytics SQL engine with SQLite audit logging and LLM repair."""

    def __init__(
        self,
        duckdb_path: Path | None = None,
        audit_db_path: Path | None = None,
        *,
        max_rows: int | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        settings = get_settings()
        self.duckdb_path = Path(duckdb_path or settings.duckdb_path)
        self.audit_logger = QueryAuditLogger(audit_db_path or settings.audit_db_path)
        self.max_rows = max_rows if max_rows is not None else settings.sql_max_rows
        self.timeout_seconds = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(settings.sql_timeout_seconds)
        )

    def get_schema_metadata(
        self,
        *,
        analytics_only: bool = True,
        dataset_id: str | None = None,
    ) -> dict[str, list[dict[str, str]]]:
        """Inspect DuckDB `information_schema.columns` for allowlisted analytics tables."""
        if not self.duckdb_path.exists():
            raise SQLExecutionError(f"DuckDB database does not exist: {self.duckdb_path}")

        conn = duckdb.connect(str(self.duckdb_path), read_only=True)
        try:
            rows = conn.execute(
                """
                SELECT table_name, column_name, data_type
                FROM information_schema.columns
                WHERE table_schema = 'main'
                ORDER BY table_name, ordinal_position
                """
            ).fetchall()
        finally:
            conn.close()

        schema: dict[str, list[dict[str, str]]] = {}
        expected_prefix = f"analytics_{dataset_id.lower()}" if dataset_id else "analytics_"
        for table_name, column_name, data_type in rows:
            t_lower = str(table_name).lower()
            if analytics_only and not t_lower.startswith(expected_prefix):
                continue
            schema.setdefault(str(table_name), []).append(
                {"name": str(column_name), "type": str(data_type)}
            )
        return schema

    def get_allowed_tables(
        self,
        *,
        analytics_only: bool = True,
        dataset_id: str | None = None,
    ) -> dict[str, set[str]]:
        """Return `{table_name: {col_name, ...}}` for DuckDB allowlist enforcement."""
        metadata = self.get_schema_metadata(analytics_only=analytics_only, dataset_id=dataset_id)
        return {table: {col["name"] for col in cols} for table, cols in metadata.items()}

    def execute_sql(
        self,
        sql: str,
        *,
        allowed_tables: Mapping[str, Set[str]] | None = None,
        dataset_id: str | None = None,
        user_question: str | None = None,
        source: Literal["template", "llm", "direct"] = "direct",
        max_rows: int | None = None,
        timeout_seconds: float | None = None,
        analytics_only: bool = True,
    ) -> QueryResult:
        """Validate SQL with sqlglot, execute on DuckDB with timeout, and log to SQLite."""
        effective_max_rows = max_rows if max_rows is not None else self.max_rows
        effective_timeout = (
            float(timeout_seconds) if timeout_seconds is not None else self.timeout_seconds
        )

        allowlist = (
            dict(allowed_tables)
            if allowed_tables is not None
            else self.get_allowed_tables(analytics_only=analytics_only, dataset_id=dataset_id)
        )
        if not allowlist:
            err = "No analytics tables available in DuckDB allowlist."
            self.audit_logger.record(
                source=source,
                raw_sql=sql,
                status="validation_failed",
                dataset_id=dataset_id,
                user_question=user_question,
                error_message=err,
            )
            raise SQLValidationError(err)

        try:
            safe_sql = validate_sql(
                sql,
                allowed_tables=allowlist,
                max_rows=effective_max_rows,
            )
        except SQLValidationError as exc:
            self.audit_logger.record(
                source=source,
                raw_sql=sql,
                status="validation_failed",
                dataset_id=dataset_id,
                user_question=user_question,
                error_message=str(exc),
            )
            raise

        start_ts = time.perf_counter()
        timed_out = threading.Event()
        conn = duckdb.connect(str(self.duckdb_path), read_only=True)

        def _on_timeout() -> None:
            timed_out.set()
            conn.interrupt()

        timer = threading.Timer(effective_timeout, _on_timeout)
        timer.daemon = True
        try:
            timer.start()
            df = conn.execute(safe_sql).fetchdf()
        except duckdb.Error as exc:
            elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
            self.audit_logger.record(
                source=source,
                raw_sql=sql,
                executed_sql=safe_sql,
                status="execution_failed",
                dataset_id=dataset_id,
                user_question=user_question,
                execution_time_ms=elapsed_ms,
                error_message=str(exc),
            )
            if timed_out.is_set():
                raise SQLTimeoutError(
                    f"Query exceeded timeout of {effective_timeout:.2f}s."
                ) from exc
            raise SQLExecutionError(f"DuckDB execution error: {exc}") from exc
        finally:
            timer.cancel()
            conn.close()

        elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
        row_count = int(len(df))
        self.audit_logger.record(
            source=source,
            raw_sql=sql,
            executed_sql=safe_sql,
            status="success",
            dataset_id=dataset_id,
            user_question=user_question,
            row_count=row_count,
            execution_time_ms=elapsed_ms,
        )
        logger.info(
            f"DuckDB query succeeded ({row_count} rows in {elapsed_ms} ms, source={source})"
        )
        return QueryResult(
            dataframe=df,
            executed_sql=safe_sql,
            execution_time_ms=elapsed_ms,
            row_count=row_count,
            repaired=False,
            attempts=1,
            source=source,
        )

    def run_template_sql(
        self,
        sql: str,
        *,
        allowed_tables: Mapping[str, Set[str]] | None = None,
        dataset_id: str | None = None,
        user_question: str | None = None,
        max_rows: int | None = None,
        timeout_seconds: float | None = None,
    ) -> QueryResult:
        """Execute a prebuilt deterministic KPI template query against DuckDB."""
        return self.execute_sql(
            sql,
            allowed_tables=allowed_tables,
            dataset_id=dataset_id,
            user_question=user_question,
            source="template",
            max_rows=max_rows,
            timeout_seconds=timeout_seconds,
        )

    def ask_and_execute(
        self,
        user_question: str,
        *,
        kpis: Sequence[KPI | SuggestedKPI] | None = None,
        allowed_tables: Mapping[str, Set[str]] | None = None,
        schema_metadata: dict[str, list[dict[str, str]]] | None = None,
        llm_client: LLMClient | None = None,
        dataset_id: str | None = None,
        max_repairs: int = _MAX_REPAIR_ATTEMPTS,
        max_rows: int | None = None,
        timeout_seconds: float | None = None,
    ) -> QueryResult:
        """Generate SQL via LLM, validate/execute on DuckDB, and repair up to 2 times."""
        if not user_question or not user_question.strip():
            raise ValueError("user_question must not be empty.")
        if not 0 <= max_repairs <= _MAX_REPAIR_ATTEMPTS:
            raise ValueError(f"max_repairs must be between 0 and {_MAX_REPAIR_ATTEMPTS}.")

        resolved_schema = (
            schema_metadata
            if schema_metadata is not None
            else self.get_schema_metadata(analytics_only=True, dataset_id=dataset_id)
        )
        allowlist = (
            dict(allowed_tables)
            if allowed_tables is not None
            else {table: {col["name"] for col in cols} for table, cols in resolved_schema.items()}
        )

        kpi_json = json.dumps(
            [k.model_dump() for k in (kpis or ())],
            separators=(",", ":"),
        )
        schema_json = json.dumps(resolved_schema, separators=(",", ":"))
        system_prompt = load_prompt_template("sql_system.md")
        user_template = load_prompt_template("sql_user.md")
        repair_template = load_prompt_template("sql_repair_user.md")

        initial_prompt = (
            user_template.replace("{user_question}", user_question.strip())
            .replace("{kpi_definitions}", kpi_json)
            .replace("{schema_json}", schema_json)
        )

        client = llm_client or create_llm_client()
        candidate: GeneratedSQL = client.generate_structured(
            system_prompt=system_prompt,
            user_prompt=initial_prompt,
            response_model=GeneratedSQL,
        )

        last_error: Exception | None = None
        total_attempts = 1 + max_repairs
        for attempt_idx in range(total_attempts):
            try:
                result = self.execute_sql(
                    candidate.sql,
                    allowed_tables=allowlist,
                    dataset_id=dataset_id,
                    user_question=user_question,
                    source="llm",
                    max_rows=max_rows,
                    timeout_seconds=timeout_seconds,
                )
                return result.model_copy(
                    update={"repaired": attempt_idx > 0, "attempts": attempt_idx + 1}
                )
            except (SQLValidationError, SQLExecutionError) as exc:
                last_error = exc
                logger.warning(f"SQL attempt {attempt_idx + 1}/{total_attempts} failed: {exc}")
                if attempt_idx >= max_repairs:
                    break

                repair_prompt = (
                    repair_template.replace("{user_question}", user_question.strip())
                    .replace("{schema_json}", schema_json)
                    .replace("{failed_sql}", candidate.sql)
                    .replace("{error_message}", str(exc))
                )
                candidate = client.generate_structured(
                    system_prompt=system_prompt,
                    user_prompt=repair_prompt,
                    response_model=GeneratedSQL,
                )

        assert last_error is not None
        raise last_error


def execute_sql(
    sql: str,
    *,
    duckdb_path: Path | None = None,
    audit_db_path: Path | None = None,
    allowed_tables: Mapping[str, Set[str]] | None = None,
    dataset_id: str | None = None,
    max_rows: int | None = None,
    timeout_seconds: float | None = None,
    analytics_only: bool = True,
) -> QueryResult:
    """Convenience helper executing validated DuckDB SQL via `SQLEngine`."""
    engine = SQLEngine(
        duckdb_path=duckdb_path,
        audit_db_path=audit_db_path,
        max_rows=max_rows,
        timeout_seconds=timeout_seconds,
    )
    return engine.execute_sql(
        sql,
        allowed_tables=allowed_tables,
        dataset_id=dataset_id,
        analytics_only=analytics_only,
    )


def _format_audit_summary(entries: list[Any]) -> list[dict[str, Any]]:
    """Serialize audit entries for downstream UI inspection."""
    return [e.model_dump() for e in entries]
