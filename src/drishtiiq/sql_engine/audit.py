"""SQLite audit logger recording every SQL validation and execution attempt."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from drishtiiq.logging_setup import get_logger
from drishtiiq.sql_engine.models import AuditLogEntry

logger = get_logger(__name__)

_CREATE_AUDIT_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS query_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    dataset_id TEXT,
    user_question TEXT,
    source TEXT NOT NULL,
    raw_sql TEXT NOT NULL,
    executed_sql TEXT,
    status TEXT NOT NULL,
    row_count INTEGER,
    execution_time_ms REAL,
    error_message TEXT
)
"""


class QueryAuditLogger:
    """Thread-safe SQLite audit store for DrishtiIQ SQL queries."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=10.0)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(_CREATE_AUDIT_TABLE_SQL)
            conn.commit()

    def record(
        self,
        *,
        source: str,
        raw_sql: str,
        status: str,
        dataset_id: str | None = None,
        user_question: str | None = None,
        executed_sql: str | None = None,
        row_count: int | None = None,
        execution_time_ms: float | None = None,
        error_message: str | None = None,
    ) -> int:
        """Persist an audit row in SQLite and return its inserted ID."""
        ts = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO query_audit_log (
                    timestamp, dataset_id, user_question, source, raw_sql,
                    executed_sql, status, row_count, execution_time_ms, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    dataset_id,
                    user_question,
                    source,
                    raw_sql,
                    executed_sql,
                    status,
                    row_count,
                    execution_time_ms,
                    error_message,
                ),
            )
            conn.commit()
            row_id = int(cursor.lastrowid or 0)
        logger.debug(f"Recorded SQL audit entry #{row_id} (status={status}, source={source})")
        return row_id

    def list_entries(
        self,
        *,
        limit: int = 100,
        dataset_id: str | None = None,
    ) -> list[AuditLogEntry]:
        """Retrieve recent audit log entries ordered newest first."""
        query = (
            "SELECT id, timestamp, dataset_id, user_question, source, raw_sql, "
            "executed_sql, status, row_count, execution_time_ms, error_message "
            "FROM query_audit_log"
        )
        params: list[object] = []
        if dataset_id is not None:
            query += " WHERE dataset_id = ?"
            params.append(dataset_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            AuditLogEntry(
                audit_id=row[0],
                timestamp=row[1],
                dataset_id=row[2],
                user_question=row[3],
                source=row[4],
                raw_sql=row[5],
                executed_sql=row[6],
                status=row[7],
                row_count=row[8],
                execution_time_ms=row[9],
                error_message=row[10],
            )
            for row in rows
        ]
