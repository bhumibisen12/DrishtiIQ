"""Dataset loaders for CSV, multi-sheet Excel, Parquet, and SQLAlchemy databases."""

from __future__ import annotations

import csv
import io
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import chardet
import pandas as pd
from sqlalchemy import MetaData, Table, create_engine, inspect, select
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

from drishtiiq.data.models import IngestionError, IngestionResult
from drishtiiq.logging_setup import get_logger
from drishtiiq.settings import get_settings

logger = get_logger(__name__)

_CANDIDATE_DELIMITERS: tuple[str, ...] = (",", ";", "\t", "|")
_NUMERIC_PATTERN = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")


def _sanitize_identifier(name: str, fallback: str = "dataset") -> str:
    """Convert an arbitrary string into a safe filesystem/table identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_-")
    return cleaned or fallback


def _generate_dataset_id(source_name: str) -> str:
    """Build a unique dataset identifier from a source stem and random suffix."""
    stem = _sanitize_identifier(Path(source_name).stem, fallback="dataset")[:40]
    return f"{stem}_{uuid.uuid4().hex[:8]}"


def _validate_file_path(
    file_path: Path,
    allowed_extensions: tuple[str, ...],
    max_size_bytes: int,
) -> str:
    """Validate file existence, extension allowlist, and size bounds."""
    if not file_path.exists() or not file_path.is_file():
        raise IngestionError(f"Input file does not exist: {file_path}")

    ext = file_path.suffix.lower()
    normalized_allowlist = {e.lower() for e in allowed_extensions}
    if ext not in normalized_allowlist:
        raise IngestionError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(normalized_allowlist)}"
        )

    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        raise IngestionError(f"Input file is empty: {file_path}")
    if size_bytes > max_size_bytes:
        raise IngestionError(
            f"File size ({size_bytes} bytes) exceeds limit ({max_size_bytes} bytes)."
        )
    return ext


def _prepare_immutable_raw_dir(raw_root: Path, dataset_id: str) -> tuple[str, Path]:
    """Create a fresh immutable directory at `raw_root / dataset_id`."""
    safe_id = _sanitize_identifier(dataset_id, fallback="dataset")
    resolved_root = raw_root.resolve()
    target_dir = (resolved_root / safe_id).resolve()
    if not target_dir.is_relative_to(resolved_root) or target_dir == resolved_root:
        raise IngestionError(f"Invalid raw dataset path outside root: {target_dir}")
    if target_dir.exists():
        raise IngestionError(f"Raw dataset directory already exists and is immutable: {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=False)
    return safe_id, target_dir


def _normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to unique, stripped strings without mutating caller data."""
    normalized = df.copy()
    seen: dict[str, int] = {}
    new_columns: list[str] = []

    for idx, col in enumerate(normalized.columns):
        raw_name = "" if pd.isna(col) else str(col).strip()
        if not raw_name or raw_name.lower().startswith("unnamed:"):
            raw_name = f"column_{idx}"
        count = seen.get(raw_name, 0)
        seen[raw_name] = count + 1
        new_columns.append(raw_name if count == 0 else f"{raw_name}_{count}")

    normalized.columns = new_columns
    return normalized


def _write_immutable_parquet(df: pd.DataFrame, target_path: Path) -> Path:
    """Write a DataFrame to an immutable Parquet file."""
    if target_path.exists():
        raise IngestionError(f"Target raw Parquet file already exists: {target_path}")
    cleaned = _normalize_dataframe_columns(df)
    cleaned.to_parquet(target_path, index=False, engine="pyarrow")
    return target_path


def _detect_encoding(raw_bytes: bytes) -> str:
    """Detect text encoding from raw file bytes."""
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"

    detection = chardet.detect(raw_bytes[:65_536])
    candidate = detection.get("encoding")
    confidence = float(detection.get("confidence") or 0.0)

    if candidate and confidence >= 0.6:
        try:
            raw_bytes.decode(candidate)
            return candidate
        except UnicodeDecodeError:
            pass

    for fallback in ("utf-8", "cp1252", "latin-1"):
        try:
            raw_bytes.decode(fallback)
            return fallback
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _detect_delimiter(sample_lines: list[str]) -> str:
    """Infer the most consistent CSV delimiter across non-empty sample lines."""
    non_empty = [line for line in sample_lines if line.strip()]
    if not non_empty:
        return ","

    best_delimiter = ","
    best_score: tuple[int, float, int] = (-1, -1.0, -1)

    for delim in _CANDIDATE_DELIMITERS:
        widths: list[int] = []
        for line in non_empty[:30]:
            parsed = next(csv.reader([line], delimiter=delim))
            widths.append(len(parsed))

        multi_col_widths = [w for w in widths if w >= 2]
        if not multi_col_widths:
            continue

        modal_width, modal_freq = Counter(multi_col_widths).most_common(1)[0]
        consistency = modal_freq / len(non_empty[:30])
        score = (1 if modal_width >= 2 else 0, consistency, modal_width)
        if score > best_score:
            best_score = score
            best_delimiter = delim

    if best_score[0] > 0:
        return best_delimiter

    try:
        sniffed = csv.Sniffer().sniff(
            "\n".join(non_empty[:10]), delimiters="".join(_CANDIDATE_DELIMITERS)
        )
        return sniffed.delimiter
    except csv.Error:
        return ","


def _is_numeric_token(value: Any) -> bool:
    """Return True when a cell value looks like a pure number."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        return True
    text = str(value).strip()
    return bool(text and _NUMERIC_PATTERN.match(text))


def _is_year_token(value: Any) -> bool:
    """Return True when a cell looks like a standalone 4-digit year header (e.g. 2024)."""
    text = str(value).strip()
    return bool(re.fullmatch(r"(19\d{2}|20\d{2}|2100)", text))


def _row_looks_like_data(rows: list[list[Any]], candidate_idx: int) -> bool:
    """Heuristic check returning True when `rows[candidate_idx]` looks like data, not headers."""
    candidate = rows[candidate_idx]
    trimmed = [
        str(cell).strip()
        for cell in candidate
        if cell is not None
        and not (isinstance(cell, float) and pd.isna(cell))
        and str(cell).strip() != ""
    ]
    if not trimmed:
        return True

    # Pure non-year numbers (e.g. IDs like 22 or prices like 49900) strongly indicate data rows.
    for val in trimmed:
        if _is_numeric_token(val) and not _is_year_token(val):
            return True

    # Very long prose/descriptions (e.g. product titles > 60 chars) indicate data rows.
    if any(len(val) > 60 for val in trimmed):
        return True

    # Compare against subsequent rows: repeated identical cell values in the same column
    # (e.g. "Intel", "DDR4 RAM", "8 GB") indicate categorical data rather than column names.
    following = rows[candidate_idx + 1 : candidate_idx + 15]
    if following:
        col_count = len(candidate)
        for col_idx in range(col_count):
            raw = candidate[col_idx]
            if raw is None or (isinstance(raw, float) and pd.isna(raw)):
                continue
            cell_str = str(raw).strip()
            if not cell_str:
                continue
            for next_row in following:
                if col_idx < len(next_row):
                    next_raw = next_row[col_idx]
                    is_valid = next_raw is not None and not (
                        isinstance(next_raw, float) and pd.isna(next_raw)
                    )
                    if is_valid and str(next_raw).strip() == cell_str:
                        return True

    return False


def _detect_header_row(
    rows: list[list[Any]],
    *,
    has_header: bool | None = None,
) -> int | None:
    """Return the 0-based header row index, or `None` when the table is headerless."""
    if not rows:
        return None if has_header is False else 0

    non_empty_counts: list[int] = []
    for row in rows[:25]:
        non_empty = sum(1 for cell in row if cell is not None and str(cell).strip() != "")
        non_empty_counts.append(non_empty)

    multi_counts = [c for c in non_empty_counts if c >= 2]
    target_width = (
        Counter(multi_counts).most_common(1)[0][0]
        if multi_counts
        else max(non_empty_counts, default=1)
    )

    if has_header is False:
        return None

    best_idx: int | None = None
    best_score = -1.0
    fallback_idx = 0
    fallback_score = -1.0
    for idx, row in enumerate(rows[:25]):
        trimmed = [
            str(cell).strip()
            for cell in row
            if cell is not None
            and not (isinstance(cell, float) and pd.isna(cell))
            and str(cell).strip() != ""
        ]
        if len(trimmed) < max(1, target_width - 1):
            continue

        non_numeric_ratio = sum(1 for val in trimmed if not _is_numeric_token(val)) / len(trimmed)
        uniqueness_ratio = len(set(trimmed)) / len(trimmed)
        width_match = 1.0 if len(trimmed) == target_width else 0.5
        score = width_match * 2.0 + non_numeric_ratio + uniqueness_ratio
        if score > fallback_score:
            fallback_score = score
            fallback_idx = idx
        if has_header is None and _row_looks_like_data(rows, idx):
            continue
        if score > best_score:
            best_score = score
            best_idx = idx

    if has_header is True:
        return fallback_idx
    return best_idx


def _ingest_csv(
    file_path: Path,
    raw_dir: Path,
    *,
    has_header: bool | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Parse a CSV file using detected encoding, delimiter, and header row."""
    raw_bytes = file_path.read_bytes()
    encoding = _detect_encoding(raw_bytes)
    text = raw_bytes.decode(encoding)

    physical_lines = text.splitlines()
    indexed_non_empty = [(idx, line) for idx, line in enumerate(physical_lines) if line.strip()]
    if not indexed_non_empty:
        raise IngestionError(f"CSV file contains no readable rows: {file_path}")

    sample_texts = [line for _, line in indexed_non_empty[:30]]
    delimiter = _detect_delimiter(sample_texts)

    parsed_sample: list[list[Any]] = [
        next(csv.reader([line], delimiter=delimiter)) for line in sample_texts
    ]
    relative_header_idx = _detect_header_row(parsed_sample, has_header=has_header)

    if relative_header_idx is None:
        widths = [len(row) for row in parsed_sample]
        multi_widths = [w for w in widths if w >= 2]
        target_width = Counter(multi_widths).most_common(1)[0][0] if multi_widths else widths[0]
        first_data_rel = next(
            (i for i, row in enumerate(parsed_sample) if len(row) >= max(1, target_width - 1)),
            0,
        )
        physical_start_idx = indexed_non_empty[first_data_rel][0]
        df = pd.read_csv(
            io.StringIO(text),
            sep=delimiter,
            header=None,
            skiprows=physical_start_idx,
            skip_blank_lines=True,
        )
        df.columns = [f"column_{i}" for i in range(len(df.columns))]
        physical_header_idx: int | None = None
    else:
        physical_header_idx = indexed_non_empty[relative_header_idx][0]
        df = pd.read_csv(
            io.StringIO(text),
            sep=delimiter,
            header=0,
            skiprows=physical_header_idx,
            skip_blank_lines=True,
        )
    if df.empty and len(df.columns) == 0:
        raise IngestionError(f"CSV produced an empty table: {file_path}")

    parquet_path = _write_immutable_parquet(df, raw_dir / "data.parquet")
    metadata = {
        "encoding": encoding,
        "delimiter": delimiter,
        "has_header": physical_header_idx is not None,
        "header_row": physical_header_idx,
        "tables": {
            "data": {"rows": int(len(df)), "columns": int(len(df.columns))},
        },
    }
    return {"data": parquet_path}, metadata


def _parse_excel_sheet(
    raw_sheet: pd.DataFrame,
    *,
    has_header: bool | None = None,
) -> tuple[pd.DataFrame, int | None] | None:
    """Detect header row in a raw Excel sheet and return cleaned DataFrame."""
    trimmed = raw_sheet.dropna(how="all").dropna(axis=1, how="all")
    if trimmed.empty:
        return None

    rows = trimmed.values.tolist()
    rel_header_idx = _detect_header_row(rows, has_header=has_header)
    if rel_header_idx is None:
        df = pd.DataFrame(rows, columns=[f"column_{i}" for i in range(trimmed.shape[1])])
        df = df.dropna(how="all").reset_index(drop=True)
        return df, None

    header_values = rows[rel_header_idx]
    data_rows = rows[rel_header_idx + 1 :]
    df = pd.DataFrame(data_rows, columns=header_values)
    df = df.dropna(how="all").reset_index(drop=True)
    return df, int(trimmed.index[rel_header_idx])


def _ingest_excel(
    file_path: Path,
    raw_dir: Path,
    sheet_names: list[str] | None = None,
    *,
    has_header: bool | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Ingest one or more sheets from an XLSX workbook as separate Parquet files."""
    with pd.ExcelFile(file_path, engine="openpyxl") as excel_file:
        available_sheets = list(excel_file.sheet_names)
        if not available_sheets:
            raise IngestionError(f"Excel workbook has no sheets: {file_path}")

        target_sheets = sheet_names if sheet_names is not None else available_sheets
        missing = [s for s in target_sheets if s not in available_sheets]
        if missing:
            raise IngestionError(f"Requested Excel sheets not found: {missing}")

        tables: dict[str, Path] = {}
        sheet_meta: dict[str, Any] = {}
        used_names: set[str] = set()

        for sheet in target_sheets:
            raw_df = excel_file.parse(sheet_name=sheet, header=None)
            parsed = _parse_excel_sheet(raw_df, has_header=has_header)
            if parsed is None:
                logger.warning(f"Skipping empty Excel sheet '{sheet}' in {file_path.name}")
                continue

            df, header_row = parsed
            safe_sheet = _sanitize_identifier(sheet, fallback="sheet")
            while safe_sheet in used_names:
                safe_sheet = f"{safe_sheet}_dup"
            used_names.add(safe_sheet)

            parquet_path = _write_immutable_parquet(df, raw_dir / f"{safe_sheet}.parquet")
            tables[safe_sheet] = parquet_path
            sheet_meta[safe_sheet] = {
                "original_sheet": sheet,
                "has_header": header_row is not None,
                "header_row": header_row,
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
            }

    if not tables:
        raise IngestionError(f"No non-empty sheets found in Excel file: {file_path}")

    return tables, {"sheets": sheet_meta}


def _ingest_parquet(
    file_path: Path,
    raw_dir: Path,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Ingest an existing Parquet file into the immutable raw store."""
    df = pd.read_parquet(file_path, engine="pyarrow")
    if len(df.columns) == 0:
        raise IngestionError(f"Parquet file has no columns: {file_path}")

    parquet_path = _write_immutable_parquet(df, raw_dir / "data.parquet")
    metadata = {
        "tables": {
            "data": {"rows": int(len(df)), "columns": int(len(df.columns))},
        },
    }
    return {"data": parquet_path}, metadata


def ingest_file(
    file_path: str | Path,
    *,
    dataset_id: str | None = None,
    raw_root: Path | None = None,
    max_size_bytes: int | None = None,
    allowed_extensions: tuple[str, ...] | None = None,
    sheet_names: list[str] | None = None,
    has_header: bool | None = None,
) -> IngestionResult:
    """Ingest a CSV, XLSX, or Parquet file into immutable raw Parquet storage."""
    settings = get_settings()
    path = Path(file_path)
    ext = _validate_file_path(
        path,
        allowed_extensions=allowed_extensions or settings.allowed_extensions,
        max_size_bytes=max_size_bytes
        if max_size_bytes is not None
        else settings.max_file_size_bytes,
    )

    resolved_id = dataset_id or _generate_dataset_id(path.name)
    safe_id, raw_dir = _prepare_immutable_raw_dir(raw_root or settings.raw_data_dir, resolved_id)

    logger.info(f"Ingesting file '{path.name}' as dataset '{safe_id}'")

    if ext == ".csv":
        source_type = "csv"
        tables, metadata = _ingest_csv(path, raw_dir, has_header=has_header)
    elif ext == ".xlsx":
        source_type = "excel"
        tables, metadata = _ingest_excel(
            path, raw_dir, sheet_names=sheet_names, has_header=has_header
        )
    elif ext == ".parquet":
        source_type = "parquet"
        tables, metadata = _ingest_parquet(path, raw_dir)
    else:  # pragma: no cover - guarded by _validate_file_path
        raise IngestionError(f"Unsupported extension: {ext}")

    return IngestionResult(
        dataset_id=safe_id,
        source_type=source_type,
        source_name=path.name,
        raw_dir=raw_dir,
        tables=tables,
        metadata=metadata,
    )


def ingest_database(
    sqlalchemy_url: str,
    tables: list[str] | None = None,
    *,
    dataset_id: str | None = None,
    raw_root: Path | None = None,
    row_limit: int | None = None,
) -> IngestionResult:
    """Ingest one or more tables from a SQLAlchemy database into immutable Parquet."""
    if not sqlalchemy_url or not sqlalchemy_url.strip():
        raise IngestionError("SQLAlchemy connection URL must not be empty.")

    settings = get_settings()
    try:
        parsed_url = make_url(sqlalchemy_url)
    except Exception as exc:
        raise IngestionError(f"Invalid SQLAlchemy URL: {exc}") from exc

    safe_url_label = parsed_url.render_as_string(hide_password=True)
    resolved_id = dataset_id or _generate_dataset_id(parsed_url.database or "database")
    safe_id = _sanitize_identifier(resolved_id, fallback="dataset")
    target_root = raw_root or settings.raw_data_dir

    logger.info(f"Ingesting database '{safe_url_label}' as dataset '{safe_id}'")

    engine = create_engine(sqlalchemy_url)
    try:
        inspector = inspect(engine)
        available_tables = inspector.get_table_names()
        if not available_tables:
            raise IngestionError("No tables found in the connected database.")

        target_tables = tables if tables is not None else available_tables
        missing = [t for t in target_tables if t not in available_tables]
        if missing:
            raise IngestionError(f"Requested database tables not found: {missing}")

        safe_id, raw_dir = _prepare_immutable_raw_dir(target_root, safe_id)
        persisted: dict[str, Path] = {}
        table_meta: dict[str, Any] = {}
        reflection_meta = MetaData()

        with engine.connect() as conn:
            for table_name in target_tables:
                sa_table = Table(table_name, reflection_meta, autoload_with=engine)
                stmt = select(sa_table)
                if row_limit is not None:
                    stmt = stmt.limit(row_limit)

                df = pd.read_sql(stmt, con=conn)
                safe_table = _sanitize_identifier(table_name, fallback="table")
                parquet_path = _write_immutable_parquet(df, raw_dir / f"{safe_table}.parquet")
                persisted[safe_table] = parquet_path
                table_meta[safe_table] = {
                    "source_table": table_name,
                    "rows": int(len(df)),
                    "columns": int(len(df.columns)),
                }
    except SQLAlchemyError as exc:
        raise IngestionError(f"Database ingestion failed: {exc}") from exc
    finally:
        engine.dispose()

    return IngestionResult(
        dataset_id=safe_id,
        source_type="database",
        source_name=safe_url_label,
        raw_dir=raw_dir,
        tables=persisted,
        metadata={"tables": table_meta},
    )
