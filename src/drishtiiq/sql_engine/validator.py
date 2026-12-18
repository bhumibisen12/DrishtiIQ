"""SQL AST validation using sqlglot (SELECT-only, allowlist, row limit)."""

from __future__ import annotations

from collections.abc import Mapping, Set
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

from drishtiiq.logging_setup import get_logger
from drishtiiq.sql_engine.models import SQLValidationError

logger = get_logger(__name__)

_FORBIDDEN_NODE_NAMES: tuple[str, ...] = (
    "Drop",
    "Delete",
    "Insert",
    "Update",
    "Alter",
    "Create",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Copy",
    "Export",
    "LoadData",
    "Merge",
    "TruncateTable",
    "Grant",
    "Revoke",
    "Transaction",
    "Commit",
    "Rollback",
    "Set",
    "Use",
    "Describe",
    "Show",
    "Analyze",
    "Vacuum",
    "Into",
    "ReadCSV",
)

_FORBIDDEN_NODE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    node_cls
    for name in _FORBIDDEN_NODE_NAMES
    if (node_cls := getattr(exp, name, None)) is not None and isinstance(node_cls, type)
)

_BLOCKED_FUNCTIONS: frozenset[str] = frozenset(
    {
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_ndjson",
        "read_ndjson_auto",
        "read_text",
        "read_blob",
        "read_xlsx",
        "parquet_scan",
        "csv_scan",
        "sqlite_scan",
        "postgres_scan",
        "mysql_scan",
        "iceberg_scan",
        "delta_scan",
        "glob",
        "copy",
        "attach",
        "detach",
        "pragma",
        "pragma_table_info",
        "duckdb_settings",
        "duckdb_secrets",
        "duckdb_extensions",
        "duckdb_databases",
        "duckdb_tables",
        "duckdb_columns",
        "duckdb_views",
        "duckdb_functions",
        "current_setting",
        "set_config",
        "getenv",
        "system",
        "install_extension",
        "load_extension",
        "http_get",
        "http_post",
        "version",
    }
)


def normalize_allowlist(allowed_tables: Mapping[str, Set[str]]) -> dict[str, set[str]]:
    """Normalize table and column allowlist keys to lowercase for validation."""
    return {
        str(table).strip().lower(): {str(col).strip().lower() for col in cols}
        for table, cols in allowed_tables.items()
    }


def _check_no_comments(sql: str, root: exp.Expression) -> None:
    """Reject any SQL line or block comments outside string literals."""
    try:
        tokens = sqlglot.tokenize(sql, read="duckdb")
    except TokenError as exc:
        raise SQLValidationError(f"SQL tokenization failed: {exc}") from exc

    if any(tok.comments for tok in tokens) or any(node.comments for node in root.walk()):
        raise SQLValidationError("SQL comments are not permitted.")


def _check_ast_safety(root: exp.Expression) -> None:
    """Ensure root is a single SELECT/set query with no DDL/DML or file/system functions."""
    allowed_roots = (exp.Select, exp.Union, exp.Intersect, exp.Except)
    if not isinstance(root, allowed_roots):
        raise SQLValidationError(
            f"Only SELECT/WITH statements are permitted (got {type(root).__name__})."
        )

    for node in root.walk():
        if _FORBIDDEN_NODE_TYPES and isinstance(node, _FORBIDDEN_NODE_TYPES):
            raise SQLValidationError(f"Forbidden SQL operation detected: {type(node).__name__}.")

        if isinstance(node, exp.Select) and node.args.get("into") is not None:
            raise SQLValidationError("SELECT INTO statements are not permitted.")

        if isinstance(node, exp.Table):
            if isinstance(node.this, exp.Literal):
                raise SQLValidationError("Direct file-path table references are not permitted.")
            if not isinstance(node.this, exp.Identifier):
                raise SQLValidationError("Non-identifier table expressions are not permitted.")

        if isinstance(node, exp.Anonymous):
            fn_name = node.name.strip().lower()
            _assert_allowed_function(fn_name)
        elif isinstance(node, exp.Func):
            fn_name = node.sql_name().strip().lower()
            _assert_allowed_function(fn_name)


def _assert_allowed_function(fn_name: str) -> None:
    """Reject file, extension, metadata, and system functions."""
    if (
        fn_name in _BLOCKED_FUNCTIONS
        or fn_name.startswith(("read_", "duckdb_", "pragma_"))
        or fn_name.endswith("_scan")
    ):
        raise SQLValidationError(f"Blocked SQL function: '{fn_name}'.")


def _extract_projected_columns(
    query: exp.Expression,
    allowed_map: dict[str, set[str]],
    derived_sources: dict[str, set[str]],
) -> set[str]:
    """Infer output column names exposed by a subquery or CTE."""
    if isinstance(query, exp.Subquery):
        return _extract_projected_columns(query.this, allowed_map, derived_sources)
    if isinstance(query, exp.Union | exp.Intersect | exp.Except):
        return _extract_projected_columns(query.left, allowed_map, derived_sources)
    if not isinstance(query, exp.Select):
        return set()

    projected: set[str] = set()
    for expr in query.expressions:
        if isinstance(expr, exp.Star):
            for tbl in _direct_from_tables(query):
                t_name = tbl.name.lower()
                if t_name in allowed_map:
                    projected.update(allowed_map[t_name])
                elif t_name in derived_sources:
                    projected.update(derived_sources[t_name])
        elif isinstance(expr, exp.Alias) and expr.alias:
            projected.add(expr.alias.lower())
        elif isinstance(expr, exp.Column) and expr.name:
            projected.add(expr.name.lower())
        elif expr.alias_or_name:
            projected.add(expr.alias_or_name.lower())
    return projected


def _direct_from_tables(select_node: exp.Select) -> list[exp.Table]:
    """Return direct `exp.Table` nodes from a Select's FROM and JOIN clauses."""
    tables: list[exp.Table] = []
    from_clause = select_node.args.get("from_") or select_node.args.get("from")
    if isinstance(from_clause, exp.From) and isinstance(from_clause.this, exp.Table):
        tables.append(from_clause.this)
    for join in select_node.args.get("joins") or ():
        if isinstance(join, exp.Join) and isinstance(join.this, exp.Table):
            tables.append(join.this)
    return tables


def _direct_subqueries(select_node: exp.Select) -> list[exp.Subquery]:
    """Return direct `exp.Subquery` nodes in a Select's FROM and JOIN clauses."""
    subqueries: list[exp.Subquery] = []
    from_clause = select_node.args.get("from_") or select_node.args.get("from")
    if isinstance(from_clause, exp.From) and isinstance(from_clause.this, exp.Subquery):
        subqueries.append(from_clause.this)
    for join in select_node.args.get("joins") or ():
        if isinstance(join, exp.Join) and isinstance(join.this, exp.Subquery):
            subqueries.append(join.this)
    return subqueries


def _validate_select_scope(
    select_node: exp.Select,
    allowed_map: dict[str, set[str]],
    cte_cols: dict[str, set[str]],
    outer_sources: dict[str, set[str]],
) -> None:
    """Validate table and column references within a single Select AST node."""
    scope_sources: dict[str, set[str]] = dict(outer_sources)
    alias_to_cols: dict[str, set[str]] = {}

    for tbl in _direct_from_tables(select_node):
        if tbl.db or tbl.catalog:
            raise SQLValidationError(
                f"Cross-schema/database table references are not permitted: '{tbl.sql()}'."
            )
        tbl_name = tbl.name.lower()
        if tbl_name in cte_cols:
            cols = cte_cols[tbl_name]
        elif tbl_name in allowed_map:
            cols = allowed_map[tbl_name]
        else:
            raise SQLValidationError(f"Table '{tbl.name}' is not in the allowlist.")

        alias = (tbl.alias or tbl.name).lower()
        scope_sources[alias] = cols
        alias_to_cols[alias] = cols
        alias_to_cols[tbl_name] = cols

    for sub in _direct_subqueries(select_node):
        sub_cols = _extract_projected_columns(sub.this, allowed_map, cte_cols)
        if sub.alias:
            sub_alias = sub.alias.lower()
            scope_sources[sub_alias] = sub_cols
            alias_to_cols[sub_alias] = sub_cols

    # Validate nested expressions/subqueries in this Select before checking outer aliases
    select_aliases = {
        expr.alias.lower()
        for expr in select_node.expressions
        if isinstance(expr, exp.Alias) and expr.alias
    }
    available_unqualified = set(select_aliases)
    for cols in scope_sources.values():
        available_unqualified.update(cols)

    # Walk direct column references belonging to this Select (stop at child Select/Subquery)
    _walk_columns_in_scope(select_node, alias_to_cols, available_unqualified, scope_sources)

    # Recurse into child queries inside FROM/JOIN/WHERE/etc.
    for child in select_node.iter_expressions():
        if isinstance(child, exp.With):
            continue
        _validate_query_tree(child, allowed_map, cte_cols, scope_sources)


def _walk_columns_in_scope(
    node: exp.Expression,
    alias_to_cols: dict[str, set[str]],
    available_unqualified: set[str],
    scope_sources: dict[str, set[str]],
) -> None:
    """Validate column nodes directly owned by the current Select scope."""
    for child in node.iter_expressions():
        if isinstance(child, exp.Select | exp.Subquery | exp.With | exp.CTE):
            continue
        if isinstance(child, exp.Column):
            if isinstance(child.this, exp.Star):
                continue
            col_name = child.name.lower()
            if child.table:
                tbl_key = child.table.lower()
                valid_cols = alias_to_cols.get(tbl_key) or scope_sources.get(tbl_key)
                if valid_cols is None:
                    raise SQLValidationError(
                        f"Unknown table/alias '{child.table}' for column '{child.name}'."
                    )
                if col_name not in valid_cols:
                    raise SQLValidationError(
                        f"Column '{child.table}.{child.name}' is not in the allowlist."
                    )
            elif col_name not in available_unqualified:
                raise SQLValidationError(f"Column '{child.name}' is not in the allowlist.")
        else:
            _walk_columns_in_scope(child, alias_to_cols, available_unqualified, scope_sources)


def _validate_query_tree(
    node: exp.Expression,
    allowed_map: dict[str, set[str]],
    cte_cols: dict[str, set[str]],
    outer_sources: dict[str, set[str]],
) -> None:
    """Recursively validate CTEs, set operations, and nested Select scopes."""
    if isinstance(node, exp.Select):
        local_cte_cols = dict(cte_cols)
        with_clause = node.args.get("with_") or node.args.get("with")
        if isinstance(with_clause, exp.With):
            for cte in with_clause.expressions:
                if isinstance(cte, exp.CTE):
                    _validate_query_tree(cte.this, allowed_map, local_cte_cols, outer_sources)
                    if cte.alias_or_name:
                        local_cte_cols[cte.alias_or_name.lower()] = _extract_projected_columns(
                            cte.this, allowed_map, local_cte_cols
                        )
        _validate_select_scope(node, allowed_map, local_cte_cols, outer_sources)
        return

    if isinstance(node, exp.Union | exp.Intersect | exp.Except):
        _validate_query_tree(node.left, allowed_map, cte_cols, outer_sources)
        _validate_query_tree(node.right, allowed_map, cte_cols, outer_sources)
        return

    for child in node.iter_expressions():
        _validate_query_tree(child, allowed_map, cte_cols, outer_sources)


def _enforce_row_limit(root: exp.Expression, max_rows: int) -> None:
    """Ensure the top-level query has a bounded LIMIT <= `max_rows`."""
    limit_node = root.args.get("limit")
    if limit_node is None:
        root.set("limit", exp.Limit(expression=exp.Literal.number(max_rows)))
        return

    limit_expr = limit_node.expression if isinstance(limit_node, exp.Limit) else None
    if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
        requested = int(limit_expr.this)
        if requested <= 0:
            raise SQLValidationError("LIMIT must be a positive integer.")
        if requested > max_rows:
            limit_node.set("expression", exp.Literal.number(max_rows))
        return

    raise SQLValidationError("LIMIT must be a positive integer literal.")


def validate_sql(
    sql: str,
    *,
    allowed_tables: Mapping[str, Set[str]],
    max_rows: int = 10_000,
) -> str:
    """Validate candidate DuckDB SQL via sqlglot AST checks and return safe SQL with LIMIT."""
    if not sql or not sql.strip():
        raise SQLValidationError("SQL query must not be empty.")
    if not allowed_tables:
        raise SQLValidationError("Table allowlist must not be empty.")

    allowed_map = normalize_allowlist(allowed_tables)

    try:
        parsed = sqlglot.parse(sql, read="duckdb")
    except ParseError as exc:
        raise SQLValidationError(f"SQL syntax error: {exc}") from exc

    statements: list[Any] = [stmt for stmt in parsed if stmt is not None]
    if len(statements) != 1:
        raise SQLValidationError("Only a single SQL statement is permitted.")

    root: exp.Expression = statements[0]
    _check_no_comments(sql, root)
    _check_ast_safety(root)
    _validate_query_tree(root, allowed_map=allowed_map, cte_cols={}, outer_sources={})
    _enforce_row_limit(root, max_rows=max_rows)

    safe_sql = root.sql(dialect="duckdb")
    logger.debug(f"Validated SQL: {safe_sql}")
    return safe_sql
