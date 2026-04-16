"""Query planner: SQL -> ExecutionPlan with schema validation at planning time."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum, auto

from ._duckdb_compat import create_connection, explain_query, register_arrow
from .catalog import DatasetCatalog
from .exceptions import CatalogError, QueryPlanError, QuerySyntaxError

logger = logging.getLogger(__name__)


class QueryType(Enum):
    """Classification of SQL query operations."""

    PARTITION_LOCAL = auto()
    AGGREGATE = auto()
    WINDOW = auto()
    JOIN = auto()
    ORDER_BY = auto()
    CTE = auto()
    DISTINCT = auto()


@dataclass(frozen=True)
class ExecutionPlan:
    """Immutable execution plan produced by the QueryPlanner."""

    sql: str
    query_types: frozenset[QueryType]
    tables_referenced: tuple[str, ...]
    explain_output: str
    has_aggregation: bool = False
    has_window: bool = False
    has_join: bool = False
    has_order_by: bool = False
    has_cte: bool = False
    has_limit: bool = False
    limit_value: int | None = None
    has_distinct: bool = False
    group_by_columns: tuple[str, ...] = ()
    join_tables: tuple[str, ...] = ()
    window_partition_keys: tuple[str, ...] = ()


class QueryPlanner:
    """Parse SQL and produce a distributed ExecutionPlan."""

    def __init__(self, catalog: DatasetCatalog) -> None:
        self._catalog = catalog

    def plan(self, sql: str) -> ExecutionPlan:
        """Analyze SQL and produce an ExecutionPlan.

        Args:
            sql: The SQL query string.

        Returns:
            An ExecutionPlan describing how to execute the query.

        Raises:
            QuerySyntaxError: If SQL has syntax errors.
            QueryPlanError: If columns or types don't match.
            CatalogError: If referenced tables are not registered.
        """
        tables = self._extract_tables(sql)
        self._validate_with_duckdb(sql, tables)
        explain_out = self._get_explain(sql, tables)
        qtypes = self._classify(sql)

        upper = sql.upper()
        has_limit = "LIMIT" in upper
        limit_val = self._extract_limit(sql) if has_limit else None
        group_cols = self._extract_group_by(sql)

        return ExecutionPlan(
            sql=sql,
            query_types=frozenset(qtypes),
            tables_referenced=tuple(tables),
            explain_output=explain_out,
            has_aggregation=QueryType.AGGREGATE in qtypes,
            has_window=QueryType.WINDOW in qtypes,
            has_join=QueryType.JOIN in qtypes,
            has_order_by=QueryType.ORDER_BY in qtypes,
            has_cte=QueryType.CTE in qtypes,
            has_limit=has_limit,
            limit_value=limit_val,
            has_distinct=QueryType.DISTINCT in qtypes,
            group_by_columns=tuple(group_cols),
            join_tables=tuple(tables) if QueryType.JOIN in qtypes else (),
            window_partition_keys=(),
        )

    def _extract_tables(self, sql: str) -> list[str]:
        """Find which registered tables are referenced in the SQL.

        Strips single-quoted string literals before scanning so that a table
        named ``employees`` does not match ``WHERE dept = 'employees'``.
        """
        known = set(self._catalog.list_tables())
        sql_no_literals = re.sub(r"'[^']*'", "''", sql)
        found = []
        for name in known:
            pattern = rf'\b{re.escape(name)}\b'
            if re.search(pattern, sql_no_literals, re.IGNORECASE):
                found.append(name)
        if not found:
            raise QueryPlanError(
                f"No registered tables found in SQL. "
                f"Available: {sorted(known)}"
            )
        return found

    def _validate_with_duckdb(self, sql: str, tables: list[str]) -> None:
        """Create schema-only DuckDB and EXPLAIN to validate references."""
        import pyarrow as pa
        conn = create_connection()
        try:
            for name in tables:
                schema = self._catalog.get_schema(name)
                empty = pa.table(
                    {f.name: pa.array([], type=f.type) for f in schema}
                )
                register_arrow(conn, name, empty)
            conn.execute(f"EXPLAIN {sql}")
        except Exception as e:
            err = str(e).lower()
            if "catalog" in err or "not found" in err or "does not exist" in err:
                raise CatalogError(f"Table/column not found: {e}") from e
            if "binder" in err or "column" in err or "type" in err:
                raise QueryPlanError(f"Column or type error: {e}") from e
            if "parser" in err or "syntax" in err:
                raise QuerySyntaxError(f"SQL syntax error: {e}") from e
            raise QueryPlanError(f"Planning failed: {e}") from e
        finally:
            conn.close()

    def _get_explain(self, sql: str, tables: list[str]) -> str:
        """Get DuckDB EXPLAIN output for the query."""
        import pyarrow as pa
        conn = create_connection()
        try:
            for name in tables:
                schema = self._catalog.get_schema(name)
                empty = pa.table(
                    {f.name: pa.array([], type=f.type) for f in schema}
                )
                register_arrow(conn, name, empty)
            return explain_query(conn, sql)
        except Exception:
            return "(explain unavailable)"
        finally:
            conn.close()

    def _classify(self, sql: str) -> set[QueryType]:
        """Classify the SQL into one or more QueryTypes."""
        upper = sql.upper()
        types: set[QueryType] = set()

        if re.search(r'\bGROUP\s+BY\b', upper):
            types.add(QueryType.AGGREGATE)
        agg_fns = r'\b(COUNT|SUM|AVG|MIN|MAX|STDDEV|VARIANCE)\s*\('
        if re.search(agg_fns, upper) and QueryType.AGGREGATE not in types:
            types.add(QueryType.AGGREGATE)

        if re.search(r'\bOVER\s*\(', upper):
            types.add(QueryType.WINDOW)
        if re.search(r'\bJOIN\b', upper):
            types.add(QueryType.JOIN)
        if re.search(r'\bORDER\s+BY\b', upper):
            types.add(QueryType.ORDER_BY)
        if re.search(r'\bWITH\b', upper) and re.search(r'\bAS\s*\(', upper):
            types.add(QueryType.CTE)
        if re.search(r'\bDISTINCT\b', upper):
            types.add(QueryType.DISTINCT)

        if not types:
            types.add(QueryType.PARTITION_LOCAL)
        return types

    def _extract_limit(self, sql: str) -> int | None:
        """Extract the LIMIT value from SQL, if present."""
        m = re.search(r'\bLIMIT\s+(\d+)', sql, re.IGNORECASE)
        return int(m.group(1)) if m else None

    def _extract_group_by(self, sql: str) -> list[str]:
        """Extract GROUP BY column names from SQL."""
        m = re.search(
            r'\bGROUP\s+BY\s+(.+?)(?:\bHAVING\b|\bORDER\b|\bLIMIT\b|$)',
            sql, re.IGNORECASE | re.DOTALL,
        )
        if not m:
            return []
        cols_str = m.group(1).strip().rstrip(";")
        return [c.strip() for c in cols_str.split(",") if c.strip()]
