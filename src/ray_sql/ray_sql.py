"""RaySQL — user-facing API for SQL over Ray Datasets."""
from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

from ._dialect_validator import list_functions, reject_non_select, validate_dialect
from ._duckdb_compat import get_duckdb_version, validate_workers_remote
from .catalog import DatasetCatalog
from .configs import QueryConfig
from .exceptions import QueryError
from .executor import QueryExecutor
from .planner import QueryPlanner

if TYPE_CHECKING:
    import pyarrow as pa
    import ray.data

logger = logging.getLogger(__name__)


class RaySQL:
    """SQL query engine for Ray Datasets backed by in-memory DuckDB.

    Supports context manager protocol for graceful resource cleanup::

        with RaySQL() as sql:
            sql.register("emp", ray_dataset)
            result = sql.query("SELECT dept, UPPER(name) FROM emp WHERE active = true")
            rows = result.take_all()
        # catalog cleared, shutdown flag set on exit

    Or explicit shutdown::

        sql = RaySQL()
        try:
            ...
        finally:
            sql.shutdown()
    """

    def __init__(self, config: QueryConfig | None = None) -> None:
        self._config = config or QueryConfig()
        self._catalog = DatasetCatalog()
        self._planner = QueryPlanner(self._catalog)
        self._executor = QueryExecutor(self._catalog, self._config)
        self._shutdown = False
        self._lock = threading.RLock()
        logger.info("RaySQL ready (DuckDB %s)", get_duckdb_version())

        if self._config.validate_workers_on_init:
            logger.info("Validating DuckDB availability on Ray workers...")
            validate_workers_remote()
            logger.info("All Ray workers have DuckDB available.")

    def _check_shutdown(self) -> None:
        """Fail fast if this instance has been shut down."""
        if self._shutdown:
            raise QueryError("RaySQL instance has been shut down.")

    # --- Context manager protocol ---

    def __enter__(self) -> RaySQL:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        del exc_type, exc_val, exc_tb
        self.shutdown()

    def shutdown(self) -> None:
        """Shut down this RaySQL instance. Idempotent.

        Clears catalog and sets shutdown flag.
        """
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True
        self._catalog.shutdown()
        logger.info("RaySQL shut down.")

    # --- Public API ---

    @property
    def catalog(self) -> DatasetCatalog:
        """Return the underlying DatasetCatalog."""
        return self._catalog

    @property
    def config(self) -> QueryConfig:
        """Return the QueryConfig for this instance."""
        return self._config

    def register(
        self, name: str, dataset: ray.data.Dataset, *, schema: pa.Schema | None = None,
    ) -> None:
        """Register a Ray Dataset as a named table for SQL queries.

        Args:
            name: Table name (must match ``[a-zA-Z_][a-zA-Z0-9_]*``).
            dataset: The Ray Dataset to register.
            schema: Optional explicit Arrow schema.

        Raises:
            CatalogError: If name is invalid or already registered.
            QueryError: If instance has been shut down.
        """
        with self._lock:
            self._check_shutdown()
        self._catalog.register(name, dataset, schema=schema)

    def deregister(self, name: str) -> None:
        """Remove a previously registered table.

        Raises:
            CatalogError: If table not found.
            QueryError: If instance has been shut down.
        """
        with self._lock:
            self._check_shutdown()
        self._catalog.deregister(name)

    def query(self, sql: str) -> ray.data.Dataset:
        """Execute a SQL SELECT query and return a Ray Dataset.

        Args:
            sql: A SELECT or WITH query. DML/DDL is rejected.

        Returns:
            A Ray Dataset with the query results.

        Raises:
            QuerySyntaxError: If SQL is not a SELECT/WITH query.
            QueryPlanError: If columns/types don't match registered schemas.
            QueryExecutionError: If DuckDB fails during partition execution.
            QueryError: If instance has been shut down.
        """
        with self._lock:
            self._check_shutdown()
        reject_non_select(sql)
        if self._config.warn_dialect_pitfalls:
            warnings = validate_dialect(sql)
            for w in warnings:
                logger.warning("SQL dialect pitfall: %s", w)
        plan = self._planner.plan(sql)
        return self._executor.execute(plan)

    def explain(self, sql: str) -> str:
        """Return a human-readable execution plan for the given SQL.

        Args:
            sql: A SELECT or WITH query.

        Returns:
            Multi-line string with query classification, DuckDB EXPLAIN,
            dialect warnings, and version info.

        Raises:
            QuerySyntaxError: If SQL is not a SELECT/WITH query.
            QueryError: If instance has been shut down.
        """
        with self._lock:
            self._check_shutdown()
        reject_non_select(sql)
        warnings = validate_dialect(sql)
        plan = self._planner.plan(sql)

        lines = [
            "=== RaySQL Execution Plan ===",
            f"SQL: {plan.sql}",
            f"Types: {', '.join(qt.name for qt in plan.query_types)}",
            f"Tables: {', '.join(plan.tables_referenced)}",
            f"Aggregation: {plan.has_aggregation}",
            f"Window: {plan.has_window}",
            f"JOIN: {plan.has_join}",
            f"ORDER BY: {plan.has_order_by}",
            f"CTE: {plan.has_cte}",
            f"LIMIT: {plan.has_limit} ({plan.limit_value})",
            f"DISTINCT: {plan.has_distinct}",
        ]

        if warnings:
            lines.append("")
            lines.append("--- SQL Dialect Warnings ---")
            for w in warnings:
                lines.append(f"  ! {w}")

        lines.append("")
        lines.append("--- SQL Dialect Info ---")
        lines.append(f"DuckDB version: {get_duckdb_version()}")
        lines.append("Dialect: DuckDB SQL (PostgreSQL-compatible)")

        lines.append("")
        lines.append("--- DuckDB EXPLAIN ---")
        lines.append(plan.explain_output)

        return "\n".join(lines)

    def list_tables(self) -> list[str]:
        """Return sorted list of registered table names."""
        with self._lock:
            self._check_shutdown()
        return self._catalog.list_tables()

    def get_schema(self, name: str) -> pa.Schema:
        """Return the Arrow schema for a registered table."""
        with self._lock:
            self._check_shutdown()
        return self._catalog.get_schema(name)

    @staticmethod
    def list_functions(*, dynamic: bool = True) -> list[str]:
        """Return list of supported SQL functions.

        Args:
            dynamic: If True (default), queries DuckDB's duckdb_functions()
                for the live catalog. Falls back to curated list if unavailable.
        """
        return list_functions(dynamic=dynamic)

    @staticmethod
    def duckdb_version() -> str:
        """Return the installed DuckDB version string."""
        return get_duckdb_version()
