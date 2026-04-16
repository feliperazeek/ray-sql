"""ray-sql — SQL queries over Ray Datasets using in-memory DuckDB.

Supported SQL Dialect
=====================
RaySQL uses DuckDB as its per-partition SQL engine. DuckDB implements a
PostgreSQL-compatible SQL dialect with extensions.

Common Pitfalls (auto-detected by validate_dialect)
----------------------------------------------------
- Use ``COALESCE()``, not ``ISNULL()`` (T-SQL) or ``NVL()`` (Oracle).
- Use ``LIMIT n``, not ``TOP n`` (T-SQL).
- Use ``strftime()``, not ``DATE_FORMAT()`` (MySQL).
- Use ``CASE WHEN``, not ``IF()`` (MySQL).
- Use ``LIMIT n OFFSET m``, not ``LIMIT m, n`` (MySQL).

For the complete list of supported functions, call::

    RaySQL.list_functions()               # dynamic from DuckDB
    RaySQL.list_functions(dynamic=False)   # curated fallback
"""
from __future__ import annotations

from ._duckdb_compat import get_duckdb_runtime_env
from .catalog import CatalogEntry, DatasetCatalog
from .configs import QueryConfig
from .exceptions import (
    CatalogError,
    DuckDBCompatError,
    QueryError,
    QueryExecutionError,
    QueryPlanError,
    QuerySyntaxError,
    SchemaValidationError,
)
from .planner import ExecutionPlan, QueryPlanner, QueryType
from .ray_sql import RaySQL

__all__ = [
    "CatalogEntry",
    "CatalogError",
    "DatasetCatalog",
    "DuckDBCompatError",
    "ExecutionPlan",
    "QueryConfig",
    "QueryError",
    "QueryExecutionError",
    "QueryPlanError",
    "QueryPlanner",
    "QuerySyntaxError",
    "QueryType",
    "RaySQL",
    "SchemaValidationError",
    "get_duckdb_runtime_env",
]
