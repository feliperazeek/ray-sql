"""Exception classes for Ray SQL operations."""
from __future__ import annotations


class QueryError(Exception):
    """Base exception for Ray SQL operations."""


class QuerySyntaxError(QueryError):
    """Invalid SQL syntax."""


class QueryPlanError(QueryError):
    """Cannot create execution plan (unknown column, type mismatch, etc.)."""


class CatalogError(QueryError):
    """Table not found or registration error."""


class QueryExecutionError(QueryError):
    """Runtime error during distributed query execution."""


class SchemaValidationError(QueryError):
    """Schema contains unsupported types or partitions have schema drift."""


class DuckDBCompatError(QueryError):
    """DuckDB version incompatibility or import failure."""
