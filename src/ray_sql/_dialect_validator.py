"""SQL dialect validator.

Provides:
- validate_dialect(): warn on non-DuckDB SQL patterns (ISNULL, TOP, NVL, etc.)
- reject_non_select(): block DML/DDL (INSERT, UPDATE, DELETE, DROP, etc.)
- list_functions(): query DuckDB for the live function catalog, with curated fallback.
"""
from __future__ import annotations

import logging
import re
import threading

from .exceptions import QuerySyntaxError

logger = logging.getLogger(__name__)

# --- Pitfall patterns: non-DuckDB SQL that users commonly attempt ---
_PITFALLS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bISNULL\s*\(", re.I), "Use COALESCE(), not ISNULL() (T-SQL)."),
    (re.compile(r"\bTOP\s+\d+", re.I), "Use LIMIT, not TOP (T-SQL)."),
    (re.compile(r"\bNVL\s*\(", re.I), "Use COALESCE(), not NVL() (Oracle)."),
    (re.compile(r"\bDATE_FORMAT\s*\(", re.I), "Use strftime(), not DATE_FORMAT() (MySQL)."),
    (re.compile(r"\bDATEADD\s*\(", re.I), "Use date + INTERVAL, not DATEADD() (T-SQL)."),
    (re.compile(r"\bDATEDIFF\s*\(", re.I), "Use date_diff(), not DATEDIFF() (T-SQL)."),
    (re.compile(r"\bIF\s*\(", re.I), "Use CASE WHEN, not IF() (MySQL)."),
    (
        re.compile(r"\bLIMIT\s+\d+\s*,\s*\d+", re.I),
        "Use LIMIT n OFFSET m, not LIMIT m,n (MySQL).",
    ),
]

# --- Curated fallback list when dynamic query is unavailable ---
_CURATED_FUNCTIONS: list[str] = [
    # Aggregates
    "COUNT", "SUM", "AVG", "MIN", "MAX", "STDDEV", "VARIANCE",
    "STDDEV_POP", "STDDEV_SAMP", "VAR_POP", "VAR_SAMP",
    "STRING_AGG", "LIST", "ARRAY_AGG", "FIRST", "LAST",
    "MEDIAN", "QUANTILE", "QUANTILE_CONT", "QUANTILE_DISC",
    "APPROX_COUNT_DISTINCT", "APPROX_QUANTILE",
    # Window
    "ROW_NUMBER", "RANK", "DENSE_RANK", "NTILE",
    "LAG", "LEAD", "FIRST_VALUE", "LAST_VALUE", "NTH_VALUE",
    "PERCENT_RANK", "CUME_DIST",
    # String
    "LOWER", "UPPER", "LENGTH", "TRIM", "LTRIM", "RTRIM",
    "SUBSTRING", "REPLACE", "CONCAT", "CONCAT_WS",
    "LEFT", "RIGHT", "LPAD", "RPAD", "REPEAT",
    "STARTS_WITH", "ENDS_WITH", "CONTAINS", "REGEXP_MATCHES",
    "REGEXP_REPLACE", "REGEXP_EXTRACT", "SPLIT_PART", "REVERSE",
    # Numeric
    "ABS", "CEIL", "FLOOR", "ROUND", "TRUNC",
    "SIGN", "MOD", "POWER", "SQRT", "LN", "LOG", "LOG2", "LOG10",
    "GREATEST", "LEAST", "RANDOM",
    # Date/Time
    "DATE_TRUNC", "DATE_PART", "DATE_DIFF", "DATE_ADD", "DATE_SUB",
    "STRFTIME", "STRPTIME", "CURRENT_DATE", "CURRENT_TIMESTAMP",
    "NOW", "AGE", "EXTRACT", "EPOCH",
    # Type
    "CAST", "TRY_CAST", "TYPEOF",
    # Null
    "COALESCE", "NULLIF", "IFNULL",
    # Conditional
    "CASE", "IIF",
    # List / struct
    "LIST_VALUE", "LIST_AGGREGATE", "UNNEST", "GENERATE_SERIES",
    "STRUCT_PACK",
]

# Cache for dynamic function list (populated once per process)
_dynamic_cache: list[str] | None = None
_cache_lock = threading.Lock()


def validate_dialect(sql: str) -> list[str]:
    """Return list of dialect-pitfall warning messages for the given SQL."""
    return [msg for pat, msg in _PITFALLS if pat.search(sql)]


def reject_non_select(sql: str) -> None:
    """Raise QuerySyntaxError if the SQL is not a SELECT or WITH query.

    Raises:
        QuerySyntaxError: If the SQL starts with anything other than SELECT or WITH.
    """
    s = sql.strip().upper()
    if not (s.startswith("SELECT") or s.startswith("WITH")):
        raise QuerySyntaxError(
            f"Only SELECT queries supported. Got: {sql[:60]}..."
        )


def list_functions(*, dynamic: bool = True) -> list[str]:
    """Return supported SQL functions.

    Args:
        dynamic: If True (default), query DuckDB's ``duckdb_functions()``
            catalog view for the live list. Falls back to a curated static
            list if DuckDB is not importable.
    """
    global _dynamic_cache
    if not dynamic:
        return list(_CURATED_FUNCTIONS)

    # Fast path: already cached
    if _dynamic_cache is not None:
        return list(_dynamic_cache)

    # Slow path: populate cache under lock (double-checked locking)
    with _cache_lock:
        cached = _dynamic_cache  # re-read; another thread may have populated it
        if cached is not None:
            return list(cached)
        try:
            from ._duckdb_compat import create_connection
            conn = create_connection()
            try:
                result = conn.execute(
                    "SELECT DISTINCT function_name FROM duckdb_functions() "
                    "ORDER BY function_name"
                ).fetchall()
                _dynamic_cache = [row[0] for row in result]
                return list(_dynamic_cache)
            finally:
                conn.close()
        except Exception:
            logger.debug("Dynamic function list unavailable, using curated fallback")
            return list(_CURATED_FUNCTIONS)
