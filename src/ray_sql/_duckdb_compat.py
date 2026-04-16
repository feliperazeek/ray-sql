"""DuckDB compatibility shim — ALL DuckDB API calls go through this module.

No file outside this module should ever import or call duckdb directly.
When DuckDB introduces breaking API changes, only THIS file needs updating.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .exceptions import DuckDBCompatError

if TYPE_CHECKING:
    import duckdb
    import pyarrow as pa

logger = logging.getLogger(__name__)
MINIMUM_VERSION = "0.10.0"


def _parse_version(v: str) -> tuple[int, ...]:
    """Parse a dotted version string into a tuple of ints."""
    return tuple(int(x) for x in v.split(".")[:3])


def _check_version() -> None:
    """Verify duckdb is installed and meets minimum version."""
    try:
        import duckdb as _ddb
    except ImportError as e:
        raise DuckDBCompatError(
            f"duckdb is not installed. Run: pip install 'duckdb>={MINIMUM_VERSION},<2.0.0'"
        ) from e
    installed = _ddb.__version__
    if _parse_version(installed) < _parse_version(MINIMUM_VERSION):
        raise DuckDBCompatError(
            f"duckdb >={MINIMUM_VERSION} required, found {installed}"
        )


def get_duckdb_version() -> str:
    """Return the installed DuckDB version string."""
    import duckdb as _ddb
    return _ddb.__version__


def create_connection(
    memory_limit_bytes: int = 512 * 1024 * 1024,
    threads: int = 1,
    spill_to_disk: bool = False,
    spill_directory: str | None = None,
) -> duckdb.DuckDBPyConnection:
    """Create a configured in-memory DuckDB connection."""
    import duckdb as _ddb
    conn = _ddb.connect(":memory:")
    mb = max(1, memory_limit_bytes // (1024 * 1024))
    conn.execute(f"SET memory_limit='{mb}MB'")
    conn.execute(f"SET threads={threads}")
    conn.execute("SET enable_progress_bar=false")
    if spill_to_disk:
        import tempfile
        d = spill_directory or tempfile.mkdtemp(prefix="raysql_spill_")
        conn.execute(f"SET temp_directory='{d}'")
    return conn


def register_arrow(
    conn: duckdb.DuckDBPyConnection, name: str, table: pa.Table,
) -> None:
    """Register an Arrow table as a named view in the DuckDB connection."""
    conn.register(name, table)


def unregister_arrow(conn: duckdb.DuckDBPyConnection, name: str) -> None:
    """Unregister a previously registered Arrow table."""
    conn.unregister(name)


def execute_to_arrow(conn: duckdb.DuckDBPyConnection, sql: str) -> pa.Table:
    """Execute SQL and return the result as an Arrow table."""
    result = conn.execute(sql)
    if hasattr(result, "to_arrow_table"):
        return result.to_arrow_table()
    return result.fetch_arrow_table()


def explain_query(conn: duckdb.DuckDBPyConnection, sql: str) -> str:
    """Return the EXPLAIN output for a query."""
    row = conn.execute(f"EXPLAIN {sql}").fetchone()
    if row is None:
        return ""
    # DuckDB EXPLAIN returns (explain_key, explain_value); index 1 is the plan text.
    return row[1] if len(row) > 1 else row[0]


def get_duckdb_runtime_env() -> dict:
    """Return Ray runtime_env dict ensuring DuckDB is available on workers."""
    return {"pip": [f"duckdb>={MINIMUM_VERSION},<2.0.0"]}


def validate_worker_duckdb() -> None:
    """Run on a worker to validate DuckDB availability."""
    try:
        _check_version()
    except DuckDBCompatError:
        raise
    except Exception as e:
        raise DuckDBCompatError(f"DuckDB validation failed on worker: {e}") from e


def validate_workers_remote() -> str:
    """Spot-check one Ray worker via @ray.remote to confirm DuckDB."""
    import ray as _ray

    @_ray.remote
    def _check():
        import duckdb
        return duckdb.__version__

    try:
        worker_version = _ray.get(_check.remote(), timeout=10)
        logger.info("DuckDB v%s confirmed on Ray workers.", worker_version)
        return worker_version
    except Exception as e:
        raise DuckDBCompatError(
            f"DuckDB not available on Ray workers: {e}. "
            f"Use: ray.init(runtime_env=get_duckdb_runtime_env())"
        ) from e


# Fail fast at import time on the driver
_check_version()
