"""Distributed query executor — dispatches by query type."""
from __future__ import annotations

import contextlib
import logging
import re
from typing import TYPE_CHECKING

from ._duckdb_compat import (
    create_connection,
    execute_to_arrow,
    get_duckdb_runtime_env,
    register_arrow,
    unregister_arrow,
)
from ._schema_reconciler import validate_output_schema, validate_partition_schema
from .catalog import DatasetCatalog
from .configs import QueryConfig
from .exceptions import QueryExecutionError
from .planner import ExecutionPlan, QueryType

if TYPE_CHECKING:
    import pyarrow as pa
    import ray.data

logger = logging.getLogger(__name__)


def _workers_need_duckdb_env() -> bool:
    """Spot-check one Ray worker to see if DuckDB is already available.

    Returns True if workers need runtime_env injection, False if DuckDB is present.
    """
    try:
        import ray as _ray
        if not _ray.is_initialized():
            return False

        @_ray.remote(num_cpus=0)
        def _probe():
            try:
                import duckdb  # noqa: F401
                return True
            except ImportError:
                return False

        available = _ray.get(_probe.remote(), timeout=10)
        if not available:
            logger.info("DuckDB not found on workers — will inject runtime_env.")
        return not available
    except Exception:
        logger.debug("Worker probe failed — will inject runtime_env to be safe.")
        return True


class _PartitionFn:
    """Per-partition DuckDB callable for use with ``dataset.map_batches()``.

    Handles:
    - Lazy DuckDB connection creation (after deserialization on worker).
    - Serialization safety via ``__getstate__``/``__setstate__``.
    - Deterministic cleanup via ``close()`` and ``__del__``.
    """

    def __init__(
        self,
        sql: str,
        expected_schema: pa.Schema,
        memory_limit_bytes: int,
        threads: int,
        spill_to_disk: bool,
        spill_directory: str | None,
    ) -> None:
        self._sql = sql
        self._expected_schema = expected_schema
        self._memory_limit_bytes = memory_limit_bytes
        self._threads = threads
        self._spill_to_disk = spill_to_disk
        self._spill_directory = spill_directory
        self._conn = None

    def __call__(self, batch: pa.Table) -> pa.Table:
        validate_partition_schema(batch, self._expected_schema)
        if self._conn is None:
            try:
                self._conn = create_connection(
                    memory_limit_bytes=self._memory_limit_bytes,
                    threads=self._threads,
                    spill_to_disk=self._spill_to_disk,
                    spill_directory=self._spill_directory,
                )
            except Exception as e:
                raise QueryExecutionError(
                    f"Failed to create DuckDB connection on worker: {e}. "
                    "Ensure DuckDB is available on Ray workers by passing "
                    "runtime_env=ray_sql.get_duckdb_runtime_env() to ray.init(), "
                    "or set QueryConfig(ensure_duckdb_on_workers=True)."
                ) from e
        register_arrow(self._conn, "__input__", batch)
        try:
            return execute_to_arrow(self._conn, self._sql)
        except Exception as e:
            raise QueryExecutionError(
                f"DuckDB execution failed (rows={batch.num_rows}): {e}"
            ) from e
        finally:
            unregister_arrow(self._conn, "__input__")

    def close(self) -> None:
        """Explicit deterministic cleanup."""
        if self._conn is not None:
            with contextlib.suppress(Exception):
                self._conn.close()
            self._conn = None

    def __del__(self) -> None:
        """Last-resort cleanup on GC."""
        self.close()

    def __getstate__(self) -> dict:
        """Exclude DuckDB connection from pickle."""
        state = self.__dict__.copy()
        state["_conn"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore from pickle — connection starts as None."""
        self.__dict__.update(state)


def _make_partition_fn(
    sql: str, expected_schema: pa.Schema, config: QueryConfig,
) -> _PartitionFn:
    """Create a partition function for use with ``dataset.map_batches()``."""
    return _PartitionFn(
        sql=sql,
        expected_schema=expected_schema,
        memory_limit_bytes=config.per_worker_memory_limit_bytes,
        threads=config.duckdb_threads,
        spill_to_disk=config.spill_to_disk,
        spill_directory=config.spill_directory,
    )


class QueryExecutor:
    """Execute query plans against Ray Datasets via DuckDB."""

    def __init__(self, catalog: DatasetCatalog, config: QueryConfig) -> None:
        self._catalog = catalog
        self._config = config
        self._inject_runtime_env: bool | None = None  # lazy — resolved on first query

    def _should_inject_runtime_env(self) -> bool:
        """Determine whether to inject DuckDB runtime_env into map_batches.

        On first call, probes one Ray worker to check if DuckDB is available.
        Result is cached for subsequent queries.
        """
        if not self._config.ensure_duckdb_on_workers:
            return False
        if self._inject_runtime_env is None:
            self._inject_runtime_env = _workers_need_duckdb_env()
        return self._inject_runtime_env

    def execute(self, plan: ExecutionPlan) -> ray.data.Dataset:
        """Execute an ExecutionPlan and return a Ray Dataset.

        Args:
            plan: The execution plan produced by QueryPlanner.

        Returns:
            A Ray Dataset with the query results.

        Raises:
            QueryExecutionError: If execution fails or query type is not yet supported.
        """
        if QueryType.AGGREGATE in plan.query_types:
            return self._execute_aggregate(plan)
        if QueryType.WINDOW in plan.query_types:
            return self._execute_window(plan)
        if QueryType.JOIN in plan.query_types:
            return self._execute_join(plan)
        if QueryType.CTE in plan.query_types:
            return self._execute_cte(plan)
        if QueryType.ORDER_BY in plan.query_types:
            return self._execute_order_by(plan)
        if QueryType.DISTINCT in plan.query_types:
            return self._execute_distinct(plan)
        return self._execute_partition_local(plan)

    def _execute_partition_local(self, plan: ExecutionPlan) -> ray.data.Dataset:
        """Execute a partition-local query (SELECT, WHERE, scalar functions)."""
        table_name = plan.tables_referenced[0]
        entry = self._catalog.get(table_name)
        dataset, schema = entry.dataset, entry.schema

        if self._config.auto_reconcile_schemas:
            from ._schema_reconciler import reconcile_schemas
            dataset, schema = reconcile_schemas(
                dataset, self._config.schema_sample_size,
            )

        dataset = self._maybe_repartition(dataset)
        rewritten = self._rewrite_table_refs(plan.sql, table_name)
        fn = _make_partition_fn(rewritten, schema, self._config)

        map_kwargs: dict[str, object] = {"batch_format": "pyarrow"}
        if self._should_inject_runtime_env():
            map_kwargs["runtime_env"] = get_duckdb_runtime_env()

        result = dataset.map_batches(fn, **map_kwargs)
        validate_output_schema(result)
        return result

    def _maybe_repartition(self, dataset: ray.data.Dataset) -> ray.data.Dataset:
        """Repartition dataset if blocks are larger than max_partition_bytes."""
        try:
            size = dataset.size_bytes()
            blocks = dataset.num_blocks()
        except Exception:
            return dataset
        if size and blocks and size // blocks > self._config.max_partition_bytes:
            target = max(blocks, (size // self._config.max_partition_bytes) + 1)
            logger.warning("Auto-repartitioning: %d -> %d blocks", blocks, target)
            return dataset.repartition(target)
        return dataset

    def _rewrite_table_refs(self, sql: str, table_name: str) -> str:
        """Replace table name with __input__, preserving string literals.

        Splits on single-quoted strings so that values like ``WHERE col = 'tablename'``
        are never rewritten.
        """
        parts = re.split(r"('[^']*')", sql)
        rewritten = []
        for i, part in enumerate(parts):
            if i % 2 == 1:  # inside a string literal — leave untouched
                rewritten.append(part)
            else:
                rewritten.append(re.sub(
                    rf'\b{re.escape(table_name)}\b',
                    '__input__',
                    part,
                    flags=re.IGNORECASE,
                ))
        return "".join(rewritten)

    def _strip_limit(self, sql: str) -> str:
        """Remove a trailing LIMIT clause from SQL.

        Used by the DISTINCT path so that per-partition scans are not artificially
        capped — the limit is re-applied after global deduplication.
        """
        return re.sub(r'\bLIMIT\s+\d+\s*;?\s*$', '', sql, flags=re.IGNORECASE).strip()

    def _execute_distinct(self, plan: ExecutionPlan) -> ray.data.Dataset:
        """Execute a DISTINCT query with global deduplication.

        Two-phase approach:
          Phase 1 — ``map_batches`` runs the DISTINCT SQL per partition (reduces
                     intra-partition duplicates and shrinks data volume).
          Phase 2 — partial results are collected to the driver and deduplicated
                     globally in a single DuckDB connection.

        Fast path: if the dataset has only one block after Phase 1, per-partition
        DISTINCT is already globally correct and Phase 2 is skipped.

        Size guard: if the input dataset exceeds ``global_distinct_threshold_bytes``
        an error is raised rather than silently OOM-ing the driver.
        """
        import pyarrow as pa
        import ray

        table_name = plan.tables_referenced[0]
        entry = self._catalog.get(table_name)
        dataset, schema = entry.dataset, entry.schema

        # Capture block count before any transformation.
        # In Ray Data 2.x, num_blocks() is only available on MaterializedDataset.
        # Lazy datasets raise NotImplementedError, which is caught and treated as
        # "unknown" — those datasets fall through to Phase 2.
        single_block = False
        try:
            single_block = entry.dataset.num_blocks() <= 1
        except Exception:
            pass

        if self._config.auto_reconcile_schemas:
            from ._schema_reconciler import reconcile_schemas
            dataset, schema = reconcile_schemas(dataset, self._config.schema_sample_size)

        dataset = self._maybe_repartition(dataset)

        # Strip LIMIT from the per-partition SQL; it is re-applied globally after dedup
        # so partitions never cut off values that would be globally unique.
        per_partition_sql = self._strip_limit(plan.sql) if plan.has_limit else plan.sql
        rewritten = self._rewrite_table_refs(per_partition_sql, table_name)
        fn = _make_partition_fn(rewritten, schema, self._config)

        map_kwargs: dict[str, object] = {"batch_format": "pyarrow"}
        if self._should_inject_runtime_env():
            map_kwargs["runtime_env"] = get_duckdb_runtime_env()

        # Phase 1: per-partition DISTINCT (parallel, stays distributed)
        partials = dataset.map_batches(fn, **map_kwargs)

        # Fast path: single input block means per-partition DISTINCT is already global.
        # Skip Phase 2 entirely — no collect to driver needed.
        if single_block:
            return partials

        # Size guard: estimate whether collecting to driver is safe
        try:
            estimated_bytes = dataset.size_bytes() or 0
            threshold = self._config.global_distinct_threshold_bytes
            if estimated_bytes > threshold:
                raise QueryExecutionError(
                    f"DISTINCT query input ({estimated_bytes / 1024 ** 2:.0f} MB) exceeds "
                    f"global_distinct_threshold_bytes ({threshold / 1024 ** 2:.0f} MB). "
                    "Global deduplication requires collecting partial results to the driver. "
                    "Increase QueryConfig(global_distinct_threshold_bytes=...) to allow this."
                )
        except QueryExecutionError:
            raise
        except Exception:
            pass  # size_bytes() unavailable — proceed and let memory limits catch it

        # Phase 2: collect partial results and deduplicate globally on the driver
        logger.info("DISTINCT: collecting partial results to driver for global deduplication.")
        try:
            batches = list(partials.iter_batches(batch_format="pyarrow"))
        except Exception as e:
            raise QueryExecutionError(
                f"DISTINCT: failed to collect partial results from workers: {e}"
            ) from e

        if not batches:
            return ray.data.from_arrow(
                pa.table({f.name: pa.array([], type=f.type) for f in schema})
            )

        combined = pa.concat_tables(batches)

        global_sql = "SELECT DISTINCT * FROM __dedup__"
        if plan.has_limit and plan.limit_value is not None:
            global_sql = f"{global_sql} LIMIT {plan.limit_value}"

        conn = create_connection(
            memory_limit_bytes=self._config.per_worker_memory_limit_bytes,
            threads=self._config.duckdb_threads,
        )
        try:
            register_arrow(conn, "__dedup__", combined)
            deduped = execute_to_arrow(conn, global_sql)
        except Exception as e:
            raise QueryExecutionError(
                f"DISTINCT: global deduplication failed: {e}"
            ) from e
        finally:
            conn.close()

        return ray.data.from_arrow(deduped)

    def _execute_aggregate(self, plan: ExecutionPlan) -> ray.data.Dataset:
        del plan
        raise QueryExecutionError(
            "Aggregation queries (GROUP BY, SUM, AVG, COUNT) are not yet supported. "
            "Only partition-local queries (SELECT, WHERE, scalar functions, LIMIT, DISTINCT) "
            "are available in this version."
        )

    def _execute_window(self, plan: ExecutionPlan) -> ray.data.Dataset:
        del plan
        raise QueryExecutionError(
            "Window function queries (OVER, PARTITION BY) are not yet supported. "
            "Only partition-local queries (SELECT, WHERE, scalar functions, LIMIT, DISTINCT) "
            "are available in this version."
        )

    def _execute_join(self, plan: ExecutionPlan) -> ray.data.Dataset:
        del plan
        raise QueryExecutionError(
            "JOIN queries are not yet supported. "
            "Only partition-local queries (SELECT, WHERE, scalar functions, LIMIT, DISTINCT) "
            "are available in this version."
        )

    def _execute_cte(self, plan: ExecutionPlan) -> ray.data.Dataset:
        del plan
        raise QueryExecutionError(
            "CTE queries (WITH ... AS) are not yet supported. "
            "Only partition-local queries (SELECT, WHERE, scalar functions, LIMIT, DISTINCT) "
            "are available in this version."
        )

    def _execute_order_by(self, plan: ExecutionPlan) -> ray.data.Dataset:
        del plan
        raise QueryExecutionError(
            "Distributed ORDER BY is not yet supported. "
            "Per-partition ordering produces no global order guarantee. "
            "Only partition-local queries (SELECT, WHERE, scalar functions, LIMIT, DISTINCT) "
            "are available in this version."
        )
