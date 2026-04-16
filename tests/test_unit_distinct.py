"""Tests for global DISTINCT execution — two-phase deduplication across partitions.

Each test class targets a specific aspect of the DISTINCT path:
  - TestGlobalDistinctCorrectness  : result set is correct
  - TestGlobalDistinctFastPath     : single-block short-circuit
  - TestGlobalDistinctSizeGuard    : threshold enforcement
  - TestGlobalDistinctEdgeCases    : empty data, NULLs, all-identical, all-unique
  - TestGlobalDistinctWithFilter   : DISTINCT + WHERE
  - TestGlobalDistinctMultiColumn  : DISTINCT on more than one column
  - TestGlobalDistinctExpressions  : DISTINCT on scalar expressions
  - TestGlobalDistinctLimit        : LIMIT interaction (applied globally, not per-partition)
"""
from __future__ import annotations

import pytest
from ray_sql.catalog import DatasetCatalog
from ray_sql.configs import QueryConfig
from ray_sql.exceptions import QueryExecutionError
from ray_sql.executor import QueryExecutor
from ray_sql.planner import QueryPlanner

from helpers import ray_context


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _run(sql: str, data: list[dict], *, n_partitions: int = 4, config: QueryConfig | None = None) -> list[dict]:
    """Register `data` as table `t`, run `sql`, return rows as list of dicts."""
    import ray
    config = config or QueryConfig()
    cat = DatasetCatalog()
    ds = ray.data.from_items(data).repartition(n_partitions)
    cat.register("t", ds)
    plan = QueryPlanner(cat).plan(sql)
    return QueryExecutor(cat, config).execute(plan).take_all()


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------

class TestGlobalDistinctCorrectness:
    def test_basic_cross_partition_dedup(self):
        """Same value appearing in multiple partitions must appear exactly once."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT dept FROM t",
                [
                    {"dept": "eng"},
                    {"dept": "sales"},
                    {"dept": "eng"},    # cross-partition duplicate
                    {"dept": "sales"},  # cross-partition duplicate
                ],
                n_partitions=4,
            )
            assert {r["dept"] for r in rows} == {"eng", "sales"}
            assert len(rows) == 2

    def test_all_unique_rows_returned(self):
        """When no duplicates exist, DISTINCT returns every row."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT x FROM t",
                [{"x": i} for i in range(8)],
                n_partitions=4,
            )
            assert {r["x"] for r in rows} == set(range(8))
            assert len(rows) == 8

    def test_all_identical_rows_collapse_to_one(self):
        """When all rows have the same value, DISTINCT returns exactly one row."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT x FROM t",
                [{"x": 42}] * 6,
                n_partitions=3,
            )
            assert len(rows) == 1
            assert rows[0]["x"] == 42

    def test_many_partitions_many_duplicates(self):
        """Correctness holds with a high partition count and heavy cross-partition overlap."""
        with ray_context():
            # 3 unique values repeated across 9 blocks
            data = [{"v": i % 3} for i in range(9)]
            rows = _run("SELECT DISTINCT v FROM t", data, n_partitions=9)
            assert {r["v"] for r in rows} == {0, 1, 2}
            assert len(rows) == 3


# ---------------------------------------------------------------------------
# Fast path — single block
# ---------------------------------------------------------------------------

class TestGlobalDistinctFastPath:
    """Fast path: materialized single-block datasets skip Phase 2 (no driver collect).

    Ray Data 2.x only exposes ``num_blocks()`` on ``MaterializedDataset`` instances.
    Lazy datasets (e.g. after ``repartition`` without ``materialize()``) raise
    ``NotImplementedError`` and fall through to Phase 2, which is safe and correct.
    Tests here use ``.materialize()`` explicitly to exercise the fast path.
    """

    def test_single_block_returns_correct_result(self):
        """Materialized single-block dataset: fast path returns correct DISTINCT result."""
        with ray_context():
            import ray
            cat = DatasetCatalog()
            # materialize() so num_blocks() is available; repartition(1) gives 1 block
            ds = ray.data.from_items([
                {"x": 1}, {"x": 1}, {"x": 2},
            ]).repartition(1).materialize()
            cat.register("t", ds)
            plan = QueryPlanner(cat).plan("SELECT DISTINCT x FROM t")
            rows = QueryExecutor(cat, QueryConfig()).execute(plan).take_all()
            assert {r["x"] for r in rows} == {1, 2}
            assert len(rows) == 2

    def test_single_block_size_guard_not_triggered(self):
        """Fast path bypasses the size guard for materialized single-block datasets."""
        with ray_context():
            import ray
            cat = DatasetCatalog()
            # materialize() ensures num_blocks() returns 1, activating the fast path
            ds = ray.data.from_items([
                {"x": 1}, {"x": 1}, {"x": 2},
            ]).repartition(1).materialize()
            cat.register("t", ds)
            plan = QueryPlanner(cat).plan("SELECT DISTINCT x FROM t")
            # threshold=1 byte would block Phase 2 via size guard, but fast path fires first
            cfg = QueryConfig(global_distinct_threshold_bytes=1)
            rows = QueryExecutor(cat, cfg).execute(plan).take_all()
            assert {r["x"] for r in rows} == {1, 2}

    def test_lazy_dataset_falls_through_to_phase2(self):
        """Lazy (non-materialized) datasets fall through to Phase 2 — still correct."""
        with ray_context():
            import ray
            cat = DatasetCatalog()
            # repartition without materialize → lazy → num_blocks() unavailable → Phase 2
            ds = ray.data.from_items([
                {"x": 1}, {"x": 1}, {"x": 2},
            ]).repartition(1)
            cat.register("t", ds)
            plan = QueryPlanner(cat).plan("SELECT DISTINCT x FROM t")
            rows = QueryExecutor(cat, QueryConfig()).execute(plan).take_all()
            assert {r["x"] for r in rows} == {1, 2}


# ---------------------------------------------------------------------------
# Size guard
# ---------------------------------------------------------------------------

class TestGlobalDistinctSizeGuard:
    def test_exceeding_threshold_raises(self):
        """Dataset larger than global_distinct_threshold_bytes must raise, not OOM driver."""
        with ray_context():
            import ray
            cat = DatasetCatalog()
            # Multiple blocks so the fast path does not fire
            ds = ray.data.from_items([{"x": i} for i in range(4)]).repartition(4)
            cat.register("t", ds)
            plan = QueryPlanner(cat).plan("SELECT DISTINCT x FROM t")
            cfg = QueryConfig(global_distinct_threshold_bytes=1)  # 1 byte — always exceeded
            with pytest.raises(QueryExecutionError, match="global_distinct_threshold_bytes"):
                QueryExecutor(cat, cfg).execute(plan).take_all()

    def test_within_threshold_succeeds(self):
        """Dataset within threshold must execute normally."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT x FROM t",
                [{"x": 1}, {"x": 1}, {"x": 2}],
                n_partitions=3,
                config=QueryConfig(global_distinct_threshold_bytes=512 * 1024 * 1024),
            )
            assert {r["x"] for r in rows} == {1, 2}


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestGlobalDistinctEdgeCases:
    def test_empty_dataset(self):
        """DISTINCT on an empty dataset returns an empty result."""
        with ray_context():
            import pyarrow as pa
            import ray
            cat = DatasetCatalog()
            empty = ray.data.from_arrow(pa.table({"x": pa.array([], type=pa.int64())}))
            cat.register("t", empty)
            plan = QueryPlanner(cat).plan("SELECT DISTINCT x FROM t")
            rows = QueryExecutor(cat, QueryConfig()).execute(plan).take_all()
            assert rows == []

    def test_null_values_collapsed(self):
        """NULL values must be treated as equal — only one NULL in DISTINCT output."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT x FROM t",
                [{"x": None}, {"x": None}, {"x": 1}],
                n_partitions=3,
            )
            values = [r["x"] for r in rows]
            # Exactly one None and one 1
            assert values.count(None) == 1
            assert values.count(1) == 1
            assert len(rows) == 2

    def test_single_row_dataset(self):
        """DISTINCT on a single-row dataset returns that one row."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT x FROM t",
                [{"x": 99}],
                n_partitions=1,
            )
            assert len(rows) == 1
            assert rows[0]["x"] == 99


# ---------------------------------------------------------------------------
# DISTINCT + WHERE
# ---------------------------------------------------------------------------

class TestGlobalDistinctWithFilter:
    def test_where_applied_before_dedup(self):
        """WHERE reduces the candidate set; DISTINCT deduplicates the filtered rows."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT dept FROM t WHERE active = true",
                [
                    {"dept": "eng",   "active": True},
                    {"dept": "eng",   "active": True},   # dup
                    {"dept": "sales", "active": False},  # excluded by WHERE
                    {"dept": "sales", "active": True},
                    {"dept": "sales", "active": True},   # dup
                ],
                n_partitions=5,
            )
            assert {r["dept"] for r in rows} == {"eng", "sales"}
            assert len(rows) == 2

    def test_where_eliminates_all_rows(self):
        """WHERE that matches nothing → DISTINCT returns empty result."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT x FROM t WHERE x > 100",
                [{"x": 1}, {"x": 2}, {"x": 3}],
                n_partitions=3,
            )
            assert rows == []


# ---------------------------------------------------------------------------
# Multi-column DISTINCT
# ---------------------------------------------------------------------------

class TestGlobalDistinctMultiColumn:
    def test_multi_column_dedup_on_combination(self):
        """DISTINCT on (a, b) deduplicates on the full tuple, not individual columns."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT a, b FROM t",
                [
                    {"a": 1, "b": "x"},
                    {"a": 1, "b": "y"},  # same a, different b — distinct tuple
                    {"a": 1, "b": "x"},  # full duplicate
                    {"a": 2, "b": "x"},  # same b, different a — distinct tuple
                ],
                n_partitions=4,
            )
            tuples = {(r["a"], r["b"]) for r in rows}
            assert tuples == {(1, "x"), (1, "y"), (2, "x")}
            assert len(rows) == 3

    def test_multi_column_all_same(self):
        """All rows identical across multiple columns → exactly one row returned."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT a, b FROM t",
                [{"a": 1, "b": "z"}] * 5,
                n_partitions=5,
            )
            assert len(rows) == 1
            assert rows[0]["a"] == 1
            assert rows[0]["b"] == "z"


# ---------------------------------------------------------------------------
# DISTINCT on scalar expressions
# ---------------------------------------------------------------------------

class TestGlobalDistinctExpressions:
    def test_distinct_on_upper(self):
        """DISTINCT applied to a scalar expression must deduplicate on the expression output."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT UPPER(name) AS uname FROM t",
                [
                    {"name": "alice"},
                    {"name": "Alice"},  # same after UPPER
                    {"name": "bob"},
                    {"name": "BOB"},    # same after UPPER
                ],
                n_partitions=4,
            )
            assert {r["uname"] for r in rows} == {"ALICE", "BOB"}
            assert len(rows) == 2

    def test_distinct_on_arithmetic(self):
        """DISTINCT on an arithmetic expression deduplicates on the computed value."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT x * 2 AS doubled FROM t",
                [{"x": 1}, {"x": 1}, {"x": 2}, {"x": 3}, {"x": 3}],
                n_partitions=5,
            )
            assert {r["doubled"] for r in rows} == {2, 4, 6}
            assert len(rows) == 3


# ---------------------------------------------------------------------------
# DISTINCT + LIMIT
# ---------------------------------------------------------------------------

class TestGlobalDistinctLimit:
    def test_limit_caps_global_result(self):
        """LIMIT is applied after global dedup so the final count respects the cap."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT x FROM t LIMIT 2",
                [{"x": i % 5} for i in range(10)],  # 5 unique values
                n_partitions=5,
            )
            assert len(rows) == 2
            # All returned values must themselves be distinct
            assert len({r["x"] for r in rows}) == 2

    def test_limit_larger_than_unique_count(self):
        """When LIMIT > unique row count, all unique rows are returned (no padding)."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT x FROM t LIMIT 100",
                [{"x": i % 3} for i in range(9)],  # 3 unique values
                n_partitions=9,
            )
            assert {r["x"] for r in rows} == {0, 1, 2}
            assert len(rows) == 3

    def test_limit_one(self):
        """LIMIT 1 on DISTINCT always returns exactly one row."""
        with ray_context():
            rows = _run(
                "SELECT DISTINCT x FROM t LIMIT 1",
                [{"x": i} for i in range(5)],
                n_partitions=5,
            )
            assert len(rows) == 1
