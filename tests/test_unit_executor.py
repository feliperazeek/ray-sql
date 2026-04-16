"""Unit tests for QueryExecutor."""
from __future__ import annotations

import pickle

import pyarrow as pa
import pytest
from ray_sql.catalog import DatasetCatalog
from ray_sql.configs import QueryConfig
from ray_sql.exceptions import QueryExecutionError
from ray_sql.executor import QueryExecutor, _make_partition_fn
from ray_sql.planner import QueryPlanner

from helpers import ray_context


class TestPartitionLocalExecution:
    def test_select(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1}, {"a": 2}]))
            plan = QueryPlanner(cat).plan("SELECT a FROM t")
            result = QueryExecutor(cat, QueryConfig()).execute(plan)
            rows = result.take_all()
            assert len(rows) == 2

    def test_where_filter(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1}, {"a": 2}, {"a": 3}]))
            plan = QueryPlanner(cat).plan("SELECT a FROM t WHERE a > 1")
            rows = QueryExecutor(cat, QueryConfig()).execute(plan).take_all()
            assert all(r["a"] > 1 for r in rows)

    def test_scalar_function(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"name": "alice"}]))
            plan = QueryPlanner(cat).plan("SELECT UPPER(name) AS uname FROM t")
            rows = QueryExecutor(cat, QueryConfig()).execute(plan).take_all()
            assert rows[0]["uname"] == "ALICE"


class TestUnsupportedQueryTypes:
    def test_aggregate_raises(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1, "b": 2}]))
            plan = QueryPlanner(cat).plan("SELECT a, SUM(b) FROM t GROUP BY a")
            with pytest.raises(QueryExecutionError, match="not yet supported"):
                QueryExecutor(cat, QueryConfig()).execute(plan)

    def test_order_by_raises(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1}]))
            plan = QueryPlanner(cat).plan("SELECT a FROM t ORDER BY a")
            with pytest.raises(QueryExecutionError, match="not yet supported"):
                QueryExecutor(cat, QueryConfig()).execute(plan)

    def test_cte_raises(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1}]))
            plan = QueryPlanner(cat).plan(
                "WITH cte AS (SELECT a FROM t) SELECT a FROM cte"
            )
            with pytest.raises(QueryExecutionError, match="not yet supported"):
                QueryExecutor(cat, QueryConfig()).execute(plan)


class TestRewriteTableRefs:
    def test_rewrites_table_name(self):
        from ray_sql.catalog import DatasetCatalog
        from ray_sql.executor import QueryExecutor
        executor = QueryExecutor(DatasetCatalog(), QueryConfig())
        result = executor._rewrite_table_refs(
            "SELECT name FROM employees WHERE id = 1", "employees"
        )
        assert result == "SELECT name FROM __input__ WHERE id = 1"

    def test_preserves_string_literal_containing_table_name(self):
        from ray_sql.catalog import DatasetCatalog
        from ray_sql.executor import QueryExecutor
        executor = QueryExecutor(DatasetCatalog(), QueryConfig())
        sql = "SELECT dept FROM employees WHERE dept = 'employees'"
        result = executor._rewrite_table_refs(sql, "employees")
        assert result == "SELECT dept FROM __input__ WHERE dept = 'employees'"

    def test_strip_limit(self):
        from ray_sql.catalog import DatasetCatalog
        from ray_sql.executor import QueryExecutor
        executor = QueryExecutor(DatasetCatalog(), QueryConfig())
        assert executor._strip_limit("SELECT a FROM t LIMIT 10") == "SELECT a FROM t"
        assert executor._strip_limit("SELECT a FROM t LIMIT 5;") == "SELECT a FROM t"
        assert executor._strip_limit("SELECT a FROM t") == "SELECT a FROM t"


class TestGlobalDistinct:
    def test_distinct_deduplicates_across_partitions(self):
        """DISTINCT must eliminate duplicates that span partition boundaries."""
        with ray_context():
            import ray
            cat = DatasetCatalog()
            # 4 rows, 4 blocks — "eng" and "sales" each appear in two blocks
            ds = ray.data.from_items([
                {"dept": "eng"},
                {"dept": "sales"},
                {"dept": "eng"},
                {"dept": "sales"},
            ]).repartition(4)
            cat.register("t", ds)
            plan = QueryPlanner(cat).plan("SELECT DISTINCT dept FROM t")
            rows = QueryExecutor(cat, QueryConfig()).execute(plan).take_all()
            assert {r["dept"] for r in rows} == {"eng", "sales"}
            assert len(rows) == 2  # global dedup, not 4 (one per partition)

    def test_distinct_limit_applied_after_dedup(self):
        """LIMIT on a DISTINCT query must be applied globally, not per partition."""
        with ray_context():
            import ray
            cat = DatasetCatalog()
            ds = ray.data.from_items([
                {"x": 1}, {"x": 1}, {"x": 2}, {"x": 2}, {"x": 3},
            ]).repartition(5)
            cat.register("t", ds)
            plan = QueryPlanner(cat).plan("SELECT DISTINCT x FROM t LIMIT 2")
            rows = QueryExecutor(cat, QueryConfig()).execute(plan).take_all()
            assert len(rows) == 2
            # All returned values must themselves be unique
            assert len({r["x"] for r in rows}) == 2


class TestPartitionFnSerialization:
    def test_pickle_roundtrip(self):
        schema = pa.schema([("x", pa.int64())])
        fn = _make_partition_fn("SELECT x FROM __input__", schema, QueryConfig())

        data = pickle.dumps(fn)
        fn2 = pickle.loads(data)  # noqa: S301

        batch = pa.table({"x": [1, 2, 3]})
        result = fn2(batch)
        assert result.column("x").to_pylist() == [1, 2, 3]
        fn2.close()
