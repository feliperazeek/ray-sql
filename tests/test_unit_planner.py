"""Unit tests for QueryPlanner."""
from __future__ import annotations

import pytest
from ray_sql.catalog import DatasetCatalog
from ray_sql.exceptions import CatalogError, QueryPlanError
from ray_sql.planner import QueryPlanner, QueryType

from helpers import ray_context


class TestQueryPlanner:
    def test_simple_select_is_partition_local(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1}]))
            plan = QueryPlanner(cat).plan("SELECT a FROM t")
            assert QueryType.PARTITION_LOCAL in plan.query_types

    def test_group_by_classified_as_aggregate(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1, "b": 2}]))
            plan = QueryPlanner(cat).plan("SELECT a, SUM(b) FROM t GROUP BY a")
            assert QueryType.AGGREGATE in plan.query_types

    def test_window_classified(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1, "b": 2}]))
            plan = QueryPlanner(cat).plan(
                "SELECT a, ROW_NUMBER() OVER(ORDER BY b) FROM t"
            )
            assert QueryType.WINDOW in plan.query_types

    def test_join_classified(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t1", ray.data.from_items([{"id": 1}]))
            cat.register("t2", ray.data.from_items([{"id": 1}]))
            plan = QueryPlanner(cat).plan(
                "SELECT * FROM t1 JOIN t2 ON t1.id = t2.id"
            )
            assert QueryType.JOIN in plan.query_types

    def test_unknown_column_raises(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1}]))
            with pytest.raises((QueryPlanError, CatalogError)):
                QueryPlanner(cat).plan("SELECT nonexistent FROM t")

    def test_no_registered_tables_raises(self):
        cat = DatasetCatalog()
        with pytest.raises(QueryPlanError, match="No registered tables"):
            QueryPlanner(cat).plan("SELECT a FROM t")

    def test_limit_extraction(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1}]))
            plan = QueryPlanner(cat).plan("SELECT a FROM t LIMIT 10")
            assert plan.has_limit is True
            assert plan.limit_value == 10

    def test_explain_output_populated(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1}]))
            plan = QueryPlanner(cat).plan("SELECT a FROM t")
            assert isinstance(plan.explain_output, str)
            assert len(plan.explain_output) > 0

    def test_table_name_in_string_literal_not_matched(self):
        """Table name inside a string literal must not be counted as a table reference."""
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("employees", ray.data.from_items([{"dept": "engineering"}]))
            cat.register("sales", ray.data.from_items([{"x": 1}]))
            # 'sales' appears only inside a string literal — must NOT be a table ref
            plan = QueryPlanner(cat).plan(
                "SELECT dept FROM employees WHERE dept = 'sales'"
            )
            assert "employees" in plan.tables_referenced
            assert "sales" not in plan.tables_referenced

    def test_distinct_classified(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1}]))
            plan = QueryPlanner(cat).plan("SELECT DISTINCT a FROM t")
            assert QueryType.DISTINCT in plan.query_types
            assert plan.has_distinct is True

    def test_order_by_classified(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1}]))
            plan = QueryPlanner(cat).plan("SELECT a FROM t ORDER BY a")
            assert QueryType.ORDER_BY in plan.query_types

    def test_cte_classified(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1}]))
            plan = QueryPlanner(cat).plan(
                "WITH cte AS (SELECT a FROM t) SELECT a FROM cte"
            )
            assert QueryType.CTE in plan.query_types
