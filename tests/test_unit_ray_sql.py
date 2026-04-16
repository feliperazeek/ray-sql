"""Unit tests for RaySQL user-facing API."""
from __future__ import annotations

import pytest
from ray_sql import QuerySyntaxError, RaySQL
from ray_sql.exceptions import QueryError

from helpers import ray_context


class TestRaySQLInit:
    def test_starts_with_empty_tables(self):
        sql = RaySQL()
        assert sql.list_tables() == []
        sql.shutdown()

    def test_duckdb_version_available(self):
        assert "." in RaySQL.duckdb_version()

    def test_list_functions_dynamic(self):
        fns = RaySQL.list_functions(dynamic=True)
        assert isinstance(fns, list)
        assert len(fns) > 50

    def test_list_functions_static(self):
        fns = RaySQL.list_functions(dynamic=False)
        assert "COUNT" in fns
        assert "AVG" in fns
        assert "ROW_NUMBER" in fns


class TestRaySQLQuery:
    def test_simple_query(self):
        with ray_context():
            import ray
            sql = RaySQL()
            sql.register(
                "t",
                ray.data.from_items([{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}]),
            )
            rows = sql.query("SELECT name FROM t WHERE id = 1").take_all()
            assert len(rows) == 1
            assert rows[0]["name"] == "Alice"
            sql.shutdown()

    def test_rejects_dml(self):
        with pytest.raises(QuerySyntaxError):
            RaySQL().query("INSERT INTO t VALUES (1)")

    def test_rejects_ddl(self):
        with pytest.raises(QuerySyntaxError):
            RaySQL().query("DROP TABLE t")


class TestRaySQLExplain:
    def test_explain_output(self):
        with ray_context():
            import ray
            with RaySQL() as sql:
                sql.register("t", ray.data.from_items([{"a": 1}]))
                out = sql.explain("SELECT a FROM t")
                assert "RaySQL Execution Plan" in out
                assert "DuckDB version:" in out
                assert "DuckDB EXPLAIN" in out

    def test_dialect_warnings_detected(self):
        """Dialect pitfalls are detected by validate_dialect."""
        from ray_sql._dialect_validator import validate_dialect
        warnings = validate_dialect("SELECT ISNULL(a, 0) FROM t")
        assert any("COALESCE" in w for w in warnings)

        warnings = validate_dialect("SELECT TOP 10 * FROM t")
        assert any("LIMIT" in w for w in warnings)


class TestRaySQLLifecycle:
    def test_context_manager(self):
        with ray_context():
            import ray
            with RaySQL() as sql:
                sql.register("t", ray.data.from_items([{"a": 1}]))
                rows = sql.query("SELECT a FROM t").take_all()
                assert len(rows) == 1
            with pytest.raises(QueryError, match="shut down"):
                sql.query("SELECT a FROM t")

    def test_shutdown_is_idempotent(self):
        sql = RaySQL()
        sql.shutdown()
        sql.shutdown()

    def test_operations_after_shutdown_fail(self):
        with ray_context():
            import ray
            sql = RaySQL()
            sql.register("t", ray.data.from_items([{"a": 1}]))
            sql.shutdown()
            with pytest.raises(QueryError, match="shut down"):
                sql.register("t2", ray.data.from_items([{"x": 1}]))
