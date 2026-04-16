"""End-to-end integration test for Ray SQL.

This test exercises the full flow: init -> register -> query -> verify -> shutdown.
"""
from __future__ import annotations

import pytest
from ray_sql import RaySQL
from ray_sql.exceptions import QueryError

from helpers import ray_context


class TestEndToEnd:
    """Full end-to-end integration test using realistic data and queries."""

    def test_employee_queries(self):
        """Register an employee dataset and run several real queries against it."""
        with ray_context():
            import ray

            employees = ray.data.from_items([
                {"id": 1, "name": "Alice", "dept": "engineering", "salary": 120000},
                {"id": 2, "name": "Bob", "dept": "sales", "salary": 85000},
                {"id": 3, "name": "Carol", "dept": "engineering", "salary": 135000},
                {"id": 4, "name": "Dave", "dept": "sales", "salary": 90000},
                {"id": 5, "name": "Eve", "dept": "engineering", "salary": 110000},
            ])

            with RaySQL() as sql:
                sql.register("employees", employees)

                # Verify table is registered
                assert "employees" in sql.list_tables()
                schema = sql.get_schema("employees")
                assert "name" in schema.names
                assert "salary" in schema.names

                # Simple select
                all_rows = sql.query("SELECT * FROM employees").take_all()
                assert len(all_rows) == 5

                # Filter
                eng = sql.query(
                    "SELECT name FROM employees WHERE dept = 'engineering'"
                ).take_all()
                eng_names = {r["name"] for r in eng}
                assert eng_names == {"Alice", "Carol", "Eve"}

                # Scalar functions
                upper_names = sql.query(
                    "SELECT UPPER(name) AS uname FROM employees WHERE id <= 2"
                ).take_all()
                unames = {r["uname"] for r in upper_names}
                assert unames == {"ALICE", "BOB"}

                # Expression and aliasing
                bonuses = sql.query(
                    "SELECT name, salary * 0.1 AS bonus FROM employees "
                    "WHERE salary > 100000"
                ).take_all()
                assert len(bonuses) == 3
                for row in bonuses:
                    assert row["bonus"] > 10000

                # COALESCE / null handling
                nullable = ray.data.from_items([
                    {"x": 1, "y": None},
                    {"x": 2, "y": 10},
                ])
                sql.register("nullable", nullable)
                result = sql.query(
                    "SELECT x, COALESCE(y, 0) AS y_safe FROM nullable"
                ).take_all()
                by_x = {r["x"]: r["y_safe"] for r in result}
                assert by_x[1] == 0
                assert by_x[2] == 10

                # Explain works
                explain_out = sql.explain("SELECT name FROM employees")
                assert "RaySQL Execution Plan" in explain_out
                assert "DuckDB EXPLAIN" in explain_out

            # After context manager exit, operations should fail
            with pytest.raises(QueryError, match="shut down"):
                sql.query("SELECT * FROM employees")

    def test_global_distinct(self):
        """SELECT DISTINCT must produce globally unique rows across all partitions."""
        with ray_context():
            import ray

            # 6 rows forced into 6 blocks — each unique value appears in multiple blocks
            ds = ray.data.from_items([
                {"dept": "engineering"},
                {"dept": "sales"},
                {"dept": "engineering"},
                {"dept": "sales"},
                {"dept": "marketing"},
                {"dept": "marketing"},
            ]).repartition(6)

            with RaySQL() as sql:
                sql.register("t", ds)
                rows = sql.query("SELECT DISTINCT dept FROM t").take_all()
                depts = {r["dept"] for r in rows}
                assert depts == {"engineering", "sales", "marketing"}
                assert len(rows) == 3  # not 6 (one per raw row) or more

    def test_multiple_datasets(self):
        """Register multiple datasets and verify independent queries."""
        with ray_context():
            import ray

            products = ray.data.from_items([
                {"sku": "A1", "price": 29.99, "category": "electronics"},
                {"sku": "B2", "price": 9.99, "category": "books"},
                {"sku": "C3", "price": 49.99, "category": "electronics"},
            ])
            orders = ray.data.from_items([
                {"order_id": 1, "sku": "A1", "qty": 2},
                {"order_id": 2, "sku": "B2", "qty": 1},
            ])

            with RaySQL() as sql:
                sql.register("products", products)
                sql.register("orders", orders)
                assert sql.list_tables() == ["orders", "products"]

                # Query each table independently
                expensive = sql.query(
                    "SELECT sku, price FROM products WHERE price > 20"
                ).take_all()
                assert len(expensive) == 2

                order_rows = sql.query(
                    "SELECT order_id, qty FROM orders WHERE qty > 1"
                ).take_all()
                assert len(order_rows) == 1
                assert order_rows[0]["order_id"] == 1

                # Deregister and verify
                sql.deregister("orders")
                assert "orders" not in sql.list_tables()
                assert "products" in sql.list_tables()
