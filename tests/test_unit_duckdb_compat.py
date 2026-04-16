"""Unit tests for DuckDB compatibility shim."""
from __future__ import annotations

import pyarrow as pa
from ray_sql._duckdb_compat import (
    _parse_version,
    create_connection,
    execute_to_arrow,
    explain_query,
    get_duckdb_runtime_env,
    get_duckdb_version,
    register_arrow,
    unregister_arrow,
)


class TestDuckDBCompat:
    def test_version_parsing(self):
        assert _parse_version("1.2.3") == (1, 2, 3)
        assert _parse_version("0.10.0") == (0, 10, 0)

    def test_get_version(self):
        v = get_duckdb_version()
        assert isinstance(v, str)
        assert "." in v

    def test_create_and_close_connection(self):
        conn = create_connection()
        assert conn is not None
        conn.close()

    def test_create_connection_with_spill(self):
        conn = create_connection(spill_to_disk=True)
        conn.close()

    def test_arrow_roundtrip(self):
        conn = create_connection()
        t = pa.table({"x": [1, 2, 3]})
        register_arrow(conn, "t", t)
        result = execute_to_arrow(conn, "SELECT x * 2 AS y FROM t")
        assert result.column("y").to_pylist() == [2, 4, 6]
        unregister_arrow(conn, "t")
        conn.close()

    def test_explain_returns_plan_text_not_key(self):
        """explain_query must return row[1] (plan text), not row[0] (explain key)."""
        conn = create_connection()
        register_arrow(conn, "t", pa.table({"a": [1]}))
        out = explain_query(conn, "SELECT a FROM t")
        assert isinstance(out, str)
        assert len(out) > 0
        # row[0] is the key name ("physical_plan"); row[1] is the actual plan text.
        assert out != "physical_plan"
        conn.close()

    def test_runtime_env(self):
        env = get_duckdb_runtime_env()
        assert "pip" in env
        assert any("duckdb" in p for p in env["pip"])
