"""Unit tests for QueryConfig."""
from __future__ import annotations

import pytest
from ray_sql.configs import QueryConfig
from ray_sql.exceptions import QueryError


class TestQueryConfig:
    def test_defaults(self):
        c = QueryConfig()
        assert c.duckdb_threads == 1
        assert c.spill_to_disk is False
        assert c.auto_reconcile_schemas is True

    def test_frozen(self):
        c = QueryConfig()
        with pytest.raises(AttributeError):
            c.duckdb_threads = 99  # type: ignore[misc]

    def test_custom_values(self, tmp_path):
        spill_dir = str(tmp_path / "spill")
        c = QueryConfig(duckdb_threads=4, spill_to_disk=True, spill_directory=spill_dir)
        assert c.duckdb_threads == 4
        assert c.spill_to_disk is True
        assert c.spill_directory == spill_dir

    def test_rejects_zero_threads(self):
        with pytest.raises(QueryError, match="duckdb_threads"):
            QueryConfig(duckdb_threads=0)

    def test_rejects_negative_memory(self):
        with pytest.raises(QueryError, match="per_worker_memory"):
            QueryConfig(per_worker_memory_limit_bytes=-1)

    def test_rejects_blank_spill_directory(self):
        with pytest.raises(QueryError, match="spill_directory"):
            QueryConfig(spill_to_disk=True, spill_directory="  ")
