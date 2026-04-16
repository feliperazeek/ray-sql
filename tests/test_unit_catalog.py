"""Unit tests for DatasetCatalog."""
from __future__ import annotations

import pytest
from ray_sql.catalog import DatasetCatalog
from ray_sql.exceptions import CatalogError

from helpers import ray_context


class TestDatasetCatalog:
    def test_register_and_get(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            ds = ray.data.from_items([{"a": 1, "b": "x"}])
            cat.register("t", ds)
            entry = cat.get("t")
            assert entry.name == "t"
            assert "a" in entry.column_names

    def test_invalid_name_rejected(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            with pytest.raises(CatalogError, match="Invalid"):
                cat.register("123bad", ray.data.from_items([{"a": 1}]))

    def test_duplicate_name_rejected(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            ds = ray.data.from_items([{"a": 1}])
            cat.register("t", ds)
            with pytest.raises(CatalogError, match="already registered"):
                cat.register("t", ds)

    def test_deregister(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1}]))
            cat.deregister("t")
            assert not cat.exists("t")

    def test_deregister_missing_raises(self):
        cat = DatasetCatalog()
        with pytest.raises(CatalogError, match="not found"):
            cat.deregister("nope")

    def test_list_tables_sorted(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("b", ray.data.from_items([{"x": 1}]))
            cat.register("a", ray.data.from_items([{"y": 2}]))
            assert cat.list_tables() == ["a", "b"]

    def test_get_schema(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1, "b": 2.0}]))
            s = cat.get_schema("t")
            assert "a" in s.names
            assert "b" in s.names

    def test_clear(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1}]))
            cat.clear()
            assert cat.list_tables() == []

    def test_operations_after_shutdown_fail(self):
        with ray_context():
            import ray
            cat = DatasetCatalog()
            cat.register("t", ray.data.from_items([{"a": 1}]))
            cat.shutdown()
            with pytest.raises(CatalogError, match="shut down"):
                cat.register("t2", ray.data.from_items([{"x": 2}]))

    def test_shutdown_is_idempotent(self):
        cat = DatasetCatalog()
        cat.shutdown()
        cat.shutdown()
