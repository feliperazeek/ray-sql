"""Thread-safe dataset catalog: name <-> Ray Dataset registry."""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._schema_reconciler import validate_registration_schema
from .exceptions import CatalogError

if TYPE_CHECKING:
    import pyarrow as pa
    import ray.data

_VALID_NAME = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


@dataclass(frozen=True)
class CatalogEntry:
    """Immutable record for a registered dataset."""

    name: str
    dataset: ray.data.Dataset
    schema: pa.Schema
    column_names: frozenset[str]
    estimated_size_bytes: int | None


class DatasetCatalog:
    """Thread-safe registry of named Ray Datasets.

    Uses RLock (reentrant) to prevent TOCTOU races: check-then-act is done
    under a single lock acquisition.
    """

    def __init__(self) -> None:
        self._entries: dict[str, CatalogEntry] = {}
        self._lock = threading.RLock()
        self._shutdown = False

    def _check_shutdown(self) -> None:
        """Fail fast if catalog has been shut down."""
        if self._shutdown:
            raise CatalogError("DatasetCatalog has been shut down.")

    def register(
        self,
        name: str,
        dataset: ray.data.Dataset,
        *,
        schema: pa.Schema | None = None,
    ) -> None:
        """Register a Ray Dataset as a named table.

        Args:
            name: Table name (must match ``[a-zA-Z_][a-zA-Z0-9_]*``).
            dataset: The Ray Dataset to register.
            schema: Optional explicit Arrow schema. Inferred from dataset if omitted.

        Raises:
            CatalogError: If name is invalid, table already exists, or schema
                contains DuckDB-unsupported types.
        """
        import pyarrow as pa

        if not name or not _VALID_NAME.match(name):
            raise CatalogError(
                f"Invalid table name '{name}'. "
                "Must match [a-zA-Z_][a-zA-Z0-9_]*"
            )

        # Schema inference OUTSIDE lock (may be slow — Ray materialization)
        if schema is not None:
            arrow_schema = schema
        else:
            raw = dataset.schema()
            if raw is None:
                raise CatalogError(f"Cannot infer schema for '{name}'.")
            if isinstance(raw, pa.Schema):
                arrow_schema = raw
            else:
                arrow_schema = pa.schema(
                    [(n, t) for n, t in zip(raw.names, raw.types, strict=True)]
                )

        unsupported = validate_registration_schema(arrow_schema)
        if unsupported:
            raise CatalogError(
                f"Table '{name}' has DuckDB-unsupported types: {unsupported}"
            )

        try:
            size = dataset.size_bytes()
        except Exception:
            size = None

        entry = CatalogEntry(
            name=name,
            dataset=dataset,
            schema=arrow_schema,
            column_names=frozenset(arrow_schema.names),
            estimated_size_bytes=size,
        )

        # SINGLE lock acquisition for check + insert (TOCTOU fix)
        with self._lock:
            self._check_shutdown()
            if name in self._entries:
                raise CatalogError(
                    f"Table '{name}' already registered. Deregister first."
                )
            self._entries[name] = entry

    def deregister(self, name: str) -> None:
        """Remove a previously registered table.

        Raises:
            CatalogError: If table not found or catalog is shut down.
        """
        with self._lock:
            self._check_shutdown()
            if name not in self._entries:
                raise CatalogError(f"Table '{name}' not found.")
            del self._entries[name]

    def get(self, name: str) -> CatalogEntry:
        """Look up a registered table by name.

        Raises:
            CatalogError: If table not found or catalog is shut down.
        """
        with self._lock:
            self._check_shutdown()
            if name not in self._entries:
                raise CatalogError(
                    f"Table '{name}' not found. "
                    f"Available: {sorted(self._entries.keys())}"
                )
            return self._entries[name]

    def get_schema(self, name: str) -> pa.Schema:
        """Return the Arrow schema for a registered table."""
        return self.get(name).schema

    def list_tables(self) -> list[str]:
        """Return sorted list of registered table names."""
        with self._lock:
            self._check_shutdown()
            return sorted(self._entries.keys())

    def exists(self, name: str) -> bool:
        """Check whether a table name is registered."""
        with self._lock:
            return name in self._entries

    def clear(self) -> None:
        """Remove all registered tables."""
        with self._lock:
            self._entries.clear()

    def shutdown(self) -> None:
        """Mark catalog as shut down. Idempotent."""
        with self._lock:
            self._shutdown = True
            self._entries.clear()
