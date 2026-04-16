"""Schema validation and cross-partition reconciliation.

Provides schema type checking for DuckDB compatibility, cross-partition
schema merging, and per-partition validation guards.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .exceptions import SchemaValidationError

if TYPE_CHECKING:
    import pyarrow as pa
    import ray.data

logger = logging.getLogger(__name__)

_DUCKDB_SUPPORTED_PREFIXES: tuple[str, ...] = (
    "int", "uint", "float", "double", "half_float",
    "bool", "string", "large_string", "utf8", "large_utf8",
    "binary", "large_binary", "date", "time", "timestamp",
    "duration", "decimal", "null",
    "list", "large_list", "fixed_size_list",
    "struct", "map", "dictionary",
)


def _is_duckdb_compatible(arrow_type: pa.DataType) -> bool:
    """Check whether an Arrow type can be handled by DuckDB."""
    import pyarrow as pa
    del pa
    type_str = str(arrow_type).split("(")[0].split("<")[0].lower()
    return any(type_str.startswith(p) for p in _DUCKDB_SUPPORTED_PREFIXES)


def _to_arrow_schema(raw_schema: object) -> pa.Schema:
    """Convert a Ray schema to a PyArrow Schema."""
    import pyarrow as pa
    if isinstance(raw_schema, pa.Schema):
        return raw_schema
    return pa.schema([(n, t) for n, t in zip(raw_schema.names, raw_schema.types, strict=True)])


def validate_registration_schema(schema: pa.Schema) -> list[tuple[str, str]]:
    """Return list of (field_name, type_str) for unsupported DuckDB types."""
    unsupported = []
    for field in schema:
        if not _is_duckdb_compatible(field.type):
            unsupported.append((field.name, str(field.type)))
    return unsupported


class _CastBatchFn:
    """Serialization-safe callable that casts Arrow batches to a canonical schema.

    Replaces the ``lambda batch: self._cast_batch(batch, canonical)`` that was
    previously passed to ``map_batches``. A lambda captures ``self`` (the
    SchemaReconciler), which makes the closure fragile if the reconciler ever
    acquires non-picklable state. This named class captures only what it needs.
    """

    def __init__(self, canonical: pa.Schema) -> None:
        self._canonical = canonical

    def __call__(self, batch: pa.Table) -> pa.Table:
        return SchemaReconciler._cast_batch(batch, self._canonical)


class SchemaReconciler:
    """Reconcile schemas across partitions before query execution.

    Strategy:
      1. Sample schemas from a subset of partitions.
      2. Fast path: all identical -> pass through.
      3. Slow path: merge schemas, then cast each partition to the canonical schema.
    """

    def reconcile(
        self, dataset: ray.data.Dataset, sample_size: int = 10,
    ) -> tuple[ray.data.Dataset, pa.Schema]:
        """Reconcile schema across dataset partitions.

        Args:
            dataset: The Ray Dataset to reconcile.
            sample_size: Number of partitions to sample for schema comparison.

        Returns:
            Tuple of (possibly transformed dataset, canonical schema).
        """
        import pyarrow as pa
        del pa
        sampled = self._sample_schemas(dataset, sample_size)
        if not sampled:
            raw = dataset.schema()
            if raw is None:
                raise SchemaValidationError("Dataset has no inferrable schema.")
            return dataset, _to_arrow_schema(raw)

        unique = list({str(s): s for s in sampled}.values())
        if len(unique) == 1:
            return dataset, unique[0]

        logger.info("Found %d distinct schemas. Merging before query.", len(unique))
        canonical = self._merge(unique)
        dataset = dataset.map_batches(
            _CastBatchFn(canonical), batch_format="pyarrow",
        )
        return dataset, canonical

    def _sample_schemas(
        self, dataset: ray.data.Dataset, sample_size: int,
    ) -> list[pa.Schema]:
        """Read schemas from a sample of partitions."""
        import pyarrow as pa

        import ray as _ray
        schemas: list[pa.Schema] = []
        try:
            refs = dataset.get_internal_block_refs()
            for i, ref in enumerate(refs):
                if i >= sample_size:
                    break
                block = _ray.get(ref)  # type: ignore[call-overload]
                if isinstance(block, pa.Table):
                    schemas.append(block.schema)
        except Exception:
            raw = dataset.schema()
            if raw is not None:
                schemas.append(_to_arrow_schema(raw))
        return schemas

    def _merge(self, schemas: list[pa.Schema]) -> pa.Schema:
        """Merge multiple schemas into one canonical schema."""
        import pyarrow as pa
        try:
            return pa.unify_schemas(schemas)
        except pa.ArrowInvalid as e:
            raise SchemaValidationError(
                f"Cannot merge partition schemas: {e}"
            ) from e

    @staticmethod
    def _cast_batch(batch: pa.Table, canonical: pa.Schema) -> pa.Table:
        """Cast a batch to match the canonical schema."""
        import pyarrow as pa
        if batch.schema.equals(canonical):
            return batch
        columns = []
        for field in canonical:
            if field.name in batch.schema.names:
                col = batch.column(field.name)
                if col.type != field.type:
                    col = col.cast(field.type)
                columns.append(col)
            else:
                columns.append(pa.nulls(batch.num_rows, type=field.type))
        return pa.table(
            {f.name: c for f, c in zip(canonical, columns, strict=True)},
            schema=canonical,
        )


def reconcile_schemas(
    dataset: ray.data.Dataset, sample_size: int = 10,
) -> tuple[ray.data.Dataset, pa.Schema]:
    """Module-level convenience — delegates to SchemaReconciler."""
    return SchemaReconciler().reconcile(dataset, sample_size)


def validate_partition_schema(batch: pa.Table, expected: pa.Schema) -> None:
    """Fast per-partition guard: check for missing columns or incompatible types."""
    import pyarrow as pa
    actual_names = set(batch.schema.names)
    expected_names = set(expected.names)
    missing = expected_names - actual_names
    if missing:
        raise SchemaValidationError(
            f"Partition missing columns: {missing}. "
            f"Expected: {expected.names}, got: {batch.schema.names}."
        )
    for field in expected:
        actual_field = batch.schema.field(field.name)
        if actual_field.type == pa.null():
            continue
        if actual_field.type != field.type and not _is_duckdb_compatible(actual_field.type):
            raise SchemaValidationError(
                f"Column '{field.name}': expected {field.type}, "
                f"got incompatible {actual_field.type}"
            )


def validate_output_schema(dataset: ray.data.Dataset) -> pa.Schema:
    """Verify result dataset has a consistent schema."""
    import pyarrow as pa
    schema = dataset.schema()
    if schema is None:
        raise SchemaValidationError("Query produced a dataset with no schema.")
    if isinstance(schema, pa.Schema):
        return schema
    return pa.schema(
        [(n, t) for n, t in zip(schema.names, schema.types, strict=True)]
    )
