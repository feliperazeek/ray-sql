"""Configuration for Ray SQL query execution."""
from __future__ import annotations

from dataclasses import dataclass

from .exceptions import QueryError


@dataclass(frozen=True)
class QueryConfig:
    """Immutable configuration for RaySQL query execution.

    All memory/size values are in bytes.
    """

    duckdb_threads: int = 1
    per_worker_memory_limit_bytes: int = 512 * 1024 * 1024
    max_partition_bytes: int = 512 * 1024 * 1024
    spill_to_disk: bool = False
    spill_directory: str | None = None
    broadcast_join_threshold_bytes: int = 256 * 1024 * 1024
    global_distinct_threshold_bytes: int = 512 * 1024 * 1024
    allow_global_window: bool = False
    global_window_threshold_bytes: int = 256 * 1024 * 1024
    auto_reconcile_schemas: bool = True
    schema_sample_size: int = 10
    warn_on_full_sort: bool = True
    validate_workers_on_init: bool = False
    warn_dialect_pitfalls: bool = True
    ensure_duckdb_on_workers: bool = True

    def __post_init__(self) -> None:
        if self.duckdb_threads < 1:
            raise QueryError("duckdb_threads must be >= 1")
        if self.per_worker_memory_limit_bytes <= 0:
            raise QueryError("per_worker_memory_limit_bytes must be > 0")
        if self.max_partition_bytes <= 0:
            raise QueryError("max_partition_bytes must be > 0")
        if self.broadcast_join_threshold_bytes < 0:
            raise QueryError("broadcast_join_threshold_bytes must be >= 0")
        if self.global_distinct_threshold_bytes <= 0:
            raise QueryError("global_distinct_threshold_bytes must be > 0")
        if self.global_window_threshold_bytes <= 0:
            raise QueryError("global_window_threshold_bytes must be > 0")
        if self.schema_sample_size < 1:
            raise QueryError("schema_sample_size must be >= 1")
        if (
            self.spill_to_disk
            and self.spill_directory is not None
            and not self.spill_directory.strip()
        ):
            raise QueryError("spill_directory must not be blank when set")
