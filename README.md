# RaySQL — SQL Query Layer for Ray Datasets

**Status:** POC (Phase 1)

---

## 1. Problem Statement

The Ray Data SDK (`ray_data`) provides read/write access to Ray Datasets across different formats (Parquet, CSV, JSON, Avro, and more). It has no SQL query layer.

Users who need analytical operations today — filtering, projections, GROUP BY, window functions, JOINs — must fall back to Ray's imperative Python API:

```python
# What users have to write today
result = (
    dataset
    .filter(lambda row: row["dept"] == "engineering")
    .map(lambda row: {**row, "name": row["name"].upper()})
)
```

This forces ML engineers and data scientists onto a low-level API for tasks that can be naturally expressed as SQL.

**RaySQL** solves this by providing a standard SQL interface directly over registered Ray Datasets, using DuckDB as the per-partition execution engine.

```python
# What users can write with RaySQL
with RaySQL() as sql:
    sql.register("employees", dataset)
    result = sql.query(
        "SELECT UPPER(name) AS name, dept FROM employees WHERE dept = 'engineering'"
    )
```

---

## 2. Goals

### In Scope

- SQL `SELECT` queries (filters, projections, scalar expressions, `LIMIT`, `DISTINCT`) over registered Ray Datasets
- Zero-copy Arrow ↔ DuckDB integration
- Thread-safe dataset registry with schema validation at registration time
- SQL syntax and dialect validation
- Schema drift detection and cross-partition reconciliation

### Out of Scope (coming soon on future phases)

- Aggregation queries (`GROUP BY`, `SUM`, `AVG`, `COUNT`)
- Window functions (`OVER`, `PARTITION BY`)
- Cross-dataset JOINs
- CTEs (`WITH ... AS`)
- Distributed `ORDER BY` with merge sort
- Query caching or materialization of intermediate results
- Custom UDFs

---

## 3. Architecture

### System Diagram

```
User: sql.query("SELECT ...")
         │
    ┌────▼──────────────────────┐
    │  RaySQL                   │  Context manager, shutdown guard,
    │  (ray_sql.py)             │  public API surface
    └────┬──────────────────────┘
         │
    ┌────▼─────────────────┐    ┌───────────────────────┐
    │  QueryPlanner        │───▶│  DatasetCatalog       │
    │  (planner.py)        │    │  (catalog.py)         │
    │  SQL → ExecutionPlan │    │  name → CatalogEntry  │
    └────┬─────────────────┘    └───────────────────────┘
         │
    ┌────▼─────────────────┐
    │  QueryExecutor       │  Dispatches by QueryType:
    │  (executor.py)       │  ├─ PARTITION_LOCAL ✅ (Phase A)
    │                      │  ├─ DISTINCT        ✅ (Phase B — two-phase global dedup)
    │                      │  ├─ AGGREGATE       🔲 (Phase C)
    │                      │  ├─ WINDOW          🔲 (Phase D)
    │                      │  └─ JOIN            🔲 (Phase E)
    └────┬─────────────────┘
         │
    ┌────▼─────────────────┐
    │  _PartitionFn        │  Serialization-safe callable for
    │  (executor.py)       │  dataset.map_batches()
    └────┬─────────────────┘
         │
    ┌────▼─────────────────┐
    │  _duckdb_compat      │  Centralized DuckDB API shim.
    │  (_duckdb_compat.py) │  Zero-copy Arrow via conn.register()
    └──────────────────────┘
```

---

## 5. Execution Model

### Phase A: Partition-Local Queries

Partition-local queries (SELECT, WHERE, scalar functions, LIMIT) are the foundational case. The entire query runs independently inside each Ray worker against its partition — no cross-partition coordination required.

```
Driver                         Ray Worker 1              Ray Worker 2
──────                         ────────────              ────────────
sql.query("SELECT ...")
  │
  ├── planner.plan(sql)
  │     └── creates empty DuckDB, runs EXPLAIN
  │         to validate columns/types at plan time
  │
  ├── executor.execute(plan)
  │     └── dataset.map_batches(_PartitionFn)
  │                                │                         │
  │                         batch (Arrow Table)       batch (Arrow Table)
  │                                │                         │
  │                         _PartitionFn.__call__     _PartitionFn.__call__
  │                           conn.register(batch)      conn.register(batch)
  │                           conn.execute(sql)         conn.execute(sql)
  │                           → Arrow Table             → Arrow Table
  │
  └── returns Ray Dataset (lazy)
```

Key property: DuckDB connections are **never shared**. Each worker gets its own `_PartitionFn` copy via Ray's serialization, with a lazily initialized connection created on first call after deserialization.

### SQL Rewriting

Before dispatch to `map_batches`, the table name in the SQL is rewritten to `__input__`, which is the name used when registering the Arrow batch into the per-partition DuckDB connection:

```
"SELECT name FROM employees WHERE dept = 'eng'"
              ↓
"SELECT name FROM __input__  WHERE dept = 'eng'"
```

### Schema Validation Flow

```
register("t", dataset)
  │
  ├── 1. Infer Arrow schema (or accept explicit)
  ├── 2. validate_registration_schema() — check DuckDB type compatibility
  ├── 3. dataset.size_bytes() — estimate size for future partitioning decisions
  └── 4. Store CatalogEntry (immutable frozen dataclass)

query("SELECT ...")
  │
  ├── 1. reject_non_select() — block DML/DDL
  ├── 2. validate_dialect() — warn on dialect pitfalls
  ├── 3. planner.plan():
  │     ├── extract referenced tables (regex scan against known names)
  │     ├── create ephemeral DuckDB with empty tables matching registered schemas
  │     ├── run EXPLAIN — catches unknown columns, type mismatches at plan time
  │     └── classify query types
  └── 4. executor.execute():
        ├── (optional) reconcile_schemas() — merge drifted partition schemas
        ├── (optional) repartition — if blocks exceed max_partition_bytes
        ├── rewrite table refs → __input__
        └── dataset.map_batches(_PartitionFn)
              └── per partition: validate_partition_schema → execute → Arrow result
```

---

## 6. Concurrency and Thread Safety

All shared mutable state is guarded. The implementation follows the patterns established in `ray_data` (`DatasetIO`, `MultiFormatJob`).

| Component | Lock | What it protects |
|---|---|---|
| `DatasetCatalog._lock` | `threading.RLock` | `_entries` dict, `_shutdown` flag. Single acquisition for check + insert to prevent TOCTOU. |
| `RaySQL._lock` | `threading.RLock` | `_shutdown` flag. Guards all public method entry points. |
| `_dynamic_cache` in `_dialect_validator` | `threading.Lock` | Double-checked locking for DuckDB function catalog cache population. |
| `_PartitionFn._conn` | N/A (worker-local) | Each serialized copy on a worker is single-threaded within `map_batches`. |

### Serialization Safety

`_PartitionFn` cannot be pickled with an open DuckDB connection. This is handled via `__getstate__`/`__setstate__` (the same pattern used by `FileSystemProvider` in `refreshable_filesystem`):

```python
def __getstate__(self) -> dict:
    state = self.__dict__.copy()
    state["_conn"] = None       # excluded from pickle
    return state

def __setstate__(self, state: dict) -> None:
    self.__dict__.update(state) # conn is None; created lazily on worker
```

### Resource Lifecycle

```
Primary:   _PartitionFn.close()          — explicit, deterministic
Secondary: _PartitionFn.__del__()        — GC fallback
Shutdown:  RaySQL.shutdown()             — sets flag, calls catalog.shutdown()
           DatasetCatalog.shutdown()     — sets flag, clears entries
Context:   RaySQL.__exit__()             — calls shutdown(), idempotent
```

---

## 7. Dependency Management

DuckDB is isolated behind a single compatibility shim (`_duckdb_compat.py`). No other module imports `duckdb` directly. When DuckDB releases breaking API changes, only this one file requires updating.

**Version pinning:** `duckdb>=0.10.0,<2.0.0`

**Worker availability:** DuckDB may not be installed on Ray workers by default. Two mechanisms handle this:

1. `QueryConfig(ensure_duckdb_on_workers=True)` (default) — probes one worker on first query; if DuckDB is missing, injects `runtime_env={"pip": ["duckdb>=0.10.0,<2.0.0"]}` into `map_batches`.
2. `QueryConfig(validate_workers_on_init=True)` — validates all workers at `RaySQL()` construction time (fails fast before any query).

Users can also pass the env at `ray.init()` for cluster-level control:

```python
ray.init(runtime_env=get_duckdb_runtime_env())
```

---

## 8. Configuration

`QueryConfig` is an immutable frozen dataclass. All fields are validated at construction.

| Field | Default | Purpose |
|---|---|---|
| `duckdb_threads` | `1` | Threads per DuckDB connection (per partition) |
| `per_worker_memory_limit_bytes` | `512 MB` | DuckDB memory cap per worker |
| `max_partition_bytes` | `512 MB` | Auto-repartition trigger threshold |
| `spill_to_disk` | `False` | Enable DuckDB disk spill for large partitions |
| `spill_directory` | `None` | Custom spill path (defaults to `tempfile.mkdtemp`) |
| `auto_reconcile_schemas` | `True` | Detect and merge schema drift before execution |
| `schema_sample_size` | `10` | Partitions sampled for schema comparison |
| `warn_dialect_pitfalls` | `True` | Log warnings for non-DuckDB SQL patterns |
| `ensure_duckdb_on_workers` | `True` | Probe workers and inject runtime_env if needed |
| `validate_workers_on_init` | `False` | Eagerly validate DuckDB on all workers at init |
| `broadcast_join_threshold_bytes` | `256 MB` | Reserved for Phase E broadcast JOIN |
| `global_distinct_threshold_bytes` | `512 MB` | Input size cap for global DISTINCT collect-to-driver. Queries above this threshold raise an error. Increase to allow larger DISTINCT scans. |
| `allow_global_window` | `False` | Reserved for Phase D global window |
| `global_window_threshold_bytes` | `256 MB` | Reserved for Phase D window memory guard |

---

## 9. Delivery Phases

RaySQL is being built in five phases, each adding a layer of SQL capability on top of the last. The phasing exists because not all SQL operations distribute the same way — some are trivially parallel, others require coordination across the cluster, and the engineering complexity grows accordingly.

**Phase A — Filter and transform (done)**
The foundation. Users can run SELECT queries that filter rows, rename or transform columns, and apply functions like UPPER, COALESCE, and date formatting. Every partition processes its slice of data independently with no coordination between workers. This covers the majority of day-to-day data pipeline work.

**Phase B — Correctness hardening (done)**
Not a new feature — a quality gate. Phase A shipped with a handful of known edge cases where users could get wrong results silently (DISTINCT returning per-partition duplicates, table names matching inside string literals). Phase B fixes these before any further capability is added.

**Phase C — Aggregation**
GROUP BY, COUNT, SUM, AVG, MIN, MAX. This requires a two-step execution: each worker computes partial aggregates over its partition, then the driver merges them into a final result. Some functions like MEDIAN cannot be decomposed this way and will require special handling.

**Phase D — Window functions**
ROW_NUMBER, RANK, LAG, LEAD, and similar analytical functions. These are harder than aggregation because they require ordering and ranking across rows, which may span partition boundaries. The implementation strategy depends on whether the user's PARTITION BY columns align with how the data is already split in Ray.

**Phase E — Joins and CTEs**
Multi-table JOINs and WITH clauses. Small tables can be broadcast to every worker and joined locally. Large tables require shuffling both datasets so matching rows land on the same worker. CTEs are handled by materializing each clause as an intermediate dataset before executing the final query against it.

### Phase A — Partition-Local Queries (POC complete)

**Scope:** SELECT, WHERE, scalar functions (UPPER, LOWER, CAST, COALESCE, math, string, date), LIMIT, DISTINCT (per-partition), expressions and aliasing.

**What was built:**
- All core modules: `ray_sql.py`, `catalog.py`, `planner.py`, `executor.py`, `_duckdb_compat.py`, `_dialect_validator.py`, `_schema_reconciler.py`, `configs.py`, `exceptions.py`
- Full thread safety model (8 concurrency issues identified and resolved)
- Unit tests for all modules and integration tests
- Query classification stubs for future phases (AGGREGATE, WINDOW, JOIN, CTE, ORDER_BY)

**Correctness scope:** Any query that produces correct results by running independently per partition with no cross-partition coordination. This covers the majority of filter, transform, and projection workloads.

---

### Phase B — Correctness Hardening (complete)

Fixed the known gaps from Phase A without adding new execution strategies.

| Item | Status | Description |
|---|---|---|
| Global DISTINCT | ✅ Done | Two-phase execution: per-partition DISTINCT via `map_batches` reduces cardinality, then partial results are collected to the driver and deduplicated globally in a single DuckDB connection. Fast path skips Phase 2 when the dataset is a single block. Size-gated by `global_distinct_threshold_bytes` (default 512 MB) to prevent accidental driver OOM. |
| Table ref extraction | ✅ Done | Strip single-quoted string literals before regex scan so that a table named `sales` does not match `WHERE dept = 'sales'`. Same fix applied to `_rewrite_table_refs` to prevent value corruption. |
| `explain_query` column index | ✅ Done | Fixed `row[0]` → `row[1]`. DuckDB EXPLAIN returns `(explain_key, explain_value)`; `row[0]` was returning the key name, not the plan text. |
| CTE / ORDER BY guards | ✅ Done | CTE and ORDER BY queries now raise `QueryExecutionError` explicitly instead of silently falling through to partition-local execution with wrong results. |
| Schema reconciler serialization | ✅ Done | Replaced the `lambda batch: self._cast_batch(batch, canonical)` passed to `map_batches` with a named `_CastBatchFn` class that captures only the canonical schema. Eliminates the risk of pickle failures if `SchemaReconciler` acquires non-picklable state. |

---

### Phase C — Aggregation (GROUP BY)

**Scope:** `GROUP BY`, `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `HAVING`.

**Execution strategy:** Two-phase aggregation.

```
Phase 1 — map_batches (per partition):
  SELECT dept, SUM(salary) AS partial_sum, COUNT(*) AS cnt
  FROM __input__ GROUP BY dept

Phase 2 — reduce on driver (merge partials):
  SELECT dept, SUM(partial_sum) AS total_salary, SUM(cnt) AS headcount
  FROM partials GROUP BY dept
```

**Challenges:**
- Aggregate function decomposition: only decomposable functions (SUM, COUNT, MIN, MAX) work cleanly in two phases. AVG requires SUM + COUNT. Non-decomposable functions (MEDIAN, PERCENTILE_CONT) require full data collection.
- HAVING must be applied after the global merge, not per partition.
- Partial aggregate schema must be inferred per query, not fixed.

---

### Phase D — Window Functions

**Scope:** `ROW_NUMBER()`, `RANK()`, `DENSE_RANK()`, `LAG()`, `LEAD()`, `FIRST_VALUE()`, `LAST_VALUE()` with `OVER (PARTITION BY ... ORDER BY ...)`.

**Execution strategies:**

| Case | Strategy |
|---|---|
| `PARTITION BY` keys align with Ray partition keys | Execute window per partition — zero shuffle |
| `OVER (ORDER BY ...)` with no PARTITION BY (global window) | Collect all data, gated by `allow_global_window=True` and `global_window_threshold_bytes` |
| `PARTITION BY` on arbitrary keys | Hash-repartition dataset by window partition keys, then apply per-partition DuckDB window |

**Challenges:**
- Determining whether the dataset's physical partitioning aligns with the SQL `PARTITION BY` columns
- Global ORDER BY within a window requires a total order across partitions — per-partition rank is meaningless without a shuffle
- Global window on large datasets requires memory guards and explicit user opt-in

---

### Phase E — JOINs and CTEs

**Scope:** `INNER JOIN`, `LEFT JOIN`, `RIGHT JOIN`, `WITH ... AS` CTEs.

**JOIN execution strategies:**

| Strategy | Trigger | Mechanism |
|---|---|---|
| Broadcast JOIN | Right table <= `broadcast_join_threshold_bytes` (default 256 MB) | Collect small table to driver as Arrow bytes; pass to each worker; register as a second view in per-partition DuckDB |
| Shuffle JOIN | Right table > threshold | Hash-repartition both datasets on join key, then local DuckDB join per co-located partition pair |

**CTE execution strategy:**
- Materialize each CTE clause as a named intermediate Ray Dataset
- Register it in the catalog under a temporary name
- Execute the final SELECT against it
- Deregister on completion

**Challenges:**
- Shuffle JOIN requires deterministic, consistent partitioning of both datasets on the join key
- CTEs referenced multiple times must be deduplicated to avoid redundant materialization
- Cartesian products (JOIN without ON clause) must be rejected or gated behind a size guard

---

## 10. Usage Examples

### Basic Query

```python
import ray
from ray_sql import RaySQL

ray.init()

with RaySQL() as sql:
    ds = ray.data.read_parquet("s3://bucket/employees/")
    sql.register("employees", ds)

    result = sql.query("""
        SELECT dept, UPPER(name) AS name, salary * 1.1 AS adjusted_salary
        FROM employees
        WHERE active = true AND salary > 80000
    """)

    result.write_parquet("s3://bucket/output/")
```

### Multiple Tables

```python
with RaySQL() as sql:
    sql.register("products", ray.data.read_parquet("s3://bucket/products/"))
    sql.register("inventory", ray.data.read_parquet("s3://bucket/inventory/"))

    # Each query runs independently against its registered dataset
    electronics = sql.query(
        "SELECT sku, price FROM products WHERE category = 'electronics'"
    )
    low_stock = sql.query(
        "SELECT sku FROM inventory WHERE qty < 10"
    )
```

### Explicit Schema

```python
import pyarrow as pa

schema = pa.schema([
    ("id", pa.int64()),
    ("name", pa.string()),
    ("score", pa.float64()),
])

sql.register("scores", dataset, schema=schema)
```

### Explain Plan

```python
print(sql.explain("SELECT dept, salary FROM employees WHERE salary > 100000"))

# === RaySQL Execution Plan ===
# SQL: SELECT dept, salary FROM employees WHERE salary > 100000
# Types: PARTITION_LOCAL
# Tables: employees
# Aggregation: False
# ...
# --- DuckDB EXPLAIN ---
# PROJECTION [dept, salary]
#   FILTER [salary > 100000]
#     TABLE_SCAN employees
```

### Worker DuckDB Setup

```python
from ray_sql import get_duckdb_runtime_env

# Option 1: cluster-level (preferred for production)
ray.init(runtime_env=get_duckdb_runtime_env())

# Option 2: RaySQL probes and injects per map_batches call (default behavior)
sql = RaySQL()  # ensure_duckdb_on_workers=True by default

# Option 3: disable if DuckDB is pre-installed on all workers
sql = RaySQL(QueryConfig(ensure_duckdb_on_workers=False))
```

---

## 11. Production Readiness

This section gives an honest assessment of what is safe to ship today, what requires hardening before production use, and what is not yet built.

### Ready for Production Use

| Capability | Why it's safe |
|---|---|
| **Partition-local SELECT / WHERE / LIMIT** | Correct by construction — each partition is independent. No cross-partition coordination means no consistency issues. Validated end-to-end in integration tests. |
| **Scalar functions** (UPPER, LOWER, CAST, COALESCE, math, string, date) | Delegated entirely to DuckDB per partition. DuckDB is a mature, battle-tested engine. Results are deterministic and correct. |
| **Schema validation at registration** | Arrow type compatibility is checked against DuckDB before any query runs. Unsupported types are rejected at register time, not silently corrupted at query time. |
| **Column and type validation at plan time** | The planner runs DuckDB EXPLAIN on an empty schema before executing against real data. Unknown columns and type mismatches are caught before a single worker is dispatched. |
| **Thread-safe catalog** | Full RLock coverage with single-acquisition check-and-insert guards. Concurrent register/query/shutdown is safe. |
| **DuckDB connection isolation** | No connection is shared between partitions or across threads. Each worker gets its own isolated DuckDB instance. No risk of cross-partition data contamination. |
| **Graceful shutdown and resource cleanup** | Context manager, explicit `shutdown()`, and `__del__` fallback all verified. No DuckDB connection leaks on driver. |
| **DML/DDL rejection** | INSERT, UPDATE, DELETE, DROP are blocked at entry. Workers cannot mutate any external state. |
| **Actionable error messages for unsupported queries** | GROUP BY, window functions, and JOINs raise `QueryExecutionError` immediately with a clear message. Users are never silently given wrong results for unsupported operations. |

### Phase B Hardening (complete — safe for production)

All Phase A correctness issues have been resolved. Partition-local queries including `SELECT DISTINCT` are now safe to ship.

### Not Yet Built (Stubs Only)

These query types are classified by the planner but raise `QueryExecutionError` when executed. They are not available to users.

| Feature | Status | Phase |
|---|---|---|
| `GROUP BY` / aggregation | Stub — raises error | Phase C |
| Window functions (`OVER`, `PARTITION BY`) | Stub — raises error | Phase D |
| `JOIN` (any type) | Stub — raises error | Phase E |
| CTEs (`WITH ... AS`) | Stub — raises error | Phase E |
| Distributed `ORDER BY` | Stub — raises error | Phase E |
| Custom UDFs | Not planned | — |

### Recommended Path to Production

```
Phase A + B (complete)
  Usable for: filter, project, transform, DISTINCT pipelines — no aggregation, no joins
  All Phase A correctness issues resolved. Safe to ship to production.

Phase C (aggregation)
  After Phase C: GROUP BY pipelines safe for decomposable aggregates
  (SUM, COUNT, MIN, MAX — not MEDIAN, PERCENTILE)

Phase D (window)
  After Phase D: partition-aligned window functions safe
  Global windows require explicit opt-in and memory guardrails

Phase E (joins + CTEs)
  After Phase E: full analytical SQL supported
```

---

## 12. Open Questions for Review

1. **DuckDB version ceiling:** Pinned at `<2.0.0`. DuckDB 2.x is under active development. Should the shim layer be extended to handle version-specific API differences, or should we track and lift the ceiling on a release cadence?

2. ~~**Partition-local DISTINCT correctness**~~ — **Resolved in Phase B.** Global DISTINCT is now implemented via two-phase execution: per-partition DISTINCT reduces cardinality, then partial results are collected to the driver and deduplicated globally. A `global_distinct_threshold_bytes` guard (default 512 MB) prevents accidental driver OOM. Single-block datasets skip Phase 2 entirely.

3. **Schema reconciler opt-in:** The serialization risk from Phase A (lambda capturing `self`) is fixed in Phase B — `SchemaReconciler` now uses a named `_CastBatchFn` class. The remaining question: if schema drift is rare in practice, should reconciliation default to opt-in (`auto_reconcile_schemas=False`) to avoid the sampling overhead on every query?

4. ~~**`ray_data` coupling**~~ — **Resolved.** `_schema_reconciler.py` uses `pa.unify_schemas` only and has no dependency on `ray_data` internals. `ray_sql` is independently installable.

5. **Phase C aggregation scope:** Two-phase aggregation only works cleanly for decomposable functions (SUM, COUNT, MIN, MAX). Non-decomposable functions (MEDIAN, PERCENTILE_CONT) require full data collection. Should Phase C explicitly reject non-decomposable aggregations, or route them through a collect-on-driver path gated by a size threshold?

6. **`validate_workers_on_init` default:** Currently `False` because it makes `RaySQL()` construction block on a remote Ray task. Should the default be `True` to fail fast at startup, or stay `False` for faster construction and lazy detection on the first query?

7. **`global_distinct_threshold_bytes` sizing:** The current default of 512 MB is conservative — it checks input dataset size, not the Phase 1 output size (which is always smaller after intra-partition dedup). Should the threshold be applied to the estimated Phase 1 output instead, allowing larger datasets through when their DISTINCT cardinality is low?
