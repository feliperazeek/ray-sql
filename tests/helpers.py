"""Test helpers for ray_sql tests."""
from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, cast

# =============================================================================
# Environment Configuration - Must be set BEFORE importing Ray
# =============================================================================
_SAVED_ENV: dict[str, str | None] = {}
_ENV_VARS_TO_SET = {
    "RAY_DATA_DISABLE_PROGRESS_BARS": "1",
    "RAY_LOG_TO_STDERR": "0",
}

for _key, _val in _ENV_VARS_TO_SET.items():
    _SAVED_ENV[_key] = os.environ.get(_key)
    os.environ[_key] = _val


def restore_env_vars() -> None:
    """Restore original environment variable values."""
    for key, original in _SAVED_ENV.items():
        if original is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = original


# =============================================================================
# DataContext Patch - MUST be applied before any Ray Data imports
# =============================================================================

def _noop() -> None:
    """No-op default so ``_unpatch_datacontext`` is always callable."""


_unpatch_datacontext: Callable[[], None] = _noop


def _patch_datacontext_deprecation_warnings() -> None:
    """Patch Ray's DataContext to avoid spurious deprecation warnings during init."""
    global _unpatch_datacontext
    from ray.data.context import DataContext

    original_setattr = cast(
        Callable[[DataContext, str, Any], None], DataContext.__setattr__,
    )

    def _patched_setattr(self: DataContext, name: str, value: Any) -> None:
        in_init = 'eager_free' not in self.__dict__
        if name in ('use_push_based_shuffle', 'use_polars') and in_init:
            object.__setattr__(self, name, value)
            return
        original_setattr(self, name, value)

    DataContext.__setattr__ = _patched_setattr

    def _restore() -> None:
        DataContext.__setattr__ = original_setattr

    _unpatch_datacontext = _restore


def _unpatch_datacontext_deprecation_warnings() -> None:
    """Restore original DataContext.__setattr__."""
    global _unpatch_datacontext
    _unpatch_datacontext()
    _unpatch_datacontext = _noop


_patch_datacontext_deprecation_warnings()


import atexit
from contextlib import contextmanager

# =============================================================================
# Ray Session Management
# =============================================================================

_ray_session_active = False


def _ensure_ray_initialized() -> None:
    """Initialize Ray if not already running."""
    global _ray_session_active

    import ray

    if not ray.is_initialized():
        ray.init(
            num_cpus=2,
            object_store_memory=100 * 1024 * 1024,
            include_dashboard=False,
            configure_logging=False,
            log_to_driver=False,
            _system_config={
                "metrics_report_interval_ms": 0,
                "enable_timeline": False,
                "record_ref_creation_sites": False,
            },
        )
        _ray_session_active = True


def _shutdown_ray_session() -> None:
    """Shutdown Ray session."""
    global _ray_session_active
    import ray

    if ray.is_initialized():
        ray.shutdown()
    _ray_session_active = False


@contextmanager
def ray_context():
    """Context manager ensuring Ray is initialized for tests.

    Usage::

        def test_something(self):
            with ray_context():
                sql = RaySQL()
                sql.register("t", ray.data.from_items([{"a": 1}]))
                rows = sql.query("SELECT a FROM t").take_all()
    """
    _ensure_ray_initialized()
    yield


# Register cleanup at module exit (LIFO order)
atexit.register(restore_env_vars)
atexit.register(_unpatch_datacontext_deprecation_warnings)
atexit.register(_shutdown_ray_session)
