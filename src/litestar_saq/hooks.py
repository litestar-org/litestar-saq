"""Default lifecycle hooks for SAQ workers.

All hooks follow SAQ's signature ``async def hook(ctx: Context) -> None``.
"""

import logging
import time
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Mapping

    from saq.types import Context

__all__ = (
    "after_process_logger",
    "before_process_logger",
    "shutdown_logger",
    "startup_logger",
    "timing_after_process",
    "timing_before_process",
)

logger = logging.getLogger(__name__)


async def startup_logger(ctx: "Context") -> None:
    """Log worker startup information at ``INFO`` level.

    Args:
        ctx: SAQ context dictionary containing optional ``worker_id`` and ``queue``.
    """
    worker_id, queue_name = _worker_log_fields(ctx)
    logger.info(
        "SAQ worker starting", extra={"worker_id": worker_id, "queue_name": queue_name, "event": "worker_startup"}
    )


async def shutdown_logger(ctx: "Context") -> None:
    """Log worker shutdown information at ``INFO`` level.

    Args:
        ctx: SAQ context dictionary containing optional ``worker_id`` and ``queue``.
    """
    worker_id, queue_name = _worker_log_fields(ctx)
    logger.info(
        "SAQ worker shutting down", extra={"worker_id": worker_id, "queue_name": queue_name, "event": "worker_shutdown"}
    )


async def before_process_logger(ctx: "Context") -> None:
    """Log job start metadata at ``DEBUG`` level without logging job arguments.

    Args:
        ctx: SAQ context dictionary containing optional ``job``.
    """
    job_id, function, _ = _job_log_fields(ctx)
    logger.debug("Processing job", extra={"job_id": job_id, "function": function, "event": "job_start"})


async def after_process_logger(ctx: "Context") -> None:
    """Log job completion metadata at ``DEBUG`` level.

    Args:
        ctx: SAQ context dictionary containing optional ``job``.
    """
    job_id, function, status = _job_log_fields(ctx)
    logger.debug(
        "Job completed", extra={"job_id": job_id, "function": function, "status": status, "event": "job_complete"}
    )


async def timing_before_process(ctx: "Context") -> None:
    """Record a monotonic start timestamp in ``ctx["_timing_start"]``.

    Args:
        ctx: SAQ context dictionary.
    """
    ctx["_timing_start"] = time.perf_counter()  # type: ignore[typeddict-unknown-key]


async def timing_after_process(ctx: "Context") -> None:
    """Calculate elapsed job duration from ``_timing_start`` and log at ``INFO`` level.

    Args:
        ctx: SAQ context dictionary.
    """
    start_time = cast("Mapping[str, Any]", ctx).get("_timing_start")
    if not isinstance(start_time, (int, float)):
        logger.warning("timing_after_process called without timing_before_process")
        return

    duration_ms = (time.perf_counter() - start_time) * 1000
    job_id, function, _ = _job_log_fields(ctx)
    logger.info(
        "Job completed in %.2fms",
        duration_ms,
        extra={"job_id": job_id, "function": function, "duration_ms": duration_ms, "event": "job_timing"},
    )


def _worker_log_fields(ctx: "Context") -> tuple[object, object]:
    """Extract worker identifier and queue name with safe defaults."""
    mapping = cast("Mapping[str, Any]", ctx)
    worker_id = mapping.get("worker_id", "unknown")
    queue = mapping.get("queue")
    queue_name = getattr(queue, "name", "unknown") if queue else "unknown"
    return worker_id, queue_name


def _job_log_fields(ctx: "Context") -> tuple[object, object, object]:
    """Extract job ID, function name, and status with safe defaults."""
    job = cast("Mapping[str, Any]", ctx).get("job")
    if not job:
        return "unknown", "unknown", "unknown"
    return (getattr(job, "id", "unknown"), getattr(job, "function", "unknown"), getattr(job, "status", "unknown"))
