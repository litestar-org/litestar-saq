"""Decorators for SAQ job functions.

Provides ``monitored_job`` for signaling the worker's ``HeartbeatManager``
during long-running jobs so SAQ does not mark active jobs as stuck.
"""

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from functools import wraps
from typing import TYPE_CHECKING, Concatenate, ParamSpec, TypeVar, cast

if TYPE_CHECKING:
    from saq.job import Job
    from saq.types import Context

    from litestar_saq.heartbeat import HeartbeatManager

__all__ = ("DEFAULT_HEARTBEAT_INTERVAL", "MIN_HEARTBEAT_INTERVAL", "monitored_job")

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

MIN_HEARTBEAT_INTERVAL = 1.0
DEFAULT_HEARTBEAT_INTERVAL = 5.0


def monitored_job(
    interval: float | None = None,
) -> Callable[[Callable[Concatenate["Context", P], Awaitable[R]]], Callable[Concatenate["Context", P], Awaitable[R]]]:
    """Add automatic heartbeat signaling to a SAQ job function.

    Signals the ``HeartbeatManager`` injected into ``ctx["heartbeat_manager"]``
    at the configured interval. When no job is present in ``ctx``, executes the
    function without signaling. When a job is present without a manager, logs a
    warning and runs the function without heartbeats.

    Args:
        interval: Seconds between heartbeat signals. When ``None``, computed as
            ``max(job.heartbeat / 2, MIN_HEARTBEAT_INTERVAL)``, or
            ``DEFAULT_HEARTBEAT_INTERVAL`` when the job has no heartbeat set.

    Returns:
        Decorated async job callable.

    Raises:
        ValueError: If ``interval`` is explicitly set to ``<= 0``.
    """
    if interval is not None and interval <= 0:
        msg = f"Heartbeat interval must be positive, got {interval}"
        raise ValueError(msg)

    def decorator(
        func: Callable[Concatenate["Context", P], Awaitable[R]],
    ) -> Callable[Concatenate["Context", P], Awaitable[R]]:
        @wraps(func)
        async def wrapper(ctx: "Context", *args: P.args, **kwargs: P.kwargs) -> R:
            job: Job | None = ctx.get("job")  # pyright: ignore[reportUnknownMemberType]
            if job is None:
                return await func(ctx, *args, **kwargs)

            manager: HeartbeatManager | None = ctx.get("heartbeat_manager")  # type: ignore[assignment]  # pyright: ignore[reportUnknownMemberType]
            if manager is None:
                logger.warning(
                    "No HeartbeatManager in context for job %s - running without heartbeat monitoring. "
                    "Ensure Worker has enable_heartbeat_manager=True (default).",
                    getattr(job, "id", "unknown"),
                )
                return await func(ctx, *args, **kwargs)

            effective_interval = _calculate_interval(job, interval)
            return await _run_with_manager(func, ctx, job, manager, effective_interval, *args, **kwargs)

        return cast("Callable[Concatenate[Context, P], Awaitable[R]]", wrapper)

    return decorator


async def _run_with_manager(
    func: Callable[Concatenate["Context", P], Awaitable[R]],
    ctx: "Context",
    job: "Job",
    manager: "HeartbeatManager",
    interval: float,
    *args: P.args,
    **kwargs: P.kwargs,
) -> R:
    """Register ``job``, run the periodic signal task, and unregister on exit."""
    job_id = getattr(job, "id", "unknown")
    manager.register_job(job)
    logger.debug("Job %s registered with HeartbeatManager (signal interval: %.1fs)", job_id, interval)
    signal_task = asyncio.create_task(_signal_loop(manager, job_id, interval))
    try:
        return await func(ctx, *args, **kwargs)
    finally:
        signal_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await signal_task
        manager.unregister_job(job_id)
        logger.debug("Job %s unregistered from HeartbeatManager", job_id)


async def _signal_loop(manager: "HeartbeatManager", job_id: str, interval: float) -> None:
    """Periodically signal ``manager`` for ``job_id`` until cancelled."""
    with contextlib.suppress(asyncio.CancelledError):
        while True:
            await asyncio.sleep(interval)
            manager.signal(job_id)


def _calculate_interval(job: "Job | None", explicit_interval: float | None) -> float:
    """Return the effective heartbeat signaling interval in seconds."""
    if explicit_interval is not None:
        return explicit_interval

    if job is not None:
        job_heartbeat = getattr(job, "heartbeat", 0)
        if job_heartbeat > 0:
            return max(job_heartbeat / 2, MIN_HEARTBEAT_INTERVAL)

    return DEFAULT_HEARTBEAT_INTERVAL
