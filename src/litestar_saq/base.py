"""Core SAQ subclasses (``Job``, ``CronJob``, and ``Worker``) with Litestar lifecycle hooks."""

import asyncio
import contextlib
import logging
import warnings
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import UTC, tzinfo
from typing import TYPE_CHECKING, Any, Literal, cast

from litestar.utils.module_loader import import_string
from saq import Job as SaqJob
from saq.job import CronJob as SaqCronJob
from saq.types import Context
from saq.worker import Worker as SaqWorker

from litestar_saq.heartbeat import HeartbeatManager
from litestar_saq.typing import OPENTELEMETRY_INSTALLED, STRUCTLOG_INSTALLED, Span, Tracer

if TYPE_CHECKING:
    from saq.queue.base import Queue
    from saq.types import Function, PartialTimersDict, ReceivesContext

__all__ = ("CronJob", "Job", "JsonDict", "Worker")

JsonDict = dict[str, Any]
_OTEL_SPAN_KEY = "_otel_span"
logger = logging.getLogger(__name__)


@dataclass
class Job(SaqJob):
    """SAQ job details."""


@dataclass
class CronJob(SaqCronJob[Context]):
    """SAQ scheduled cron job allowing dotted-path function strings and metadata."""

    function: "Function[Context] | str"  # type: ignore[assignment]
    meta: dict[str, Any] = field(default_factory=dict)  # pyright: ignore[reportUnknownVariableType]

    def __post_init__(self) -> None:
        if isinstance(self.function, str):
            self.function = cast("Function[Context]", import_string(self.function))  # pyright: ignore[reportIncompatibleMethodOverride]


class Worker(SaqWorker[Context]):
    """SAQ ``Worker`` extended with Litestar lifecycle, OTEL, and heartbeat integration.

    Args:
        queue: SAQ ``Queue`` instance.
        functions: Registered task functions or ``(name, function)`` tuples.
        id: Optional worker identifier.
        concurrency: Number of concurrent tasks (default: ``10``).
        cron_jobs: Scheduled cron jobs.
        cron_tz: Timezone for cron jobs (default: UTC).
        startup: Async callable(s) invoked on worker startup.
        shutdown: Async callable(s) invoked on worker shutdown.
        before_process: Async callable(s) invoked before each job.
        after_process: Async callable(s) invoked after each job.
        timers: Dict with timer overrides (``schedule``, ``worker_info``, ``sweep``, ``abort``).
        dequeue_timeout: Seconds to wait for dequeue (default: ``0``).
        burst: Process jobs in burst mode when ``True``.
        max_burst_jobs: Maximum jobs to process in burst mode.
        metadata: Arbitrary metadata registered with SAQ.
        separate_process: Run in a dedicated worker process when ``True`` (default).
        multiprocessing_mode: Deprecated no-op retained for compatibility until ``1.0.0``.
        shutdown_grace_period_s: Seconds to wait for running jobs before cancelling.
        cancellation_hard_deadline_s: Hard deadline in seconds for task cancellation.
        poll_interval: Queue polling interval in seconds for PostgreSQL queues.
        enable_otel: Enable OpenTelemetry instrumentation for job processing.
        otel_tracer: Optional OpenTelemetry tracer instance.
        enable_heartbeat_manager: Enable centralized ``HeartbeatManager`` (default: ``True``).
        heartbeat_flush_interval: Seconds between heartbeat batch flushes (default: ``30.0``).
    """

    def __init__(
        self,
        queue: "Queue",
        functions: "Collection[Function[Context] | tuple[str, Function[Context]]]",
        *,
        id: str | None = None,  # noqa: A002
        concurrency: int = 10,
        cron_jobs: Collection[CronJob] | None = None,
        cron_tz: tzinfo = UTC,
        startup: "ReceivesContext[Context] | Collection[ReceivesContext[Context]] | None" = None,
        shutdown: "ReceivesContext[Context] | Collection[ReceivesContext[Context]] | None" = None,
        before_process: "ReceivesContext[Context] | Collection[ReceivesContext[Context]] | None" = None,
        after_process: "ReceivesContext[Context] | Collection[ReceivesContext[Context]] | None" = None,
        timers: "PartialTimersDict | None" = None,
        dequeue_timeout: float = 0,
        burst: bool = False,
        max_burst_jobs: int | None = None,
        metadata: JsonDict | None = None,
        separate_process: bool = True,
        multiprocessing_mode: Literal["multiprocessing", "threading"] = "multiprocessing",
        shutdown_grace_period_s: int | None = None,
        cancellation_hard_deadline_s: float | None = None,
        poll_interval: float | None = None,
        enable_otel: bool = False,
        otel_tracer: Tracer | None = None,
        enable_heartbeat_manager: bool = True,
        heartbeat_flush_interval: float = 30.0,
    ) -> None:
        if multiprocessing_mode != "multiprocessing":
            warnings.warn(
                "`Worker.multiprocessing_mode` has no runtime effect and is deprecated for removal in 1.0.0.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.separate_process = separate_process
        self.multiprocessing_mode = multiprocessing_mode
        self._enable_otel = enable_otel and OPENTELEMETRY_INSTALLED
        self._otel_tracer = otel_tracer
        self._enable_heartbeat_manager = enable_heartbeat_manager
        self._heartbeat_manager: HeartbeatManager | None = None
        self._heartbeat_flush_interval = heartbeat_flush_interval
        self._saq_asyncio_tasks: asyncio.Task[None] | None = None

        otel_before: list[Any] = [self._otel_before_process] if self._enable_otel else []
        otel_after: list[Any] = [self._otel_after_process] if self._enable_otel else []
        heartbeat_before: list[Any] = [self._inject_heartbeat_manager] if enable_heartbeat_manager else []
        user_before = self._normalize_hooks(before_process)
        user_after = self._normalize_hooks(after_process)

        kwargs: dict[str, Any] = {
            "id": id,
            "concurrency": concurrency,
            "cron_jobs": cron_jobs,
            "cron_tz": cron_tz,
            "startup": startup,
            "shutdown": shutdown,
            "before_process": otel_before + heartbeat_before + user_before,
            "after_process": user_after + otel_after,
            "timers": timers,
            "dequeue_timeout": dequeue_timeout,
            "burst": burst,
            "max_burst_jobs": max_burst_jobs,
            "metadata": metadata,
        }
        if shutdown_grace_period_s is not None:
            kwargs["shutdown_grace_period_s"] = shutdown_grace_period_s
        if cancellation_hard_deadline_s is not None:
            kwargs["cancellation_hard_deadline_s"] = cancellation_hard_deadline_s
        if poll_interval is not None:
            kwargs["poll_interval"] = poll_interval

        super().__init__(queue, functions, **kwargs)

    def get_structlog_context(self) -> dict[str, Any]:
        """Build a context dictionary suitable for structlog contextvars binding."""
        context: dict[str, Any] = {
            "worker_id": self.id or "unknown",
            "queue_name": self.queue.name,
            "concurrency": self.concurrency,
            "separate_process": self.separate_process,
        }
        if self._metadata:
            for key, value in self._metadata.items():
                context[f"worker_meta_{key}"] = value
        return context

    def configure_structlog_context(self) -> None:
        """Bind worker metadata to structlog contextvars when structlog is installed."""
        if not STRUCTLOG_INSTALLED:
            return

        try:
            import structlog

            structlog.contextvars.bind_contextvars(**self.get_structlog_context())
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to configure structlog context: %s", exc)

    def start_heartbeat_manager(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Start the worker's ``HeartbeatManager`` if enabled and not already active."""
        if not self._enable_heartbeat_manager or self._heartbeat_manager is not None:
            return
        if loop is None:
            with contextlib.suppress(RuntimeError):
                loop = asyncio.get_running_loop()
        self._heartbeat_manager = HeartbeatManager(
            queue=self.queue, flush_interval=self._heartbeat_flush_interval, loop=loop
        )
        self._heartbeat_manager.start()

    def stop_heartbeat_manager(self) -> None:
        """Stop the worker's ``HeartbeatManager`` synchronously if active."""
        manager = self._heartbeat_manager
        if manager is not None:
            manager.stop()
            self._heartbeat_manager = None

    async def astop_heartbeat_manager(self) -> None:
        """Stop the worker's ``HeartbeatManager`` without blocking the event loop."""
        manager = self._heartbeat_manager
        if manager is not None:
            self._heartbeat_manager = None
            await manager.astop()

    async def on_app_startup(self) -> None:
        """Attach the worker lifecycle to the Litestar application startup."""
        self.configure_structlog_context()
        self.start_heartbeat_manager()

        if not self.separate_process:
            self.SIGNALS = []
            loop = asyncio.get_running_loop()
            self._saq_asyncio_tasks = loop.create_task(self.start())

    async def on_app_shutdown(self) -> None:
        """Stop the worker and clean up heartbeat resources without blocking the loop."""
        await self.astop_heartbeat_manager()

        if not self.separate_process:
            await self.stop()
            task = self._saq_asyncio_tasks
            if task is not None:
                self._saq_asyncio_tasks = None
                if not task.done():
                    task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    def _get_otel_tracer(self) -> Tracer:
        if self._otel_tracer is None:
            from litestar_saq.instrumentation import get_tracer

            self._otel_tracer = get_tracer()
        return self._otel_tracer

    async def _otel_before_process(self, ctx: Context) -> None:
        from litestar_saq.instrumentation import create_process_span

        tracer = self._get_otel_tracer()
        span = create_process_span(ctx, tracer, self.queue.name)
        ctx[_OTEL_SPAN_KEY] = span  # type: ignore[literal-required]

    async def _otel_after_process(self, ctx: Context) -> None:
        from litestar_saq.instrumentation import end_process_span

        span = cast("Span | None", ctx.get(_OTEL_SPAN_KEY))  # pyright: ignore[reportUnknownMemberType]
        error: BaseException | None = ctx.get("exception")  # pyright: ignore[reportUnknownMemberType]
        end_process_span(ctx, span, error)

    async def _inject_heartbeat_manager(self, ctx: Context) -> None:
        if self._heartbeat_manager is not None:
            ctx["heartbeat_manager"] = self._heartbeat_manager  # type: ignore[typeddict-unknown-key]

    @staticmethod
    def _normalize_hooks(
        hooks: "ReceivesContext[Context] | Collection[ReceivesContext[Context]] | None",
    ) -> "list[ReceivesContext[Context]]":
        if hooks is None:
            return []
        if callable(hooks):
            return [hooks]
        return list(hooks)
