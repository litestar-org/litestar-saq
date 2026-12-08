"""Heartbeat manager for batched, non-blocking job heartbeat updates.

Collects signals from active jobs and flushes deduplicated heartbeat updates in
a single batch per interval using Redis pipelines or a single PostgreSQL
transaction. All database and broker I/O stays non-blocking on the queue's
owning event loop when provided, and ``astop()`` offloads thread joining so
async shutdown hooks never block the event loop.
"""

import asyncio
import contextlib
import logging
import threading
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from saq.job import Job
    from saq.queue.base import Queue

__all__ = ("HeartbeatManager",)

logger = logging.getLogger(__name__)


class HeartbeatManager:
    """Centralized heartbeat manager using batched, deduplicated updates.

    A lightweight daemon thread drives the flush cadence without blocking the
    worker's event loop. When constructed with the worker's running ``loop``,
    each batch flush runs asynchronously on that owning loop via
    ``asyncio.run_coroutine_threadsafe`` so async connection pools remain
    loop-affine and non-blocking. When constructed standalone without an owning
    loop, the daemon thread runs an isolated event loop with an event wakeup
    for clean shutdown.

    Args:
        queue: SAQ ``Queue`` instance used for backend-specific batching.
        flush_interval: Seconds between batch flushes (default: ``30.0``).
        loop: Optional owning asyncio event loop for the queue's async client.
    """

    __slots__ = (
        "_flush_interval",
        "_jobs",
        "_jobs_lock",
        "_loop",
        "_owner_loop",
        "_pending",
        "_pending_lock",
        "_queue",
        "_stop_event",
        "_thread",
        "_wake_event",
    )

    def __init__(
        self, queue: "Queue", flush_interval: float = 30.0, loop: asyncio.AbstractEventLoop | None = None
    ) -> None:
        self._queue = queue
        self._flush_interval = flush_interval
        self._owner_loop = loop
        self._pending: set[str] = set()
        self._pending_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake_event: asyncio.Event | None = None
        self._jobs: dict[str, Job] = {}
        self._jobs_lock = threading.Lock()

    def start(self) -> None:
        """Start the heartbeat manager daemon thread idempotently."""
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="heartbeat-manager")
        self._thread.start()
        logger.debug("HeartbeatManager started")

    def stop(self) -> None:
        """Signal the daemon thread to stop and wait up to 5 seconds synchronously."""
        self._stop_event.set()
        loop = self._loop
        wake_event = self._wake_event
        if loop is not None and wake_event is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(wake_event.set)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
            logger.debug("HeartbeatManager stopped")

    async def astop(self) -> None:
        """Stop the heartbeat manager without blocking the active event loop."""
        self._stop_event.set()
        loop = self._loop
        wake_event = self._wake_event
        if loop is not None and wake_event is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(wake_event.set)
        thread = self._thread
        if thread is not None and thread.is_alive():
            await asyncio.to_thread(thread.join, 5.0)
            logger.debug("HeartbeatManager stopped")

    def register_job(self, job: "Job") -> None:
        """Register an active ``job`` for heartbeat batch updates."""
        with self._jobs_lock:
            self._jobs[job.id] = job

    def unregister_job(self, job_id: str) -> None:
        """Remove ``job_id`` and any queued signal when a job exits."""
        with self._jobs_lock:
            self._jobs.pop(job_id, None)
        with self._pending_lock:
            self._pending.discard(job_id)

    def signal(self, job_id: str) -> None:
        """Record a deduplicated, thread-safe heartbeat request for ``job_id``."""
        with self._pending_lock:
            self._pending.add(job_id)

    def _run(self) -> None:
        if self._owner_loop is not None:
            self._run_with_owner_loop(self._owner_loop)
            return

        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._manager_loop())
        except Exception:
            logger.exception("HeartbeatManager thread crashed")
        finally:
            self._wake_event = None
            self._loop = None
            loop.close()

    def _run_with_owner_loop(self, owner_loop: asyncio.AbstractEventLoop) -> None:
        while not self._stop_event.wait(timeout=self._flush_interval):
            if owner_loop.is_closed() or not owner_loop.is_running():
                return
            try:
                future = asyncio.run_coroutine_threadsafe(self._flush(), owner_loop)
                while not future.done():
                    if self._stop_event.is_set() or owner_loop.is_closed():
                        future.cancel()
                        return
                    try:
                        future.result(timeout=0.1)
                    except TimeoutError:
                        continue
            except Exception:
                logger.exception("HeartbeatManager flush scheduling failed")

    async def _manager_loop(self) -> None:
        wake_event = asyncio.Event()
        self._wake_event = wake_event
        while not self._stop_event.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(wake_event.wait(), timeout=self._flush_interval)
            if self._stop_event.is_set():
                break
            wake_event.clear()
            await self._flush()

    async def _flush(self) -> None:
        with self._pending_lock:
            if not self._pending:
                return
            pending_ids = self._pending.copy()
            self._pending.clear()

        with self._jobs_lock:
            jobs_to_update = [self._jobs[job_id] for job_id in pending_ids if job_id in self._jobs]

        if not jobs_to_update:
            return

        try:
            await self._batch_update(jobs_to_update)
            logger.debug("Heartbeat batch sent for %d jobs", len(jobs_to_update))
        except Exception:
            logger.exception("Heartbeat batch failed")

    async def _batch_update(self, jobs: list["Job"]) -> None:
        postgres_queue_cls: type[Any] | None
        try:
            from saq.queue.postgres import PostgresQueue

            postgres_queue_cls = PostgresQueue
        except ImportError:
            postgres_queue_cls = None

        redis_queue_cls: type[Any] | None
        try:
            from saq.queue.redis import RedisQueue

            redis_queue_cls = RedisQueue
        except ImportError:
            redis_queue_cls = None

        if redis_queue_cls is not None and isinstance(self._queue, redis_queue_cls):
            await self._batch_update_redis(jobs)
        elif postgres_queue_cls is not None and isinstance(self._queue, postgres_queue_cls):
            await self._batch_update_postgres(jobs)
        else:
            await self._batch_update_fallback(jobs)

    async def _batch_update_redis(self, jobs: list["Job"]) -> None:
        queue: Any = self._queue
        now_ts = _now()
        for job in jobs:
            job.touched = now_ts

        try:
            async with queue.redis.pipeline(transaction=True) as pipe:
                for job in jobs:
                    pipe.set(job.id, queue.serialize(job))
                await pipe.execute()

            results = await asyncio.gather(*(queue.notify(job) for job in jobs), return_exceptions=True)
            for job, result in zip(jobs, results, strict=True):
                if isinstance(result, Exception):
                    logger.debug("Failed to notify for job %s", job.id)
        except Exception:
            logger.warning("Redis pipeline failed, falling back to sequential updates", exc_info=True)
            await self._batch_update_fallback(jobs)

    async def _batch_update_postgres(self, jobs: list["Job"]) -> None:
        try:
            from psycopg.sql import SQL
        except ImportError:
            logger.warning("psycopg not available, falling back to sequential updates")
            await self._batch_update_fallback(jobs)
            return

        queue: Any = self._queue
        now_ts = _now()
        for job in jobs:
            job.touched = now_ts

        statement = SQL(
            """
            UPDATE {jobs_table} SET
                job = %(job)s,
                scheduled = %(scheduled)s
            WHERE key = %(key)s
              AND status = 'active'
            """
        ).format(jobs_table=queue.jobs_table)

        try:
            async with queue.pool.connection() as conn, conn.transaction():
                for job in jobs:
                    await conn.execute(
                        statement, {"job": queue.serialize(job), "key": job.key, "scheduled": job.scheduled}
                    )
        except Exception:
            logger.warning("PostgreSQL transaction failed, falling back to sequential updates", exc_info=True)
            await self._batch_update_fallback(jobs)

    async def _batch_update_fallback(self, jobs: list["Job"]) -> None:
        for job in jobs:
            try:
                await job.update()
            except Exception:
                logger.warning("Failed to update job %s", job.id, exc_info=True)


def _now() -> int:
    """Return the current UNIX timestamp in milliseconds."""
    return int(time.time() * 1000)
