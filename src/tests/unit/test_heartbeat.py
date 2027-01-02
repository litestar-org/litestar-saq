"""Tests for ``HeartbeatManager`` and worker heartbeat lifecycle integration."""

import asyncio
import contextlib
import logging
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from psycopg.sql import Identifier

from litestar_saq import heartbeat
from litestar_saq.base import Worker
from litestar_saq.heartbeat import HeartbeatManager

pytestmark = pytest.mark.anyio


@pytest.fixture
def manager_waiting(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Signal when the manager enters its asynchronous event wait."""
    waiting = threading.Event()

    class WaitingEvent(asyncio.Event):
        async def wait(self) -> bool:
            waiting.set()
            return await super().wait()

    monkeypatch.setattr(heartbeat.asyncio, "Event", WaitingEvent)
    return waiting


def test_signal_deduplication_and_tracking() -> None:
    manager = HeartbeatManager(queue=Mock(), flush_interval=30.0)

    manager.signal("job-123")
    manager.signal("job-123")
    manager.signal("job-456")

    assert manager._pending == {"job-123", "job-456"}


def test_signal_is_thread_safe() -> None:
    manager = HeartbeatManager(queue=Mock(), flush_interval=30.0)

    def signal_from_thread(job_id: str) -> None:
        for _ in range(100):
            manager.signal(job_id)

    threads = [threading.Thread(target=signal_from_thread, args=(f"job-{i}",)) for i in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(manager._pending) == 10


def test_register_and_unregister_job() -> None:
    manager = HeartbeatManager(queue=Mock(), flush_interval=30.0)
    job_mock = Mock(id="job-123")

    manager.register_job(job_mock)
    manager.signal("job-123")
    assert manager._jobs["job-123"] is job_mock

    manager.unregister_job("job-123")
    assert "job-123" not in manager._jobs
    assert "job-123" not in manager._pending

    manager.unregister_job("nonexistent")


def test_start_creates_idempotent_daemon_thread_and_stops_cleanly(caplog: pytest.LogCaptureFixture) -> None:
    manager = HeartbeatManager(queue=Mock(), flush_interval=30.0)

    with caplog.at_level(logging.ERROR, logger="litestar_saq.heartbeat"):
        manager.start()
        first_thread = manager._thread
        manager.start()

        try:
            assert first_thread is not None
            assert manager._thread is first_thread
            assert first_thread.daemon is True
            assert first_thread.name == "heartbeat-manager"
            assert first_thread.is_alive()
        finally:
            manager.stop()

    assert not first_thread.is_alive()
    assert caplog.text == ""


async def test_astop_stops_without_blocking_event_loop(caplog: pytest.LogCaptureFixture) -> None:
    loop = asyncio.get_running_loop()
    manager = HeartbeatManager(queue=Mock(), flush_interval=30.0, loop=loop)

    with caplog.at_level(logging.ERROR, logger="litestar_saq.heartbeat"):
        manager.start()
        thread = manager._thread
        assert thread is not None
        assert thread.is_alive()
        await manager.astop()

    assert not thread.is_alive()
    assert caplog.text == ""


def test_stop_without_start_is_noop() -> None:
    HeartbeatManager(queue=Mock(), flush_interval=30.0).stop()


def test_stop_does_not_log_thread_crashed(caplog: pytest.LogCaptureFixture, manager_waiting: threading.Event) -> None:
    """Verify normal shutdown does not log the manager thread as crashed."""
    manager = HeartbeatManager(queue=Mock(), flush_interval=30.0)
    caplog.set_level(logging.ERROR, logger="litestar_saq.heartbeat")

    manager.start()
    try:
        assert manager_waiting.wait(timeout=5.0)
        manager.stop()
        assert manager._thread is not None
        assert not manager._thread.is_alive()
    finally:
        manager.stop()

    assert "HeartbeatManager thread crashed" not in caplog.text
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


def test_stop_wakes_sleeping_manager_without_waiting_flush_interval(
    manager_waiting: threading.Event, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify stop() wakes the manager promptly even with a long flush interval."""
    manager = HeartbeatManager(queue=Mock(), flush_interval=30.0)

    manager.start()
    try:
        assert manager_waiting.wait(timeout=5.0)
        started = time.monotonic()
        manager.stop()
        assert time.monotonic() - started < 1.0
        assert manager._thread is not None
        assert not manager._thread.is_alive()
    finally:
        manager.stop()

    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


@pytest.mark.parametrize("fields", [("_loop",), ("_wake_event",), ("_loop", "_wake_event")])
def test_stop_uses_local_references_during_cleanup(monkeypatch: pytest.MonkeyPatch, fields: tuple[str, ...]) -> None:
    """Retain local loop and event references when cleanup runs after the guard."""
    manager = HeartbeatManager(queue=Mock())
    loop = Mock(spec=asyncio.AbstractEventLoop)
    loop.is_closed.return_value = False
    wake_event = asyncio.Event()
    manager._loop = loop
    manager._wake_event = wake_event

    @contextlib.contextmanager
    def cleanup_before_call(*exceptions: type[BaseException]) -> Iterator[None]:
        for field_name in fields:
            setattr(manager, field_name, None)
        with contextlib.suppress(*exceptions):
            yield

    monkeypatch.setattr(heartbeat, "contextlib", SimpleNamespace(suppress=cleanup_before_call))

    manager.stop()

    loop.call_soon_threadsafe.assert_called_once_with(wake_event.set)
    callback = loop.call_soon_threadsafe.call_args.args[0]
    callback()
    assert wake_event.is_set()


def test_stop_with_closed_loop() -> None:
    """Tolerate a loop that closed before the shutdown callback was scheduled."""
    manager = HeartbeatManager(queue=Mock())
    loop = asyncio.new_event_loop()
    loop.close()
    manager._loop = loop
    manager._wake_event = asyncio.Event()

    manager.stop()

    assert manager._stop_event.is_set()


def test_stop_after_thread_exited(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Allow repeated stop calls after the manager thread has exited."""
    manager = HeartbeatManager(queue=Mock())
    monkeypatch.setattr(HeartbeatManager, "_manager_loop", AsyncMock())

    manager.start()
    try:
        assert manager._thread is not None
        manager._thread.join(timeout=5.0)
        assert not manager._thread.is_alive()
        assert manager._loop is None
        assert manager._wake_event is None
        manager.stop()
        manager.stop()
    finally:
        manager.stop()

    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


async def test_flush_updates_registered_jobs_and_skips_ghosts() -> None:
    manager = HeartbeatManager(queue=Mock(), flush_interval=30.0)
    job1 = AsyncMock(id="job-1")
    job2 = AsyncMock(id="job-2")
    job1.update.side_effect = RuntimeError("Connection lost")

    manager.register_job(job1)
    manager.register_job(job2)
    manager.signal("job-1")
    manager.signal("job-2")
    manager.signal("job-ghost")

    await manager._flush()

    assert manager._pending == set()
    job1.update.assert_called_once()
    job2.update.assert_called_once()


async def test_flush_no_op_when_pending_empty() -> None:
    await HeartbeatManager(queue=Mock(), flush_interval=30.0)._flush()


def test_manager_thread_runs_flush_loop_and_deduplicates() -> None:
    manager = HeartbeatManager(queue=Mock(), flush_interval=0.05)
    job1 = AsyncMock(id="job-1")
    manager.register_job(job1)
    manager.start()

    try:
        for _ in range(5):
            manager.signal("job-1")
            time.sleep(0.005)
        time.sleep(0.12)
        assert 1 <= job1.update.call_count <= 3
    finally:
        manager.stop()


async def test_manager_dispatches_flush_on_owner_event_loop() -> None:
    owner_loop = asyncio.get_running_loop()
    observed_loops: list[asyncio.AbstractEventLoop] = []

    async def record_loop() -> None:
        observed_loops.append(asyncio.get_running_loop())

    job = Mock(id="job-loop")
    job.update = AsyncMock(side_effect=record_loop)

    manager = HeartbeatManager(queue=Mock(), flush_interval=0.03, loop=owner_loop)
    manager.register_job(job)
    manager.signal("job-loop")
    manager.start()

    try:
        await asyncio.sleep(0.1)
    finally:
        await manager.astop()

    assert observed_loops
    assert all(seen is owner_loop for seen in observed_loops)


async def test_batch_update_postgres_preserves_non_active_status() -> None:
    executed: list[tuple[str, list[dict[str, Any]]]] = []

    class FakeCursor:
        async def executemany(self, statement: Any, params_seq: list[dict[str, Any]]) -> None:
            executed.append((statement.as_string(None), list(params_seq)))

    class FakeConn:
        @contextlib.asynccontextmanager
        async def transaction(self) -> Any:
            yield

        @contextlib.asynccontextmanager
        async def cursor(self) -> Any:
            yield FakeCursor()

    class FakePool:
        @contextlib.asynccontextmanager
        async def connection(self) -> Any:
            yield FakeConn()

    queue = MagicMock()
    queue.jobs_table = Identifier("saq_jobs")
    queue.pool = FakePool()
    queue.serialize.side_effect = lambda job: f"payload-{job.key}".encode()

    job1 = Mock(id="saq:job:default:k1", key="k1", scheduled=0, touched=0, status="active")
    job2 = Mock(id="saq:job:default:k2", key="k2", scheduled=5, touched=0, status="active")
    manager = HeartbeatManager(queue=queue)
    await manager._batch_update_postgres([job1, job2])

    assert len(executed) == 1
    sql_text, params_seq = executed[0]
    assert "AND status = 'active'" in sql_text
    assert "status = %(status)s" not in sql_text
    assert params_seq == [
        {"job": b"payload-k1", "key": "k1", "scheduled": 0},
        {"job": b"payload-k2", "key": "k2", "scheduled": 5},
    ]


async def test_batch_update_fallback_runs_updates_concurrently(caplog: pytest.LogCaptureFixture) -> None:
    started_first = asyncio.Event()
    started_second = asyncio.Event()

    async def first_update() -> None:
        started_first.set()
        await asyncio.wait_for(started_second.wait(), timeout=1.0)
        msg = "transient http failure"
        raise RuntimeError(msg)

    async def second_update() -> None:
        await asyncio.wait_for(started_first.wait(), timeout=1.0)
        started_second.set()

    job1 = Mock(id="j1", update=AsyncMock(side_effect=first_update))
    job2 = Mock(id="j2", update=AsyncMock(side_effect=second_update))
    manager = HeartbeatManager(queue=Mock())

    with caplog.at_level(logging.WARNING, logger="litestar_saq.heartbeat"):
        await manager._batch_update_fallback([job1, job2])

    job1.update.assert_awaited_once()
    job2.update.assert_awaited_once()
    assert "Failed to update job j1" in caplog.text


async def test_batch_update_redis_pipelines_and_notifies_concurrently() -> None:
    pipe = MagicMock()
    pipe.set = Mock()
    pipe.execute = AsyncMock()

    @contextlib.asynccontextmanager
    async def fake_pipeline(*, transaction: bool = True) -> Any:
        assert transaction is True
        yield pipe

    queue = MagicMock()
    queue.redis.pipeline = fake_pipeline
    queue.serialize.side_effect = lambda j: f"data-{j.id}"
    queue.notify = AsyncMock(side_effect=[None, RuntimeError("notify error")])

    job1 = Mock(id="j1", touched=0)
    job2 = Mock(id="j2", touched=0)
    manager = HeartbeatManager(queue=queue)
    await manager._batch_update_redis([job1, job2])

    assert pipe.set.call_count == 2
    pipe.execute.assert_awaited_once()
    assert queue.notify.await_count == 2


@pytest.mark.parametrize(("kwargs", "expected_interval"), [({}, 30.0), ({"flush_interval": 60.0}, 60.0)])
def test_flush_interval_configuration(kwargs: dict[str, Any], expected_interval: float) -> None:
    manager = HeartbeatManager(queue=Mock(), **kwargs)
    assert manager._flush_interval == expected_interval


def test_heartbeat_manager_in_all() -> None:
    assert heartbeat.__all__ == ("HeartbeatManager",)


@pytest.mark.parametrize(
    ("kwargs", "expected_enabled", "expected_interval"),
    [
        ({}, True, 30.0),
        ({"enable_heartbeat_manager": True, "heartbeat_flush_interval": 15.0}, True, 15.0),
        ({"enable_heartbeat_manager": False}, False, 30.0),
    ],
)
def test_worker_heartbeat_configuration(
    kwargs: dict[str, Any], expected_enabled: bool, expected_interval: float
) -> None:
    async def dummy_task(_ctx: dict[str, Any]) -> None:
        return None

    worker = Worker(queue=Mock(), functions=[dummy_task], **kwargs)
    assert worker._enable_heartbeat_manager is expected_enabled
    assert worker._heartbeat_flush_interval == expected_interval
    assert worker._heartbeat_manager is None


async def test_worker_starts_injects_and_stops_heartbeat_manager() -> None:
    async def dummy_task(_ctx: dict[str, Any]) -> None:
        return None

    worker = Worker(queue=Mock(), functions=[dummy_task], enable_heartbeat_manager=True, separate_process=True)

    await worker.on_app_startup()
    manager = worker._heartbeat_manager
    assert manager is not None
    assert manager._owner_loop is asyncio.get_running_loop()
    assert manager._thread is not None
    assert manager._thread.is_alive()

    ctx: dict[str, Any] = {}
    await worker._inject_heartbeat_manager(ctx)
    assert ctx["heartbeat_manager"] is manager

    await worker.on_app_shutdown()
    assert worker._heartbeat_manager is None
    assert not manager._thread.is_alive()
