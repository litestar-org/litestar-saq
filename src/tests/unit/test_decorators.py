"""Tests for SAQ job decorators."""

import asyncio
import logging
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from saq.types import Context

from litestar_saq import QueueConfig, decorators, monitored_job
from litestar_saq.decorators import DEFAULT_HEARTBEAT_INTERVAL, _calculate_interval

pytestmark = pytest.mark.anyio


@pytest.fixture
def manager_mock() -> Mock:
    return Mock(register_job=Mock(), unregister_job=Mock(), signal=Mock())


@pytest.fixture
def job_mock() -> AsyncMock:
    job = AsyncMock()
    job.id = "job-123"
    job.heartbeat = 0
    return job


def test_monitored_job_preserves_function_metadata() -> None:
    @monitored_job()
    async def documented_task(_ctx: Context) -> None:
        """This is my docstring."""

    assert documented_task.__name__ == "documented_task"
    assert documented_task.__doc__ == "This is my docstring."
    assert documented_task.__module__ == __name__
    assert "monitored_job" in decorators.__all__


@pytest.mark.parametrize("bad_interval", [0, -1.0, -0.01])
def test_monitored_job_rejects_non_positive_interval(bad_interval: float) -> None:
    with pytest.raises(ValueError, match="Heartbeat interval must be positive"):

        @monitored_job(interval=bad_interval)
        async def _task(_ctx: Context) -> None:
            return None


@pytest.mark.parametrize("valid_interval", [None, 0.001, 5.0])
def test_monitored_job_accepts_valid_interval(valid_interval: float | None) -> None:
    @monitored_job(interval=valid_interval)
    async def task(_ctx: Context) -> None:
        return None

    assert callable(task)


async def test_monitored_job_signals_and_unregisters_on_completion(
    job_mock: AsyncMock, manager_mock: Mock, caplog: pytest.LogCaptureFixture
) -> None:
    ctx = cast("Context", {"job": job_mock, "heartbeat_manager": manager_mock})

    @monitored_job(interval=0.02)
    async def slow_task(_ctx: Context) -> dict[str, Any]:
        await asyncio.sleep(0.08)
        return {"status": "complete", "count": 42}

    with caplog.at_level(logging.DEBUG, logger="litestar_saq.decorators"):
        result = await slow_task(ctx)

    assert result == {"status": "complete", "count": 42}
    manager_mock.register_job.assert_called_once_with(job_mock)
    manager_mock.unregister_job.assert_called_once_with("job-123")
    assert manager_mock.signal.call_count >= 2
    assert "job-123 registered with HeartbeatManager" in caplog.text
    assert "job-123 unregistered from HeartbeatManager" in caplog.text


async def test_monitored_job_does_not_signal_before_first_interval(job_mock: AsyncMock, manager_mock: Mock) -> None:
    ctx = cast("Context", {"job": job_mock, "heartbeat_manager": manager_mock})

    @monitored_job(interval=1.0)
    async def quick_task(_ctx: Context) -> str:
        await asyncio.sleep(0.01)
        return "done"

    assert await quick_task(ctx) == "done"
    assert manager_mock.signal.call_count == 0


async def test_monitored_job_unregisters_on_exception(job_mock: AsyncMock, manager_mock: Mock) -> None:
    ctx = cast("Context", {"job": job_mock, "heartbeat_manager": manager_mock})

    class CustomError(Exception):
        pass

    @monitored_job(interval=0.01)
    async def failing_task(_ctx: Context) -> None:
        await asyncio.sleep(0.02)
        raise CustomError("Task failed")

    with pytest.raises(CustomError, match="Task failed"):
        await failing_task(ctx)

    manager_mock.unregister_job.assert_called_once_with("job-123")


async def test_monitored_job_stops_and_unregisters_on_cancellation(job_mock: AsyncMock, manager_mock: Mock) -> None:
    ctx = cast("Context", {"job": job_mock, "heartbeat_manager": manager_mock})

    @monitored_job(interval=0.01)
    async def long_task(_ctx: Context) -> None:
        await asyncio.sleep(10)

    task = asyncio.create_task(long_task(ctx))
    await asyncio.sleep(0.03)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    manager_mock.unregister_job.assert_called_once_with("job-123")


@pytest.mark.parametrize("raw_ctx", [{}, {"job": None}])
async def test_monitored_job_skips_when_job_missing(raw_ctx: dict[str, Any], manager_mock: Mock) -> None:
    ctx = cast("Context", {**raw_ctx, "heartbeat_manager": manager_mock})

    @monitored_job(interval=0.01)
    async def task(_ctx: Context) -> str:
        return "completed"

    assert await task(ctx) == "completed"
    manager_mock.register_job.assert_not_called()
    manager_mock.signal.assert_not_called()


async def test_monitored_job_warns_without_manager(job_mock: AsyncMock, caplog: pytest.LogCaptureFixture) -> None:
    job_mock.id = "job-no-manager"
    ctx = cast("Context", {"job": job_mock})

    @monitored_job(interval=0.02)
    async def task(_ctx: Context) -> str:
        await asyncio.sleep(0.01)
        return "done"

    with caplog.at_level(logging.WARNING, logger="litestar_saq.decorators"):
        result = await task(ctx)

    assert result == "done"
    assert "No HeartbeatManager in context" in caplog.text
    assert "job-no-manager" in caplog.text
    assert job_mock.update.call_count == 0


async def test_monitored_job_forwards_positional_and_keyword_args(job_mock: AsyncMock, manager_mock: Mock) -> None:
    ctx = cast("Context", {"job": job_mock, "heartbeat_manager": manager_mock})

    @monitored_job(interval=0.5)
    async def task(_ctx: Context, name: str, count: int, flag: bool = False) -> dict[str, Any]:
        return {"name": name, "count": count, "flag": flag}

    assert await task(ctx, "mixed", 10, flag=True) == {"name": "mixed", "count": 10, "flag": True}


async def test_monitored_job_handles_job_without_id_attribute(manager_mock: Mock) -> None:
    job = Mock(spec=[])
    ctx = cast("Context", {"job": job, "heartbeat_manager": manager_mock})

    @monitored_job(interval=0.02)
    async def task(_ctx: Context) -> str:
        await asyncio.sleep(0.05)
        return "done"

    assert await task(ctx) == "done"
    manager_mock.unregister_job.assert_called_once_with("unknown")


async def test_monitored_job_concurrent_execution() -> None:
    managers = [Mock(register_job=Mock(), unregister_job=Mock(), signal=Mock()) for _ in range(3)]
    jobs = [AsyncMock(id=f"job-{i}") for i in range(3)]

    @monitored_job(interval=0.01)
    async def task(_ctx: Context, task_id: str) -> str:
        await asyncio.sleep(0.05)
        return task_id

    results = await asyncio.gather(
        *(
            task(cast("Context", {"job": job, "heartbeat_manager": mgr}), task_id=f"task-{i}")
            for i, (job, mgr) in enumerate(zip(jobs, managers, strict=True))
        )
    )

    assert set(results) == {"task-0", "task-1", "task-2"}
    assert all(mgr.signal.call_count >= 1 for mgr in managers)


def test_monitored_job_with_queue_config_tasks() -> None:
    @monitored_job(interval=5.0)
    async def monitored_task(_ctx: Context) -> None:
        return None

    config = QueueConfig(broker_instance=MagicMock(), name="test-queue", tasks=[monitored_task])
    assert config.tasks == [monitored_task]


@pytest.mark.parametrize(
    ("job_heartbeat", "explicit", "expected"),
    [
        (60, 10.0, 10.0),
        (60, None, 30.0),
        (1, None, 1.0),
        (0, None, DEFAULT_HEARTBEAT_INTERVAL),
        (None, None, DEFAULT_HEARTBEAT_INTERVAL),
    ],
)
def test_calculate_interval(job_heartbeat: int | None, explicit: float | None, expected: float) -> None:
    job = None if job_heartbeat is None else Mock(heartbeat=job_heartbeat)
    assert _calculate_interval(job, explicit) == expected


def test_calculate_interval_missing_heartbeat_attr() -> None:
    assert _calculate_interval(Mock(spec=[]), None) == DEFAULT_HEARTBEAT_INTERVAL
