"""Tests for default lifecycle hooks."""

import asyncio
import logging
from typing import Any, cast
from unittest.mock import MagicMock, Mock

import pytest
from saq.types import Context

from litestar_saq import (
    QueueConfig,
    after_process_logger,
    before_process_logger,
    hooks,
    shutdown_logger,
    startup_logger,
    timing_after_process,
    timing_before_process,
)

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(
    ("hook", "expected_message", "expected_event"),
    [
        (startup_logger, "SAQ worker starting", "worker_startup"),
        (shutdown_logger, "SAQ worker shutting down", "worker_shutdown"),
    ],
)
async def test_worker_lifecycle_loggers(
    hook: Any, expected_message: str, expected_event: str, caplog: pytest.LogCaptureFixture
) -> None:
    queue_mock = Mock()
    queue_mock.name = "test-queue"
    ctx = cast("Context", {"worker_id": "worker-1", "queue": queue_mock})

    with caplog.at_level(logging.INFO, logger="litestar_saq.hooks"):
        await hook(ctx)

    assert expected_message in caplog.text
    record = caplog.records[0]
    assert record.worker_id == "worker-1"
    assert record.queue_name == "test-queue"
    assert record.event == expected_event


@pytest.mark.parametrize(
    ("hook", "ctx_data"),
    [(startup_logger, {}), (startup_logger, {"worker_id": "w1", "queue": object()}), (shutdown_logger, {})],
)
async def test_worker_lifecycle_loggers_handle_missing_fields(
    hook: Any, ctx_data: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="litestar_saq.hooks"):
        await hook(cast("Context", ctx_data))

    record = caplog.records[0]
    assert record.queue_name == "unknown"


async def test_before_process_logger(caplog: pytest.LogCaptureFixture) -> None:
    ctx = cast("Context", {"job": Mock(id="job-123", function="my_task")})

    with caplog.at_level(logging.DEBUG, logger="litestar_saq.hooks"):
        await before_process_logger(ctx)

    assert "Processing job" in caplog.text
    record = caplog.records[0]
    assert record.job_id == "job-123"
    assert record.function == "my_task"
    assert record.event == "job_start"


async def test_after_process_logger(caplog: pytest.LogCaptureFixture) -> None:
    ctx = cast("Context", {"job": Mock(id="job-456", function="another_task", status="complete")})

    with caplog.at_level(logging.DEBUG, logger="litestar_saq.hooks"):
        await after_process_logger(ctx)

    assert "Job completed" in caplog.text
    record = caplog.records[0]
    assert record.job_id == "job-456"
    assert record.function == "another_task"
    assert record.status == "complete"
    assert record.event == "job_complete"


@pytest.mark.parametrize("hook", [before_process_logger, after_process_logger])
async def test_process_loggers_handle_missing_job(hook: Any, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger="litestar_saq.hooks"):
        await hook(cast("Context", {}))

    record = caplog.records[0]
    assert record.job_id == "unknown"
    assert record.function == "unknown"


async def test_timing_hooks_calculate_monotonic_duration(caplog: pytest.LogCaptureFixture) -> None:
    ctx = cast("Context", {"job": Mock(id="job-789", function="slow_task")})

    await timing_before_process(ctx)
    assert isinstance(ctx["_timing_start"], float)
    await asyncio.sleep(0.05)

    with caplog.at_level(logging.INFO, logger="litestar_saq.hooks"):
        await timing_after_process(ctx)

    assert "Job completed in" in caplog.text
    record = caplog.records[0]
    assert record.job_id == "job-789"
    assert record.function == "slow_task"
    assert record.duration_ms >= 40
    assert record.event == "job_timing"


async def test_timing_after_without_before_warns(caplog: pytest.LogCaptureFixture) -> None:
    ctx = cast("Context", {"job": Mock(id="job-000")})

    with caplog.at_level(logging.WARNING, logger="litestar_saq.hooks"):
        await timing_after_process(ctx)

    assert "timing_after_process called without timing_before_process" in caplog.text


async def test_timing_after_handles_missing_job(caplog: pytest.LogCaptureFixture) -> None:
    ctx = cast("Context", {})
    await timing_before_process(ctx)

    with caplog.at_level(logging.INFO, logger="litestar_saq.hooks"):
        await timing_after_process(ctx)

    record = caplog.records[0]
    assert record.job_id == "unknown"
    assert record.function == "unknown"


def test_hooks_exports_and_queue_config_normalization() -> None:
    assert set(hooks.__all__) == {
        "after_process_logger",
        "before_process_logger",
        "shutdown_logger",
        "startup_logger",
        "timing_after_process",
        "timing_before_process",
    }

    config = QueueConfig(
        broker_instance=MagicMock(),
        name="test-queue",
        startup=startup_logger,
        shutdown=[shutdown_logger],
        before_process=[timing_before_process, before_process_logger],
        after_process=[after_process_logger, timing_after_process],
    )

    assert config.startup == [startup_logger]
    assert config.shutdown == [shutdown_logger]
    assert config.before_process == [timing_before_process, before_process_logger]
    assert config.after_process == [after_process_logger, timing_after_process]
