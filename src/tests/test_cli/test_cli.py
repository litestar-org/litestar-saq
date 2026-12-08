"""Tests for ``litestar workers`` CLI commands and shutdown helpers."""

import asyncio
import signal
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from click.testing import CliRunner
from litestar.cli._utils import LitestarGroup
from redis.asyncio import Redis

from litestar_saq.cli import _terminate_worker_processes, get_max_shutdown_timeout, run_saq_worker
from litestar_saq.exceptions import ImproperConfigurationError
from tests.test_cli.conftest import CreateAppFileFixture

if TYPE_CHECKING:
    from pytest_databases.docker.redis import RedisService

pytestmark = pytest.mark.anyio


def get_app_config_content(redis_port: int) -> str:
    return f"""
from litestar import Controller, Litestar, get
from litestar.di import NamedDependency
from saq.types import QueueInfo

from examples import tasks
from litestar_saq import CronJob, QueueConfig, SAQConfig, SAQPlugin, TaskQueues


class SampleController(Controller):
    @get(path="/samples")
    async def samples_queue_info(self, task_queues: NamedDependency[TaskQueues]) -> QueueInfo:
        queue = task_queues.get("samples")
        return await queue.info()


saq = SAQPlugin(
    config=SAQConfig(
        web_enabled=True,
        use_server_lifespan=True,
        queue_configs=[
            QueueConfig(
                dsn="redis://localhost:{redis_port}/0",
                name="samples",
                tasks=[tasks.background_worker_task, tasks.system_task, tasks.system_upkeep],
                scheduled_tasks=[CronJob(function=tasks.system_upkeep, cron="* * * * *", timeout=600, ttl=2000)],
            ),
        ],
    ),
)
app = Litestar(plugins=[saq], route_handlers=[SampleController])
"""


def get_broker_instance_app_config_content() -> str:
    return """
from litestar import Litestar
from redis.asyncio import from_url as redis_from_url

from litestar_saq import QueueConfig, SAQConfig, SAQPlugin


async def background_worker_task(_ctx: dict) -> None:
    return None


saq = SAQPlugin(
    config=SAQConfig(
        queue_configs=[
            QueueConfig(
                broker_instance=redis_from_url("redis://localhost:6379/0"),
                name="samples",
                tasks=[background_worker_task],
            ),
        ],
    ),
)
app = Litestar(plugins=[saq])
"""


async def test_basic_command(
    runner: CliRunner,
    create_app_file: CreateAppFileFixture,
    root_command: LitestarGroup,
    redis_service: "RedisService",
    redis: Redis,
) -> None:
    app_file = create_app_file("command_test_app.py", content=get_app_config_content(redis_service.port))
    result = runner.invoke(root_command, ["--app", f"{app_file.stem}:app", "workers", "status"])

    assert result.exit_code == 0
    assert "Checking SAQ worker status" in result.output


def test_run_worker_single_parent_worker_allows_broker_instance_without_dsn(
    runner: CliRunner, create_app_file: CreateAppFileFixture, root_command: LitestarGroup, mocker: Any
) -> None:
    app_file = create_app_file("broker_instance_app.py", content=get_broker_instance_app_config_content())
    patched_run = mocker.patch("litestar_saq.cli.run_saq_worker")
    process = mocker.patch("multiprocessing.Process")

    result = runner.invoke(root_command, ["--app", f"{app_file.stem}:app", "workers", "run"])

    assert result.exit_code == 0, result.output
    patched_run.assert_called_once()
    process.assert_not_called()


def test_run_worker_fork_children_allow_broker_instance_without_dsn_and_terminate_on_exit(
    runner: CliRunner, create_app_file: CreateAppFileFixture, root_command: LitestarGroup, mocker: Any
) -> None:
    app_file = create_app_file("broker_instance_app.py", content=get_broker_instance_app_config_content())
    patched_run = mocker.patch("litestar_saq.cli.run_saq_worker")
    mocker.patch("litestar_saq.cli.multiprocessing.get_start_method", return_value="fork")
    fake_proc = MagicMock()
    fake_proc.is_alive.return_value = False
    process = mocker.patch("multiprocessing.Process", return_value=fake_proc)
    terminate_mock = mocker.patch("litestar_saq.cli._terminate_worker_processes")

    result = runner.invoke(root_command, ["--app", f"{app_file.stem}:app", "workers", "run", "--workers", "2"])

    assert result.exit_code == 0, result.output
    patched_run.assert_called_once()
    process.assert_called_once()
    terminate_mock.assert_called_once()


def test_run_worker_unknown_queue_raises_configuration_error(
    runner: CliRunner, create_app_file: CreateAppFileFixture, root_command: LitestarGroup
) -> None:
    app_file = create_app_file("broker_instance_app.py", content=get_broker_instance_app_config_content())
    result = runner.invoke(root_command, ["--app", f"{app_file.stem}:app", "workers", "run", "--queues", "missing"])

    assert result.exit_code != 0
    assert isinstance(result.exception, ImproperConfigurationError)
    assert "missing" in str(result.exception)
    assert "samples" in str(result.exception)


def test_terminate_worker_processes_graceful_shutdown() -> None:
    mock_process = Mock(name="test-worker")
    mock_process.is_alive.side_effect = [True, False, False]

    with patch("litestar_saq.cli.time") as mock_time:
        mock_time.monotonic.side_effect = [0.0, 0.1]
        mock_time.sleep = Mock()
        _terminate_worker_processes([mock_process], timeout=5.0)

    mock_process.terminate.assert_called_once()
    mock_process.kill.assert_not_called()


def test_terminate_worker_processes_force_kill_on_timeout() -> None:
    mock_process = Mock(name="stuck-worker")
    mock_process.is_alive.return_value = True

    with patch("litestar_saq.cli.time") as mock_time:
        mock_time.monotonic.side_effect = [0.0, 6.0]
        mock_time.sleep = Mock()
        _terminate_worker_processes([mock_process], timeout=5.0, join_timeout=2.0)

    mock_process.terminate.assert_called_once()
    mock_process.kill.assert_called_once()
    mock_process.join.assert_called_once_with(timeout=2.0)


def test_terminate_worker_processes_handles_kill_exception() -> None:
    mock_process = Mock(name="error-worker")
    mock_process.is_alive.return_value = True
    mock_process.kill.side_effect = RuntimeError("Kill failed")

    with patch("litestar_saq.cli.time") as mock_time:
        mock_time.monotonic.side_effect = [0.0, 6.0]
        mock_time.sleep = Mock()
        _terminate_worker_processes([mock_process], timeout=5.0)

    mock_process.terminate.assert_called_once()
    mock_process.kill.assert_called_once()


def test_terminate_worker_processes_skips_dead_processes() -> None:
    mock_process = Mock(name="dead-worker")
    mock_process.is_alive.return_value = False

    _terminate_worker_processes([mock_process], timeout=5.0)

    mock_process.terminate.assert_not_called()
    mock_process.kill.assert_not_called()


def test_terminate_worker_processes_multiple_processes() -> None:
    proc1 = Mock(name="worker-1")
    proc1.is_alive.side_effect = [True, False, False]
    proc2 = Mock(name="worker-2")
    proc2.is_alive.side_effect = [True, False, False]

    with patch("litestar_saq.cli.time") as mock_time:
        mock_time.monotonic.side_effect = [0.0, 0.1]
        mock_time.sleep = Mock()
        _terminate_worker_processes([proc1, proc2], timeout=5.0)

    proc1.terminate.assert_called_once()
    proc2.terminate.assert_called_once()


def test_signal_handlers_and_heartbeat_lifecycle_in_run_saq_worker() -> None:
    mock_worker = Mock()
    mock_worker.separate_process = True
    mock_worker.queue = MagicMock()
    mock_worker.queue.connect = AsyncMock()
    mock_worker.queue.disconnect = AsyncMock()
    mock_worker.start = AsyncMock()
    mock_worker.stop = AsyncMock()
    mock_worker.start_heartbeat_manager = Mock()
    mock_worker.astop_heartbeat_manager = AsyncMock()

    try:
        original_loop = asyncio.get_event_loop()
    except RuntimeError:
        original_loop = None

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    registered_signals: list[int] = []
    original_add_handler = loop.add_signal_handler

    def tracking_add_handler(sig: int, _callback: Any, *_args: Any) -> None:
        registered_signals.append(sig)

    try:
        loop.add_signal_handler = tracking_add_handler  # type: ignore[method-assign]
        run_saq_worker(mock_worker, None)
        assert signal.SIGTERM in registered_signals
        assert signal.SIGINT in registered_signals
        mock_worker.start_heartbeat_manager.assert_called_once_with(loop=loop)
        mock_worker.astop_heartbeat_manager.assert_awaited_once()
    finally:
        loop.add_signal_handler = original_add_handler  # type: ignore[method-assign]
        loop.close()
        asyncio.set_event_loop(original_loop)


@pytest.mark.parametrize(
    ("workers", "expected"),
    [
        ([Mock(_shutdown_grace_period_s=None, _cancellation_hard_deadline_s=10)], 12.0),
        ([Mock(_shutdown_grace_period_s=4, _cancellation_hard_deadline_s=None)], 6.0),
        (
            [
                Mock(_shutdown_grace_period_s=3.0, _cancellation_hard_deadline_s=5.0),
                Mock(_shutdown_grace_period_s=2.0, _cancellation_hard_deadline_s=3.0),
            ],
            10.0,
        ),
        ([Mock(spec=[])], 5.0),
    ],
)
def test_get_max_shutdown_timeout(workers: list[Mock], expected: float) -> None:
    assert get_max_shutdown_timeout(workers) == expected
