"""Tests for ``litestar workers`` CLI commands and shutdown helpers."""

import asyncio
import logging
import signal
import sys
import types
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from click.testing import CliRunner

from litestar_saq import SAQConfig, SAQPlugin
from litestar_saq._compat import FallbackTable, PlainConsole
from litestar_saq.cli import (
    build_cli_app,
    get_max_shutdown_timeout,
    run_saq_worker,
    show_saq_info,
    terminate_worker_processes,
)
from litestar_saq.exceptions import ImproperConfigurationError, MissingDependencyError
from tests.conftest import CreateAppFileFixture

pytestmark = pytest.mark.anyio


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


def test_run_worker_single_parent_worker_allows_broker_instance_without_dsn(
    runner: CliRunner, create_app_file: CreateAppFileFixture, root_command: Any, mocker: Any
) -> None:
    app_file = create_app_file("broker_instance_app.py", content=get_broker_instance_app_config_content())
    patched_run = mocker.patch("litestar_saq.cli.run_saq_worker")
    process = mocker.patch("multiprocessing.Process")

    result = runner.invoke(root_command, ["--app", f"{app_file.stem}:app", "workers", "run"])

    assert result.exit_code == 0, result.output
    patched_run.assert_called_once()
    process.assert_not_called()


def test_run_worker_fork_children_allow_broker_instance_without_dsn_and_terminate_on_exit(
    runner: CliRunner, create_app_file: CreateAppFileFixture, root_command: Any, mocker: Any
) -> None:
    app_file = create_app_file("broker_instance_app.py", content=get_broker_instance_app_config_content())
    patched_run = mocker.patch("litestar_saq.cli.run_saq_worker")
    mocker.patch("litestar_saq.cli.multiprocessing.get_start_method", return_value="fork")
    fake_proc = MagicMock()
    fake_proc.is_alive.return_value = False
    process = mocker.patch("multiprocessing.Process", return_value=fake_proc)
    terminate_mock = mocker.patch("litestar_saq.cli.terminate_worker_processes")

    result = runner.invoke(root_command, ["--app", f"{app_file.stem}:app", "workers", "run", "--workers", "2"])

    assert result.exit_code == 0, result.output
    patched_run.assert_called_once()
    process.assert_called_once()
    terminate_mock.assert_called_once()


def test_run_worker_debug_flag_sets_saq_loggers_when_app_debug_is_readonly(
    runner: CliRunner, create_app_file: CreateAppFileFixture, root_command: Any, mocker: Any
) -> None:
    app_file = create_app_file("broker_instance_app.py", content=get_broker_instance_app_config_content())
    patched_run = mocker.patch("litestar_saq.cli.run_saq_worker")
    mocker.patch("litestar_saq.cli.enable_app_debug", return_value=False)

    saq_logger = logging.getLogger("saq")
    plugin_logger = logging.getLogger("litestar_saq")
    orig_saq_level = saq_logger.level
    orig_plugin_level = plugin_logger.level
    try:
        saq_logger.setLevel(logging.WARNING)
        plugin_logger.setLevel(logging.WARNING)
        result = runner.invoke(root_command, ["--app", f"{app_file.stem}:app", "workers", "run", "--debug"])

        assert result.exit_code == 0, result.output
        assert saq_logger.level == logging.DEBUG
        assert plugin_logger.level == logging.DEBUG
        assert patched_run.call_args.kwargs["debug"] is True
    finally:
        saq_logger.setLevel(orig_saq_level)
        plugin_logger.setLevel(orig_plugin_level)


def test_run_worker_unknown_queue_raises_configuration_error(
    runner: CliRunner, create_app_file: CreateAppFileFixture, root_command: Any
) -> None:
    app_file = create_app_file("broker_instance_app.py", content=get_broker_instance_app_config_content())
    result = runner.invoke(root_command, ["--app", f"{app_file.stem}:app", "workers", "run", "--queues", "missing"])

    assert result.exit_code != 0
    assert isinstance(result.exception, ImproperConfigurationError)
    assert "missing" in str(result.exception)
    assert "samples" in str(result.exception)


def test_build_cli_app_without_click_raises_missing_dependency_error() -> None:
    with (
        patch.dict(sys.modules, {"rich_click": None, "click": None}),
        pytest.raises(MissingDependencyError, match="litestar-saq\\[cli\\]"),
    ):
        build_cli_app()


def test_show_saq_info_falls_back_to_plain_text_without_rich(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("litestar_saq.cli.create_console", PlainConsole)
    monkeypatch.setattr("litestar_saq.cli.load_table_cls", lambda: FallbackTable)
    fake_app = types.SimpleNamespace(debug=True)
    plugin = SAQPlugin(SAQConfig())

    show_saq_info(fake_app, 2, plugin)  # type: ignore[arg-type]

    out = capsys.readouterr().out
    assert "SAQ version" in out
    assert "Debug mode" in out
    assert "Enabled" in out
    assert "[green]" not in out
    assert "Number of Processes" in out
    assert "2" in out


def test_terminate_worker_processes_graceful_shutdown() -> None:
    mock_process = Mock(name="test-worker")
    mock_process.is_alive.side_effect = [True, False, False]

    with patch("litestar_saq.cli.time") as mock_time:
        mock_time.monotonic.side_effect = [0.0, 0.1]
        mock_time.sleep = Mock()
        terminate_worker_processes([mock_process], timeout=5.0)

    mock_process.terminate.assert_called_once()
    mock_process.kill.assert_not_called()


def test_terminate_worker_processes_force_kill_on_timeout() -> None:
    mock_process = Mock(name="stuck-worker")
    mock_process.is_alive.return_value = True

    with patch("litestar_saq.cli.time") as mock_time:
        mock_time.monotonic.side_effect = [0.0, 6.0]
        mock_time.sleep = Mock()
        terminate_worker_processes([mock_process], timeout=5.0, join_timeout=2.0)

    mock_process.terminate.assert_called_once()
    mock_process.kill.assert_called_once()
    mock_process.join.assert_called_once_with(timeout=2.0)


def test_terminate_worker_processes_logs_kill_exception(caplog: pytest.LogCaptureFixture) -> None:
    mock_process = Mock()
    mock_process.name = "error-worker"
    mock_process.is_alive.return_value = True
    mock_process.kill.side_effect = RuntimeError("Kill failed")

    with patch("litestar_saq.cli.time") as mock_time, caplog.at_level(logging.ERROR, logger="litestar_saq.cli"):
        mock_time.monotonic.side_effect = [0.0, 6.0]
        mock_time.sleep = Mock()
        terminate_worker_processes([mock_process], timeout=5.0)

    mock_process.terminate.assert_called_once()
    mock_process.kill.assert_called_once()
    assert any("error-worker" in record.getMessage() for record in caplog.records)


def test_terminate_worker_processes_skips_dead_processes() -> None:
    mock_process = Mock(name="dead-worker")
    mock_process.is_alive.return_value = False

    terminate_worker_processes([mock_process], timeout=5.0)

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
        terminate_worker_processes([proc1, proc2], timeout=5.0)

    proc1.terminate.assert_called_once()
    proc2.terminate.assert_called_once()


def test_signal_handlers_and_heartbeat_lifecycle_in_run_saq_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_worker = Mock()
    mock_worker.separate_process = True
    mock_worker.queue = MagicMock()
    mock_worker.queue.connect = AsyncMock()
    mock_worker.queue.disconnect = AsyncMock()
    mock_worker.start = AsyncMock()
    mock_worker.stop = AsyncMock()
    mock_worker.start_heartbeat_manager = Mock()
    mock_worker.astop_heartbeat_manager = AsyncMock()

    loop = asyncio.new_event_loop()
    registered_signals: list[int] = []
    original_add_handler = loop.add_signal_handler

    def tracking_add_handler(sig: int, _callback: Any, *_args: Any) -> None:
        registered_signals.append(sig)

    loop.add_signal_handler = tracking_add_handler  # type: ignore[method-assign]
    monkeypatch.setattr("litestar_saq.cli.asyncio.new_event_loop", lambda: loop)

    try:
        run_saq_worker(mock_worker, None)
        assert signal.SIGTERM in registered_signals
        assert signal.SIGINT in registered_signals
        mock_worker.start_heartbeat_manager.assert_called_once_with(loop=loop)
        mock_worker.astop_heartbeat_manager.assert_awaited_once()
        assert loop.is_closed()
    finally:
        loop.add_signal_handler = original_add_handler  # type: ignore[method-assign]
        if not loop.is_closed():
            loop.close()


def test_run_saq_worker_tolerates_plain_worker_without_heartbeat_methods() -> None:
    class PlainWorker:
        separate_process = True

        def __init__(self) -> None:
            self.queue = MagicMock()
            self.queue.connect = AsyncMock()
            self.queue.disconnect = AsyncMock()
            self.start = AsyncMock()
            self.stop = AsyncMock()

        def configure_structlog_context(self) -> None:
            return None

    worker = PlainWorker()
    run_saq_worker(worker, None)  # type: ignore[arg-type]

    worker.queue.connect.assert_awaited_once()
    worker.start.assert_awaited_once()
    worker.queue.disconnect.assert_awaited_once()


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
