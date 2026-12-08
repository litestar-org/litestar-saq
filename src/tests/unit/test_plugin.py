"""Tests for ``SAQPlugin`` lifecycle, OTEL auto-detection, and configuration wiring."""

import signal
import types
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest
from litestar import Litestar
from litestar.cli._utils import LitestarGroup
from litestar.plugins import InitPluginProtocol

from litestar_saq import QueueConfig, SAQConfig, SAQPlugin


async def _dummy_task(_ctx: dict[str, Any]) -> None:
    return None


def test_on_cli_init_registers_workers_command() -> None:
    cli_group = Mock(spec=LitestarGroup)
    plugin = SAQPlugin(SAQConfig())

    plugin.on_cli_init(cli_group)

    cli_group.add_command.assert_called_once()


def test_get_queues_and_get_queue_return_configured_queue() -> None:
    plugin = SAQPlugin(SAQConfig(queue_configs=[QueueConfig(dsn="redis://localhost:6379/0", name="emails")]))

    queues = plugin.get_queues()
    assert plugin.get_queue("emails") is queues.get("emails")


def test_get_workers_forwards_heartbeat_settings() -> None:
    plugin = SAQPlugin(
        SAQConfig(
            queue_configs=[
                QueueConfig(
                    dsn="redis://localhost:6379/0",
                    name="bg",
                    tasks=[_dummy_task],
                    enable_heartbeat_manager=False,
                    heartbeat_flush_interval=12.5,
                )
            ]
        )
    )

    worker = plugin.get_workers()["bg"]
    assert worker._enable_heartbeat_manager is False
    assert worker._heartbeat_flush_interval == 12.5


def test_on_app_init_auto_detects_opentelemetry_plugin() -> None:
    class FakeOpenTelemetryPlugin(InitPluginProtocol):
        pass

    fake_module = types.ModuleType("litestar.plugins.opentelemetry")
    fake_module.OpenTelemetryPlugin = FakeOpenTelemetryPlugin  # type: ignore[attr-defined]

    plugin = SAQPlugin(
        SAQConfig(
            queue_configs=[QueueConfig(dsn="redis://localhost:6379/0", name="traced", tasks=[_dummy_task])],
            enable_otel=None,
        )
    )

    with patch.dict("sys.modules", {"litestar.plugins.opentelemetry": fake_module}):
        Litestar(plugins=[FakeOpenTelemetryPlugin(), plugin])

    assert plugin._enable_otel is True
    assert plugin.get_workers()["traced"]._enable_otel is True


def test_on_app_init_auto_detect_stays_false_without_otel_plugin() -> None:
    plugin = SAQPlugin(
        SAQConfig(
            queue_configs=[QueueConfig(dsn="redis://localhost:6379/0", name="plain", tasks=[_dummy_task])],
            enable_otel=None,
        )
    )

    Litestar(plugins=[plugin])

    assert plugin._enable_otel is False


def test_shutdown_timeout_includes_cancellation_hard_deadline() -> None:
    plugin = SAQPlugin(
        SAQConfig(
            queue_configs=[
                QueueConfig(
                    dsn="redis://localhost:6379/0",
                    name="slow",
                    shutdown_grace_period_s=10,
                    cancellation_hard_deadline_s=3.5,
                )
            ]
        )
    )

    assert plugin._get_shutdown_timeout() == 15.5


def test_server_lifespan_restores_signal_handlers(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_process = MagicMock()
    fake_process.is_alive.return_value = False
    monkeypatch.setattr("litestar_saq.plugin.Process", lambda **_kwargs: fake_process)
    monkeypatch.setattr("litestar_saq.cli.requires_multiprocessing_safe_args", lambda: False)

    plugin = SAQPlugin(
        SAQConfig(
            use_server_lifespan=True,
            queue_configs=[QueueConfig(dsn="redis://localhost:6379/0", name="default", tasks=[_dummy_task])],
        )
    )
    app = Litestar(plugins=[plugin])

    orig_sigterm = signal.getsignal(signal.SIGTERM)
    orig_sigint = signal.getsignal(signal.SIGINT)

    with plugin.server_lifespan(app):
        assert signal.getsignal(signal.SIGTERM) is not orig_sigterm
        assert signal.getsignal(signal.SIGINT) is not orig_sigint

    assert signal.getsignal(signal.SIGTERM) is orig_sigterm
    assert signal.getsignal(signal.SIGINT) is orig_sigint
