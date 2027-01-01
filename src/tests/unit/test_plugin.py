"""Tests for ``SAQPlugin`` lifecycle, OTEL auto-detection, and configuration wiring."""

import asyncio
import inspect
import logging
import signal
from collections.abc import AsyncGenerator
from typing import Any, get_type_hints
from unittest.mock import AsyncMock, MagicMock, Mock

import litestar.di
import pytest
from litestar import Litestar, Request, get
from litestar.connection import ASGIConnection
from litestar.di import NamedDependency
from litestar.events import listener
from litestar.exceptions import NotAuthorizedException
from litestar.handlers import BaseRouteHandler
from litestar.plugins import CLIPlugin, InitPlugin
from litestar.testing import TestClient

from litestar_saq import QueueConfig, SAQConfig, SAQPlugin, TaskQueues
from litestar_saq._compat import build_provider, load_litestar_cli_primitives


async def _dummy_task(_ctx: dict[str, Any]) -> None:
    return None


def test_on_cli_init_registers_workers_command() -> None:
    cli_group = Mock(spec=load_litestar_cli_primitives().group)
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
    otel_cls = type(
        "OpenTelemetryPlugin",
        (InitPlugin,),
        {"__module__": "litestar.plugins.opentelemetry.plugin", "middleware": staticmethod(lambda app: app)},
    )

    plugin = SAQPlugin(
        SAQConfig(
            queue_configs=[QueueConfig(dsn="redis://localhost:6379/0", name="traced", tasks=[_dummy_task])],
            enable_otel=None,
        )
    )

    Litestar(plugins=[otel_cls(), plugin])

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


def test_server_lifespan_restores_signal_handlers_and_terminates_once(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_process = MagicMock()
    fake_process.is_alive.return_value = False
    monkeypatch.setattr("litestar_saq.plugin.Process", lambda **_kwargs: fake_process)
    monkeypatch.setattr("litestar_saq.cli.requires_multiprocessing_safe_args", lambda: False)
    terminate_mock = Mock()
    monkeypatch.setattr("litestar_saq.cli.terminate_worker_processes", terminate_mock)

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
        installed_handler = signal.getsignal(signal.SIGTERM)
        assert installed_handler is not orig_sigterm
        assert signal.getsignal(signal.SIGINT) is not orig_sigint

    assert signal.getsignal(signal.SIGTERM) is orig_sigterm
    assert signal.getsignal(signal.SIGINT) is orig_sigint
    terminate_mock.assert_called_once()


def test_server_lifespan_signal_handler_terminates_workers_once(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_process = MagicMock()
    fake_process.is_alive.return_value = False
    monkeypatch.setattr("litestar_saq.plugin.Process", lambda **_kwargs: fake_process)
    monkeypatch.setattr("litestar_saq.cli.requires_multiprocessing_safe_args", lambda: False)
    terminate_mock = Mock()
    monkeypatch.setattr("litestar_saq.cli.terminate_worker_processes", terminate_mock)

    plugin = SAQPlugin(
        SAQConfig(
            use_server_lifespan=True,
            queue_configs=[QueueConfig(dsn="redis://localhost:6379/0", name="default", tasks=[_dummy_task])],
        )
    )
    app = Litestar(plugins=[plugin])
    orig_sigterm = signal.getsignal(signal.SIGTERM)

    with pytest.raises(SystemExit) as exc_info, plugin.server_lifespan(app):
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        handler(signal.SIGTERM, None)

    assert exc_info.value.code == 0
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm
    terminate_mock.assert_called_once()


def test_server_lifespan_disabled_skips_cli_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = SAQPlugin(SAQConfig(use_server_lifespan=False))
    app = Litestar(plugins=[plugin])
    monkeypatch.setattr(
        "litestar_saq.plugin.create_console", Mock(side_effect=AssertionError("should not load console when disabled"))
    )

    with plugin.server_lifespan(app):
        pass


def test_plugin_inherits_init_and_cli_plugin() -> None:
    plugin = SAQPlugin(SAQConfig())

    assert isinstance(plugin, InitPlugin)
    assert isinstance(plugin, CLIPlugin)


def test_provider_signatures_resolve_at_runtime() -> None:
    cfg = SAQConfig()

    assert get_type_hints(cfg.get_queues)["return"] is TaskQueues
    assert "return" in get_type_hints(cfg.provide_queues)


def test_on_app_init_preserves_user_dependency_override() -> None:
    @get("/override")
    async def check_override(task_queues: NamedDependency[str]) -> dict[str, str]:
        return {"value": task_queues}

    plugin = SAQPlugin(SAQConfig())
    app = Litestar(
        route_handlers=[check_override],
        dependencies={
            "task_queues": build_provider(lambda: "custom", key="task_queues", scope="app", sync_to_thread=False)
        },
        plugins=[plugin],
    )

    with TestClient(app) as client:
        resp = client.get("/override")
        assert resp.status_code == 200
        assert resp.json() == {"value": "custom"}


def test_plugin_connects_lazily_and_resets_only_owned_queues(monkeypatch: pytest.MonkeyPatch) -> None:
    built_queues: list[MagicMock] = []

    def fake_build_queue(self: QueueConfig, **_kwargs: Any) -> Any:
        q = MagicMock()
        q.name = self.name
        q.connect = AsyncMock()
        q.disconnect = AsyncMock()
        self.broker_instance = object()
        built_queues.append(q)
        return q

    qc_owned = QueueConfig(dsn="redis://localhost:6379/0", name="owned")
    monkeypatch.setattr(QueueConfig, "build_queue", fake_build_queue)

    @get("/noop")
    async def noop_route() -> dict[str, str]:
        return {"status": "ok"}

    @get("/use-queues")
    async def use_queues_route(task_queues: NamedDependency[TaskQueues]) -> dict[str, str]:
        return {"queue": task_queues.get("owned").name}

    owned_plugin = SAQPlugin(SAQConfig(queue_configs=[qc_owned]))
    app = Litestar(route_handlers=[noop_route, use_queues_route], plugins=[owned_plugin])

    with TestClient(app) as client:
        assert client.get("/noop").status_code == 200
        assert len(built_queues) == 1
        built_queues[0].connect.assert_not_awaited()
    built_queues[0].disconnect.assert_not_awaited()

    with TestClient(app) as client:
        assert client.get("/use-queues").json() == {"queue": "owned"}
        assert client.get("/use-queues").json() == {"queue": "owned"}
        built_queues[0].connect.assert_awaited_once()
        built_queues[0].disconnect.assert_not_awaited()
    built_queues[0].disconnect.assert_awaited_once()
    assert owned_plugin.config.queue_instances is None
    assert qc_owned.broker_instance is None

    with TestClient(app) as client:
        assert client.get("/use-queues").json() == {"queue": "owned"}
        assert len(built_queues) == 2
        built_queues[1].connect.assert_awaited_once()
    built_queues[1].disconnect.assert_awaited_once()

    user_queue = MagicMock()
    user_queue.name = "external"
    user_queue.connect = AsyncMock()
    user_queue.disconnect = AsyncMock()

    @get("/external-queues")
    async def external_route(task_queues: NamedDependency[TaskQueues]) -> dict[str, str]:
        return {"queue": task_queues.get("external").name}

    external_plugin = SAQPlugin(
        SAQConfig(
            queue_configs=[QueueConfig(dsn="redis://localhost:6379/0", name="external")],
            queue_instances={"external": user_queue},
        )
    )
    with TestClient(Litestar(route_handlers=[external_route], plugins=[external_plugin])) as client:
        assert client.get("/external-queues").json() == {"queue": "external"}
        user_queue.connect.assert_awaited_once()
    user_queue.disconnect.assert_not_awaited()
    assert external_plugin.config.queue_instances == {"external": user_queue}


def test_worker_hooks_run_after_user_hooks_and_queues_disconnect_last(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    queue = MagicMock()
    queue.name = "default"
    queue.connect = AsyncMock(side_effect=lambda: events.append("connect"))
    queue.disconnect = AsyncMock(side_effect=lambda: events.append("disconnect"))
    worker = MagicMock(separate_process=False, queue=queue)
    worker.on_app_startup = AsyncMock(side_effect=lambda: events.append("worker_startup"))
    worker.on_app_shutdown = AsyncMock(side_effect=lambda: events.append("worker_shutdown"))
    monkeypatch.setattr(QueueConfig, "build_queue", lambda _self, **_kwargs: queue)

    plugin = SAQPlugin(SAQConfig(queue_configs=[QueueConfig(dsn="redis://localhost:6379/0", name="default")]))
    monkeypatch.setattr(plugin, "get_workers", lambda: {"default": worker})

    @listener("slow_event")
    async def slow_listener() -> None:
        await asyncio.sleep(0.05)
        events.append("listener_done")

    @get("/")
    async def emit_event(request: Request[Any, Any, Any], task_queues: NamedDependency[TaskQueues]) -> dict[str, str]:
        request.app.emit("slow_event")
        return {"queue": task_queues.get("default").name}

    async def user_startup() -> None:
        events.append("user_startup")

    async def user_shutdown() -> None:
        events.append("user_shutdown")

    app = Litestar(
        route_handlers=[emit_event],
        plugins=[plugin],
        listeners=[slow_listener],
        on_startup=[user_startup],
        on_shutdown=[user_shutdown],
    )
    with TestClient(app) as client:
        assert client.get("/").json() == {"queue": "default"}

    assert events == [
        "user_startup",
        "worker_startup",
        "connect",
        "listener_done",
        "user_shutdown",
        "worker_shutdown",
        "disconnect",
    ]


def test_failed_worker_startup_stops_only_started_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    started = MagicMock(on_app_startup=AsyncMock(), on_app_shutdown=AsyncMock())
    failing = MagicMock(on_app_startup=AsyncMock(side_effect=RuntimeError("boom")), on_app_shutdown=AsyncMock())
    plugin = SAQPlugin(SAQConfig())
    monkeypatch.setattr(plugin, "get_workers", lambda: {"started": started, "failing": failing})

    with pytest.raises(Exception), TestClient(Litestar(route_handlers=[], plugins=[plugin])):
        pass

    started.on_app_shutdown.assert_awaited_once()
    failing.on_app_shutdown.assert_not_awaited()


def test_plugin_uses_overridden_provide_queues() -> None:
    class CustomConfig(SAQConfig):
        async def provide_queues(self) -> AsyncGenerator[TaskQueues, None]:
            queue = MagicMock()
            queue.name = "custom"
            yield TaskQueues(queues={"custom": queue})

    @get("/")
    async def queue_names(task_queues: NamedDependency[TaskQueues]) -> list[str]:
        return list(task_queues.queues)

    with TestClient(Litestar(route_handlers=[queue_names], plugins=[SAQPlugin(CustomConfig())])) as client:
        assert client.get("/").json() == ["custom"]


@pytest.mark.parametrize("dsn", ["redis://127.0.0.1:1/0", "postgresql://user:pass@127.0.0.1:1/db"])
def test_unused_dsn_queue_does_not_connect_or_error_in_testclient(dsn: str, caplog: pytest.LogCaptureFixture) -> None:
    @get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    litestar_kwargs: dict[str, Any] = {}
    if "logging_config" in inspect.signature(Litestar.__init__).parameters:
        litestar_kwargs["logging_config"] = None

    app = Litestar(
        route_handlers=[health],
        plugins=[SAQPlugin(SAQConfig(queue_configs=[QueueConfig(dsn=dsn, name="default")]))],
        **litestar_kwargs,
    )

    with caplog.at_level(logging.ERROR, logger="litestar_saq.plugin"):
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200

    assert not caplog.records


def test_plugin_populates_and_refreshes_app_state(monkeypatch: pytest.MonkeyPatch) -> None:
    built_queues: list[MagicMock] = []

    def fake_build_queue(self: QueueConfig, **_kwargs: Any) -> Any:
        q = MagicMock()
        q.name = self.name
        q.connect = AsyncMock()
        q.disconnect = AsyncMock()
        self.broker_instance = object()
        built_queues.append(q)
        return q

    monkeypatch.setattr(QueueConfig, "build_queue", fake_build_queue)
    plugin = SAQPlugin(
        SAQConfig(
            queue_configs=[QueueConfig(dsn="redis://localhost:6379/0", name="default")], queues_state_key="saq_state"
        )
    )

    @get("/state-check")
    async def state_check(request: Request[Any, Any, Any], task_queues: NamedDependency[TaskQueues]) -> dict[str, bool]:
        from_state = request.app.state["saq_state"]
        return {
            "matches_di": from_state.get("default") is task_queues.get("default"),
            "matches_helper": plugin.get_queue("default", state=request.app.state) is task_queues.get("default"),
        }

    app = Litestar(route_handlers=[state_check], plugins=[plugin])
    assert isinstance(app.state["saq_state"], TaskQueues)

    with TestClient(app) as client:
        assert client.get("/state-check").json() == {"matches_di": True, "matches_helper": True}
    assert "saq_state" not in app.state

    with TestClient(app) as client:
        assert client.get("/state-check").json() == {"matches_di": True, "matches_helper": True}
        assert app.state["saq_state"].get("default") is built_queues[1]

    custom_sentinel = object()
    preserved_app = Litestar(
        route_handlers=[],
        plugins=[SAQPlugin(SAQConfig(queues_state_key="saq_state"))],
        state=app.state.__class__({"saq_state": custom_sentinel}),
    )
    assert preserved_app.state["saq_state"] is custom_sentinel


@pytest.mark.skipif(getattr(litestar.di, "TypeDependency", None) is None, reason="TypeDependency requires Litestar 3")
def test_type_dependency_aliases_named_override_and_skips_multi_plugin() -> None:
    type_dependency = getattr(litestar.di, "TypeDependency")

    class DummyQueue:
        def __init__(self, name: str) -> None:
            self.name = name

        async def connect(self) -> None:
            return None

        async def disconnect(self) -> None:
            return None

    custom_queues = TaskQueues(queues={"custom": DummyQueue("custom")})  # type: ignore[dict-item]

    @get("/typed-override")
    async def typed_override(queues: type_dependency[TaskQueues]) -> dict[str, str]:  # type: ignore[valid-type]
        return {"queue": queues.get("custom").name}

    override_app = Litestar(
        route_handlers=[typed_override],
        plugins=[SAQPlugin(SAQConfig())],
        dependencies={
            "task_queues": build_provider(
                lambda: custom_queues, key="task_queues", scope="handler", sync_to_thread=False
            )
        },
    )
    with TestClient(override_app) as client:
        assert client.get("/typed-override").json() == {"queue": "custom"}

    multi_app = Litestar(
        route_handlers=[],
        plugins=[
            SAQPlugin(SAQConfig(queues_dependency_key="queues_a", queues_state_key="queues_a")),
            SAQPlugin(SAQConfig(queues_dependency_key="queues_b", queues_state_key="queues_b")),
        ],
    )
    assert TaskQueues not in multi_app.dependencies


@pytest.mark.skipif(getattr(litestar.di, "TypeDependency", None) is None, reason="TypeDependency requires Litestar 3")
def test_type_dependency_injection_on_litestar_v3() -> None:
    type_dependency = getattr(litestar.di, "TypeDependency")

    class DummyQueue:
        name = "default"

        async def connect(self) -> None:
            return None

        async def disconnect(self) -> None:
            return None

    @get("/typed")
    async def typed_route(queues: type_dependency[TaskQueues]) -> dict[str, str]:  # type: ignore[valid-type]
        return {"queue": queues.get("default").name}

    plugin = SAQPlugin(
        SAQConfig(
            queue_configs=[QueueConfig(dsn="redis://localhost:6379/0", name="default")],
            queue_instances={"default": DummyQueue()},  # type: ignore[dict-item]
        )
    )
    app = Litestar(route_handlers=[typed_route], plugins=[plugin])

    with TestClient(app) as client:
        resp = client.get("/typed")
        assert resp.status_code == 200
        assert resp.json() == {"queue": "default"}


def test_web_ui_works_with_custom_queues_dependency_key() -> None:
    class DummyQueue:
        name = "default"

        async def connect(self) -> None:
            return None

        async def disconnect(self) -> None:
            return None

        async def info(self, jobs: bool = False, offset: int = 0, limit: int = 10) -> dict[str, Any]:
            return {"name": self.name, "jobs": [] if jobs else None}

    def require_token(connection: ASGIConnection[Any, Any, Any, Any], _: BaseRouteHandler) -> None:
        if connection.headers.get("x-token") != "allow":
            msg = "Unauthorized"
            raise NotAuthorizedException(msg)

    @get("/custom-route")
    async def custom_route(queues: NamedDependency[TaskQueues], task_queues: NamedDependency[str]) -> dict[str, str]:
        return {"queue": queues.get("default").name, "app_dependency": task_queues}

    plugin = SAQPlugin(
        SAQConfig(
            queues_dependency_key="queues",
            web_enabled=True,
            web_path="/admin/queues",
            web_guards=[require_token],
            queue_configs=[QueueConfig(dsn="redis://localhost:6379/0", name="default")],
            queue_instances={"default": DummyQueue()},  # type: ignore[dict-item]
        )
    )
    app = Litestar(
        route_handlers=[custom_route],
        dependencies={
            "task_queues": build_provider(lambda: "user-owned", key="task_queues", scope="app", sync_to_thread=False)
        },
        plugins=[plugin],
    )

    assert app.route_reverse("worker:queue-list") == "/admin/queues/api/queues"

    with TestClient(app) as client:
        custom_resp = client.get("/custom-route")
        assert custom_resp.status_code == 200
        assert custom_resp.json() == {"queue": "default", "app_dependency": "user-owned"}

        assert client.get("/admin/queues/health").status_code == 401

        headers = {"x-token": "allow"}
        assert client.get("/admin/queues", headers=headers).status_code == 200
        assert client.get("/admin/queues/health", headers=headers).text == "OK"
        api_resp = client.get("/admin/queues/api/queues", headers=headers)
        assert api_resp.status_code == 200
        assert api_resp.json() == {"queues": [{"name": "default", "jobs": None}]}
