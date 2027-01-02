"""Litestar plugin integrating SAQ queues, workers, CLI commands, and web UI."""

import asyncio
import contextlib
import logging
import signal
from contextlib import contextmanager
from multiprocessing import Process
from typing import TYPE_CHECKING, Any, cast

from litestar import Router
from litestar.plugins import CLIPlugin, InitPlugin

from litestar_saq._compat import (
    build_provider,
    create_console,
    create_static_assets_router,
    register_type_provider,
    resolve_outer_scope,
    resolve_worker_logging_config,
)
from litestar_saq.base import Worker
from litestar_saq.config import SAQConfig, TaskQueues

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator

    from click import Group
    from litestar import Controller, Litestar
    from litestar.config.app import AppConfig
    from litestar.datastructures import State
    from saq.queue.base import Queue
    from saq.types import Context, Function, ReceivesContext

__all__ = ("SAQPlugin",)

logger = logging.getLogger(__name__)


class SAQPlugin(InitPlugin, CLIPlugin):
    """Litestar plugin managing SAQ task queues, worker processes, and web UI.

    Omits ``__slots__`` because Litestar 3's ``CLIPlugin`` base class is unslotted.
    """

    DEFAULT_SHUTDOWN_TIMEOUT = 5.0
    SHUTDOWN_BUFFER = 2.0
    WORKER_JOIN_TIMEOUT = 1.0

    def __init__(self, config: "SAQConfig") -> None:
        """Initialize ``SAQPlugin`` with ``config``."""
        self._config = config
        self._controller: type[Controller] | None = None
        self._worker_instances: dict[str, Worker] | None = None
        self._started_workers: list[Worker] = []
        self._enable_otel: bool | None = None
        self._otel_tracer: Any = None
        self._processes: list[Process] = []
        self._shutdown_timeout: float = self.DEFAULT_SHUTDOWN_TIMEOUT
        self._queues_connected: bool = False
        self._connected_owned_queues: list[Queue] = []
        self._connect_lock: asyncio.Lock | None = None
        self._owns_state_entry: bool = False

    @property
    def config(self) -> "SAQConfig":
        """Return the plugin configuration."""
        return self._config

    def on_cli_init(self, cli: "Group") -> None:
        """Register the ``workers`` CLI command group."""
        from litestar_saq.cli import build_cli_app

        cli.add_command(build_cli_app())

    def on_app_init(self, app_config: "AppConfig") -> "AppConfig":
        """Configure the Litestar application for use with SAQ.

        Registers the ``TaskQueues`` dependency by name and type, optional SAQ
        web UI and static files router, signature namespace entries,
        OpenTelemetry auto-detection against ``app_config.plugins``, and worker
        startup/shutdown hooks. The hooks are appended after user hooks, so
        in-process workers start after user ``on_startup`` hooks and queues stay
        connected until user ``on_shutdown`` hooks and event listeners finish.
        """
        from litestar_saq.controllers import build_controller  # pyright: ignore[reportUnknownVariableType]

        scope = resolve_outer_scope(app_config)
        provide_queues = self._resolve_queues_dependency()
        named_key = self._config.queues_dependency_key
        named_overridden = named_key in app_config.dependencies
        queues_provider = build_provider(provide_queues, key=named_key, scope=scope)
        app_config.dependencies.setdefault(named_key, queues_provider)
        if sum(1 for plugin in app_config.plugins if isinstance(plugin, SAQPlugin)) <= 1:
            type_scope = "handler" if named_overridden else scope
            register_type_provider(app_config, TaskQueues, provide_queues, scope=type_scope, named_key=named_key)

        if self._config.web_enabled:
            app_config.route_handlers.append(
                create_static_assets_router(
                    path=f"{self._config.web_path}/static",
                    directory=self._config.static_files,
                    name="saq",
                    opt={"exclude_from_auth": True},
                )
            )
            if self._controller is None:
                self._controller = build_controller(
                    self._config.web_path,
                    self._config.web_guards,  # pyright: ignore[reportUnknownMemberType]
                    self._config.web_include_in_schema,
                )
            if self._config.queues_dependency_key != "task_queues":
                web_provider = build_provider(provide_queues, key="task_queues", scope=scope)
                app_config.route_handlers.append(
                    Router(path="/", route_handlers=[self._controller], dependencies={"task_queues": web_provider})
                )
            else:
                app_config.route_handlers.append(self._controller)

        for key, value in self._config.signature_namespace.items():
            app_config.signature_namespace.setdefault(key, value)

        state_key = self._config.queues_state_key
        if state_key not in app_config.state:
            app_config.state[state_key] = self.get_queues()
            self._owns_state_entry = True
        else:
            self._owns_state_entry = False

        if self._enable_otel is None:
            self._enable_otel = self._config.should_enable_otel(plugins=app_config.plugins)

        app_config.on_startup.append(self._on_startup)
        app_config.on_shutdown.append(self._on_shutdown)
        return app_config

    def get_workers(self) -> dict[str, Worker]:
        """Build (once) and return the configured ``Worker`` instances keyed by queue name."""
        if self._worker_instances is not None:
            return self._worker_instances

        if self._enable_otel is None:
            self._enable_otel = self._config.should_enable_otel()

        otel_tracer = self._get_otel_tracer() if self._enable_otel else None

        self._worker_instances = {
            queue_config.name: Worker(
                queue=self.get_queue(queue_config.name),
                id=queue_config.id,
                functions=cast("Collection[Function[Context] | tuple[str, Function[Context]]]", queue_config.tasks),
                cron_jobs=queue_config.scheduled_tasks,
                cron_tz=queue_config.cron_tz,
                concurrency=queue_config.concurrency,
                startup=cast("Collection[ReceivesContext[Context]]", queue_config.startup),
                shutdown=cast("Collection[ReceivesContext[Context]]", queue_config.shutdown),
                before_process=cast("Collection[ReceivesContext[Context]]", queue_config.before_process),
                after_process=cast("Collection[ReceivesContext[Context]]", queue_config.after_process),
                timers=queue_config.timers,
                dequeue_timeout=queue_config.dequeue_timeout,
                separate_process=queue_config.separate_process,
                burst=queue_config.burst,
                max_burst_jobs=queue_config.max_burst_jobs,
                metadata=queue_config.metadata,
                shutdown_grace_period_s=queue_config.shutdown_grace_period_s,
                cancellation_hard_deadline_s=queue_config.cancellation_hard_deadline_s,
                poll_interval=queue_config.poll_interval,
                enable_otel=self._enable_otel,
                otel_tracer=otel_tracer,
                enable_heartbeat_manager=queue_config.enable_heartbeat_manager,
                heartbeat_flush_interval=queue_config.heartbeat_flush_interval,
            )
            for queue_config in self._config.queue_configs
        }
        return self._worker_instances

    def remove_workers(self) -> None:
        """Clear cached worker instances."""
        self._worker_instances = None

    def get_queues(self, state: "State | None" = None) -> TaskQueues:
        """Return the configured ``TaskQueues`` registry, preferring ``state`` when provided."""
        return self._config.get_queues(state=state)

    def get_queue(self, name: str, state: "State | None" = None) -> "Queue":
        """Return a single configured queue by ``name``."""
        return self.get_queues(state=state).get(name)

    @contextmanager
    def server_lifespan(self, app: "Litestar") -> "Generator[None, None, None]":
        """Spawn and manage worker child processes alongside the Litestar server."""
        if not self._config.use_server_lifespan:
            yield
            return

        from litestar_saq.cli import (
            prepare_config_for_spawn,
            prepare_logging_config_for_spawn,
            requires_multiprocessing_safe_args,
            run_worker_in_child,
        )

        console = create_console()
        console.rule("[yellow]Starting SAQ Workers[/]", align="left")
        self._processes = []
        self._shutdown_timeout = self._get_shutdown_timeout()

        original_sigterm: Any = None
        original_sigint: Any = None
        signals_installed = False

        def restore_signals() -> None:
            nonlocal signals_installed
            if not signals_installed:
                return
            signals_installed = False
            with contextlib.suppress(ValueError):
                if original_sigterm is not None:
                    signal.signal(signal.SIGTERM, original_sigterm)
                if original_sigint is not None:
                    signal.signal(signal.SIGINT, original_sigint)

        def handle_shutdown(_signum: int, _frame: Any) -> None:
            restore_signals()
            raise SystemExit(0)

        try:
            original_sigterm = signal.getsignal(signal.SIGTERM)
            original_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGTERM, handle_shutdown)
            signal.signal(signal.SIGINT, handle_shutdown)
            signals_installed = True
        except ValueError:
            signals_installed = False

        requires_safe_args = requires_multiprocessing_safe_args()
        child_config = prepare_config_for_spawn(self._config) if requires_safe_args else self._config
        logging_config = resolve_worker_logging_config(app, self._config)
        child_logging_config = (
            prepare_logging_config_for_spawn(logging_config) if requires_safe_args else logging_config
        )

        try:
            for worker_name in self.get_workers():
                for i in range(self.config.worker_processes):
                    console.print(f"[yellow]Starting worker process {i + 1} for {worker_name}[/]")
                    process = Process(
                        target=run_worker_in_child,
                        args=(worker_name, child_config, child_logging_config),
                        name=f"worker-{worker_name}-{i + 1}",
                    )
                    process.start()
                    self._processes.append(process)
            yield
        except Exception as exc:
            console.print(f"[red]Error in worker processes: {exc}[/]")
            raise
        finally:
            restore_signals()
            console.print(f"[yellow]Shutting down SAQ workers (timeout: {self._shutdown_timeout:.1f}s)...[/]")
            self._terminate_workers(self._processes, timeout=self._shutdown_timeout)
            console.print("[yellow]SAQ workers stopped.[/]")

    def _resolve_queues_dependency(self) -> "Callable[..., Any]":
        """Return the connect-once provider, or ``config.provide_queues`` when a user has overridden it."""
        provide_queues = self._config.provide_queues
        if getattr(provide_queues, "__func__", None) is SAQConfig.provide_queues:
            return self._provide_queues
        return provide_queues

    async def _provide_queues(self) -> TaskQueues:
        if self._queues_connected:
            return self.get_queues()
        if self._connect_lock is None:
            self._connect_lock = asyncio.Lock()
        async with self._connect_lock:
            queues = self.get_queues()
            if not self._queues_connected:
                owned = self._config.owned_queue_names()
                for name, queue in queues.queues.items():
                    await queue.connect()
                    if name in owned and queue not in self._connected_owned_queues:
                        self._connected_owned_queues.append(queue)
                self._queues_connected = True
            return queues

    async def _on_startup(self, app: "Litestar") -> None:
        if self._owns_state_entry:
            app.state[self._config.queues_state_key] = self.get_queues()
        owned = self._config.owned_queue_names()
        for name, worker in self.get_workers().items():
            await worker.on_app_startup()
            self._started_workers.append(worker)
            if not worker.separate_process and name in owned and worker.queue not in self._connected_owned_queues:
                self._connected_owned_queues.append(worker.queue)

    async def _on_shutdown(self, app: "Litestar") -> None:
        started_workers, self._started_workers = self._started_workers, []
        for worker in reversed(started_workers):
            try:
                await worker.on_app_shutdown()
            except Exception:
                logger.exception("Error shutting down SAQ worker for queue %s", worker.queue.name)
        self.remove_workers()
        connected_owned, self._connected_owned_queues = self._connected_owned_queues, []
        self._queues_connected = False
        self._connect_lock = None
        for queue in reversed(connected_owned):
            try:
                await queue.disconnect()
            except Exception:
                logger.exception("Error disconnecting SAQ queue %s", queue.name)
        if connected_owned:
            self._config.reset_owned_queues()
            if self._owns_state_entry:
                app.state.pop(self._config.queues_state_key, None)

    def _get_otel_tracer(self) -> Any:
        if self._otel_tracer is None:
            from litestar_saq.instrumentation import get_tracer

            self._otel_tracer = get_tracer(self._config.otel_tracer_name)
        return self._otel_tracer

    def _get_shutdown_timeout(self) -> float:
        from litestar_saq.cli import get_max_shutdown_timeout

        return get_max_shutdown_timeout(self.get_workers().values())

    @classmethod
    def _terminate_workers(cls, processes: list[Process], timeout: float = DEFAULT_SHUTDOWN_TIMEOUT) -> None:
        from litestar_saq.cli import terminate_worker_processes

        terminate_worker_processes(processes, timeout=timeout, join_timeout=cls.WORKER_JOIN_TIMEOUT)
