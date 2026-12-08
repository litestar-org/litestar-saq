"""Litestar plugin integrating SAQ queues, workers, CLI commands, and web UI."""

import signal
import sys
from contextlib import contextmanager
from multiprocessing import Process
from typing import TYPE_CHECKING, Any, cast

from litestar import Router
from litestar.di import Provide
from litestar.plugins import CLIPlugin, InitPlugin
from litestar.static_files import create_static_files_router  # pyright: ignore[reportUnknownVariableType]

from litestar_saq.base import Worker

if TYPE_CHECKING:
    from collections.abc import Collection, Generator

    from click import Group
    from litestar import Litestar
    from litestar.config.app import AppConfig
    from saq.queue.base import Queue
    from saq.types import Context, Function, ReceivesContext

    from litestar_saq.config import SAQConfig, TaskQueues

__all__ = ("SAQPlugin",)


class SAQPlugin(InitPlugin, CLIPlugin):
    """Litestar plugin managing SAQ task queues, worker processes, and web UI."""

    __slots__ = ("_config", "_enable_otel", "_otel_tracer", "_processes", "_shutdown_timeout", "_worker_instances")

    DEFAULT_SHUTDOWN_TIMEOUT = 5.0
    SHUTDOWN_BUFFER = 2.0
    WORKER_JOIN_TIMEOUT = 1.0

    def __init__(self, config: "SAQConfig") -> None:
        """Initialize ``SAQPlugin`` with ``config``."""
        self._config = config
        self._worker_instances: dict[str, Worker] | None = None
        self._enable_otel: bool | None = None
        self._otel_tracer: Any = None
        self._processes: list[Process] = []
        self._shutdown_timeout: float = self.DEFAULT_SHUTDOWN_TIMEOUT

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

        Registers the ``TaskQueues`` dependency, optional SAQ web UI and static
        files router, signature namespace entries, OpenTelemetry auto-detection
        against ``app_config.plugins``, and worker startup/shutdown hooks.
        """
        from litestar_saq.controllers import build_controller  # pyright: ignore[reportUnknownVariableType]

        queues_provider = Provide(dependency=self._config.provide_queues)
        app_config.dependencies.update({self._config.queues_dependency_key: queues_provider})
        if self._config.web_enabled:
            app_config.route_handlers.append(
                create_static_files_router(
                    directories=[self._config.static_files],
                    path=f"{self._config.web_path}/static",
                    name="saq",
                    html_mode=False,
                    opt={"exclude_from_auth": True},
                    include_in_schema=False,
                )
            )
            controller = build_controller(
                self._config.web_path,
                self._config.web_guards,  # pyright: ignore[reportUnknownMemberType]
                self._config.web_include_in_schema,
            )
            if self._config.queues_dependency_key != "task_queues":
                app_config.route_handlers.append(
                    Router(path="/", route_handlers=[controller], dependencies={"task_queues": queues_provider})
                )
            else:
                app_config.route_handlers.append(controller)
        app_config.signature_namespace.update(self._config.signature_namespace)

        if self._enable_otel is None:
            self._enable_otel = self._config.should_enable_otel(plugins=app_config.plugins)

        workers = self.get_workers()
        for worker in workers.values():
            app_config.on_startup.append(worker.on_app_startup)
            app_config.on_shutdown.append(worker.on_app_shutdown)
        app_config.on_shutdown.append(self.remove_workers)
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

    def get_queues(self) -> "TaskQueues":
        """Return the configured ``TaskQueues`` registry."""
        return self._config.get_queues()

    def get_queue(self, name: str) -> "Queue":
        """Return a single configured queue by ``name``."""
        return self.get_queues().get(name)

    @contextmanager
    def server_lifespan(self, app: "Litestar") -> "Generator[None, None, None]":
        """Spawn and manage worker child processes alongside the Litestar server."""
        from litestar.cli._utils import console

        from litestar_saq.cli import (
            prepare_config_for_spawn,
            prepare_logging_config_for_spawn,
            requires_multiprocessing_safe_args,
            run_worker_in_child,
        )

        if not self._config.use_server_lifespan:
            yield
            return

        console.rule("[yellow]Starting SAQ Workers[/]", align="left")
        self._processes = []
        self._shutdown_timeout = self._get_shutdown_timeout()

        original_sigterm = signal.getsignal(signal.SIGTERM)
        original_sigint = signal.getsignal(signal.SIGINT)

        def handle_shutdown(_signum: int, _frame: Any) -> None:
            console.print(
                f"[yellow]Received shutdown signal, stopping workers (timeout: {self._shutdown_timeout:.1f}s)...[/]"
            )
            self._terminate_workers(self._processes, timeout=self._shutdown_timeout)
            sys.exit(0)

        signal.signal(signal.SIGTERM, handle_shutdown)
        signal.signal(signal.SIGINT, handle_shutdown)

        requires_safe_args = requires_multiprocessing_safe_args()
        child_config = prepare_config_for_spawn(self._config) if requires_safe_args else self._config
        child_logging_config = (
            prepare_logging_config_for_spawn(app.logging_config) if requires_safe_args else app.logging_config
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
            console.print(f"[yellow]Shutting down SAQ workers (timeout: {self._shutdown_timeout:.1f}s)...[/]")
            self._terminate_workers(self._processes, timeout=self._shutdown_timeout)
            signal.signal(signal.SIGTERM, original_sigterm)
            signal.signal(signal.SIGINT, original_sigint)
            console.print("[yellow]SAQ workers stopped.[/]")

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
