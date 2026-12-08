"""CLI commands and multiprocessing spawn helpers for SAQ workers."""

import asyncio
import contextlib
import copy
import importlib
import logging
import logging.config
import multiprocessing
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from multiprocessing.reduction import ForkingPickler
from typing import TYPE_CHECKING, Any, cast

from litestar_saq.exceptions import ImproperConfigurationError

if TYPE_CHECKING:
    from collections.abc import Collection

    from click import Group
    from litestar import Litestar
    from litestar.logging.config import BaseLoggingConfig

    from litestar_saq.base import Worker
    from litestar_saq.config import SAQConfig
    from litestar_saq.plugin import SAQPlugin

__all__ = (
    "DEFAULT_SHUTDOWN_TIMEOUT",
    "SHUTDOWN_BUFFER",
    "build_cli_app",
    "get_max_shutdown_timeout",
    "get_saq_plugin",
    "limited_start_up",
    "prepare_config_for_spawn",
    "prepare_logging_config_for_spawn",
    "requires_multiprocessing_safe_args",
    "run_saq_worker",
    "run_worker_in_child",
    "show_saq_info",
    "terminate_worker_processes",
)

DEFAULT_SHUTDOWN_TIMEOUT = 5.0
SHUTDOWN_BUFFER = 2.0

_QUEUE_HANDLER_CLASSES = (
    "litestar.logging.standard.QueueListenerHandler",
    "logging.handlers.QueueHandler",
    "logging.handlers.QueueListener",
)


def get_max_shutdown_timeout(workers: "Collection[Worker]") -> float:
    """Calculate the maximum graceful shutdown timeout across ``workers``.

    Computes ``max(shutdown_grace_period_s + cancellation_hard_deadline_s) + SHUTDOWN_BUFFER``,
    floored at ``DEFAULT_SHUTDOWN_TIMEOUT``.
    """
    grace_periods = [
        (getattr(worker, "_shutdown_grace_period_s", 0) or 0)
        + (getattr(worker, "_cancellation_hard_deadline_s", 0) or 0)
        for worker in workers
    ]
    if grace_periods:
        return max(max(grace_periods) + SHUTDOWN_BUFFER, DEFAULT_SHUTDOWN_TIMEOUT)
    return DEFAULT_SHUTDOWN_TIMEOUT


def build_cli_app() -> "Group":
    """Build the ``litestar workers`` Click command group."""
    from click import IntRange, group, option
    from litestar.cli._utils import LitestarGroup, console

    @group(cls=LitestarGroup, name="workers", no_args_is_help=True)
    def background_worker_group() -> None:
        """Manage background task workers."""

    @background_worker_group.command(name="run", help="Run background worker processes.")
    @option(
        "--workers",
        help="The number of worker processes to start.",
        type=IntRange(min=1),
        default=1,
        required=False,
        show_default=True,
    )
    @option(
        "--queues", help="List of queue names to process.", type=str, multiple=True, required=False, show_default=False
    )
    @option("-v", "--verbose", help="Enable verbose logging.", is_flag=True, default=None, type=bool, required=False)
    @option("-d", "--debug", help="Enable debugging.", is_flag=True, default=None, type=bool, required=False)
    def run_worker(  # pyright: ignore[reportUnusedFunction]
        app: "Litestar", workers: int, queues: tuple[str, ...] | None, verbose: bool | None, debug: bool | None
    ) -> None:
        """Run background worker processes."""
        console.rule("[yellow]Starting SAQ Workers[/]", align="left")
        if app.logging_config is not None:
            app.logging_config.configure()
        if debug is not None or verbose is not None:
            app.debug = True
        plugin = get_saq_plugin(app)
        available_queues = [qc.name for qc in plugin.config.queue_configs]
        if queues:
            limited_start_up(plugin, list(queues))
        workers_map = plugin.get_workers()
        if not workers_map:
            requested = ", ".join(queues) if queues else "<none>"
            available = ", ".join(available_queues) if available_queues else "<none>"
            msg = f"No configured queues matched selection ({requested}). Available queues: {available}."
            raise ImproperConfigurationError(msg)

        show_saq_info(app, workers, plugin)
        managed_workers = list(workers_map.values())
        managed_queue_names = list(workers_map.keys())
        processes: list[multiprocessing.Process] = []
        shutdown_timeout = get_max_shutdown_timeout(managed_workers)

        requires_child_processes = workers > 1 or len(managed_queue_names) > 1
        requires_safe_args = requires_child_processes and requires_multiprocessing_safe_args()
        child_config = prepare_config_for_spawn(plugin.config) if requires_safe_args else plugin.config
        child_logging_config = (
            prepare_logging_config_for_spawn(app.logging_config) if requires_safe_args else app.logging_config
        )

        try:
            processes.extend(_spawn_child_workers(managed_queue_names, workers, child_config, child_logging_config))
            run_saq_worker(worker=managed_workers[0], logging_config=app.logging_config)
        finally:
            if processes:
                _terminate_worker_processes(processes, timeout=shutdown_timeout)

    @background_worker_group.command(name="status", help="Check the status of currently configured workers and queues.")
    @option("-v", "--verbose", help="Enable verbose logging.", is_flag=True, default=None, type=bool, required=False)
    @option("-d", "--debug", help="Enable debugging.", is_flag=True, default=None, type=bool, required=False)
    def worker_status(  # pyright: ignore[reportUnusedFunction]
        app: "Litestar", verbose: bool | None, debug: bool | None
    ) -> None:
        """Check the status of currently configured workers and queues."""
        console.rule("[yellow]Checking SAQ worker status[/]", align="left")
        if app.logging_config is not None:
            app.logging_config.configure()
        if debug is not None or verbose is not None:
            app.debug = True
        plugin = get_saq_plugin(app)
        show_saq_info(app, plugin.config.worker_processes, plugin)

    return background_worker_group


def limited_start_up(plugin: "SAQPlugin", queues: list[str]) -> None:
    """Reset cached workers and keep only the queues named in ``queues``."""
    plugin.remove_workers()
    plugin.config.filter_delete_queues(queues)


def get_saq_plugin(app: "Litestar") -> "SAQPlugin":
    """Return the registered ``SAQPlugin`` instance from ``app``.

    Raises:
        ImproperConfigurationError: If ``SAQPlugin`` is not registered on ``app``.
    """
    from litestar_saq.plugin import SAQPlugin

    with contextlib.suppress(KeyError):
        return app.plugins.get(SAQPlugin)
    msg = "Failed to initialize SAQ. The required plugin (SAQPlugin) is missing."
    raise ImproperConfigurationError(msg)


def show_saq_info(app: "Litestar", workers: int, plugin: "SAQPlugin") -> None:  # pragma: no cover
    """Display SAQ version, debug mode, process count, and configured queue count."""
    from litestar.cli._utils import _format_is_enabled, console  # pyright: ignore[reportPrivateUsage]
    from rich.table import Table
    from saq import __version__ as saq_version

    table = Table(show_header=False)
    table.add_column("title", style="cyan")
    table.add_column("value", style="bright_blue")
    table.add_row("SAQ version", saq_version)
    table.add_row("Debug mode", _format_is_enabled(app.debug))
    table.add_row("Number of Processes", str(workers))
    table.add_row("Queues", str(len(plugin.config.queue_configs)))
    console.print(table)


def run_saq_worker(worker: "Worker", logging_config: Any | None) -> None:
    """Configure logging and execute a separate-process SAQ worker loop."""
    from litestar.logging.config import StructLoggingConfig

    loop = _get_event_loop()

    if logging_config is not None:
        logging_config.configure()

    if worker.separate_process:
        worker.configure_structlog_context()
        if isinstance(logging_config, StructLoggingConfig) and logging_config.standard_lib_logging_config is not None:
            logging_config.standard_lib_logging_config.configure()
        if isinstance(logging_config, _SpawnLoggingConfig):
            logging_config.configure_standard_lib_logging()

    try:
        if worker.separate_process:
            loop.run_until_complete(_run_worker_with_shutdown(worker))
    except KeyboardInterrupt:
        loop.run_until_complete(loop.create_task(worker.stop()))


def requires_multiprocessing_safe_args() -> bool:
    """Return ``True`` when the active multiprocessing start method pickles child args."""
    return multiprocessing.get_start_method() != "fork"


def prepare_logging_config_for_spawn(logging_config: "BaseLoggingConfig | None") -> Any | None:
    """Return a pickle-safe logging config snapshot for spawned child worker processes.

    Raises:
        ImproperConfigurationError: If the logging config cannot be pickled.
    """
    from litestar.logging.config import LoggingConfig, StructLoggingConfig

    if logging_config is None:
        return None

    if isinstance(logging_config, LoggingConfig):
        logging_module, log_dictconfig = _logging_config_to_dict(logging_config)
        prepared: Any = _SpawnLoggingConfig(logging_config=log_dictconfig, logging_module=logging_module)
    elif isinstance(logging_config, StructLoggingConfig):
        structlog_config = _structlog_config_to_dict(logging_config)
        standard_lib_logging_config = None
        standard_lib_logging_module = "logging"
        if logging_config.standard_lib_logging_config is not None:
            standard_lib_logging_module, standard_lib_logging_config = _logging_config_to_dict(
                logging_config.standard_lib_logging_config
            )
        prepared = _SpawnLoggingConfig(
            structlog_config=structlog_config,
            standard_lib_logging_config=standard_lib_logging_config,
            standard_lib_logging_module=standard_lib_logging_module,
        )
    else:
        prepared = logging_config

    try:
        ForkingPickler.dumps(prepared)
    except Exception as exc:
        msg = (
            f"{type(logging_config).__name__} cannot be pickled for multi-process SAQ workers. "
            "Use Litestar LoggingConfig or StructLoggingConfig with pickle-safe custom callables, "
            "or disable child worker processes."
        )
        raise ImproperConfigurationError(msg) from exc
    return prepared


def prepare_config_for_spawn(config: "SAQConfig") -> "SAQConfig":
    """Return a deep-copied ``SAQConfig`` safe to pickle into a child process.

    Clears live ``broker_instance`` objects and cached backend state in the copy
    so spawned children rebuild fresh clients lazily from ``dsn``.

    Raises:
        ImproperConfigurationError: If any queue has ``broker_instance`` without ``dsn``.
    """
    for qc in config.queue_configs:
        if qc.broker_instance is not None and not qc.dsn:
            msg = (
                f"QueueConfig(name={qc.name!r}) was constructed with "
                "`broker_instance` and no `dsn`. Multi-process worker spawning "
                "requires a `dsn` so the broker can be rebuilt inside the "
                "child process. Provide a `dsn` or run with "
                "`separate_process=False`."
            )
            raise ImproperConfigurationError(msg)

    queue_states = [
        (qc, qc.broker_instance, getattr(qc, "_broker_type", None), getattr(qc, "_queue_class", None))
        for qc in config.queue_configs
    ]
    queue_instances = config.queue_instances
    try:
        config.queue_instances = None
        for qc, _broker_instance, _broker_type, _queue_class in queue_states:
            qc.broker_instance = None
            setattr(qc, "_broker_type", None)
            setattr(qc, "_queue_class", None)
        return copy.deepcopy(config)
    finally:
        config.queue_instances = queue_instances
        for qc, broker_instance, broker_type, queue_class in queue_states:
            qc.broker_instance = broker_instance
            setattr(qc, "_broker_type", broker_type)
            setattr(qc, "_queue_class", queue_class)


def run_worker_in_child(queue_name: str, config: "SAQConfig", logging_config: Any | None) -> None:
    """Top-level multiprocessing target that rebuilds and runs a worker inside a child process."""
    from litestar_saq.plugin import SAQPlugin

    plugin = SAQPlugin(config=config)
    worker = plugin.get_workers()[queue_name]
    run_saq_worker(worker, logging_config)


@dataclass(slots=True)
class _SpawnLoggingConfig:
    """Pickle-safe logging config snapshot for worker child processes."""

    logging_config: dict[str, Any] | None = None
    logging_module: str = "logging"
    structlog_config: dict[str, Any] | None = None
    standard_lib_logging_config: dict[str, Any] | None = None
    standard_lib_logging_module: str = "logging"

    def configure(self) -> Callable[[str], Any]:
        logger_factory: Callable[[str], Any] | None = None
        if self.structlog_config is not None:
            try:
                import structlog
            except ImportError as exc:
                from litestar.exceptions import MissingDependencyException

                msg = "structlog"
                raise MissingDependencyException(msg) from exc
            logger_factory = structlog.get_logger
            structlog.configure(**self.structlog_config)
        if self.logging_config is not None:
            logger_factory = _configure_logging_dict(self.logging_module, self.logging_config)
        if logger_factory is None:
            logger_factory = logging.getLogger
        return logger_factory

    def configure_standard_lib_logging(self) -> Callable[[str], Any]:
        if self.standard_lib_logging_config is not None:
            return _configure_logging_dict(self.standard_lib_logging_module, self.standard_lib_logging_config)
        return logging.getLogger


def _configure_logging_dict(logging_module: str, logging_config: dict[str, Any]) -> Callable[[str], Any]:
    if logging_module == "picologging":
        try:
            pico_logging = importlib.import_module("picologging")
            pico_config = importlib.import_module("picologging.config")
        except ImportError as exc:
            from litestar.exceptions import MissingDependencyException

            msg = "picologging"
            raise MissingDependencyException(msg) from exc
        get_logger = cast("Callable[[str], Any]", pico_logging.getLogger)
        dict_config = pico_config.dictConfig
    else:
        get_logger = logging.getLogger
        dict_config = logging.config.dictConfig

    dict_config(copy.deepcopy(logging_config))
    return get_logger


def _is_queue_handler(handler: dict[str, Any]) -> bool:
    handler_class = handler.get("class") or handler.get("()")
    if isinstance(handler_class, str) and any(cls in handler_class for cls in _QUEUE_HANDLER_CLASSES):
        return True
    if isinstance(handler_class, type):
        handler_path = f"{handler_class.__module__}.{handler_class.__qualname__}"
        if any(cls in handler_path for cls in _QUEUE_HANDLER_CLASSES):
            return True
    return "listener" in handler


def _neutralize_queue_handlers_for_spawn(logging_config: dict[str, Any]) -> None:
    handlers = logging_config.get("handlers")
    if not isinstance(handlers, dict):
        return
    typed_handlers = cast("dict[str, Any]", handlers)
    for name, handler in list(typed_handlers.items()):
        if not isinstance(handler, dict):
            continue
        handler_config = cast("dict[str, Any]", handler)
        if not _is_queue_handler(handler_config):
            continue
        replacement: dict[str, Any] = {"class": "logging.StreamHandler"}
        if "formatter" in handler_config:
            replacement["formatter"] = handler_config["formatter"]
        if "level" in handler_config:
            replacement["level"] = handler_config["level"]
        typed_handlers[name] = replacement


def terminate_worker_processes(
    processes: list[multiprocessing.Process], timeout: float = DEFAULT_SHUTDOWN_TIMEOUT, join_timeout: float = 1.0
) -> None:
    """Send ``SIGTERM`` to ``processes``, wait monotonically up to ``timeout``, then ``SIGKILL`` survivors."""
    from litestar.cli._utils import console

    for proc in processes:
        if proc.is_alive():
            proc.terminate()

    termination_start = time.monotonic()
    while time.monotonic() - termination_start < timeout:
        if not any(proc.is_alive() for proc in processes):
            break
        time.sleep(0.1)

    for proc in processes:
        if proc.is_alive():
            try:
                proc.kill()
                proc.join(timeout=join_timeout)
            except Exception:  # noqa: BLE001
                console.print(f"[red]Error killing worker process: {proc.name}[/]")


_terminate_worker_processes = terminate_worker_processes


def _spawn_child_workers(
    queue_names: list[str], workers: int, child_config: "SAQConfig", child_logging_config: Any | None
) -> list[multiprocessing.Process]:
    spawned: list[multiprocessing.Process] = []
    targets = queue_names * (workers - 1) + queue_names[1:]
    for queue_name in targets:
        proc = multiprocessing.Process(
            target=run_worker_in_child, args=(queue_name, child_config, child_logging_config)
        )
        proc.start()
        spawned.append(proc)
    return spawned


def _get_event_loop() -> asyncio.AbstractEventLoop:
    try:
        return asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop


def _register_shutdown_handlers(loop: asyncio.AbstractEventLoop, shutdown_event: asyncio.Event) -> Callable[[], None]:
    signal_handlers_registered = False
    fallback_handlers_registered = False
    original_sigterm: Any = None
    original_sigint: Any = None

    try:
        loop.add_signal_handler(signal.SIGTERM, shutdown_event.set)
        loop.add_signal_handler(signal.SIGINT, shutdown_event.set)
        signal_handlers_registered = True
    except (NotImplementedError, RuntimeError):
        original_sigterm = signal.getsignal(signal.SIGTERM)
        original_sigint = signal.getsignal(signal.SIGINT)

        def fallback_handler(_signum: int, _frame: Any) -> None:
            loop.call_soon_threadsafe(shutdown_event.set)

        try:
            signal.signal(signal.SIGTERM, fallback_handler)
            signal.signal(signal.SIGINT, fallback_handler)
            fallback_handlers_registered = True
        except ValueError:
            fallback_handlers_registered = False

    def cleanup() -> None:
        if signal_handlers_registered:
            loop.remove_signal_handler(signal.SIGTERM)
            loop.remove_signal_handler(signal.SIGINT)
            return
        if not fallback_handlers_registered:
            return
        if original_sigterm is not None:
            with contextlib.suppress(ValueError):
                signal.signal(signal.SIGTERM, original_sigterm)
        if original_sigint is not None:
            with contextlib.suppress(ValueError):
                signal.signal(signal.SIGINT, original_sigint)

    return cleanup


async def _run_worker_with_shutdown(worker: "Worker") -> None:
    loop = asyncio.get_running_loop()
    shutdown_event = asyncio.Event()
    cleanup_handlers = _register_shutdown_handlers(loop, shutdown_event)
    started_heartbeat = False

    try:
        await worker.queue.connect()
        if hasattr(worker, "start_heartbeat_manager"):
            worker.start_heartbeat_manager(loop=loop)
            started_heartbeat = True
        worker_task = asyncio.create_task(worker.start())
        shutdown_task = asyncio.create_task(shutdown_event.wait())

        done, pending = await asyncio.wait([worker_task, shutdown_task], return_when=asyncio.FIRST_COMPLETED)

        if worker_task in done:
            worker_task.result()

        if shutdown_event.is_set():
            await worker.stop()
            if not worker_task.done():
                worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await worker_task
            pending.discard(worker_task)

        for task in pending:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    finally:
        if started_heartbeat:
            if hasattr(worker, "astop_heartbeat_manager"):
                await worker.astop_heartbeat_manager()
            elif hasattr(worker, "stop_heartbeat_manager"):
                worker.stop_heartbeat_manager()
        await worker.queue.disconnect()
        cleanup_handlers()


def _logging_config_to_dict(logging_config: Any) -> tuple[str, dict[str, Any]]:
    excluded_fields = {
        "logging_module",
        "configure_root_logger",
        "exception_logging_handler",
        "log_exceptions",
        "propagate",
        "traceback_line_limit",
        "disable_stack_trace",
    }
    if not logging_config.configure_root_logger:
        excluded_fields.add("root")
    if logging_config.logging_module == "picologging":
        excluded_fields.add("incremental")

    log_dictconfig = {
        item.name: copy.deepcopy(getattr(logging_config, item.name))
        for item in fields(logging_config)
        if getattr(logging_config, item.name) is not None and item.name not in excluded_fields
    }
    _neutralize_queue_handlers_for_spawn(log_dictconfig)
    return cast("str", logging_config.logging_module), log_dictconfig


def _structlog_config_to_dict(logging_config: Any) -> dict[str, Any]:
    excluded_fields = {
        "standard_lib_logging_config",
        "log_exceptions",
        "traceback_line_limit",
        "exception_logging_handler",
        "pretty_print_tty",
        "disable_stack_trace",
    }
    return {
        item.name: copy.deepcopy(getattr(logging_config, item.name))
        for item in fields(logging_config)
        if getattr(logging_config, item.name) is not None and item.name not in excluded_fields
    }
