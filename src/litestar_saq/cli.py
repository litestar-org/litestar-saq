"""CLI commands and multiprocessing spawn helpers for SAQ workers."""

import asyncio
import contextlib
import copy
import logging
import logging.config
import multiprocessing
import signal
import time
from collections.abc import Callable
from multiprocessing.reduction import ForkingPickler
from typing import TYPE_CHECKING, Any, cast

from litestar_saq._compat import (
    configure_v2_logging,
    enable_app_debug,
    get_console,
    import_litestar_group,
    is_plain_console,
    is_v2_logging_config,
    is_v2_spawn_logging_config,
    prepare_v2_logging_config,
    resolve_worker_logging_config,
)
from litestar_saq.exceptions import ImproperConfigurationError, MissingDependencyError

if TYPE_CHECKING:
    from collections.abc import Collection

    from click import Group
    from litestar import Litestar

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

logger = logging.getLogger(__name__)

DEFAULT_SHUTDOWN_TIMEOUT = 5.0
SHUTDOWN_BUFFER = 2.0

_STDLIB_QUEUE_HANDLER_CLASSES = ("logging.handlers.QueueHandler", "logging.handlers.QueueListener")
_WORKER_LOGGER_NAMES = ("saq", "litestar_saq")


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
    try:
        from click import IntRange, group, option
    except ImportError as exc:
        raise MissingDependencyError(package="click", extra="cli") from exc

    litestar_group = import_litestar_group()
    console = get_console()

    @group(cls=litestar_group, name="workers", no_args_is_help=True)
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
        _execute_run_worker(app, workers=workers, queues=queues, verbose=verbose, debug=debug)

    @background_worker_group.command(name="status", help="Check the status of currently configured workers and queues.")
    @option("-v", "--verbose", help="Enable verbose logging.", is_flag=True, default=None, type=bool, required=False)
    @option("-d", "--debug", help="Enable debugging.", is_flag=True, default=None, type=bool, required=False)
    def worker_status(  # pyright: ignore[reportUnusedFunction]
        app: "Litestar", verbose: bool | None, debug: bool | None
    ) -> None:
        """Check the status of currently configured workers and queues."""
        console.rule("[yellow]Checking SAQ worker status[/]", align="left")
        plugin = get_saq_plugin(app)
        _apply_logging_config(resolve_worker_logging_config(app, plugin.config))
        if debug or verbose:
            enable_app_debug(app)
            _enable_worker_debug_logging()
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
    from saq import __version__ as saq_version

    console = get_console()
    rows = (
        ("SAQ version", saq_version),
        ("Debug mode", _format_is_enabled(app.debug)),
        ("Number of Processes", str(workers)),
        ("Queues", str(len(plugin.config.queue_configs))),
    )
    if is_plain_console(console):
        for title, value in rows:
            console.print(f"{title}: {value}")
        return

    try:
        from rich.table import Table
    except ImportError:
        for title, value in rows:
            console.print(f"{title}: {value}")
        return

    table = Table(show_header=False)
    table.add_column("title", style="cyan")
    table.add_column("value", style="bright_blue")
    for title, value in rows:
        table.add_row(title, value)
    console.print(table)


def run_saq_worker(worker: "Worker", logging_config: Any | None, *, debug: bool = False) -> None:
    """Configure logging and execute a separate-process SAQ worker loop."""
    _apply_logging_config(logging_config)
    if debug:
        _enable_worker_debug_logging()

    if not worker.separate_process:
        return

    worker.configure_structlog_context()
    if is_v2_logging_config(logging_config) or is_v2_spawn_logging_config(logging_config):
        configure_v2_logging(logging_config)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(_run_worker_with_shutdown(worker))
    except KeyboardInterrupt:
        loop.run_until_complete(worker.stop())
    finally:
        loop.close()
        asyncio.set_event_loop(None)


def requires_multiprocessing_safe_args() -> bool:
    """Return ``True`` when the active multiprocessing start method pickles child args."""
    return multiprocessing.get_start_method() != "fork"


def prepare_logging_config_for_spawn(logging_config: Any | None) -> Any | None:
    """Return a pickle-safe logging config snapshot for spawned child worker processes.

    Supports ``dict`` configurations for ``logging.config.dictConfig``, picklable
    zero-argument callables, objects exposing ``configure()``, and Litestar 2
    logging configurations.

    Raises:
        ImproperConfigurationError: If the logging config cannot be pickled.
    """
    if logging_config is None:
        return None

    if is_v2_logging_config(logging_config):
        prepared: Any = prepare_v2_logging_config(logging_config)
    elif isinstance(logging_config, dict):
        copied: dict[str, Any] = copy.deepcopy(cast("dict[str, Any]", logging_config))
        _neutralize_stdlib_queue_handlers(copied)
        prepared = copied
    else:
        prepared = logging_config

    try:
        ForkingPickler.dumps(prepared)
    except Exception as exc:
        config_type_name = type(cast("object", logging_config)).__name__
        msg = (
            f"{config_type_name} cannot be pickled for multi-process SAQ workers. "
            "Use a stdlib dictConfig mapping, a picklable callable, or a Litestar 2 logging config "
            "with pickle-safe callables, or disable child worker processes."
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


def run_worker_in_child(queue_name: str, config: "SAQConfig", logging_config: Any | None, debug: bool = False) -> None:
    """Top-level multiprocessing target that rebuilds and runs a worker inside a child process."""
    from litestar_saq.plugin import SAQPlugin

    plugin = SAQPlugin(config=config)
    worker = plugin.get_workers()[queue_name]
    run_saq_worker(worker, logging_config, debug=debug)


def terminate_worker_processes(
    processes: list[multiprocessing.Process], timeout: float = DEFAULT_SHUTDOWN_TIMEOUT, join_timeout: float = 1.0
) -> None:
    """Send ``SIGTERM`` to ``processes``, wait monotonically up to ``timeout``, then ``SIGKILL`` survivors."""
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
            except Exception:
                logger.exception("Error killing worker process: %s", proc.name)


def _execute_run_worker(
    app: "Litestar", *, workers: int, queues: tuple[str, ...] | None, verbose: bool | None, debug: bool | None
) -> None:
    plugin = get_saq_plugin(app)
    logging_config = resolve_worker_logging_config(app, plugin.config)
    _apply_logging_config(logging_config)
    debug_enabled = bool(debug or verbose)
    if debug_enabled:
        enable_app_debug(app)
        _enable_worker_debug_logging()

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
    child_logging_config = prepare_logging_config_for_spawn(logging_config) if requires_safe_args else logging_config

    try:
        processes.extend(
            _spawn_child_workers(managed_queue_names, workers, child_config, child_logging_config, debug=debug_enabled)
        )
        run_saq_worker(worker=managed_workers[0], logging_config=logging_config, debug=debug_enabled)
    finally:
        if processes:
            terminate_worker_processes(processes, timeout=shutdown_timeout)


def _format_is_enabled(value: Any) -> str:
    return "[green]Enabled[/]" if value else "[red]Disabled[/]"


def _apply_logging_config(logging_config: Any | None) -> None:
    if logging_config is None:
        return
    if isinstance(logging_config, dict):
        logging.config.dictConfig(copy.deepcopy(cast("dict[str, Any]", logging_config)))
    elif callable(logging_config):
        logging_config()
    elif hasattr(logging_config, "configure"):
        logging_config.configure()


def _enable_worker_debug_logging() -> None:
    for name in _WORKER_LOGGER_NAMES:
        worker_logger = logging.getLogger(name)
        worker_logger.setLevel(logging.DEBUG)
        if not worker_logger.hasHandlers():
            worker_logger.addHandler(logging.StreamHandler())


def _is_stdlib_queue_handler(handler: dict[str, Any]) -> bool:
    handler_class = handler.get("class") or handler.get("()")
    if isinstance(handler_class, str) and any(cls in handler_class for cls in _STDLIB_QUEUE_HANDLER_CLASSES):
        return True
    if isinstance(handler_class, type):
        handler_path = f"{handler_class.__module__}.{handler_class.__qualname__}"
        if any(cls in handler_path for cls in _STDLIB_QUEUE_HANDLER_CLASSES):
            return True
    return "listener" in handler


def _neutralize_stdlib_queue_handlers(logging_config: dict[str, Any]) -> None:
    handlers = logging_config.get("handlers")
    if not isinstance(handlers, dict):
        return
    typed_handlers = cast("dict[str, Any]", handlers)
    for name, handler in list(typed_handlers.items()):
        if not isinstance(handler, dict):
            continue
        handler_config = cast("dict[str, Any]", handler)
        if not _is_stdlib_queue_handler(handler_config):
            continue
        replacement: dict[str, Any] = {"class": "logging.StreamHandler"}
        if "formatter" in handler_config:
            replacement["formatter"] = handler_config["formatter"]
        if "level" in handler_config:
            replacement["level"] = handler_config["level"]
        typed_handlers[name] = replacement


def _spawn_child_workers(
    queue_names: list[str],
    workers: int,
    child_config: "SAQConfig",
    child_logging_config: Any | None,
    *,
    debug: bool = False,
) -> list[multiprocessing.Process]:
    spawned: list[multiprocessing.Process] = []
    targets = queue_names * (workers - 1) + queue_names[1:]
    for queue_name in targets:
        proc = multiprocessing.Process(
            target=run_worker_in_child, args=(queue_name, child_config, child_logging_config, debug)
        )
        proc.start()
        spawned.append(proc)
    return spawned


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
