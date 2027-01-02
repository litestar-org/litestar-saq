"""Configuration objects and broker option types for ``litestar-saq``."""

import logging
import warnings
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Iterable, MutableMapping
from dataclasses import dataclass, field
from datetime import UTC, tzinfo
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypeAlias, TypedDict, cast

from litestar.datastructures import State
from litestar.di import NamedDependency
from litestar.exceptions import ImproperlyConfiguredException
from litestar.serialization import decode_json, encode_json
from litestar.utils.module_loader import import_string, module_to_os_path
from saq.queue.base import Queue
from saq.types import Context, DumpType, Function, LoadType, PartialTimersDict, QueueInfo, ReceivesContext, WorkerInfo

from litestar_saq._compat import TYPE_DEPENDENCY
from litestar_saq.base import CronJob, Job, JsonDict, Worker
from litestar_saq.exceptions import MissingDependencyError
from litestar_saq.typing import OPENTELEMETRY_INSTALLED

if TYPE_CHECKING:
    from litestar import Litestar
    from litestar.types.callable_types import Guard  # pyright: ignore[reportUnknownVariableType]

__all__ = (
    "HookInput",
    "HttpQueueOptions",
    "PostgresQueueOptions",
    "QueueConfig",
    "RedisQueueOptions",
    "SAQConfig",
    "TaskInput",
    "TaskQueues",
    "serializer",
)

logger = logging.getLogger(__name__)

HookInput: TypeAlias = ReceivesContext[Context] | str | Collection[ReceivesContext[Context] | str] | None
TaskInput: TypeAlias = Function[Context] | tuple[str, Function[Context] | str] | str


def serializer(value: Any) -> str:
    """Serialize JSON field values using Litestar's encoder."""
    return encode_json(value).decode("utf-8")


class RedisQueueOptions(TypedDict, total=False):
    """Options for SAQ's Redis queue backend."""

    max_concurrent_ops: NotRequired[int]
    """Maximum concurrent Redis operations (SAQ default: ``20``)."""
    swept_error_message: NotRequired[str]
    """Error message assigned when sweeping stuck jobs."""


class PostgresQueueOptions(TypedDict, total=False):
    """Options for SAQ's PostgreSQL queue backend."""

    versions_table: NotRequired[str]
    """Schema migration tracking table name (SAQ default: ``saq_versions``)."""
    jobs_table: NotRequired[str]
    """Table storing enqueued and completed jobs (SAQ default: ``saq_jobs``)."""
    stats_table: NotRequired[str]
    """Table storing worker heartbeats and metadata (SAQ default: ``saq_stats``)."""
    min_size: NotRequired[int]
    """Minimum number of connections maintained by the queue pool."""
    max_size: NotRequired[int]
    """Maximum number of connections maintained by the queue pool."""
    saq_lock_keyspace: NotRequired[int]
    """Advisory lock namespace separating independent SAQ deployments."""
    priorities: NotRequired[tuple[int, int]]
    """Inclusive ``(min_priority, max_priority)`` bounds accepted by the queue."""
    swept_error_message: NotRequired[str]
    """Error message assigned when sweeping stuck jobs."""
    manage_pool_lifecycle: NotRequired[bool]
    """Open and close the ``AsyncConnectionPool`` with queue connect/disconnect."""


class HttpQueueOptions(TypedDict, total=False):
    """Options for SAQ's HTTP queue backend."""

    session_callback: NotRequired[Callable[[], Awaitable[Any]]]
    """Async factory returning a configured ``aiohttp.ClientSession``."""
    swept_error_message: NotRequired[str]
    """Error message assigned when sweeping stuck jobs."""
    max_retries: NotRequired[int]
    """Maximum retry attempts for failed HTTP queue requests."""
    retry_delay: NotRequired[float]
    """Initial delay in seconds before retrying a failed HTTP request."""
    retry_backoff: NotRequired[float]
    """Exponential backoff multiplier applied between HTTP retries."""
    retry_jitter: NotRequired[bool]
    """Add random jitter to HTTP retry delays when ``True``."""


@dataclass(slots=True)
class TaskQueues:
    """Registry of configured SAQ queues injected into Litestar handlers."""

    queues: MutableMapping[str, Queue] = field(default_factory=dict)  # pyright: ignore[reportUnknownVariableType]

    def get(self, name: str) -> Queue:
        """Return the queue registered under ``name``.

        Raises:
            ImproperlyConfiguredException: If no queue with ``name`` exists.
        """
        queue = self.queues.get(name)
        if queue is not None:
            return queue
        msg = f"Could not find the specified queue {name!r}. Please check your configuration."
        raise ImproperlyConfiguredException(msg)


def _get_static_files() -> Path:
    return Path(module_to_os_path("saq") / "web" / "static")


@dataclass(slots=True)
class SAQConfig:
    """Top-level SAQ plugin configuration."""

    queue_configs: Collection["QueueConfig"] = field(default_factory=list)  # pyright: ignore[reportUnknownVariableType]
    """Configuration objects for each queue."""
    queue_instances: MutableMapping[str, Queue] | None = None
    """Pre-created queue instances; auto-created lazily when ``None``."""
    queues_dependency_key: str = field(default="task_queues")
    """Dependency key used to register ``TaskQueues`` in Litestar."""
    worker_processes: int = 1
    """Number of worker processes spawned per queue under server lifespan."""
    json_deserializer: LoadType = decode_json
    """Callable converting a JSON payload into a Python object."""
    json_serializer: DumpType = serializer
    """Callable serializing a Python object to a JSON string."""
    static_files: Path = field(default_factory=_get_static_files)
    """Filesystem path to SAQ's bundled web UI static assets."""
    web_enabled: bool = False
    """Mount the SAQ web UI and JSON API when ``True``."""
    web_path: str = "/saq"
    """Base URL path for the SAQ web UI."""
    web_guards: "list[Guard] | None" = field(default=None)
    """Optional Litestar guards applied to SAQ web UI endpoints."""
    web_include_in_schema: bool = False
    """Include SAQ JSON API endpoints in the generated OpenAPI schema."""
    use_server_lifespan: bool = False
    """Start and stop worker processes during Litestar server lifespan."""
    enable_otel: bool | None = None
    """OpenTelemetry mode: ``None`` auto-detects, ``True`` forces on, ``False`` disables."""
    otel_tracer_name: str = "litestar_saq"
    """Tracer name passed to ``opentelemetry.trace.get_tracer``."""
    logging_config: dict[str, Any] | Callable[[], Any] | Any | None = None
    """Optional logging configuration applied in SAQ worker processes.

    Accepts a standard-library ``logging.config.dictConfig`` dictionary, a
    picklable zero-argument callable, or an object exposing ``configure()``.
    When ``None``, falls back to ``app.logging_config`` on Litestar 2.
    """
    queues_state_key: str = field(default="task_queues")
    """Key under ``app.state`` where ``SAQPlugin`` stores the active ``TaskQueues`` registry."""

    _user_provided_instances: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._user_provided_instances = self.queue_instances is not None

    @property
    def signature_namespace(self) -> dict[str, Any]:
        """Return forward-reference symbols registered with Litestar's signature namespace."""
        namespace: dict[str, Any] = {
            "Queue": Queue,
            "Worker": Worker,
            "QueueInfo": QueueInfo,
            "WorkerInfo": WorkerInfo,
            "Job": Job,
            "TaskQueues": TaskQueues,
            "NamedDependency": NamedDependency,
        }
        if TYPE_DEPENDENCY is not None:
            namespace["TypeDependency"] = TYPE_DEPENDENCY
        return namespace

    def owned_queue_names(self) -> set[str]:
        """Return queue names whose broker lifecycle is owned by ``litestar-saq``."""
        if self._user_provided_instances:
            return set()
        return {qc.name for qc in self.queue_configs if qc.owns_broker}

    def reset_owned_queues(self) -> None:
        """Clear cached owned queue and broker instances after disconnect."""
        if self._user_provided_instances:
            return
        for queue_config in self.queue_configs:
            if queue_config.owns_broker:
                queue_config.broker_instance = None
        self.queue_instances = None

    def should_enable_otel(self, app: "Litestar | None" = None, *, plugins: Iterable[object] | None = None) -> bool:
        """Determine whether OpenTelemetry instrumentation should be enabled.

        Args:
            app: Optional Litestar application instance to inspect for ``OpenTelemetryPlugin``.
            plugins: Optional plugin iterable (such as ``AppConfig.plugins``) to inspect.

        Returns:
            ``True`` when OpenTelemetry instrumentation should be active.

        Raises:
            ImproperlyConfiguredException: If ``enable_otel=True`` without ``opentelemetry`` installed.
                Deprecated for removal in ``1.0.0``, when this will raise ``MissingDependencyError``.
        """
        if self.enable_otel is True:
            if not OPENTELEMETRY_INSTALLED:
                warnings.warn(
                    "Raising ImproperlyConfiguredException when enable_otel=True without opentelemetry "
                    "is deprecated and will raise MissingDependencyError in 1.0.0. "
                    "Catch (MissingDependencyError, ImproperlyConfiguredException) during the transition.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                msg = (
                    "enable_otel=True but opentelemetry is not installed. Install with: pip install litestar-saq[otel]"
                )
                raise ImproperlyConfiguredException(msg)
            return True
        if self.enable_otel is False or not OPENTELEMETRY_INSTALLED:
            return False
        if plugins is not None and self._plugins_contain_otel(plugins):
            return True
        if app is not None:
            return self._has_otel_plugin(app)
        return False

    async def provide_queues(self) -> AsyncGenerator[TaskQueues, None]:
        """Connect and yield the configured ``TaskQueues`` registry.

        Queues are shared across callers and stay connected when the generator
        exits. ``SAQPlugin`` disconnects owned queues at application shutdown.
        """
        queues = self.get_queues()
        for queue in queues.queues.values():
            await queue.connect()
        yield queues

    def filter_delete_queues(self, queues: list[str]) -> None:
        """Retain only queue configs and instances whose names are in ``queues``."""
        allowed = set(queues)
        self.queue_configs = [queue_config for queue_config in self.queue_configs if queue_config.name in allowed]
        if self.queue_instances is not None:
            for queue_name in list(self.queue_instances):
                if queue_name not in allowed:
                    del self.queue_instances[queue_name]

    def get_queues(self, state: State | None = None) -> TaskQueues:
        """Build (once) and return the configured ``TaskQueues``.

        When ``state`` contains a ``TaskQueues`` instance under
        ``queues_state_key``, return it directly.
        """
        if state is not None and self.queues_state_key in state:
            cached = state[self.queues_state_key]
            if isinstance(cached, TaskQueues):
                return cached
        if self.queue_instances is not None:
            return TaskQueues(queues=self.queue_instances)

        instances: dict[str, Queue] = {}
        for queue_config in self.queue_configs:
            instances[queue_config.name] = queue_config.build_queue(
                dump=self.json_serializer, load=self.json_deserializer
            )
        self.queue_instances = instances
        return TaskQueues(queues=self.queue_instances)

    @staticmethod
    def _plugins_contain_otel(plugins: Iterable[object]) -> bool:
        return any(
            cls.__name__ == "OpenTelemetryPlugin" and cls.__module__.startswith("litestar.plugins.opentelemetry")
            for plugin in plugins
            for cls in type(plugin).__mro__
        )

    @classmethod
    def _has_otel_plugin(cls, app: "Litestar") -> bool:
        return cls._plugins_contain_otel(app.plugins.init)


@dataclass(slots=True)
class QueueConfig:
    """Configuration for a single SAQ queue and its worker."""

    dsn: str | None = None
    """Connection DSN (``redis://``, ``rediss://``, ``redis+unix://``, ``postgresql://``, ``postgres://``, or ``http://``)."""
    broker_instance: Any | None = None
    """Pre-constructed backend client, connection pool, or ``HttpQueue`` instance."""
    id: str | None = None
    """Optional explicit worker identifier."""
    name: str = "default"
    """Queue name."""
    concurrency: int = 10
    """Maximum concurrent jobs processed per worker."""
    broker_options: RedisQueueOptions | PostgresQueueOptions | HttpQueueOptions | dict[str, Any] = field(  # pyright: ignore[reportUnknownVariableType]
        default_factory=dict
    )
    """Options passed to the SAQ queue class constructor."""
    broker_instance_options: dict[str, Any] = field(default_factory=dict)  # pyright: ignore[reportUnknownVariableType]
    """Options passed to the underlying broker client or connection pool constructor."""
    tasks: Collection[TaskInput] = field(default_factory=list)  # pyright: ignore[reportUnknownVariableType]
    """Allowed task callables, ``(alias, callable_or_path)`` tuples, or dotted import paths."""
    scheduled_tasks: Collection[CronJob] = field(default_factory=list)  # pyright: ignore[reportUnknownVariableType]
    """Scheduled cron jobs executed by this queue's worker."""
    cron_tz: tzinfo = UTC
    """Timezone applied to cron schedules."""
    startup: HookInput = None
    """Async startup hook callable, dotted path, or collection thereof."""
    shutdown: HookInput = None
    """Async shutdown hook callable, dotted path, or collection thereof."""
    before_process: HookInput = None
    """Async before-process hook callable, dotted path, or collection thereof."""
    after_process: HookInput = None
    """Async after-process hook callable, dotted path, or collection thereof."""
    timers: PartialTimersDict | None = None
    """Timer overrides in seconds: ``schedule``, ``worker_info``, ``sweep``, and ``abort``."""
    dequeue_timeout: float = 0
    """Seconds to wait when dequeuing jobs."""
    burst: bool = False
    """Stop the worker after draining available jobs when ``True``."""
    max_burst_jobs: int | None = None
    """Maximum jobs executed in burst mode."""
    metadata: JsonDict | None = None
    """Arbitrary metadata published in SAQ worker info."""
    multiprocessing_mode: Literal["multiprocessing", "threading"] = "multiprocessing"
    """Deprecated no-op retained for backwards compatibility until ``1.0.0``."""
    separate_process: bool = True
    """Run in a separate worker process when ``True``; attach to Litestar loop when ``False``."""
    shutdown_grace_period_s: int | None = None
    """Seconds to wait for in-flight jobs to finish before cancelling."""
    cancellation_hard_deadline_s: float | None = None
    """Hard deadline in seconds for task cancellation."""
    poll_interval: float | None = None
    """Polling interval in seconds for PostgreSQL queues (``0.0`` uses ``LISTEN/NOTIFY``)."""
    enable_heartbeat_manager: bool = True
    """Enable batched ``HeartbeatManager`` for ``@monitored_job`` tasks."""
    heartbeat_flush_interval: float = 30.0
    """Seconds between ``HeartbeatManager`` batch flushes."""

    _broker_type: Literal["redis", "postgres", "http"] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _queue_class: type[Queue] | None = field(default=None, init=False, repr=False, compare=False)
    _normalized: bool = field(default=False, init=False, repr=False, compare=False)
    _owns_broker: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._normalized:
            return
        if self.dsn and self.broker_instance:
            msg = "Cannot specify both `dsn` and `broker_instance`"
            raise ImproperlyConfiguredException(msg)
        if not self.dsn and not self.broker_instance:
            msg = "Must specify either `dsn` or `broker_instance`"
            raise ImproperlyConfiguredException(msg)
        if isinstance(self.tasks, (str, bytes)):
            msg = "`tasks` must be a collection of callables or dotted paths, not a bare string"
            raise ImproperlyConfiguredException(msg)
        if self.multiprocessing_mode != "multiprocessing":
            warnings.warn(
                "`QueueConfig.multiprocessing_mode` has no runtime effect and is deprecated for removal in 1.0.0.",
                DeprecationWarning,
                stacklevel=2,
            )

        self._owns_broker = self.dsn is not None and self.broker_instance is None
        self.tasks = [self._resolve_task(task) for task in self.tasks]
        self.startup = self._normalize_hook_list(self.startup)
        self.shutdown = self._normalize_hook_list(self.shutdown)
        self.before_process = self._normalize_hook_list(self.before_process)
        self.after_process = self._normalize_hook_list(self.after_process)
        self._normalized = True

    @property
    def owns_broker(self) -> bool:
        """Return ``True`` when the broker client or pool is constructed from ``dsn``."""
        return self._owns_broker

    @property
    def broker_type(self) -> Literal["redis", "postgres", "http"]:
        """Return the detected broker backend type."""
        if self._broker_type is None and self.broker_instance is not None:
            self._broker_type = self._detect_broker_type(self.broker_instance)
        if self._broker_type is None:
            self.get_broker()
        if self._broker_type is None:
            msg = "Invalid broker type"
            raise ImproperlyConfiguredException(msg)
        return self._broker_type

    @property
    def queue_class(self) -> type[Queue]:
        """Return the SAQ ``Queue`` subclass for this configuration."""
        if self._queue_class is None and self.broker_instance is not None:
            detected = self._detect_broker_type(self.broker_instance)
            if detected is not None:
                self._broker_type = detected
                self._queue_class = self._import_queue_class(detected)
        if self._queue_class is None:
            self.get_broker()
        if self._queue_class is None:
            msg = "Invalid queue class"
            raise ImproperlyConfiguredException(msg)
        return self._queue_class

    @property
    def _broker_options(self) -> dict[str, Any]:
        options: dict[str, Any] = dict(self.broker_options)
        if self.broker_type == "postgres":
            if self.dsn is not None and "manage_pool_lifecycle" not in options:
                options["manage_pool_lifecycle"] = True
            if "max_size" not in options and "max_size" in self.broker_instance_options:
                options["max_size"] = self.broker_instance_options["max_size"]
            if "min_size" not in options and "min_size" in self.broker_instance_options:
                options["min_size"] = self.broker_instance_options["min_size"]
                if "max_size" not in options:
                    options["max_size"] = options["min_size"]
        return options

    def get_broker(self) -> Any:
        """Return or construct the underlying broker connection or ``HttpQueue``."""
        if self.broker_instance is not None:
            self._ensure_postgres_pool_defaults()
            return self.broker_instance

        if self.dsn and self.dsn.startswith("redis"):
            try:
                from redis.asyncio import from_url as redis_from_url  # pyright: ignore[reportUnknownVariableType]
            except ImportError as exc:
                raise MissingDependencyError(package="redis", extra="redis") from exc
            try:
                from saq.queue.redis import RedisQueue
            except ImportError as exc:
                raise MissingDependencyError(package="redis", extra="redis") from exc

            self.broker_instance = redis_from_url(self.dsn, **self.broker_instance_options)
            self._broker_type = "redis"
            self._queue_class = RedisQueue
        elif self.dsn and self.dsn.startswith(("postgresql://", "postgres://")):
            try:
                from psycopg_pool import AsyncConnectionPool
            except ImportError as exc:
                raise MissingDependencyError(package="psycopg_pool", extra="psycopg") from exc
            try:
                from saq.queue.postgres import PostgresQueue
            except ImportError as exc:
                raise MissingDependencyError(package="psycopg", extra="psycopg") from exc

            self.broker_instance = AsyncConnectionPool(
                self.dsn, check=AsyncConnectionPool.check_connection, open=False, **self.broker_instance_options
            )
            self._ensure_postgres_pool_defaults()
            self._broker_type = "postgres"
            self._queue_class = PostgresQueue
        elif self.dsn and self.dsn.startswith(("http://", "https://")):
            try:
                from saq.queue.http import HttpQueue
            except ImportError as exc:
                raise MissingDependencyError(package="aiohttp", extra="http") from exc

            http_options: dict[str, Any] = {**self.broker_instance_options, **self.broker_options}
            if (
                "session_callback" not in http_options
                and "json_serialize" not in http_options
                and "json_serialize_bytes" not in http_options
            ):
                http_options["json_serialize"] = serializer
            self.broker_instance = HttpQueue(self.dsn, name=self.name, **http_options)
            self._broker_type = "http"
            self._queue_class = HttpQueue
        else:
            msg = "Invalid broker type"
            raise ImproperlyConfiguredException(msg)
        return self.broker_instance

    def build_queue(self, *, dump: DumpType, load: LoadType) -> Queue:
        """Construct the SAQ ``Queue`` instance without double-wrapping ``HttpQueue``."""
        broker = self.get_broker()
        if self.broker_type == "http":
            return cast("Queue", broker)
        queue_cls: Any = self.queue_class
        return cast("Queue", queue_cls(broker, name=self.name, dump=dump, load=load, **self._broker_options))

    def _ensure_postgres_pool_defaults(self) -> None:
        if self.broker_instance is None:
            return
        if not self._is_instance_of(self.broker_instance, "psycopg_pool", "AsyncConnectionPool"):
            return

        pool: Any = self.broker_instance
        kwargs: Any = getattr(pool, "kwargs", None)
        if kwargs is None:
            kwargs = {}
            pool.kwargs = kwargs
        if isinstance(kwargs, MutableMapping):
            typed_kwargs = cast("MutableMapping[str, Any]", kwargs)
            typed_kwargs.setdefault("autocommit", True)

    @classmethod
    def _detect_broker_type(cls, broker: object) -> Literal["redis", "postgres", "http"] | None:
        if cls._is_instance_of(broker, "psycopg_pool", "AsyncConnectionPool"):
            return "postgres"
        if cls._is_instance_of(broker, "redis.asyncio", "Redis") or cls._is_instance_of(broker, "redis", "Redis"):
            return "redis"
        if cls._is_instance_of(broker, "saq.queue.http", "HttpQueue"):
            return "http"
        return None

    @staticmethod
    def _import_queue_class(broker_type: Literal["redis", "postgres", "http"]) -> type[Queue]:
        if broker_type == "postgres":
            try:
                from saq.queue.postgres import PostgresQueue
            except ImportError as exc:
                raise MissingDependencyError(package="psycopg", extra="psycopg") from exc
            return PostgresQueue
        if broker_type == "redis":
            try:
                from saq.queue.redis import RedisQueue
            except ImportError as exc:
                raise MissingDependencyError(package="redis", extra="redis") from exc
            return RedisQueue
        try:
            from saq.queue.http import HttpQueue
        except ImportError as exc:
            raise MissingDependencyError(package="aiohttp", extra="http") from exc
        return HttpQueue

    @staticmethod
    def _is_instance_of(obj: object, module_path: str, class_name: str) -> bool:
        try:
            module = import_module(module_path)
            cls = getattr(module, class_name)
        except (ImportError, AttributeError):
            logger.debug("Optional broker class %s.%s unavailable", module_path, class_name, exc_info=True)
            return False
        return isinstance(obj, cls)

    @classmethod
    def _normalize_hook_list(cls, hooks: HookInput) -> list[ReceivesContext[Context]]:
        if hooks is None:
            return []
        items: list[ReceivesContext[Context] | str]
        items = [hooks] if isinstance(hooks, str) or callable(hooks) else list(hooks)
        return [cls._get_or_import_task(item) for item in items]

    @classmethod
    def _resolve_task(cls, task: TaskInput) -> Function[Context] | tuple[str, Function[Context]]:
        if isinstance(task, str):
            return cast("Function[Context]", import_string(task))
        if isinstance(task, tuple):
            alias, fn = task  # pyright: ignore[reportUnknownVariableType]
            resolved: Function[Context] = cast("Function[Context]", import_string(fn)) if isinstance(fn, str) else fn  # pyright: ignore[reportUnknownVariableType]
            return (alias, resolved)  # pyright: ignore[reportUnknownVariableType]
        return task

    @staticmethod
    def _get_or_import_task(task_or_import_string: "str | ReceivesContext[Context]") -> ReceivesContext[Context]:
        if isinstance(task_or_import_string, str):
            return cast("ReceivesContext[Context]", import_string(task_or_import_string))
        return task_or_import_string
