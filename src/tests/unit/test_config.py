"""Tests for queue and plugin configuration objects."""

import asyncio
import importlib
import logging
import sys
import types
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from litestar.datastructures import State
from litestar.di import NamedDependency
from litestar.exceptions import ImproperlyConfiguredException
from litestar.serialization import decode_json
from saq.queue.http import HttpQueue
from saq.queue.postgres import PostgresQueue

import litestar_saq.exceptions
from litestar_saq import HttpQueueOptions, PostgresQueueOptions, QueueConfig, SAQConfig, TaskQueues, startup_logger
from litestar_saq.config import serializer
from litestar_saq.exceptions import MissingDependencyError


async def sample_task(_ctx: dict[str, Any]) -> str:
    return "ok"


def test_postgres_pool_defaults_sets_autocommit(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyPool:
        def __init__(self) -> None:
            self.kwargs: dict[str, Any] | None = None

    dummy_module = types.SimpleNamespace(AsyncConnectionPool=DummyPool)

    def fake_import_module(path: str) -> types.ModuleType:
        if path == "psycopg_pool":
            return cast("types.ModuleType", dummy_module)
        return importlib.import_module(path)

    monkeypatch.setattr("litestar_saq.config.import_module", fake_import_module)

    config = QueueConfig(dsn="postgresql://user:pass@localhost/db")
    config.broker_instance = DummyPool()
    config._ensure_postgres_pool_defaults()

    pool = cast("DummyPool", config.broker_instance)
    assert pool.kwargs is not None
    assert pool.kwargs["autocommit"] is True


@pytest.mark.parametrize("dsn", ["postgresql://user:pass@localhost/db", "postgres://user:pass@localhost/db"])
def test_postgres_dsn_schemes_supported(dsn: str) -> None:
    config = QueueConfig(dsn=dsn, name="pg-queue")
    broker = config.get_broker()

    assert broker is not None
    assert config.broker_type == "postgres"


def test_broker_options_does_not_mutate_user_dict() -> None:
    user_options: dict[str, Any] = {"jobs_table": "custom_jobs"}
    config = QueueConfig(dsn="postgresql://user:pass@localhost/db", broker_options=user_options)

    resolved = config._broker_options

    assert resolved["manage_pool_lifecycle"] is True
    assert resolved["jobs_table"] == "custom_jobs"
    assert "manage_pool_lifecycle" not in user_options


def test_broker_options_leaves_user_pool_unmanaged_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyPool:
        kwargs: dict[str, Any] = {"autocommit": True}

    dummy_module = types.SimpleNamespace(AsyncConnectionPool=DummyPool)
    monkeypatch.setattr(
        "litestar_saq.config.import_module",
        lambda path: dummy_module if path == "psycopg_pool" else importlib.import_module(path),
    )

    config = QueueConfig(broker_instance=DummyPool())
    assert "manage_pool_lifecycle" not in config._broker_options


def test_broker_type_detection_with_async_redis(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyAsyncRedis:
        pass

    dummy_module = types.SimpleNamespace(Redis=DummyAsyncRedis)
    monkeypatch.setattr(
        "litestar_saq.config.import_module",
        lambda path: dummy_module if path == "redis.asyncio" else importlib.import_module(path),
    )

    config = QueueConfig(dsn="redis://localhost:6379/0")
    config.broker_instance = DummyAsyncRedis()

    assert config.broker_type == "redis"


def test_http_queue_built_without_double_wrapping() -> None:
    options: HttpQueueOptions = {"max_retries": 5, "retry_delay": 0.5, "retry_jitter": False}
    cfg = SAQConfig(
        queue_configs=[QueueConfig(dsn="http://localhost:8080/proxy", name="remote", broker_options=options)]
    )

    queue = cfg.get_queues().get("remote")

    assert isinstance(queue, HttpQueue)
    assert queue.url == "http://localhost:8080/proxy"
    assert queue.name == "remote"
    assert queue.max_retries == 5
    assert queue.retry_delay == 0.5
    assert queue.retry_jitter is False
    assert "dump" not in queue.session_kwargs
    assert "load" not in queue.session_kwargs


def test_http_queue_broker_instance_reused_directly() -> None:
    existing = HttpQueue("https://queue.example.com/proxy", name="remote")
    cfg = SAQConfig(queue_configs=[QueueConfig(broker_instance=existing, name="remote")])

    assert cfg.get_queues().get("remote") is existing


@pytest.mark.parametrize("hook_field", ["startup", "shutdown", "before_process", "after_process"])
def test_bare_string_lifecycle_hook_imports_function(hook_field: str) -> None:
    config = QueueConfig(dsn="redis://localhost:6379/0", **{hook_field: "litestar_saq.hooks.startup_logger"})

    assert getattr(config, hook_field) == [startup_logger]


def test_bare_string_tasks_rejected() -> None:
    with pytest.raises(ImproperlyConfiguredException, match="bare string"):
        QueueConfig(dsn="redis://localhost:6379/0", tasks="tests.unit.test_config.sample_task")  # type: ignore[arg-type]


def test_multiprocessing_mode_threading_warns_deprecated() -> None:
    with pytest.warns(DeprecationWarning, match="multiprocessing_mode"):
        QueueConfig(dsn="redis://localhost:6379/0", multiprocessing_mode="threading")


def test_task_alias_tuples_preserved_and_resolved() -> None:
    config = QueueConfig(
        dsn="redis://localhost:6379/0",
        tasks=[
            ("direct_alias", sample_task),
            ("string_alias", "tests.unit.test_config.sample_task"),
            "tests.unit.test_config.sample_task",
        ],
    )

    assert config.tasks == [("direct_alias", sample_task), ("string_alias", sample_task), sample_task]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "Must specify either"),
        ({"dsn": "redis://localhost:6379/0", "broker_instance": object()}, "Cannot specify both"),
    ],
)
def test_queue_config_connection_validation(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ImproperlyConfiguredException, match=match):
        QueueConfig(**kwargs)


@pytest.mark.parametrize(
    ("dsn", "blocked_module", "expected_extra"),
    [
        ("redis://localhost:6379/0", "redis.asyncio", "litestar-saq[redis]"),
        ("postgresql://user:pass@localhost/db", "psycopg_pool", "litestar-saq[psycopg]"),
        ("http://localhost:8080/proxy", "saq.queue.http", "litestar-saq[http]"),
    ],
)
def test_missing_broker_dependency_raises_missing_dependency_error(
    dsn: str, blocked_module: str, expected_extra: str
) -> None:
    config = QueueConfig(dsn=dsn)
    with patch.dict(sys.modules, {blocked_module: None}), pytest.raises(MissingDependencyError) as exc_info:
        config.get_broker()

    assert expected_extra in str(exc_info.value)


def test_is_instance_of_logs_debug_on_import_error_and_propagates_unexpected(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger="litestar_saq.config"):
        assert QueueConfig._is_instance_of(object(), "nonexistent_broker_mod_xyz", "Client") is False
    assert any("nonexistent_broker_mod_xyz.Client" in record.getMessage() for record in caplog.records)

    monkeypatch.setattr("litestar_saq.config.import_module", Mock(side_effect=RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        QueueConfig._is_instance_of(object(), "broken_mod", "Client")


def test_signature_namespace_includes_named_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SAQConfig()
    assert cfg.signature_namespace["NamedDependency"] is NamedDependency

    sentinel = object()
    monkeypatch.setattr("litestar_saq.config.TYPE_DEPENDENCY", sentinel)
    assert cfg.signature_namespace["TypeDependency"] is sentinel


def test_postgres_queue_options_excludes_deprecated_lock_options() -> None:
    assert "job_lock_keyspace" not in PostgresQueueOptions.__annotations__
    assert "job_lock_sweep" not in PostgresQueueOptions.__annotations__


def test_background_task_error_not_importable() -> None:
    assert not hasattr(litestar_saq.exceptions, "BackgroundTaskError")


def test_should_enable_otel_raises_and_warns_when_forced_without_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litestar_saq.config.OPENTELEMETRY_INSTALLED", False)
    cfg = SAQConfig(enable_otel=True)

    with (
        pytest.warns(DeprecationWarning, match="MissingDependencyError"),
        pytest.raises(ImproperlyConfiguredException, match="opentelemetry is not installed"),
    ):
        cfg.should_enable_otel()


@pytest.mark.anyio
async def test_provide_queues_keeps_shared_queues_connected_on_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = MagicMock()
    queue.name = "owned"
    queue.connect = AsyncMock()
    queue.disconnect = AsyncMock()

    qc = QueueConfig(dsn="redis://localhost:6379/0", name="owned")

    def fake_build_queue(self: QueueConfig, **_kwargs: Any) -> Any:
        self.broker_instance = object()
        return queue

    monkeypatch.setattr(QueueConfig, "build_queue", fake_build_queue)
    cfg = SAQConfig(queue_configs=[qc])

    gen = cfg.provide_queues()
    yielded = await anext(gen)
    assert yielded.get("owned") is queue
    queue.connect.assert_awaited_once()
    queue.disconnect.assert_not_awaited()

    with pytest.raises(StopAsyncIteration):
        await anext(gen)
    queue.disconnect.assert_not_awaited()
    assert cfg.get_queues().get("owned") is queue
    assert qc.broker_instance is not None


def test_filter_delete_queues_prunes_configs_and_instances() -> None:
    cfg = SAQConfig(
        queue_configs=[
            QueueConfig(dsn="redis://localhost:6379/0", name="alpha"),
            QueueConfig(dsn="redis://localhost:6379/0", name="beta"),
        ]
    )
    cfg.get_queues()
    cfg.filter_delete_queues(["beta"])

    assert [qc.name for qc in cfg.queue_configs] == ["beta"]
    assert cfg.queue_instances is not None
    assert list(cfg.queue_instances) == ["beta"]


def test_postgres_broker_instance_pool_sizes_mirror_into_broker_options() -> None:
    qc = QueueConfig(
        dsn="postgresql://user:pass@localhost:5432/db",
        broker_instance_options={"min_size": 2, "max_size": 8},
        broker_options={"max_size": 12},
    )

    assert qc._broker_options["min_size"] == 2
    assert qc._broker_options["max_size"] == 12
    assert qc._broker_options["manage_pool_lifecycle"] is True


@pytest.mark.parametrize(
    ("broker_instance_options", "broker_options", "expected_min", "expected_max"),
    [
        ({"min_size": 10}, {}, 10, 10),
        ({"min_size": 25}, {}, 25, 25),
        ({"min_size": 25, "max_size": None}, {}, 25, None),
        ({"min_size": 25}, {"max_size": 40}, 25, 40),
        ({"min_size": 25}, {"max_size": None}, 25, None),
    ],
)
def test_postgres_broker_instance_min_size_mirrors_max_size(
    broker_instance_options: dict[str, Any], broker_options: dict[str, Any], expected_min: int, expected_max: int | None
) -> None:
    instance_opts = dict(broker_instance_options)
    queue_opts = dict(broker_options)
    qc = QueueConfig(
        dsn="postgresql://user:pass@localhost:5432/db", broker_instance_options=instance_opts, broker_options=queue_opts
    )

    resolved = qc._broker_options

    assert resolved["min_size"] == expected_min
    assert resolved["max_size"] == expected_max
    assert instance_opts == broker_instance_options
    assert queue_opts == broker_options


def test_postgres_broker_options_min_size_alone_does_not_mirror_max_size() -> None:
    qc = QueueConfig(dsn="postgresql://user:pass@localhost:5432/db", broker_options={"min_size": 10})

    resolved = qc._broker_options

    assert resolved["min_size"] == 10
    assert "max_size" not in resolved


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("broker_instance_options", "broker_options", "expected_min", "expected_max"),
    [
        ({"min_size": 10}, {}, 10, 10),
        ({"min_size": 25}, {}, 25, 25),
        ({"min_size": 25, "max_size": None}, {}, 25, 25),
        ({"min_size": 25}, {"max_size": 40}, 25, 40),
    ],
)
async def test_postgres_connect_resizes_pool_for_mirrored_min_size(
    monkeypatch: pytest.MonkeyPatch,
    broker_instance_options: dict[str, Any],
    broker_options: dict[str, Any],
    expected_min: int,
    expected_max: int,
) -> None:
    qc = QueueConfig(
        dsn="postgresql://user:pass@localhost:5432/db",
        broker_instance_options=broker_instance_options,
        broker_options=broker_options,
    )
    queue = cast("PostgresQueue", qc.build_queue(dump=serializer, load=decode_json))

    async def fake_open() -> None:
        queue.pool._lock = asyncio.Lock()

    monkeypatch.setattr(queue.pool, "open", fake_open)
    monkeypatch.setattr(queue.pool, "run_task", Mock())
    monkeypatch.setattr(queue, "init_db", AsyncMock())

    await queue.connect()

    assert queue.pool.min_size == expected_min
    assert queue.pool.max_size == expected_max


def test_http_queue_defaults_json_serialize_to_serializer() -> None:
    qc_default = QueueConfig(dsn="http://localhost:8080")
    queue_default = qc_default.build_queue(dump=serializer, load=lambda raw: raw)
    assert isinstance(queue_default, HttpQueue)
    assert queue_default.session_kwargs["json_serialize"] is serializer

    def custom_dumps(value: Any) -> str:
        return str(value)

    qc_custom = QueueConfig(dsn="http://localhost:8080", broker_instance_options={"json_serialize": custom_dumps})
    queue_custom = qc_custom.build_queue(dump=serializer, load=lambda raw: raw)
    assert isinstance(queue_custom, HttpQueue)
    assert queue_custom.session_kwargs["json_serialize"] is custom_dumps

    async def custom_session() -> Any:
        return object()

    qc_callback = QueueConfig(dsn="http://localhost:8080", broker_options={"session_callback": custom_session})
    queue_callback = qc_callback.build_queue(dump=serializer, load=lambda raw: raw)
    assert isinstance(queue_callback, HttpQueue)
    assert "json_serialize" not in queue_callback.session_kwargs


def test_get_queues_prefers_state_registry() -> None:
    cfg = SAQConfig(queues_state_key="custom_saq")
    from_state = TaskQueues(queues={})
    state = State({"custom_saq": from_state})

    assert cfg.get_queues(state=state) is from_state
    assert cfg.get_queues(state=State({"custom_saq": "not-a-registry"})) is not from_state
