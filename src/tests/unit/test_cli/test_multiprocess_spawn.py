"""Tests for pickle-safe multiprocessing spawn argument preparation."""

import importlib
import io
import sys
from multiprocessing.reduction import ForkingPickler
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from litestar import Litestar
from redis.asyncio import from_url as redis_from_url

from litestar_saq import QueueConfig, SAQConfig
from litestar_saq._compat import is_v2_spawn_logging_config
from litestar_saq.cli import (
    prepare_config_for_spawn,
    prepare_logging_config_for_spawn,
    requires_multiprocessing_safe_args,
    run_saq_worker,
    run_worker_in_child,
)
from litestar_saq.exceptions import ImproperConfigurationError

_HAS_V2_LOGGING = hasattr(Litestar(route_handlers=[]), "logging_config")


async def _noop(_ctx: dict[str, Any]) -> None:
    return None


def _noop_logging_setup() -> None:
    return None


def test_prepare_config_for_spawn_nulls_broker_instance_when_dsn_present() -> None:
    cfg = SAQConfig(
        queue_configs=[
            QueueConfig(name="q1", dsn="redis://localhost:6379/0", tasks=[_noop]),
            QueueConfig(name="q2", dsn="redis://localhost:6379/0", tasks=[_noop]),
        ]
    )
    cfg.get_queues()
    assert cfg.queue_instances is not None

    prepared = prepare_config_for_spawn(cfg)

    assert cfg.queue_instances is not None
    assert all(qc.broker_instance is not None for qc in cfg.queue_configs)
    assert all(qc.broker_instance is None and qc.dsn is not None for qc in prepared.queue_configs)

    ForkingPickler.dumps(prepared)


def test_prepare_config_for_spawn_rejects_broker_instance_without_dsn() -> None:
    live_client = redis_from_url("redis://localhost:6379/0")
    cfg = SAQConfig(queue_configs=[QueueConfig(name="q1", broker_instance=live_client, tasks=[_noop])])

    with pytest.raises(ImproperConfigurationError, match="dsn"):
        prepare_config_for_spawn(cfg)


def test_run_worker_in_child_is_picklable() -> None:
    ForkingPickler.dumps(run_worker_in_child)


@pytest.mark.parametrize(("start_method", "expected"), [("fork", False), ("spawn", True), ("forkserver", True)])
def test_requires_multiprocessing_safe_args(start_method: str, expected: bool, mocker: Any) -> None:
    mocker.patch("litestar_saq.cli.multiprocessing.get_start_method", return_value=start_method)
    assert requires_multiprocessing_safe_args() is expected


def test_spawn_args_round_trip_through_forking_pickler() -> None:
    cfg = SAQConfig(
        queue_configs=[
            QueueConfig(name="queue-a", dsn="redis://localhost:6379/0", tasks=[_noop]),
            QueueConfig(name="queue-b", dsn="redis://localhost:6379/0", tasks=[_noop]),
        ]
    )
    cfg.get_queues()

    spawn_config = prepare_config_for_spawn(cfg)
    spawn_args = ("queue-a", spawn_config, None)

    buf = io.BytesIO()
    ForkingPickler(buf).dump((run_worker_in_child, spawn_args))

    target, args = ForkingPickler.loads(buf.getvalue())
    assert target is run_worker_in_child
    queue_name, restored_config, restored_logging = args
    assert queue_name == "queue-a"
    assert restored_logging is None
    assert all(
        qc.broker_instance is None and qc.dsn == "redis://localhost:6379/0" for qc in restored_config.queue_configs
    )


def test_prepare_logging_config_for_spawn_handles_stdlib_dict_without_importing_v2() -> None:
    sys.modules.pop("litestar_saq._v2", None)
    raw_config: dict[str, Any] = {
        "version": 1,
        "handlers": {
            "queue_listener": {
                "class": "logging.handlers.QueueHandler",
                "level": "INFO",
                "formatter": "standard",
                "listener": object(),
            }
        },
    }

    prepared = prepare_logging_config_for_spawn(raw_config)

    assert "litestar_saq._v2" not in sys.modules
    assert prepared["handlers"]["queue_listener"] == {
        "class": "logging.StreamHandler",
        "formatter": "standard",
        "level": "INFO",
    }
    assert "listener" in raw_config["handlers"]["queue_listener"]
    ForkingPickler.dumps(prepared)


def test_prepare_logging_config_for_spawn_handles_callable_and_rejects_unpicklable() -> None:
    sys.modules.pop("litestar_saq._v2", None)
    prepared = prepare_logging_config_for_spawn(_noop_logging_setup)

    assert prepared is _noop_logging_setup
    assert "litestar_saq._v2" not in sys.modules

    with pytest.raises(ImproperConfigurationError, match="cannot be pickled"):
        prepare_logging_config_for_spawn(lambda: None)


@pytest.mark.skipif(not _HAS_V2_LOGGING, reason="Litestar 3 removes app.logging_config")
def test_spawn_args_are_picklable_with_default_litestar_logging_config() -> None:
    cfg = SAQConfig(
        queue_configs=[
            QueueConfig(name="queue-a", dsn="redis://localhost:6379/0", tasks=[_noop]),
            QueueConfig(name="queue-b", dsn="redis://localhost:6379/0", tasks=[_noop]),
        ]
    )
    cfg.get_queues()
    spawn_config = prepare_config_for_spawn(cfg)
    app_logging = getattr(Litestar(route_handlers=[]), "logging_config")
    spawn_logging_config = prepare_logging_config_for_spawn(app_logging)
    spawn_args = ("queue-a", spawn_config, spawn_logging_config)

    buf = io.BytesIO()
    ForkingPickler(buf).dump((run_worker_in_child, spawn_args))

    _target, args = ForkingPickler.loads(buf.getvalue())
    assert args[2] is not None


@pytest.mark.skipif(not _HAS_V2_LOGGING, reason="Litestar 3 removes app.logging_config")
@pytest.mark.parametrize("class_name", ["LoggingConfig", "StructLoggingConfig"])
def test_prepare_logging_config_for_spawn_supports_user_subclasses(class_name: str) -> None:
    base = getattr(importlib.import_module("litestar.logging.config"), class_name)
    subclass = type("CustomLoggingConfig", (base,), {"__module__": "myapp.logging"})

    prepared = prepare_logging_config_for_spawn(subclass())

    assert is_v2_spawn_logging_config(prepared)
    ForkingPickler.dumps(prepared)


@pytest.mark.skipif(not _HAS_V2_LOGGING, reason="Litestar 3 removes app.logging_config")
def test_run_saq_worker_configures_stdlib_logging_for_struct_config_subclass(monkeypatch: pytest.MonkeyPatch) -> None:
    config_module = importlib.import_module("litestar.logging.config")
    struct_config = type(
        "CustomStructLoggingConfig",
        (config_module.StructLoggingConfig,),
        {"__module__": "myapp.logging", "configure": Mock()},
    )(standard_lib_logging_config=Mock())
    monkeypatch.setattr("litestar_saq.cli._run_worker_with_shutdown", AsyncMock())

    run_saq_worker(Mock(separate_process=True), struct_config)

    struct_config.standard_lib_logging_config.configure.assert_called_once_with()


@pytest.mark.skipif(not _HAS_V2_LOGGING, reason="Litestar 3 removes app.logging_config")
def test_prepare_logging_config_for_spawn_rewrites_default_queue_handler() -> None:
    app_logging = getattr(Litestar(route_handlers=[]), "logging_config")
    prepared = prepare_logging_config_for_spawn(app_logging)

    assert prepared is not None
    handler = prepared.logging_config["handlers"]["queue_listener"]
    assert handler["class"] == "logging.StreamHandler"
    assert "listener" not in handler
    ForkingPickler.dumps(prepared)
