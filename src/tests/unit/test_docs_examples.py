"""Unit tests verifying that runnable documentation example modules import and construct valid apps."""

import importlib

import pytest
from litestar import Litestar

from litestar_saq import QueueConfig, SAQPlugin


@pytest.mark.parametrize(
    ("module_path", "expected_queues"),
    [
        ("docs.examples.quickstart", ["emails"]),
        ("docs.examples.monitored_jobs", ["reports"]),
        ("docs.examples.web_ui_guarded", ["default"]),
        ("docs.examples.customization", ["billing"]),
        ("docs.examples.opentelemetry_app", ["orders"]),
    ],
)
def test_docs_example_app_modules(module_path: str, expected_queues: list[str]) -> None:
    module = importlib.import_module(module_path)
    app = module.app
    assert isinstance(app, Litestar)
    plugin = app.plugins.get(SAQPlugin)
    assert [qc.name for qc in plugin.config.queue_configs] == expected_queues


def test_docs_brokers_example_configs() -> None:
    brokers = importlib.import_module("docs.examples.brokers")
    redis_cfg = brokers.build_redis_config()
    postgres_cfg = brokers.build_postgres_config()
    http_cfg = brokers.build_http_config()

    assert isinstance(redis_cfg, QueueConfig)
    assert redis_cfg.name == "redis-jobs"
    assert isinstance(postgres_cfg, QueueConfig)
    assert postgres_cfg.poll_interval == 0.0
    assert isinstance(http_cfg, QueueConfig)
    assert http_cfg.broker_options["max_retries"] == 3


def test_docs_web_ui_guard_configuration() -> None:
    module = importlib.import_module("docs.examples.web_ui_guarded")
    plugin = module.app.plugins.get(SAQPlugin)
    assert plugin.config.web_enabled is True
    assert plugin.config.web_path == "/admin/queues"
    assert plugin.config.web_guards is not None
    assert len(plugin.config.web_guards) == 1
