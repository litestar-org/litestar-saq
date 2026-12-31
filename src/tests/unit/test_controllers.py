"""Tests for the SAQ web UI and JSON monitoring controller."""

import inspect
import logging
from typing import Any

import pytest
from litestar import Litestar
from litestar.connection import ASGIConnection
from litestar.exceptions import ImproperlyConfiguredException
from litestar.handlers import BaseRouteHandler
from litestar.testing import TestClient
from saq.job import Job as SaqJob
from saq.types import QueueInfo

from litestar_saq._compat import build_provider
from litestar_saq.config import TaskQueues
from litestar_saq.controllers import build_controller


class DummyQueue:
    def __init__(self, name: str, jobs: dict[str, SaqJob] | None = None) -> None:
        self.name = name
        self.jobs = jobs or {}
        self.last_info_call: tuple[bool, int, int] | None = None

    async def info(self, jobs: bool = False, offset: int = 0, limit: int = 10) -> dict[str, Any]:
        self.last_info_call = (jobs, offset, limit)
        return {"name": self.name, "jobs": [] if jobs else None}

    async def job(self, job_key: str) -> SaqJob | None:
        return self.jobs.get(job_key)


class FailingQueue:
    def __init__(self, name: str) -> None:
        self.name = name

    async def info(self, jobs: bool = False, offset: int = 0, limit: int = 10) -> dict[str, Any]:
        msg = "Queue connection failed"
        raise RuntimeError(msg)


def _make_app(queues: TaskQueues, controller_guards: list[Any] | None = None) -> Litestar:
    controller = build_controller("/saq", controller_guards=controller_guards)
    extra_kwargs: dict[str, Any] = {}
    if "logging_config" in inspect.signature(Litestar.__init__).parameters:
        extra_kwargs["logging_config"] = None
    return Litestar(
        route_handlers=[controller],
        dependencies={
            "task_queues": build_provider(lambda: queues, key="task_queues", scope="app", sync_to_thread=False)
        },
        signature_namespace={"TaskQueues": TaskQueues, "QueueInfo": QueueInfo},
        **extra_kwargs,
    )


def test_saq_ui_serves_without_trailing_slash() -> None:
    app = _make_app(TaskQueues(queues={"default": DummyQueue("default")}))

    with TestClient(app) as client:
        resp = client.get("/saq")
        assert resp.status_code == 200
        assert 'root_path = "/saq"' in resp.text

        resp_nested = client.get("/saq/queues/default")
        assert resp_nested.status_code == 200


def test_taskqueues_get_returns_configured_queue() -> None:
    queues = TaskQueues(queues={"alpha": DummyQueue("alpha")})
    assert queues.get("alpha").name == "alpha"

    with pytest.raises(ImproperlyConfiguredException, match="missing"):
        queues.get("missing")


@pytest.mark.parametrize(
    ("queues_map", "expected_status", "expected_text"),
    [
        ({"default": DummyQueue("default")}, 200, "OK"),
        ({"default": FailingQueue("default")}, 500, "Service Unavailable"),
        ({}, 500, "Service Unavailable"),
    ],
)
def test_health_endpoint(queues_map: dict[str, Any], expected_status: int, expected_text: str) -> None:
    app = _make_app(TaskQueues(queues=queues_map))

    with TestClient(app) as client:
        resp = client.get("/saq/health")
        assert resp.status_code == expected_status
        assert resp.text == expected_text


def test_health_endpoint_logs_warning_on_queue_error(caplog: pytest.LogCaptureFixture) -> None:
    app = _make_app(TaskQueues(queues={"default": FailingQueue("default")}))

    with caplog.at_level(logging.WARNING, logger="litestar_saq.controllers"), TestClient(app) as client:
        resp = client.get("/saq/health")

    assert resp.status_code == 500
    assert any("SAQ health check failed" in record.getMessage() for record in caplog.records)


def test_api_routes_return_json_not_html() -> None:
    queue = DummyQueue("default")
    app = _make_app(TaskQueues(queues={"default": queue}))

    with TestClient(app) as client:
        resp = client.get("/saq/api/queues")
        assert resp.status_code == 200
        assert resp.headers.get("content-type", "").startswith("application/json")
        assert "queues" in resp.json()

        resp_detail = client.get("/saq/api/queues/default?offset=5&limit=25")
        assert resp_detail.status_code == 200
        assert resp_detail.headers.get("content-type", "").startswith("application/json")
        assert queue.last_info_call == (True, 5, 25)

        resp_ui = client.get("/saq/")
        assert resp_ui.status_code == 200
        assert "text/html" in resp_ui.headers.get("content-type", "")
        assert "root_path" in resp_ui.text


def test_job_detail_uses_safe_serialization() -> None:
    job = SaqJob(function="demo", key="job-1", kwargs={"payload": {1, 2}}, result={"raw": object()})
    app = _make_app(TaskQueues(queues={"default": DummyQueue("default", jobs={"job-1": job})}))

    with TestClient(app) as client:
        resp = client.get("/saq/api/queues/default/jobs/job-1")
        assert resp.status_code == 200
        body = resp.json()["job"]
        assert body["function"] == "demo"
        assert isinstance(body["kwargs"], str)
        assert isinstance(body["result"], str)


def test_missing_queue_and_job_return_404() -> None:
    app = _make_app(TaskQueues(queues={"default": DummyQueue("default")}))

    with TestClient(app) as client:
        assert client.get("/saq/api/queues/missing").status_code == 404
        assert client.get("/saq/api/queues/default/jobs/missing").status_code == 404


def test_build_controller_with_empty_guards_list() -> None:
    app = _make_app(TaskQueues(queues={"default": DummyQueue("default")}), controller_guards=[])

    with TestClient(app) as client:
        assert client.get("/saq").status_code == 200


def test_build_controller_with_guards() -> None:
    def allow_all(connection: ASGIConnection, route_handler: BaseRouteHandler) -> None:
        return None

    app = _make_app(TaskQueues(queues={"default": DummyQueue("default")}), controller_guards=[allow_all])

    with TestClient(app) as client:
        assert client.get("/saq").status_code == 200


def test_build_controller_accepts_unhashable_guard() -> None:
    class UnhashableGuard:
        __hash__ = None  # type: ignore[assignment]

        def __call__(self, connection: ASGIConnection, route_handler: BaseRouteHandler) -> None:
            return None

    app = _make_app(TaskQueues(queues={"default": DummyQueue("default")}), controller_guards=[UnhashableGuard()])

    with TestClient(app) as client:
        assert client.get("/saq").status_code == 200
