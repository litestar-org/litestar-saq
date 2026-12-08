"""Tests for structlog context binding and worker startup/shutdown lifecycle."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
import structlog

from litestar_saq.base import Worker
from litestar_saq.cli import run_saq_worker

pytestmark = pytest.mark.anyio


async def _async_noop() -> None:
    return None


@pytest.fixture
def mock_queue() -> Mock:
    queue = Mock(spec=["name", "connect", "disconnect", "sweep", "schedule", "stats", "info"])
    queue.name = "test-queue"
    queue.connect = Mock(side_effect=lambda: _async_noop())
    queue.disconnect = Mock(side_effect=lambda: _async_noop())
    queue.sweep = Mock(side_effect=lambda *_args, **_kwargs: _async_noop())
    queue.schedule = Mock(side_effect=lambda *_args, **_kwargs: _async_noop())
    queue.stats = Mock(side_effect=lambda *_args, **_kwargs: _async_noop())
    queue.info = Mock(side_effect=lambda *_args, **_kwargs: _async_noop())
    return queue


@pytest.fixture
def create_worker(mock_queue: Mock) -> Any:
    def _create_worker(
        *,
        worker_id: str | None = "test-worker-123",
        concurrency: int = 10,
        separate_process: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> Worker:
        async def dummy_task(_ctx: dict[str, Any]) -> None:
            return None

        return Worker(
            queue=mock_queue,
            functions=[("dummy", dummy_task)],
            id=worker_id,
            concurrency=concurrency,
            separate_process=separate_process,
            metadata=metadata,
        )

    return _create_worker


def test_get_structlog_context_with_all_fields(create_worker: Any) -> None:
    worker = create_worker(
        worker_id="worker-abc",
        concurrency=5,
        separate_process=True,
        metadata={
            "env": "production",
            "int_val": 42,
            "bool_val": True,
            "list_val": [1, 2, 3],
            "dict_val": {"nested": "value"},
            "none_val": None,
        },
    )

    context = worker.get_structlog_context()

    assert context["worker_id"] == "worker-abc"
    assert context["queue_name"] == "test-queue"
    assert context["concurrency"] == 5
    assert context["separate_process"] is True
    assert context["worker_meta_env"] == "production"
    assert context["worker_meta_int_val"] == 42
    assert context["worker_meta_bool_val"] is True
    assert context["worker_meta_list_val"] == [1, 2, 3]
    assert context["worker_meta_dict_val"] == {"nested": "value"}
    assert context["worker_meta_none_val"] is None


@pytest.mark.parametrize("metadata", [None, {}])
def test_get_structlog_context_without_metadata(create_worker: Any, metadata: dict[str, Any] | None) -> None:
    worker = create_worker(worker_id=None, metadata=metadata)
    context = worker.get_structlog_context()

    assert isinstance(context["worker_id"], str)
    assert context["worker_id"] != ""
    assert not any(key.startswith("worker_meta_") for key in context)


def test_configure_structlog_context_noop_when_not_installed(
    create_worker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("litestar_saq.typing.STRUCTLOG_INSTALLED", False)
    create_worker().configure_structlog_context()


def test_configure_structlog_context_binds_when_installed(create_worker: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litestar_saq.typing.STRUCTLOG_INSTALLED", True)
    mock_structlog = Mock()
    mock_bind = Mock()
    mock_structlog.contextvars.bind_contextvars = mock_bind

    worker = create_worker(worker_id="test-worker", concurrency=3, metadata={"env": "test"})
    with patch.dict("sys.modules", {"structlog": mock_structlog}):
        worker.configure_structlog_context()

    mock_bind.assert_called_once()
    call_kwargs = mock_bind.call_args.kwargs
    assert call_kwargs["worker_id"] == "test-worker"
    assert call_kwargs["queue_name"] == "test-queue"
    assert call_kwargs["concurrency"] == 3
    assert call_kwargs["worker_meta_env"] == "test"


@pytest.mark.parametrize("fake_module", [None, Mock(spec=[])])
def test_configure_structlog_context_handles_import_and_attribute_errors(
    create_worker: Any, monkeypatch: pytest.MonkeyPatch, fake_module: Any
) -> None:
    monkeypatch.setattr("litestar_saq.typing.STRUCTLOG_INSTALLED", True)
    with patch.dict("sys.modules", {"structlog": fake_module}, clear=False):
        create_worker().configure_structlog_context()


def test_configure_structlog_context_handles_bind_error(create_worker: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litestar_saq.typing.STRUCTLOG_INSTALLED", True)
    mock_structlog = Mock()
    mock_structlog.contextvars.bind_contextvars = Mock(side_effect=RuntimeError("bind failed"))

    with patch.dict("sys.modules", {"structlog": mock_structlog}):
        create_worker().configure_structlog_context()


async def test_on_app_startup_and_shutdown_for_in_process_worker(
    create_worker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("litestar_saq.typing.STRUCTLOG_INSTALLED", True)
    mock_structlog = Mock()

    async def fake_start() -> None:
        await asyncio.sleep(10)

    worker = create_worker(separate_process=False)
    worker.start = fake_start  # type: ignore[method-assign]
    worker.stop = AsyncMock()

    with patch.dict("sys.modules", {"structlog": mock_structlog}):
        await worker.on_app_startup()

    mock_structlog.contextvars.bind_contextvars.assert_called_once()
    assert worker._saq_asyncio_tasks is not None

    await worker.on_app_shutdown()
    worker.stop.assert_awaited_once()
    assert worker._saq_asyncio_tasks is None


async def test_on_app_startup_for_separate_process_worker_skips_task(create_worker: Any) -> None:
    worker = create_worker(separate_process=True)
    await worker.on_app_startup()
    try:
        assert worker._saq_asyncio_tasks is None
    finally:
        await worker.on_app_shutdown()


@pytest.mark.parametrize(("separate_process", "expected_calls"), [(True, 1), (False, 0)])
def test_run_saq_worker_structlog_binding(
    create_worker: Any, monkeypatch: pytest.MonkeyPatch, separate_process: bool, expected_calls: int
) -> None:
    monkeypatch.setattr("litestar_saq.typing.STRUCTLOG_INSTALLED", True)
    mock_structlog = Mock()
    worker = create_worker(separate_process=separate_process)

    def close_coro(coro_or_task: Any) -> None:
        if hasattr(coro_or_task, "close"):
            coro_or_task.close()

    mock_loop = Mock()
    mock_loop.run_until_complete = Mock(side_effect=close_coro)
    mock_loop.create_task = Mock(side_effect=lambda coro: coro)
    mock_loop.close = Mock()

    with (
        patch.dict("sys.modules", {"structlog": mock_structlog}),
        patch("litestar_saq.cli.asyncio.new_event_loop", return_value=mock_loop) as new_loop_mock,
        patch("litestar_saq.cli.asyncio.set_event_loop"),
    ):
        run_saq_worker(worker, logging_config=None)

    assert mock_structlog.contextvars.bind_contextvars.call_count == expected_calls
    assert new_loop_mock.call_count == expected_calls
    assert mock_loop.close.call_count == expected_calls


async def test_real_structlog_integration(create_worker: Any) -> None:
    structlog.configure(processors=[structlog.contextvars.merge_contextvars, structlog.processors.JSONRenderer()])
    worker = create_worker(worker_id="integration-test", metadata={"test_run": "real_structlog"})
    try:
        worker.configure_structlog_context()
        context_dict = structlog.contextvars.get_contextvars()
        assert context_dict.get("worker_id") == "integration-test"
        assert context_dict.get("queue_name") == "test-queue"
        assert context_dict.get("worker_meta_test_run") == "real_structlog"
    finally:
        structlog.contextvars.clear_contextvars()
