"""Fixtures for CLI unit tests."""

from collections.abc import Callable, Generator
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from pytest_mock import MockerFixture

from tests.conftest import CreateAppFileFixture
from tests.unit.test_cli import APP_DEFAULT_CONFIG_FILE_CONTENT

if TYPE_CHECKING:
    from unittest.mock import MagicMock


@pytest.fixture(autouse=True)
def reset_litestar_app_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITESTAR_APP", raising=False)


@pytest.fixture(autouse=True)
def _use_tmp_project_dir(tmp_project_dir: Path) -> Path:
    return tmp_project_dir


@pytest.fixture
def patch_autodiscovery_paths(request: pytest.FixtureRequest) -> Callable[[list[str]], None]:
    def patcher(paths: list[str]) -> None:
        from litestar.cli._utils import AUTODISCOVERY_FILE_NAMES

        old_paths = AUTODISCOVERY_FILE_NAMES[::]
        AUTODISCOVERY_FILE_NAMES[:] = paths

        def finalizer() -> None:
            AUTODISCOVERY_FILE_NAMES[:] = old_paths

        request.addfinalizer(finalizer)

    return patcher


@pytest.fixture
def app_file(create_app_file: CreateAppFileFixture) -> Path:
    return create_app_file("app.py")


@pytest.fixture
def mock_uvicorn_run(mocker: MockerFixture) -> "MagicMock":
    return mocker.patch("uvicorn.run")


@pytest.fixture
def mock_subprocess_run(mocker: MockerFixture) -> "MagicMock":
    return mocker.patch("subprocess.run")


@pytest.fixture
def mock_confirm_ask(mocker: MockerFixture) -> Generator["MagicMock", None, None]:
    yield mocker.patch("rich.prompt.Confirm.ask", return_value=True)


@pytest.fixture(params=[pytest.param((APP_DEFAULT_CONFIG_FILE_CONTENT, "app"), id="app_obj")])
def _app_file_content(request: pytest.FixtureRequest) -> tuple[str, str]:
    return cast("tuple[str, str]", request.param)


@pytest.fixture
def app_file_content(_app_file_content: tuple[str, str]) -> str:
    return _app_file_content[0]


@pytest.fixture
def app_file_app_name(_app_file_content: tuple[str, str]) -> str:
    return _app_file_content[1]
