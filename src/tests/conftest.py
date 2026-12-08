"""Shared pytest fixtures for ``litestar-saq`` unit and integration suites."""

import importlib
import importlib.util
import sys
import warnings
from pathlib import Path
from shutil import rmtree
from typing import TYPE_CHECKING, Protocol, cast

import pytest
from click.testing import CliRunner
from litestar.cli._utils import _path_to_dotted_path

from tests.unit.test_cli import APP_DEFAULT_CONFIG_FILE_CONTENT

if TYPE_CHECKING:
    from litestar.cli._utils import LitestarGroup

warnings.filterwarnings("ignore", category=PendingDeprecationWarning)

pytestmark = pytest.mark.anyio


class CreateAppFileFixture(Protocol):
    def __call__(
        self,
        file: str | Path,
        directory: str | Path | None = None,
        content: str | None = None,
        init_content: str = "",
        subdir: str | None = None,
    ) -> Path: ...


def _purge_module(module_names: list[str], path: str | Path) -> None:
    for name in module_names:
        sys.modules.pop(name, None)
    Path(importlib.util.cache_from_source(str(path))).unlink(missing_ok=True)


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def root_command() -> "LitestarGroup":
    import litestar.cli.main

    return cast("LitestarGroup", importlib.reload(litestar.cli.main).litestar_group)


@pytest.fixture
def tmp_project_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "project_dir"
    path.mkdir(exist_ok=True)
    monkeypatch.chdir(path)
    return path


@pytest.fixture
def create_app_file(tmp_project_dir: Path, request: pytest.FixtureRequest) -> CreateAppFileFixture:
    def _create_app_file(
        file: str | Path,
        directory: str | Path | None = None,
        content: str | None = None,
        init_content: str = "",
        subdir: str | None = None,
    ) -> Path:
        base = tmp_project_dir
        if directory:
            base /= Path(Path(directory) / subdir) if subdir else Path(directory)
            base.mkdir(parents=True)
            base.joinpath("__init__.py").write_text(init_content)

        tmp_app_file = base / file
        tmp_app_file.write_text(content or APP_DEFAULT_CONFIG_FILE_CONTENT)

        if directory:
            request.addfinalizer(lambda: rmtree(directory))
            request.addfinalizer(
                lambda: _purge_module(
                    [str(directory), _path_to_dotted_path(tmp_app_file.relative_to(Path.cwd()))], tmp_app_file
                )
            )
        else:
            request.addfinalizer(tmp_app_file.unlink)
            request.addfinalizer(lambda: _purge_module([str(file).replace(".py", "")], tmp_app_file))
        return tmp_app_file

    return _create_app_file


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()
