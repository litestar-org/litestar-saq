"""Fixtures for CLI unit tests."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def reset_litestar_app_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITESTAR_APP", raising=False)


@pytest.fixture(autouse=True)
def _use_tmp_project_dir(tmp_project_dir: Path) -> Path:
    return tmp_project_dir
