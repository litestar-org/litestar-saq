"""Tests for Litestar version compatibility helpers and exception types."""

import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import litestar.di
import pytest
from litestar.exceptions import ImproperlyConfiguredException

import litestar_saq._compat as compat_module
from litestar_saq._compat import (
    _PlainConsole,
    build_provider,
    create_static_assets_router,
    enable_app_debug,
    get_app_logging_config,
    get_console,
    import_litestar_group,
    is_v2_logging_config,
    is_v2_spawn_logging_config,
    register_type_provider,
    resolve_outer_scope,
)
from litestar_saq.exceptions import ImproperConfigurationError, LitestarSaqError, MissingDependencyError


def test_improper_configuration_error_inherits_both_bases_and_preserves_str() -> None:
    exc = ImproperConfigurationError("missing queue")

    assert isinstance(exc, LitestarSaqError)
    assert isinstance(exc, ImproperlyConfiguredException)
    assert str(exc) == "missing queue"


@pytest.mark.parametrize(
    ("kwargs", "expected_target"),
    [
        ({"package": "click", "extra": "cli"}, "litestar-saq[cli]"),
        ({"package": "redis", "extra": "redis"}, "litestar-saq[redis]"),
        ({"package": "structlog"}, "structlog"),
        ({"package": "litestar[cli]", "install_hint": "litestar[cli]"}, "litestar[cli]"),
    ],
)
def test_missing_dependency_error_formats_install_hint(kwargs: dict[str, Any], expected_target: str) -> None:
    exc = MissingDependencyError(**kwargs)

    assert isinstance(exc, LitestarSaqError)
    assert isinstance(exc, ImportError)
    assert f"pip install '{expected_target}'" in str(exc)


@pytest.mark.parametrize(
    ("scopes", "expected"),
    [(None, "app"), ([], "app"), (["app", "request", "handler"], "app"), (["request", "handler"], "request")],
)
def test_resolve_outer_scope(scopes: list[str] | None, expected: str) -> None:
    app_config = types.SimpleNamespace(dependency_scopes=scopes)

    assert resolve_outer_scope(app_config) == expected  # type: ignore[arg-type]


def test_build_provider_uses_v3_provider_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[Any, dict[str, Any]]] = []

    class FakeProvider:
        def __init__(self, fn: Any, **kwargs: Any) -> None:
            captured.append((fn, kwargs))

    monkeypatch.setattr(litestar.di, "Provider", FakeProvider, raising=False)
    monkeypatch.setattr(litestar.di, "TypeDependency", object(), raising=False)

    def factory() -> str:
        return "ok"

    provider = build_provider(factory, key="task_queues", scope="request", sync_to_thread=False, use_cache=True)

    assert isinstance(provider, FakeProvider)
    assert captured == [(factory, {"key": "task_queues", "scope": "request", "sync_to_thread": False})]

    app_config = types.SimpleNamespace(dependencies={})
    register_type_provider(app_config, str, factory, scope="request", sync_to_thread=False)  # type: ignore[arg-type]
    assert isinstance(app_config.dependencies[str], FakeProvider)


def test_register_type_provider_preserves_existing_user_override(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeProvider:
        def __init__(self, fn: Any, **kwargs: Any) -> None:
            self.fn = fn
            self.kwargs = kwargs

    monkeypatch.setattr(litestar.di, "Provider", FakeProvider, raising=False)
    monkeypatch.setattr(litestar.di, "TypeDependency", object(), raising=False)

    sentinel = object()
    app_config = types.SimpleNamespace(dependencies={str: sentinel})
    register_type_provider(app_config, str, lambda: "new", scope="app", sync_to_thread=False)  # type: ignore[arg-type]

    assert app_config.dependencies[str] is sentinel


def test_enable_app_debug_handles_writable_and_readonly_properties() -> None:
    class WritableApp:
        def __init__(self) -> None:
            self._debug = False

        @property
        def debug(self) -> bool:
            return self._debug

        @debug.setter
        def debug(self, value: bool) -> None:
            self._debug = value

    class ReadOnlyApp:
        @property
        def debug(self) -> bool:
            return False

    writable = WritableApp()
    readonly = ReadOnlyApp()

    assert enable_app_debug(writable) is True  # type: ignore[arg-type]
    assert writable.debug is True
    assert enable_app_debug(readonly) is False  # type: ignore[arg-type]
    assert readonly.debug is False


def test_get_app_logging_config_returns_none_when_attribute_missing() -> None:
    assert get_app_logging_config(types.SimpleNamespace()) is None  # type: ignore[arg-type]
    sentinel = object()
    assert get_app_logging_config(types.SimpleNamespace(logging_config=sentinel)) is sentinel  # type: ignore[arg-type]


def test_v2_logging_predicates_do_not_import_v2_module() -> None:
    sys.modules.pop("litestar_saq._v2", None)

    assert is_v2_logging_config(None) is False
    assert is_v2_logging_config({"version": 1}) is False
    assert is_v2_spawn_logging_config(None) is False
    assert is_v2_spawn_logging_config({"version": 1}) is False
    assert "litestar_saq._v2" not in sys.modules


def test_plain_console_strips_rich_markup_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    plain = _PlainConsole()
    plain.rule("[yellow]Starting SAQ Workers[/]")
    plain.print("[green]Enabled[/]", "workers", [1, 2])

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--- Starting SAQ Workers ---" in captured.err
    assert "Enabled workers [1, 2]" in captured.err


def test_get_console_falls_back_to_plain_console_when_rich_unavailable() -> None:
    with patch.dict(sys.modules, {"rich": None}):
        console = get_console()

    assert isinstance(console, _PlainConsole)


def test_create_static_assets_router_handles_symlink_flag(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    def fake_create(**kwargs: Any) -> object:
        captured.clear()
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(compat_module, "create_static_files_router", fake_create)
    monkeypatch.setattr(compat_module, "_STATIC_ROUTER_PARAMS", frozenset({"allow_symlinks_outside_directory"}))
    create_static_assets_router("/saq/static", tmp_path, name="saq", opt={"exclude_from_auth": True})
    assert captured["allow_symlinks_outside_directory"] is False
    assert captured["include_in_schema"] is False
    assert captured["opt"] == {"exclude_from_auth": True}

    monkeypatch.setattr(compat_module, "_STATIC_ROUTER_PARAMS", frozenset({"resolve_symlinks"}))
    create_static_assets_router("/saq/static", tmp_path, name="saq")
    assert "allow_symlinks_outside_directory" not in captured
    assert captured["include_in_schema"] is False


def test_import_litestar_group_prefers_public_cli_export() -> None:
    fake_group = type("PublicLitestarGroup", (), {})
    fake_cli = types.ModuleType("litestar.cli")
    fake_cli.LitestarGroup = fake_group  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"litestar.cli": fake_cli}):
        assert import_litestar_group() is fake_group


def test_import_litestar_group_raises_missing_dependency_when_cli_missing() -> None:
    with (
        patch.dict(sys.modules, {"litestar.cli": None, "litestar.cli._utils": None}),
        pytest.raises(MissingDependencyError, match="litestar\\[cli\\]"),
    ):
        import_litestar_group()
