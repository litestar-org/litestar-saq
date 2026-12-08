# Contributing

## Local Setup

1. Install [uv](https://docs.astral.sh/uv/).
2. Fork and clone [litestar-org/litestar-saq](https://github.com/litestar-org/litestar-saq).
3. Install dependencies and Git hooks:

```bash
make install
uv run prek install
```

## Common Commands

| Command | Purpose |
| --- | --- |
| `make lint` | Run `prek`, `mypy`, strict `pyright`, `slotscheck`, and `zizmor`. |
| `make fix` | Run `ruff check --fix` and `ruff format`. |
| `make test-unit` | Run unit tests under `src/tests/unit/` without Docker. |
| `make test-integration` | Run integration tests under `src/tests/integration/` with ephemeral `pytest-databases` containers. |
| `make test` | Run both unit and integration suites. |
| `make docs` | Build Zensical documentation into `site/`. |
| `make docs-serve` | Preview documentation locally with live reload. |
| `make build` | Build wheel and sdist artifacts into `dist/`. |

## Code Guidelines

- Support Python `3.11` through `3.15` using built-in generic types and PEP 604 unions.
- Do not add `from __future__ import annotations` (enforced by `tools/hooks/no_future_annotations.py`).
- Export a tuple `__all__ = (...)` in every module under `src/litestar_saq/`.
- Keep classes `__slots__`-compatible (`slotscheck src/litestar_saq/`).
- Write Google-style docstrings and inline PEP 257 docstrings on `TypedDict` fields.
- Place unit tests in `src/tests/unit/` and container-backed tests in `src/tests/integration/`.
- Use Conventional Commits (`<type>(<scope>): <summary>`) for commits and pull request titles.

## Releasing

1. Run `make release bump=patch|minor|major` to bump the version and build distributions.
2. Open and merge the release pull request into `main`.
3. Draft and publish a GitHub release tagged `vMAJOR.MINOR.PATCH` matching `pyproject.toml`.
4. Approve the `release` environment deployment in GitHub Actions to publish to PyPI.
