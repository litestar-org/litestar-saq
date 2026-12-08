Contribution guide
==================

Setting up the environment
--------------------------

1. Install `uv <https://docs.astral.sh/uv/>`_
2. Run ``make install`` (or ``uv sync --all-extras --dev``) to create a virtual environment and install all development dependencies
3. Install Git hooks with ``uv run prek install``

Code contributions
------------------

Workflow
++++++++

1. `Fork <https://github.com/litestar-org/litestar-saq/fork>`_ the `litestar-saq repository <https://github.com/litestar-org/litestar-saq>`_
2. Clone your fork locally with git
3. `Set up the environment <#setting-up-the-environment>`_
4. Make your changes
5. Run ``make lint`` and ``make test`` to verify formatting, typing, slots, workflow security, and tests
6. Commit your changes using Conventional Commits
7. Push the changes to your fork
8. Open a `pull request <https://github.com/litestar-org/litestar-saq/pulls>`_ with a Conventional Commit title

Guidelines for writing code
---------------------------

- Supports Python 3.11 through 3.15
- All code should be strictly typed, verified by ``mypy`` and ``pyright``
- Format and lint with ``ruff`` via ``make fix`` and ``make lint``
- Preserve ``__slots__`` compatibility, verified by ``slotscheck``
- Avoid ``from __future__ import annotations`` so runtime annotations remain directly resolvable by Litestar
- Audit GitHub Actions workflows with ``zizmor`` via ``make zizmor``

Creating a new release
----------------------

1. Bump the version and build distributions with ``make release bump=patch|minor|major``
2. Open and merge the release pull request into ``main``
3. `Draft and publish a GitHub release <https://github.com/litestar-org/litestar-saq/releases/new>`_ tagged ``vMAJOR.MINOR.PATCH`` matching ``pyproject.toml``
4. Approve the ``release`` environment deployment in GitHub Actions to publish to PyPI
