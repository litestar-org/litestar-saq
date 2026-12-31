SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c

# =============================================================================
# Configuration and Environment Variables
# =============================================================================

.DEFAULT_GOAL := help
.ONESHELL:
.EXPORT_ALL_VARIABLES:
MAKEFLAGS += --no-print-directory
PYTHON_VERSION ?= 3.11
UV_SYNC_ARGS ?= --all-extras --dev

ifneq (,$(wildcard /etc/uv/uv.toml))
export UV_DEFAULT_INDEX ?= https://pypi.org/simple
endif

# -----------------------------------------------------------------------------
# Display Formatting and Colors
# -----------------------------------------------------------------------------
BLUE := $(shell printf "\033[1;34m")
GREEN := $(shell printf "\033[1;32m")
RED := $(shell printf "\033[1;31m")
YELLOW := $(shell printf "\033[1;33m")
NC := $(shell printf "\033[0m")
INFO := $(shell printf "$(BLUE)ℹ$(NC)")
OK := $(shell printf "$(GREEN)✓$(NC)")
WARN := $(shell printf "$(YELLOW)⚠$(NC)")
ERROR := $(shell printf "$(RED)✖$(NC)")

# =============================================================================
# Help and Documentation
# =============================================================================

.PHONY: help
help:                                               ## Display this help text for Makefile
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n"} /^[a-zA-Z0-9_-]+:.*?##/ { printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

# =============================================================================
# Installation and Environment Setup
# =============================================================================

.PHONY: setup-env
setup-env:                                          ## Configure PyPI index when a system-level uv config exists
	@bash tools/scripts/setup-env.sh

.PHONY: install-uv
install-uv:                                         ## Install latest version of uv
	@echo "${INFO} Installing uv..."
	@curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
	@echo "${OK} UV installed successfully"

.PHONY: install
install: destroy clean setup-env                    ## Install the project and locked development dependencies
	@echo "${INFO} Starting fresh installation..."
	@uv python pin $(PYTHON_VERSION) >/dev/null 2>&1
	@uv venv >/dev/null 2>&1
	@uv sync $(UV_SYNC_ARGS)
	@echo "${OK} Installation complete"

.PHONY: destroy
destroy:                                            ## Destroy the virtual environment and clean prek cache
	@echo "${INFO} Destroying virtual environment..."
	@uv run --no-sync prek cache clean >/dev/null 2>&1 || true
	@rm -rf .venv
	@echo "${OK} Virtual environment destroyed"

# =============================================================================
# Dependency Management
# =============================================================================

.PHONY: upgrade
upgrade: setup-env                                  ## Upgrade all dependencies and prek hooks
	@echo "${INFO} Updating all dependencies..."
	@uv lock --upgrade
	@echo "${OK} Dependencies updated"
	@uv run prek update --cooldown-days 7
	@echo "${OK} Updated prek hooks (7-day cooldown)"
	@uv lock >/dev/null 2>&1

.PHONY: lock
lock: setup-env                                     ## Rebuild lockfiles from scratch
	@echo "${INFO} Rebuilding lockfiles..."
	@uv lock --upgrade >/dev/null 2>&1
	@echo "${OK} Lockfiles updated"

# =============================================================================
# Build and Release
# =============================================================================

.PHONY: build
build:                                              ## Build wheel and source distributions
	@echo "${INFO} Building package..."
	@uv build
	@echo "${OK} Package build complete"

.PHONY: release
release: setup-env                                  ## Bump version and build release artifacts (bump=major|minor|patch)
	@if [ -z "$(bump)" ]; then \
		echo "${ERROR} Usage: make release bump=major|minor|patch|pre"; \
		exit 1; \
	fi
	@echo "${INFO} Preparing for release..."
	@$(MAKE) clean
	@uv run bump-my-version bump $(bump)
	@uv lock --upgrade-package litestar-saq >/dev/null 2>&1
	@$(MAKE) build
	@echo "${OK} Release complete"

.PHONY: pre-release
pre-release: setup-env                              ## Start a pre-release: make pre-release version=0.9.0-alpha.1
	@if [ -z "$(version)" ]; then \
		echo "${ERROR} Usage: make pre-release version=X.Y.Z-alpha.N"; \
		echo ""; \
		echo "Pre-release workflow:"; \
		echo "  1. Start alpha:   make pre-release version=0.9.0-alpha.1"; \
		echo "  2. Next alpha:    make pre-release version=0.9.0-alpha.2"; \
		echo "  3. Move to beta:  make pre-release version=0.9.0-beta.1"; \
		echo "  4. Move to rc:    make pre-release version=0.9.0-rc.1"; \
		echo "  5. Final release: make release bump=pre (from rc) or bump=patch|minor (from stable)"; \
		exit 1; \
	fi
	@echo "${INFO} Preparing pre-release $(version)..."
	@$(MAKE) clean
	@uv run bump-my-version bump --new-version $(version) pre
	@uv lock --upgrade-package litestar-saq >/dev/null 2>&1
	@$(MAKE) build
	@echo "${OK} Pre-release $(version) complete"

# =============================================================================
# Cleaning and Maintenance
# =============================================================================

.PHONY: clean
clean:                                              ## Cleanup temporary build artifacts
	@echo "${INFO} Cleaning working directory..."
	@rm -rf .pytest_cache .ruff_cache .hypothesis build/ dist/ site/ .cache/ .eggs/ .coverage .coverage.* coverage.xml coverage.json htmlcov/ src/tests/.pytest_cache .mypy_cache >/dev/null 2>&1
	@find . \( -path ./.venv -o -path ./.git \) -prune -o -name '*.egg-info' -prune -exec rm -rf {} + >/dev/null 2>&1
	@find . \( -path ./.venv -o -path ./.git \) -prune -o -type f \( -name '*.egg' -o -name '*.pyc' -o -name '*.pyo' -o -name '*~' \) -exec rm -f {} + >/dev/null 2>&1
	@find . \( -path ./.venv -o -path ./.git \) -prune -o -type d \( -name '__pycache__' -o -name '.ipynb_checkpoints' \) -prune -exec rm -rf {} + >/dev/null 2>&1
	@echo "${OK} Working directory cleaned"

# =============================================================================
# Testing and Quality Checks
# =============================================================================

.PHONY: test
test:                                               ## Run unit and integration test suites
	@echo "${INFO} Running test cases..."
	@uv run pytest --dist "loadgroup" -n 2 --quiet
	@echo "${OK} Tests passed"

.PHONY: test-unit
test-unit:                                          ## Run unit tests only (no Docker required)
	@echo "${INFO} Running unit tests..."
	@uv run pytest src/tests/unit -n 2 --quiet
	@echo "${OK} Unit tests passed"

.PHONY: test-integration
test-integration:                                   ## Run integration tests backed by pytest-databases
	@echo "${INFO} Running integration tests..."
	@uv run pytest src/tests/integration --dist "loadgroup" -n 2 --quiet
	@echo "${OK} Integration tests passed"

.PHONY: coverage
coverage:                                           ## Run tests with HTML and XML coverage reports
	@echo "${INFO} Running tests with coverage..."
	@uv run pytest --dist "loadgroup" --cov=litestar_saq -n 2 --quiet
	@uv run coverage html >/dev/null 2>&1
	@uv run coverage xml >/dev/null 2>&1
	@echo "${OK} Coverage report generated"

.PHONY: coverage-ci
coverage-ci:                                        ## Run tests with coverage and emit coverage.xml
	@echo "${INFO} Running CI coverage..."
	@uv run pytest --dist "loadgroup" -m "" --cov=litestar_saq --cov-report=xml -n 2
	@echo "${OK} CI coverage complete"

# -----------------------------------------------------------------------------
# Type Checking
# -----------------------------------------------------------------------------

.PHONY: mypy
mypy:                                               ## Run mypy
	@echo "${INFO} Running mypy..."
	@uv run mypy
	@echo "${OK} Mypy checks passed"

.PHONY: pyright
pyright:                                            ## Run pyright
	@echo "${INFO} Running pyright..."
	@uv run pyright
	@echo "${OK} Pyright checks passed"

.PHONY: type-check
type-check: mypy pyright                            ## Run all static type checks

# -----------------------------------------------------------------------------
# Linting and Formatting
# -----------------------------------------------------------------------------

WORKING_TREE_FILES = $$(git ls-files --cached --others --exclude-standard 2>/dev/null)

.PHONY: prek
prek:                                               ## Run prek hooks across tracked and untracked files
	@echo "${INFO} Running prek checks..."
	@files="${WORKING_TREE_FILES}"; \
	if [ -n "$$files" ]; then \
		uv run prek run --show-diff-on-failure --color=always --files $$files; \
	else \
		uv run prek run --show-diff-on-failure --color=always --all-files; \
	fi
	@echo "${OK} prek checks passed"

.PHONY: zizmor
zizmor:                                             ## Audit GitHub Actions workflows with zizmor
	@echo "${INFO} Auditing GitHub Actions workflows..."
	@uv run --locked zizmor --strict-collection .github/workflows
	@echo "${OK} zizmor checks passed"

.PHONY: slotscheck
slotscheck:                                         ## Validate slotted classes
	@echo "${INFO} Running slotscheck..."
	@uv run slotscheck src/litestar_saq/
	@echo "${OK} Slots check passed"

.PHONY: fix
fix:                                                ## Run ruff auto-fixes and formatting
	@echo "${INFO} Running code formatters..."
	@uv run ruff check --fix --unsafe-fixes .
	@uv run ruff format .
	@echo "${OK} Code formatting complete"

.PHONY: lint
lint: prek type-check slotscheck zizmor             ## Run all linting checks

# =============================================================================
# Documentation
# =============================================================================

.PHONY: docs
docs:                                               ## Build Zensical documentation into site/
	@echo "${INFO} Building documentation..."
	@uv run zensical build --clean
	@echo "${OK} Documentation build complete"

.PHONY: docs-serve
docs-serve:                                         ## Serve documentation locally with live reload
	@uv run zensical serve

.PHONY: docs-clean
docs-clean:                                         ## Remove generated documentation output
	@rm -rf site/ .cache/

.PHONY: check-all
check-all: lint coverage docs build                 ## Run all checks (lint, coverage, docs, build)
