#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

if [ -f "/etc/uv/uv.toml" ]; then
    rm -f uv.toml
    printf 'export UV_DEFAULT_INDEX=https://pypi.org/simple\n' > .envrc
    printf 'Detected /etc/uv/uv.toml; wrote UV_DEFAULT_INDEX override to .envrc.\n'
else
    printf 'No system-level /etc/uv/uv.toml detected; skipping registry overrides.\n'
fi
