# Installation

## Requirements

| Dependency | Minimum Version |
| --- | --- |
| Python | `3.11` (tested through `3.15`) |
| Litestar | `2.25.0` |
| SAQ | `0.26.5` |

## Base Package

Install `litestar-saq` directly if you already manage your broker driver dependencies separately:

=== "uv"

    ```bash
    uv add litestar-saq
    ```

=== "pip"

    ```bash
    pip install litestar-saq
    ```

=== "pdm"

    ```bash
    pdm add litestar-saq
    ```

=== "poetry"

    ```bash
    poetry add litestar-saq
    ```

## Optional Extras

| Extra | Packages Installed | Use Case |
| --- | --- | --- |
| `cli` | `click` | Worker CLI commands (prefers `rich-click` and `rich` when installed, falling back to plain `click` and plain stdout; pair with `litestar[cli]` on Litestar 3) |
| `redis` | `redis>=4.2,<8.0` | Redis queue backend (`redis://`, `rediss://`, `redis+unix://`); capped at `<8.0` to match `saq>=0.26.5` |
| `hiredis` | `redis[hiredis]>=4.2,<8.0` | Redis queue backend with faster C response parser |
| `psycopg` | `psycopg[pool,binary]>=3.2.0` | PostgreSQL queue backend (`postgresql://`, `postgres://`) |
| `http` | `aiohttp` | HTTP queue backend (`http://`, `https://`) |
| `otel` | `opentelemetry-api`, `opentelemetry-sdk` | Distributed tracing spans and context propagation |

Install one or more extras together:

=== "uv"

    ```bash
    uv add "litestar-saq[redis,hiredis,otel]"
    ```

=== "pip"

    ```bash
    pip install "litestar-saq[redis,hiredis,otel]"
    ```

=== "pdm"

    ```bash
    pdm add "litestar-saq[redis,hiredis,otel]"
    ```

=== "poetry"

    ```bash
    poetry add "litestar-saq[redis,hiredis,otel]"
    ```

For PostgreSQL queues:

=== "uv"

    ```bash
    uv add "litestar-saq[psycopg]"
    ```

=== "pip"

    ```bash
    pip install "litestar-saq[psycopg]"
    ```

=== "pdm"

    ```bash
    pdm add "litestar-saq[psycopg]"
    ```

=== "poetry"

    ```bash
    poetry add "litestar-saq[psycopg]"
    ```

!!! note "OpenTelemetry auto-detection"
    To auto-detect tracing from Litestar's `OpenTelemetryPlugin`, install `litestar[opentelemetry]` alongside `litestar-saq[otel]`. See the [OpenTelemetry guide](../guides/opentelemetry.md) for details.
