---
title: Litestar SAQ
hide:
  - navigation
  - toc
---

<div class="ls-hero">
  <h1>Litestar SAQ</h1>
  <p>
    Background task queues, scheduled cron jobs, batched heartbeats, worker lifecycle management,
    and an optional monitoring web UI for Litestar applications powered by
    <a href="https://github.com/tobymao/saq">SAQ (Simple Async Queue)</a>.
  </p>
  <div class="ls-hero-actions">
    <a class="ls-cta ls-cta--primary" href="getting-started/installation/">Get Started</a>
    <a class="ls-cta" href="guides/customization/">Customization</a>
    <a class="ls-cta" href="reference/">API Reference</a>
  </div>
</div>

## Overview

`litestar-saq` wires SAQ queues and workers directly into a Litestar application. Configure one or more queues with `SAQConfig` and `QueueConfig`, inject `TaskQueues` into route handlers with `NamedDependency[TaskQueues]`, and run workers either alongside the HTTP server or through the `litestar workers` CLI.

```mermaid
flowchart LR
    App["Litestar App"] --> Queues["TaskQueues"]
    Queues --> Broker["Redis / PostgreSQL / HTTP"]
    Broker --> Worker["SAQ Worker"]
    Worker --> WebUI["SAQ Web UI & API"]
```

## Quick Install

=== "uv"

    ```bash
    uv add "litestar-saq[redis]"
    ```

=== "pip"

    ```bash
    pip install "litestar-saq[redis]"
    ```

=== "pdm"

    ```bash
    pdm add "litestar-saq[redis]"
    ```

=== "poetry"

    ```bash
    poetry add "litestar-saq[redis]"
    ```

## Minimal Example

```python
from litestar import Litestar

from litestar_saq import QueueConfig, SAQConfig, SAQPlugin

saq = SAQPlugin(
    config=SAQConfig(
        use_server_lifespan=True,
        queue_configs=[
            QueueConfig(name="samples", dsn="redis://localhost:6379/0"),
        ],
    ),
)
app = Litestar(plugins=[saq])
```

## What Is Included

<div class="ls-grid">
  <div class="ls-card">
    <div>
      <h3>Multiple Brokers</h3>
      <p>Connect to Redis, PostgreSQL (with optional <code>LISTEN/NOTIFY</code>), or HTTP queues via DSN or pre-built client instances.</p>
    </div>
    <a href="guides/brokers/">Broker backends &rarr;</a>
  </div>
  <div class="ls-card">
    <div>
      <h3>Workers and CLI</h3>
      <p>Run in-process, spawn supervised child processes during server lifespan, or scale standalone processes with <code>litestar workers</code>.</p>
    </div>
    <a href="guides/workers-and-cli/">Workers and CLI &rarr;</a>
  </div>
  <div class="ls-card">
    <div>
      <h3>Monitored Jobs</h3>
      <p>Keep long-running jobs alive with <code>@monitored_job</code> and batched, non-blocking updates via <code>HeartbeatManager</code>.</p>
    </div>
    <a href="guides/monitored-jobs/">Monitored jobs &rarr;</a>
  </div>
  <div class="ls-card">
    <div>
      <h3>Web UI and API</h3>
      <p>Mount SAQ's single-page monitoring UI and JSON API under any path, protected by standard Litestar route guards.</p>
    </div>
    <a href="guides/web-ui/">Web UI &rarr;</a>
  </div>
  <div class="ls-card">
    <div>
      <h3>Customization</h3>
      <p>Swap JSON serializers, rename the dependency key, attach lifecycle hooks, override SAQ timers, and bind structured logging context.</p>
    </div>
    <a href="guides/customization/">Customization &rarr;</a>
  </div>
  <div class="ls-card">
    <div>
      <h3>OpenTelemetry</h3>
      <p>Auto-detect Litestar's <code>OpenTelemetryPlugin</code> for consumer spans and propagate W3C trace headers with <code>InstrumentedQueue</code>.</p>
    </div>
    <a href="guides/opentelemetry/">OpenTelemetry &rarr;</a>
  </div>
</div>
