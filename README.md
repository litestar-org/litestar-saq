# Litestar SAQ

Litestar integration for [SAQ (Simple Async Queue)](https://github.com/tobymao/saq). Requires Python 3.11+, Litestar 2.25+, and SAQ 0.26.5+.

## Installation

```shell
pip install litestar-saq
```

Optional extras (`cli`, `redis`, `hiredis`, `psycopg`, `http`, `otel`):

```shell
pip install "litestar-saq[redis]"
```

## Usage

Here is a basic application that demonstrates how to use the plugin.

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

Start a background worker:

```shell
litestar --app-dir=examples/ --app basic:app workers run
```

Run workers for specific queues only:

```shell
litestar --app-dir=examples/ --app basic:app workers run --queues samples
```

See the [documentation](https://litestar-org.github.io/litestar-saq/) and [examples](examples/) directory for full Redis, PostgreSQL, HTTP, lifecycle hook, monitored job, and OpenTelemetry guides.
