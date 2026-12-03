# Braintrust Temporal Tracing Example

This example demonstrates distributed tracing for Temporal workflows using Braintrust.

## Setup

1. Install dependencies. This is a uv project that installs `braintrust[temporal]` from the local checkout:

   ```bash
   uv sync
   ```

   Or if using mise (which also installs the `temporal` and `overmind` CLIs):

   ```bash
   mise install
   ```

2. Configure your Braintrust API key in `.env`:

   ```bash
   cp .env.example .env
   # Edit .env and add your BRAINTRUST_API_KEY
   ```

## Running

1. Start the Temporal server and workers:

   ```bash
   mise run server
   ```

2. In another terminal, run the workflow:

   ```bash
   mise run workflow
   ```

   Optional: Send a signal during workflow execution:

   ```bash
   mise run workflow -- --signal
   ```

## Choosing which Temporal spans to emit

By default, Braintrust emits a span for each workflow and activity execution. Pass a configured `BraintrustPlugin` to your worker to skip activity spans (including local activities) or spans for specific workflows.

```python
from braintrust.integrations.temporal import BraintrustPlugin

plugin = BraintrustPlugin(
    activity_spans=False,
    span_free_workflows=[MainChatWorkflow, "housekeeping"],
)
```

Use a class decorated with `@workflow.defn` or its registered Temporal workflow type name in `span_free_workflows`. The workflow setting applies to new runs and is preserved when a run replays. Child workflows, activities, and spans created inside a skipped workflow or activity inherit the incoming parent context. Continue-as-new also forwards that context.

The same keyword options are available on `BraintrustInterceptor` for workers configured with interceptors directly.

If you also use `braintrust.auto_instrument()`, pass `temporal=False` so the configured plugin handles Temporal. To include caller spans, submit workflows through a separate client configured with `BraintrustPlugin()`.

Temporal workflow and activity spans set `metadata["temporal.cancelled"]` to `True`. When `asyncio.CancelledError` exits an SDK span context manager, that span sets `metadata["cancelled"]` to `True` and propagates the exception.
