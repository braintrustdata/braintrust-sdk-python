# Run a voice eval with a saved simulated user

Select a saved simulated user, supply case facts, and run one conversation against a saved LiveKit connection. Here the simulated user plays a shopper checking an order. The order ID is a case fact, and per-run instructions ask when that order will arrive. You can reuse the same saved user with a different order ID.

## Try the example locally

From the SDK repository root, install the example dependencies, including `braintrust[simulation]`, and prepare the descriptors with sample values. Help and dry-run work without credentials or a remote lookup.

```sh
cd examples/simulation
uv sync
uv run python order_status.py --help
uv run python order_status.py --dry-run --project demo --simulated-user 00000000-0000-4000-8000-000000000002 --connection example --order 5182
```

## Select or create a simulated user

Set `PROJECT_NAME` to your existing Braintrust project name and `SIMULATED_USER_ID` to the UUID of a saved cascade simulated user in that project. The CLI accepts both `--simulated-user` and its original spelling, `--shopper`.

If you need a new user, set `PROJECT_ID` to that project's UUID and configure `BRAINTRUST_API_KEY` through your environment or secret manager. Run this optional command once. It creates a persistent record. Use the printed UUID for `SIMULATED_USER_ID`. If acknowledgement is uncertain, inspect the project's saved users before trying again.

```sh
uv run python - <<'PYTHON'
import asyncio
import os
from braintrust import create_simulated_user

row = asyncio.run(create_simulated_user(
    project_id=os.environ["PROJECT_ID"],
    name="Order-status shopper",
    instructions="Ask when order {{order_id}} is due. End after receiving an answer.",
    voice={"type": "cascade", "persona": {"voice": "noah"}, "max_turns": 4},
))
print(row["id"])
PYTHON
```

## Run the case against a saved LiveKit connection

Select a saved LiveKit connection in the same project. Set `CONNECTION_SLUG` to its saved function slug, or pass its UUID with `--connection-id "$CONNECTION_ID"` (`simulation_connection_info(id=...)` in Python). To select by display name in Python, use `simulation_connection_info(via={"livekit": {"connection": "support-staging"}})` with your saved display name. The saved connection determines routing and who speaks first. The required `agent="Order support"` argument independently labels the trace.

Start your order-support worker on the saved deployment. In the eval environment, configure `BRAINTRUST_API_KEY`. Keep LiveKit service credentials and model-provider keys in the worker environment. Propagate the dispatched experiment parent into the worker's agent session for a single trace. Enable directional audio capture only where your privacy policy permits it.

Set `ORDER_ID` to an order your agent can look up. The example passes it as `facts={"order_id": ...}` and replaces the instructions for this run. Older saved users may contain the deprecated `goal` field. The service ignores it. Put desired behavior in `instructions`. This command starts one hosted voice call and may incur charges.

```sh
uv run python order_status.py --project "$PROJECT_NAME" --simulated-user "$SIMULATED_USER_ID" --connection "$CONNECTION_SLUG" --order "$ORDER_ID"
```

## Inspect the result

Open the printed experiment link for the trace, hosted end reason and caller transcript. The score is one if the caller mentions the case's order ID and zero for a different ID. Missing caller text fails the scorer. The score measures only the caller's request. A recording is available if the backend and worker retained it. Stop any worker you started after the eval.

Maintainers can regenerate the SDK wire fixtures using the [hosted recording instructions](RECORDING.md).
