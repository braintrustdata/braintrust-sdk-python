# Recording the Simulation API tests

Run the two wire tests from `py/` with the repository's Python test environment and the simulation extra installed. Normal replay needs no account, network access or LiveKit worker. The fixture blocks outbound network connections except numeric loopback (used by the Windows event loop) and requires every recorded request to match its method, URI and body.

```sh
python -m pytest -q --vcr-record=none src/braintrust/test_simulation_replay.py
```

## Regenerate both recordings

Use Python 3.13, the repository's pytest-vcr setup, VCR.py 9.4.2 or later (stream recording and persistence hooks), python-dotenv, and the simulation extra. Set these variables in your shell:

- `VOICE_AGENT_ENV` is the absolute path to your existing worker environment file. It supplies the authorized Braintrust API key and LiveKit deployment URL. Keep credentials outside this repository.
- `SIMULATION_PROJECT_ID` is a disposable test project's UUID. The key needs access to the project, experiments, saved users and connection.
- `SIMULATION_CONNECTION_ID` is the saved LiveKit function's UUID in that project.
- `LIVEKIT_AGENT_NAME` on the worker must match the registration on that connection. Start its worker first, configured to handle the fictional order 5182, look up its status and say when it arrives. Use approved audio capture settings on the worker.

Run both tests in one serial invocation:

```sh
BRAINTRUST_RECORD_SIMULATION=1 python -m pytest -q -s --tb=short --vcr-record=all src/braintrust/test_simulation_replay.py
```

This creates one persistent simulated user, reuses the returned UUID, creates a private experiment row and launches a billable hosted call. Teardown deletes only the acknowledged user by project and UUID and checks for a 404. Publication runs after the other pytest session-finish hooks return successfully. It requires a zero session exit status, passing setup, call and teardown for both tests, two recordings that cleared redaction checks, and confirmed deletion. The publisher stages both replacements and restores the first file if the second replacement fails. A failed call leaves the previous pair in place. The experiment remains available. If a write loses acknowledgement, inspect the project before retrying. Stop your worker after recording.

VCR records the SDK's create, lookups, launch and named event stream. Its save hook strips authorization, cookies, service headers, deployment addresses, span exports and unrelated response metadata, and maps identifiers to consistent local placeholders. The recording hook tees the SSE chunks consumed by the SDK so observing a terminal event does not depend on the server closing the connection. The fixture keeps the controlled persona, scenario, caller output, event order and delimiters. The recording uses a real worker and speech providers. Replay returns the captured HTTP and SSE bodies locally. It does not reproduce media, socket arrival timing or provider calls. Peer-open cancellation and framing are covered by the separate transport tests.
