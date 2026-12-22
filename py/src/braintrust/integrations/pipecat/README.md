# Trace Pipecat voice agents

Call `setup_pipecat` before constructing a pipeline worker. Each run produces a `session` with the speech, transcript, model and tool operations Pipecat exposes. Try the [microphone example](../../../../../examples/pipecat/README.md) in native or half-cascade mode.

```python
from braintrust.integrations.pipecat import setup_pipecat
from braintrust.integrations.openai import setup_openai

setup_pipecat(project_name="pipecat-voice")
setup_openai(project_name="pipecat-voice")  # Optional, before creating OpenAI clients.
```

## OpenAI Realtime

Use `LLMContextAggregatorPair` around the service and output transport. Configure server turn detection and input transcription through `OpenAIRealtimeLLMService.Settings(session_properties=SessionProperties(...))`.

| Mode | Output modalities | Service after Realtime | Trace |
| --- | --- | --- | --- |
| Native speech | `["audio"]` | None | `llm_response` → `pipecat.llm_response` |
| Half-cascade | `["text"]` | `OpenAITTSService` | Same model spans, then a `tts` task with a `Speech` child per call when OpenAI tracing is enabled |

Pipecat opens its own Realtime WebSocket, so the model child appears with either OpenAI tracing setting. The child owns model timing, usage and generated audio. The task retains the generated answer even when the caller interrupts playback. Input transcripts can arrive later as `transcript_received`. A transcript alone does not imply a separate STT call. Turn grouping and links depend on native frame and item identities. Operations without an established turn appear under the session.

Each model input repeats all the text and tool history the server confirmed on the current connection before that response. A reconnect starts a new history. On a long call, the input can include older messages that OpenAI left out to fit the model's context window. Speech reaches the model as audio, so its transcript is not added to the input. Deleted items leave later inputs, and so does the text of a spoken reply that the server truncates after an interruption.

The `tts` task records the text passed to synthesis after transformations. It starts when the generator runs. A service can announce a context and skip synthesis. OpenAI's separate `RealtimeTTSService` uses a different transport.

## Playback and privacy

`agent_speech` starts when the output transport pushes accepted audio downstream after bot speech starts. This is the observable playback boundary. It cannot confirm delivery to a device. Some transports, including Pipecat 1.3's WebSocket server, can swallow a send error. An accepted in-flight chunk can still reach the recording after an interruption. Generated words alone cannot establish how much the caller heard. A reply the caller cuts off marks its `agent_turn` with `turn.incomplete`, even when generation had already finished.

Audio capture defaults to off. Use `capture_user_audio_attachments=True` or `capture_agent_audio_attachments=True` on `setup_pipecat` to enable either direction. Agent capture also attaches identified Realtime output audio to the model child. Session recording limits apply to the session recording. OpenAI Speech independently reads `BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS`. Conversation text, tool arguments and results can be recorded even when audio is off.

## Custom service clients

Pipecat does not expose a universal public accessor for the client that executes
an operation. Braintrust recognizes known native execution routes in the tested
Pipecat versions. For custom services that override these routes, declare the
actual executing client before running the pipeline:

```python
from braintrust.integrations.pipecat import set_model_client

# The same client your custom service actually calls:
set_model_client(my_llm_service, operation="llm_response", client=openai_client)

# A custom service that sends its own HTTP or WebSocket request:
set_model_client(my_tts_service, operation="tts", client=None)
```

Supported operations are `llm_response`, `stt`, and `tts`. A client covered by a
Braintrust integration retains ownership when that integration is disabled;
only the framework task is then emitted. An uncovered client, including `None`,
gets a framework model child. Do not bind an unused SDK client or a client used
only to read configuration. Update the binding before each operation if the
service changes its execution path. Ownership is captured when each operation
starts, so later configuration changes do not affect queued earlier operations.

An unknown, unbound custom route emits its framework task and a diagnostic;
Braintrust does not guess ownership from provider names, application bytecode,
or whether a provider span appeared. Provider instrumentation can still emit
its natural child under that task. Explicit binding is required to opt an
unknown transport into framework model spans. This is a deliberate replacement
for the earlier static bytecode inference.

## Remaining compatibility boundaries

- Pipecat 1.3 lacks the public `settings` accessor. The integration uses the
  legacy settings store only as a fallback.
- Known native request implementations have no public executing-client getter.
  `_compat.py` matches their implementation identities before reading the
  legacy client store. Application overrides require an explicit binding.
- Native transcript aggregators do not expose consumed transcription frame IDs
  when writing context. Small, capability-gated aggregation hooks retain exact
  frame/message lineage. Missing evidence omits optional links; matching text
  does not establish provenance.
- Pipecat 1.3 has no public event-handler removal API. Its single shared callback
  captures no observer or session, and uses only the originating event context.
  Newer versions unregister the callback during cleanup.
- LLM provider context uses a bounded observer handshake. Delayed delivery
  reserves the task identity for provider children while the queued observer
  supplies its actual parent and operation data. Shutdown closes any remaining
  pending task as incomplete, without extending the wait or buffering audio.
- Realtime uses a guarded receive-loop and parser hook for response identity and raw usage. On unsupported hook signatures, frame observations and independently instrumented services can still be traced.

## Replay tests

From `py/`, run the versioned Pipecat sessions offline.

```sh
CI=true UV_PYTHON=3.12 mise exec python@3.12 -- uv run nox -s 'test_pipecat(1.3.0)' 'test_pipecat(latest)' -- --vcr-record=none
```

To capture a missing Realtime conversation locally, use the repository's synthetic speech fixture and a test OpenAI key. Move the corresponding `test_realtime_<mode>.jsonl` aside first, along with `test_realtime_text.yaml` for text mode. Set `BRAINTRUST_TEST_PIPECAT_RECORD=1`, leave both `CI` and `GITHUB_ACTIONS` unset, and select only the missing mode and pin. For example, to record text mode for the latest pin, run

```sh
BRAINTRUST_TEST_PIPECAT_RECORD=1 UV_PYTHON=3.12 mise exec python@3.12 -- uv run nox -s 'test_pipecat(latest)' -- --vcr-record=once -k 'test_realtime and False and text'
```

Inspect the JSONL and YAML for credentials and unintended content before sharing. The WebSocket recording stores a digest of caller PCM. The tests need the generated PCM to compare model output with transport playback. Repeat the offline command after capture.
