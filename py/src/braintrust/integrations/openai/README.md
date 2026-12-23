# Trace OpenAI

Call `setup_openai` once to trace every OpenAI client, or wrap one client with `wrap_openai`. This guide covers GPT-Live voice sessions that your application opens directly with `client.live.connect()`. If LiveKit or Pipecat runs your call, use that integration instead.

## Trace a GPT-Live session

GPT-Live needs `openai>=3.12.0` with the `realtime` extra: `pip install braintrust "openai[realtime]"`.

```python
from braintrust import start_span
from braintrust.integrations.openai import setup_openai
from openai import OpenAI

setup_openai(project_name="phone-agent")
client = OpenAI()

with start_span(name="phone_call"):
    with client.live.connect() as connection:
        connection.session.start(session={"model": "gpt-live-1.2", "instructions": "You are a phone agent."})
        for event in connection:
            handle(event)
            if event.type == "session.closed":
                break
```

`AsyncOpenAI` works the same way. To trace a single client, use `client = wrap_openai(OpenAI())` after `init_logger`.

```text
phone_call (task)
└── openai.live (llm): recording, voice seconds
    ├── user_turn (task)
    │   └── transcript_received (task): "Can you check my order?"
    ├── openai.live.response (llm): backend tokens
    │   └── web_search_call (tool)
    └── agent_turn (task)
        └── transcript_received (task): "It arrives on Friday."
```

| Span | Type | What it holds |
| --- | --- | --- |
| `openai.live` | `llm` | One WebSocket session: voice model, instructions, history and context you sent, voice seconds, delegations, errors and the close reason |
| `user_turn`, `agent_turn` | `task` | One stretch of speech from the caller or the voice model |
| `transcript_received` | `task` | What was said in that turn, as OpenAI transcribed it |
| `openai.live.response` | `llm` | One backend response that OpenAI ran for the session: its output, token usage and service tier |
| `web_search_call` and other hosted tools | `tool` | One tool that OpenAI ran for that response |

For a remote MCP server, the recorded tool settings include only the scheme, host and port of its URL, and leave out `authorization` and `headers`.

Voice seconds are only on `openai.live`, and backend tokens are only on `openai.live.response`, so the trace total counts each once. Usage appears on `openai.live` when the session ends.

The SDK groups turns by pauses, because OpenAI does not report them: a turn ends when that speaker pauses for more than 800 ms. Slow speech, such as counting aloud, can therefore become several turns. The caller's turn and the agent's turn can overlap.

A turn's text is logged when the turn ends. If the process is killed, the text of a turn still in progress is lost.

If you use a masking function, it runs on each turn separately. A value spoken across a long pause, such as a card number, can be split over two turns, so a pattern for the whole value does not match it.

A turn's span shows when its transcript arrived, usually about half a second after the words were spoken. OpenAI's own approximate times, in milliseconds from the start of the session, are in `contrib.openai.live.start_ms` and `contrib.openai.live.end_ms` on `transcript_received`.

## Record audio

Audio is off by default. Each direction has its own setting, and transcripts are recorded either way.

| Environment variable | What it records | Channel |
| --- | --- | --- |
| `BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS=true` | Audio your application sends to OpenAI | Left |
| `BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS=true` | Audio OpenAI sends back | Right |

Set them before you call `auto_instrument()`, `setup_openai()` or `wrap_openai()`, so that the encoder loads then and not during a call. If you set them later, the first recorded call loads it when it connects, which can pause your application.

Install the encoder with `pip install "braintrust[audio]"`. Without it, the recording is uploaded as uncompressed PCM. The extra installs the encoder on Python 3.12 or later.

Each `openai.live` span gets one recording with both directions, so you can hear who spoke over whom. With one setting on, the recording is mono and holds that direction only. It is uploaded in 60-second parts during the call, and works for PCM and for G.711 telephone audio.

With audio on, the messages and the recording share the span input. Update any query or scorer that reads `input[0]`.

| Audio | `input` on `openai.live` |
| --- | --- |
| Off | `[message, ...]` |
| On | `{"messages": [message, ...], "audio": {"part-0": file, "part-1": file}}` |

Know these when you listen:

- The recording holds what crossed the connection, not what the caller heard. After an interruption, it can contain speech that your application never played.
- Audio is placed at the time it was sent or received. If you send a whole clip at once instead of streaming it, the clip plays at normal speed and the reply overlaps it. After a stall, such as a slow network or a busy process, that direction stays late by about the length of the stall until the connection ends.
- Closing a connection does not wait for the recording. The last part, up to 60 seconds of audio, uploads in the background after the span and its usage. A process that exits normally waits up to 30 seconds in total for unfinished recordings.
- If the process is killed, or a serverless platform freezes it right after `close()`, that last part is lost. Forked `multiprocessing` workers on Python 3.12 and older also exit without waiting, so they can lose the last part, or the whole recording of a call under 60 seconds. `braintrust.flush()` sends the span and its usage, but does not wait for the recording.

## Connect under the call, not a turn

`openai.live` nests under the span that is active when you connect. One connection usually lasts for the whole call, so connect inside a span for the call. If you connect inside a span for one turn, the whole session appears under that turn.

`openai.live` never becomes the current span. Spans you create during the call nest where they would without tracing.

## Nest your own backend agent

With client delegation, your application answers delegated requests. Pass a parent explicitly if that work runs in another task, thread or process, where the call's span is not current.

```python
with start_span(name="phone_call") as call:
    parent = call.export()
    ...

# In the task or service that answers `session.delegation.created`:
with start_span(name="order_agent", parent=parent, input=request) as agent:
    answer = run_agent(request)
    agent.log(output=answer)
connection.session.commentary.append(content=answer, delegation_id=delegation_id)
```

Keep your agent beside `openai.live`, not inside it. `openai.live` records the delegation ID and the context you send back, so you can match the two. OpenAI calls your agent makes with a traced client nest under `order_agent`.

## When a session ends early

| What happened | What the trace shows |
| --- | --- |
| The connection dropped | An error, `contrib.openai.incomplete`, and the turns and audio so far |
| Your application disconnected before reading `session.closed` | `contrib.openai.incomplete` |
| OpenAI refused the session, or reported that it lost the connection | An error on `openai.live` |
| The client reconnected | A new `openai.live` span with its own recording, because OpenAI bills a new session |

If OpenAI rejects one command and the session continues, `openai.live` is not marked as failed. The rejection is listed in `contrib.openai.live.errors`.

OpenAI confirms usage when a session closes. For the full voice cost, send `session.close` and read events until `session.closed` before you disconnect. An event you read after disconnecting is not recorded. Without that confirmation, `openai.live` keeps the last total OpenAI reported and sets `contrib.openai.live.usage_confirmed` to `false`. OpenAI reports about every 15 seconds, so the last total can be up to that much short, and a call that ends sooner has no usage.

The SDK sends spans in the background. If your process can be stopped right after a call, call `braintrust.flush()` first so the voice cost is not lost.

## What is not traced

- Interruptions and what the caller heard. OpenAI does not report them.
- Sessions over WebRTC, SIP or a sideband connection, and WebSockets your application opens without the OpenAI client.
- The cost of `decisions` in a session and per-request fees such as web search. The estimated cost covers voice seconds and backend tokens.
- The conversation OpenAI gives its backend. Backend spans show their instructions and are marked `contrib.openai.live.input_partial`.

If tracing or recording fails, the SDK logs a warning and your session continues.

## References

- [OpenAI GPT-Live guide](https://developers.openai.com/api/docs/guides/live)
- [OpenAI GPT-Live delegation](https://developers.openai.com/api/docs/guides/live-delegation)
- [Pipecat tracing guide](../pipecat/README.md)
