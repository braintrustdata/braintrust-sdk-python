# LiveKit voice tracing and recording

Run this example with Python 3.12–3.14. Set `LIVEKIT_URL`, `LIVEKIT_API_KEY`,
`LIVEKIT_API_SECRET`, `OPENAI_API_KEY`, and `BRAINTRUST_API_KEY`, then run from
this directory:

```sh
uv sync
uv run voice_agent.py dev
```

Connect a caller to the same LiveKit room to talk to the agent.

## Choose a pipeline

| `LIVEKIT_MODE` | Pipeline |
| --- | --- |
| `cascade` (default) | Speech-to-text → text model → text-to-speech |
| `half-cascade` | Realtime text model → text-to-speech |
| `realtime` | Native speech-to-speech |
| `gpt-live` | OpenAI GPT-Live full-duplex voice, through the LiveKit OpenAI plugin |
| `gpt-live-inference` | OpenAI GPT-Live full-duplex voice, through LiveKit Inference |

For example:

```sh
LIVEKIT_MODE=realtime uv run voice_agent.py dev
```

## What to expect

Traces appear in the `livekit-cascade` Braintrust project, with user and agent
turns, transcripts, model requests, tool calls, and available usage and timing.
Turn timing also shows the wait after the user finishes speaking.

## GPT-Live

GPT-Live listens and speaks at the same time, so the caller can talk over the agent, and the model can hand longer work, such as tool calls, to a backend model while it keeps talking. The trace shows where the agent was cut off, what it was going to say, and the backend work and tools behind each answer. No setup changes are needed beyond choosing the model. GPT-Live tracing requires `livekit-agents` 1.8.9 or later; this example pins 1.8.10.

| Mode | Credentials | Billed by |
| --- | --- | --- |
| `gpt-live` | `OPENAI_API_KEY` | OpenAI |
| `gpt-live-inference` | `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` (LiveKit Cloud) | LiveKit |

```sh
LIVEKIT_MODE=gpt-live uv run voice_agent.py dev
```

Each call produces a trace like this:

```text
session
├─ livekit.live                     voice model for the whole connection, usage_seconds
├─ agent_turn                       greeting
│  ├─ transcript_received           what the model said
│  └─ agent_speech                  what the caller heard
├─ user_turn
│  └─ transcript_received           "Where is my order?"
├─ llm_response                     backend work the voice model delegated
│  └─ livekit.live.backend_response backend model, tokens, tool request
├─ agent_turn
│  ├─ transcript_received
│  ├─ agent_speech
│  └─ lookup_order                  tool call, linked to the llm_response that requested it
└─ agent_turn                       interrupted
   ├─ transcript_received           the full answer the model generated
   └─ agent_speech                  the part that played before the interruption
```

- Voice usage is reported as cumulative seconds for the connection, on `livekit.live` only. Backend token usage stays on each `livekit.live.backend_response`.
- Backend work stays at the session level because it can overlap the caller and other turns.
- GPT-Live reports transcripts without positions in the recording, so transcript spans are marked `contrib.livekit.alignment: unknown`. Use `agent_speech` for what was audible and when.
- A transcript the model sends after the session starts closing is not kept; the `livekit.live` span is marked `contrib.livekit.transcript_ungrouped`.
- Audio recording works as for other modes: the `BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS` and `BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS` opt-ins record each direction as its own channel, and LiveKit redaction withholds recordings and content.
- If the app shuts down while backend work is still running, that `llm_response` is marked `contrib.livekit.response_status: session_closed` rather than reported as a provider error.
- Azure OpenAI GPT-Live, custom model subclasses and other duplex models keep session, turn, speech and tool spans, but get no model spans or usage.

Audio recording is off by default. To include input and generated audio, set
these flags before starting the worker:

```sh
export BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS=true
export BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS=true
```

Transcripts are still logged when audio recording is off. LiveKit already
installs PyAV; recordings use Ogg/Opus when available and raw PCM otherwise.

## Customize recordings

Replace the example's `setup_livekit_agents()` call to change recording options.
For example, use 30-second WAV segments:

```python
from braintrust.audio import AudioEncoding, AudioRecordingOptions
from braintrust.integrations.livekit_agents import setup_livekit_agents

setup_livekit_agents(
    audio=AudioRecordingOptions(
        segment_duration_seconds=30,
        encoding=AudioEncoding(codec="pcm", container="wav"),
    )
)
```

The capture flags above still control whether audio is recorded.
