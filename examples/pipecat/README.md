# Talk to a Pipecat voice agent

Run an OpenAI Realtime conversation and inspect the session in the Braintrust project `pipecat-voice`. Use headphones so the microphone does not pick up the reply.

Use Python 3.11 to 3.13, [uv](https://docs.astral.sh/uv/) and a working microphone and output device. Pipecat's local audio transport uses PyAudio. Install PortAudio first on macOS (`brew install portaudio`) or its development package on Linux. Allow microphone access for your terminal.

Set `OPENAI_API_KEY` and `BRAINTRUST_API_KEY` in your environment. These examples send microphone audio to OpenAI and trace conversation text in Braintrust. Use non-sensitive test speech. Audio attachments are off by default.

From this directory, run one mode at a time. Wait for the greeting, speak, then press Ctrl+C to finish and flush the trace.

```sh
uv run --python 3.12 voice_agent.py realtime
uv run --python 3.12 voice_agent.py half-cascade --trace-openai
```

Both modes trace the Pipecat WebSocket as `llm_response` with a `pipecat.llm_response` child. Native Realtime generates audio itself. Half-cascade sends text to OpenAI Speech. Remove `--trace-openai` to see the `tts` task without its `Speech` children.

Call `setup_pipecat` before `asyncio.run`, as this example does: when recording is on, setup loads the audio codec, which can take several seconds the first time and would otherwise delay the start of a call.

See the [Pipecat tracing guide](../../py/src/braintrust/integrations/pipecat/README.md) for capture settings and playback semantics.
