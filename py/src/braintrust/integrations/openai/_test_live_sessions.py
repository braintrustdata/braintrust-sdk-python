"""Drive the real OpenAI client through recorded GPT-Live sessions.

Sessions are recorded once through the loopback WebSocket server the LiveKit
tests use, then replayed offline for every ``openai`` version. Recordings hold
provider events and synthetic audio only. To record one again, from ``py/``:

    BRAINTRUST_LIVEKIT_RECORD_REALTIME=1 nox -s "test_openai_live(latest)" -- -k "test_session_spans and wrap-async"
    BRAINTRUST_LIVEKIT_RECORD_REALTIME=1 nox -s "test_openai_live(latest)" -- -k test_client_delegation
    BRAINTRUST_LIVEKIT_RECORD_REALTIME=1 nox -s "test_openai_live(latest)" -- -k test_refused_session

That needs ``OPENAI_API_KEY``, takes as long as the calls do, and refuses to run in CI.
"""

import asyncio
import base64
import contextlib
import json
import os
import threading
import time
from pathlib import Path

from braintrust.integrations.livekit_agents.test_realtime_helpers import LiveCassette


CASSETTES = Path(__file__).parent / "cassettes" / "latest"
CHUNK_SECONDS = 0.02
REPLAY_CHUNK_SECONDS = 0.1

LOOKUP_ORDER = {
    "type": "function",
    "name": "lookup_order",
    "description": "Look up the delivery status of a fictional demo order.",
    "parameters": {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
}
INSTRUCTIONS = (
    "You are a phone agent for a fictional demo store. Speak English. Keep each reply to one or two short sentences. "
    "Delegate every order question to the backend, and wait for its answer before giving a status."
)


class Scenario:
    """One scripted call: its configuration, and how the application reacts to events."""

    name = ""
    audio_format = {"type": "audio/pcm", "rate": 24000}
    delegation: dict = {}
    # Seconds of input audio between the last awaited event and the close command.
    linger = 6.0

    def __init__(self):
        # Set once the scripted exchange is over and the call can wind down.
        self.finished = False

    @property
    def session(self):
        return {
            "model": "gpt-live-1.2",
            "instructions": INSTRUCTIONS,
            "audio": {"format": self.audio_format, "output": {"voice": "marin"}},
            "delegation": self.delegation,
        }

    @property
    def bytes_per_second(self):
        return self.audio_format["rate"] * (2 if self.audio_format["type"] == "audio/pcm" else 1)

    @property
    def silence(self):
        return b"\0" if self.audio_format["type"] == "audio/pcm" else b"\xff"

    def speech(self):
        return (CASSETTES / f"live-order.{'pcm' if self.audio_format['type'] == 'audio/pcm' else 'pcmu'}").read_bytes()

    def react(self, event):
        """Commands to send for a server event, as ``(connection helper, arguments)``."""
        return []


class Hosted(Scenario):
    """OpenAI runs the backend, which searches the web and calls a function."""

    name = "live-hosted"
    # Long enough for periodic usage reports, which arrive about every 15 seconds.
    linger = 24.0

    def __init__(self):
        super().__init__()
        self.answered = False

    delegation = {
        "type": "responses",
        "responses": {
            "model": "gpt-6-luna",
            "instructions": (
                "For an order question, first run exactly one web_search for 'national postal holidays', then call "
                "lookup_order. After its result, answer in one short sentence."
            ),
            "tools": [{"type": "web_search"}, LOOKUP_ORDER],
        },
    }

    def react(self, event):
        inner = getattr(event, "event", None) or {}
        item = inner.get("item") or {}
        if inner.get("type") == "response.output_item.done" and item.get("type") == "function_call":
            output = json.dumps({"order_id": "DMO1042", "status": "in_transit", "delivery": "Friday"})
            result = {"type": "function_call_output", "call_id": item["call_id"], "output": output}
            return [("response.item.create", {"item": result}), ("response.create", {})]
        if inner.get("type") == "response.output_item.done" and item.get("type") == "message":
            self.answered = True
        if inner.get("type") == "response.completed" and self.answered:
            self.finished = True
        return []


class Client(Scenario):
    """The application runs the backend, and also sends one command OpenAI rejects."""

    name = "live-client"
    audio_format = {"type": "audio/pcmu", "rate": 8000}
    delegation = {"type": "client"}

    def react(self, event):
        if event.type != "session.delegation.created" or self.finished:
            return []
        self.finished = True
        delegation = event.delegation.id
        return [
            (
                "session.thinking.append",
                {"content": "Checking the order system.", "delegation_id": delegation, "event_id": "context_1"},
            ),
            (
                "session.commentary.append",
                {"content": "Order DMO1042 arrives on Friday.", "delegation_id": delegation},
            ),
            # Only a session with Responses delegation accepts this.
            ("response.create", {"event_id": "rejected_1"}),
        ]


class Refused(Scenario):
    """OpenAI refuses the session configuration."""

    name = "live-refused"
    delegation = {"type": "client"}

    @property
    def session(self):
        return {**super().session, "model": "gpt-live-does-not-exist"}


class Tape(LiveCassette):
    """The shared cassette, plus connection failures that a recording can't provoke.

    ``drop_when`` closes the TCP connection without a WebSocket close once a
    recorded server event matches. The next connection replays from the start.
    """

    def __init__(self, scenario, *, drop_when=None, early_close=False):
        super().__init__(CASSETTES / f"{scenario.name}.json", route="plugin", early_close=early_close)
        self.drop_when = drop_when
        self.dropped_connections = 0

    async def _deliver(self, entry):
        await super()._deliver(entry)
        if self.drop_when is not None and self.drop_when(entry["message"]):
            self.drop_when = None
            # Let the client read what it was sent first.
            await asyncio.sleep(0.1)
            self.request.transport.abort()
            raise ConnectionAbortedError

    async def _connect(self, request):
        self.request = request
        result = await super()._connect(request)
        if isinstance(self.error, ConnectionAbortedError):
            self.error = None
            self.dropped_connections += 1
            self.index = self.audio_bytes = 0
        return result

    async def __aexit__(self, *exc):
        if self.dropped_connections and self.index == 0:
            # The application did not reconnect, so the rest is never played.
            self.index = len(self.events)
        await super().__aexit__(*exc)


@contextlib.contextmanager
def serving(tape):
    """Run the cassette server on its own thread, so sync clients can block."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    def run(coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, loop).result(30)

    try:
        run(tape.__aenter__())
        try:
            yield tape
        finally:
            run(tape.__aexit__(None, None, None))
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        loop.close()


class Call:
    """What the application saw and sent during one call."""

    def __init__(self, scenario, *, on_event=None):
        self.scenario = scenario
        self.realtime = os.getenv("BRAINTRUST_LIVEKIT_RECORD_REALTIME") == "1"
        self.on_event = on_event
        self.chunk_bytes = int(scenario.bytes_per_second * (CHUNK_SECONDS if self.realtime else REPLAY_CHUNK_SECONDS))
        self.events = []
        self.sent_audio = bytearray()
        self.started = False
        self.over = False

    @property
    def types(self):
        return [event.type for event in self.events]

    def received_audio(self):
        return b"".join(
            base64.b64decode(event.delta) for event in self.events if event.type == "session.output_audio.delta"
        )

    def _see(self, event):
        self.events.append(event)
        if self.on_event is not None:
            self.on_event(event)
        if event.type == "session.started":
            self.started = True
        return self.scenario.react(event)

    def _ends(self, event):
        # A session that OpenAI refuses never starts, so it never closes either.
        return event.type == "session.closed" or (event.type == "error" and not self.started)

    def _chunks(self):
        """Yield input audio, then ``None`` when it is time to close, paced by the recording's own clock."""
        speech = self.scenario.silence * (self.scenario.bytes_per_second // 2) + self.scenario.speech()
        origin = time.monotonic()
        finished_at = None
        while not self.over:
            position = len(self.sent_audio)
            if self.scenario.finished and finished_at is None:
                finished_at = position
            if (
                finished_at is not None
                and position - finished_at >= self.scenario.linger * self.scenario.bytes_per_second
            ):
                yield None, 0
                return
            chunk = speech[position : position + self.chunk_bytes]
            chunk += self.scenario.silence * (self.chunk_bytes - len(chunk))
            due = origin + position / self.scenario.bytes_per_second
            yield chunk, max(0.0, due - time.monotonic()) if self.realtime else 0.0005

    @staticmethod
    def _command(connection, path):
        target = connection
        for name in path.split("."):
            target = getattr(target, name)
        return target

    def _sent(self, chunk):
        self.sent_audio += chunk
        return base64.b64encode(chunk).decode()

    def run(self, manager):
        """Drive a sync connection: one thread sends while this one receives."""
        with manager as connection:
            self.connection = connection
            self.start()
            try:
                for event in connection:
                    for path, arguments in self._see(event):
                        self._command(connection, path)(**arguments)
                    if self._ends(event):
                        break
            finally:
                self.over = True
                self.speaker.join(10)

    def start(self):
        """Start the call, or start it again on a connection the SDK reopened."""
        self.scenario = type(self.scenario)()
        self.started = False
        self.sent_audio = bytearray()
        self.connection.session.start(session=self.scenario.session)
        self.speaker = threading.Thread(target=self._speak, args=(self.scenario,), daemon=True)
        self.speaker.start()

    def _speak(self, scenario):
        # A dropped connection ends the thread; the receiver reports it.
        with contextlib.suppress(Exception):
            while not self.started and not self.over:
                time.sleep(0.001)
            for chunk, delay in self._chunks():
                time.sleep(delay)
                if chunk is None:
                    self.connection.session.close()
                    return
                if scenario is not self.scenario:
                    return
                self.connection.session.input_audio.append(audio=self._sent(chunk))

    async def arun(self, manager):
        """Drive an async connection: separate tasks send and receive."""
        async with manager as connection:

            async def speak():
                while not self.started:
                    await asyncio.sleep(0.001)
                for chunk, delay in self._chunks():
                    await asyncio.sleep(delay)
                    if chunk is None:
                        await connection.session.close()
                        return
                    await connection.session.input_audio.append(audio=self._sent(chunk))

            commands = []

            async def receive():
                async for event in connection:
                    # Keep receiving while a command is being sent.
                    for path, arguments in self._see(event):
                        commands.append(asyncio.create_task(self._command(connection, path)(**arguments)))
                    if self._ends(event):
                        break

            await connection.session.start(session=self.scenario.session)
            speaker = asyncio.create_task(speak())
            try:
                await asyncio.wait_for(asyncio.create_task(receive()), 150)
            finally:
                self.over = True
                speaker.cancel()
                await asyncio.gather(speaker, *commands, return_exceptions=True)
