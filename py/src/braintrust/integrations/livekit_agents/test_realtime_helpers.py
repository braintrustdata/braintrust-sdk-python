"""Real aiohttp WebSocket protocol recording/replay, local to LiveKit tests."""

import asyncio
import base64
import json
import os
import re
from pathlib import Path

import aiohttp
from aiohttp import web


class RealtimeCassette:
    def __init__(self, path: Path, *, late_transcript=False, burst=False, operation=None):
        self.path = path
        self.operation = operation
        self.record = os.getenv("BRAINTRUST_LIVEKIT_RECORD_REALTIME") == "1"
        if self.record and os.getenv("CI", "").lower() == "true":
            raise RuntimeError("Realtime recording is disabled in CI")
        self.events = [] if self.record else json.loads(path.read_text())
        self.generated_samples = {}
        for entry in self.events:
            message = entry["message"]
            if entry["direction"] == "receive" and message["type"] == "response.output_audio.delta":
                identifier = message["item_id"]
                self.generated_samples[identifier] = (
                    self.generated_samples.get(identifier, 0) + len(base64.b64decode(message["delta"])) // 2
                )
        self.audio_bytes = 0
        self.index = 0
        self.ids = {}
        self.error = None
        self.late_transcript = late_transcript
        self.burst = burst
        self.response_audio_gate = 0
        self.held = []
        self.client = None
        self.runner = None

    async def __aenter__(self):
        app = web.Application()
        app.router.add_get("/v1/" + (self.operation or "realtime"), self._connect)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.base_url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1"
        return self

    async def __aexit__(self, *_):
        await self.runner.cleanup()
        if self.record:
            self.path.write_text(json.dumps(self.events, separators=(",", ":")) + "\n")
        if self.error is not None:
            raise self.error

    def _match(self, actual, expected, key=""):
        if isinstance(expected, dict):
            assert isinstance(actual, dict)
            if expected.get("type") == "conversation.item.truncate":
                # Playback progress is client-local and varies under replay.
                # Keep identity strict and bound it by the real generated PCM.
                position = actual["audio_end_ms"]
                assert type(position) is int and 0 <= position <= self.generated_samples[expected["item_id"]] / 24 + 1
                actual = {name: value for name, value in actual.items() if name != "audio_end_ms"}
                expected = {name: value for name, value in expected.items() if name != "audio_end_ms"}
            assert actual.keys() == expected.keys(), (actual.keys(), expected.keys())
            for name, value in expected.items():
                self._match(actual[name], value, name)
        elif isinstance(expected, list):
            assert len(actual) == len(expected)
            for a, b in zip(actual, expected):
                self._match(a, b)
        elif isinstance(expected, str) and key in ("event_id", "id", "client_event_id"):
            assert actual == self.ids.setdefault(expected, actual)
        else:
            assert actual == expected, (key, actual, expected)

    def _remap(self, obj):
        if isinstance(obj, dict):
            return {key: self._remap(value) for key, value in obj.items()}
        if isinstance(obj, list):
            return [self._remap(value) for value in obj]
        return self.ids.get(obj, obj) if isinstance(obj, str) else obj

    async def _pump(self):
        while self.index < len(self.events):
            entry = self.events[self.index]
            message = entry["message"]
            gate = entry["audio_bytes"]
            if self.burst and entry["direction"] == "receive":
                if message["type"] == "response.created":
                    self.response_audio_gate = gate
                elif message["type"].startswith("response.") or (
                    message["type"].startswith("conversation.item.")
                    and message.get("item", {}).get("role") == "assistant"
                ):
                    gate = self.response_audio_gate
            if entry["direction"] == "send" or gate > self.audio_bytes:
                break
            self.index += 1
            message = self._remap(entry["message"])
            if self.late_transcript and message["type"] == "conversation.item.input_audio_transcription.completed":
                self.held.append(message)
                continue
            await self.client.send_json(message)
            if message["type"] == "response.done":
                for held in self.held:
                    await self.client.send_json(held)
                self.held.clear()

    async def _connect(self, request):
        self.client = web.WebSocketResponse()
        await self.client.prepare(request)
        try:
            if self.record:
                await self._record(request)
            else:
                await self._pump()
                async for item in self.client:
                    if item.type != aiohttp.WSMsgType.TEXT:
                        continue
                    message = json.loads(item.data)
                    if message["type"] in ("input_audio_buffer.append", "input_audio"):
                        data = message["audio"]
                        self.audio_bytes += len(data) * 3 // 4 - (len(data) - len(data.rstrip("=")))
                    else:
                        entry = self.events[self.index]
                        assert entry["direction"] == "send", (message["type"], entry["message"]["type"])
                        self._match(message, entry["message"])
                        self.index += 1
                    await self._pump()
        except Exception as error:
            self.error = error
            await self.client.close()
        return self.client

    async def _record(self, request):
        if self.operation:
            from livekit.agents.inference._utils import get_default_inference_url

            url = get_default_inference_url().replace("https://", "wss://") + "/" + self.operation
            query = dict(request.query)
            authorization = request.headers["Authorization"]
        else:
            url = "wss://api.openai.com/v1/realtime"
            query = (
                {"intent": "transcription"}
                if request.query.get("intent") == "transcription"
                else {"model": request.query["model"]}
            )
            authorization = "Bearer " + self.recording_key()
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(
                url,
                params=query,
                headers={"Authorization": authorization},
            ) as upstream:

                async def caller():
                    async for item in self.client:
                        if item.type != aiohttp.WSMsgType.TEXT:
                            continue
                        message = json.loads(item.data)
                        if message["type"] in ("input_audio_buffer.append", "input_audio"):
                            data = message["audio"]
                            self.audio_bytes += len(data) * 3 // 4 - (len(data) - len(data.rstrip("=")))
                        else:
                            self.events.append(
                                {"direction": "send", "audio_bytes": self.audio_bytes, "message": message}
                            )
                        await upstream.send_str(item.data)

                async def provider():
                    async for item in upstream:
                        if item.type == aiohttp.WSMsgType.TEXT:
                            message = json.loads(item.data)
                            if isinstance(message.get("session"), dict):
                                message["session"].pop("client_secret", None)
                            self.events.append(
                                {"direction": "receive", "audio_bytes": self.audio_bytes, "message": message}
                            )
                            await self.client.send_json(message)

                tasks = [asyncio.create_task(caller()), asyncio.create_task(provider())]
                try:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    def recording_key():
        return _secret("BRAINTRUST_LIVEKIT_RECORD_KEY_FILE", "OPENAI_API_KEY")

    def inference_credentials(self):
        if not self.record:
            return {"api_key": "test-key", "api_secret": "test-secret"}
        # Read LiveKit Cloud credentials from a file so they never replace the
        # local test server's LIVEKIT_API_KEY/SECRET in the environment.
        return {
            "api_key": _secret(
                "BRAINTRUST_LIVEKIT_INFERENCE_KEY_FILE", "LIVEKIT_INFERENCE_API_KEY", "LIVEKIT_API_KEY"
            ),
            "api_secret": _secret(
                "BRAINTRUST_LIVEKIT_INFERENCE_KEY_FILE", "LIVEKIT_INFERENCE_API_SECRET", "LIVEKIT_API_SECRET"
            ),
        }


def _secret(file_variable, *names):
    """Read a recording credential from the environment or a dotenv-style file, never logging it."""
    if file_variable not in os.environ:
        for name in names:
            if os.environ.get(name):
                return os.environ[name]
        raise RuntimeError(f"No recording credential configured; set {names[0]} or {file_variable}")
    text = Path(os.environ[file_variable]).read_text()
    for name in names:
        found = re.search(rf"^(?:export\s+)?{name}\s*=\s*(.+)$", text, re.M)
        if found is not None:
            return found[1].strip().strip("\"'")
    raise RuntimeError(f"No recording credential configured in {file_variable}")


# Keys that could carry credentials if a provider ever echoed them. They are
# removed before anything is persisted.
_SECRET_KEYS = frozenset({"client_secret", "authorization", "api_key", "api-key", "token", "access_token"})
# Account-scoped identifiers in GPT-Live backend response snapshots, and opaque
# encrypted reasoning. Values are replaced so the payload shape stays real.
_REDACTED = {
    "user": "user-redacted",
    "prompt_cache_key": "redacted",
    "safety_identifier": "redacted",
    "encrypted_content": "redacted",
}


def _sanitize(value):
    if isinstance(value, dict):
        return {
            key: _REDACTED[key] if key in _REDACTED and item else _sanitize(item)
            for key, item in value.items()
            if key.lower() not in _SECRET_KEYS
        }
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    return value


class LiveCassette(RealtimeCassette):
    """GPT-Live ``/live/sessions`` WebSocket recording and replay.

    GPT-Live streams output audio continuously, silence included. Server events
    are released in recorded order once the client has sent at least as much
    input audio as when they were recorded, and never ahead of a recorded client
    event. Client events must match the recording, with event IDs remapped.
    Input audio is counted, not stored: replay feeds the committed PCM files.

    Relaxations are counted so tests can bound them: ``forced`` lists server
    events a client event released ahead of their input-audio gate (type and
    byte deficit). An early close lists client events with no later recorded
    counterpart in ``skipped``, and the recorded server and client events it
    jumped over in ``dropped`` and ``jumped``. ``delivered`` keeps the non-audio
    server events actually sent.
    """

    def __init__(self, path: Path, *, route: str, early_close=False, drop_final_report=False, partial_usage=False):
        assert route in ("plugin", "inference")
        self.route = route
        # Replay perturbation: accept session.close before the recorded point by
        # skipping to the recorded close and its final session.closed.
        self.early_close = early_close
        self.drop_final_report = drop_final_report
        self.partial_usage = partial_usage
        self.skipped = []
        self.dropped = []
        self.jumped = []
        self.forced = []
        self.delivered = []
        super().__init__(path, operation="live/sessions")
        for entry in self.events:
            if "silence_bytes" in entry:
                entry["message"]["delta"] = base64.b64encode(bytes(entry.pop("silence_bytes"))).decode()

    @staticmethod
    def compact(events):
        """Store exact digital silence as a byte count; ``__init__`` restores it losslessly."""
        for entry in events:
            message = entry["message"]
            if message.get("type") == "session.output_audio.delta" and message.get("delta"):
                data = base64.b64decode(message["delta"])
                if not any(data):
                    entry["silence_bytes"] = len(data)
                    message["delta"] = ""
        return events

    async def _pump(self):
        while self.index < len(self.events):
            entry = self.events[self.index]
            if entry["direction"] == "send" or entry["audio_bytes"] > self.audio_bytes:
                break
            self.index += 1
            await self._deliver(entry)

    async def _deliver(self, entry):
        message = self._remap(entry["message"])
        if self.drop_final_report and message["type"] == "session.closed":
            self.dropped.append(message["type"])
            await self.client.close(code=1011)
            return
        if self.partial_usage and message["type"] == "session.usage.updated":
            message["usage"] = {**message["usage"], "paused_seconds": 0.25}
        elif self.partial_usage and message["type"] == "session.closed":
            # A sparse final report retains the last valid active-plus-standby
            # total. Also exercise an explicitly zero or omitted standby field.
            message["usage"] = {"paused_seconds": 0} if self.route == "plugin" else {}
        await self.client.send_json(message)
        if message["type"] != "session.output_audio.delta":
            self.delivered.append(message)

    @staticmethod
    def _input_bytes(message):
        if message.get("type") != "session.input_audio.append":
            return None
        data = message.get("audio", "")
        return len(data) * 3 // 4 - (len(data) - len(data.rstrip("=")))

    async def _connect(self, request):
        self.client = web.WebSocketResponse()
        await self.client.prepare(request)
        try:
            if self.route == "inference":
                assert request.query.get("model"), "LiveKit Inference must select a model in the query"
                self.query_model = request.query["model"]
            if self.record:
                await self._record_live(request)
            else:
                await self._pump()
                async for item in self.client:
                    if item.type != aiohttp.WSMsgType.TEXT:
                        continue
                    message = json.loads(item.data)
                    if (count := self._input_bytes(message)) is not None:
                        self.audio_bytes += count
                    else:
                        if self.early_close:
                            # Closing early also reorders the client's last
                            # events: match the next recorded one of this type,
                            # and ignore events the recording has no later
                            # counterpart for (the server never answers those).
                            found = next(
                                (
                                    index
                                    for index in range(self.index, len(self.events))
                                    if self.events[index]["direction"] == "send"
                                    and self.events[index]["message"]["type"] == message["type"]
                                ),
                                None,
                            )
                            if found is None:
                                self.skipped.append(message["type"])
                                await self._pump()
                                continue
                            for entry in self.events[self.index : found]:
                                if entry["direction"] == "receive":
                                    self.dropped.append(entry["message"]["type"])
                                else:
                                    self.jumped.append(entry["message"]["type"])
                            self.index = found
                        # The client acted after these server events in the
                        # recording; its own timing may run slightly ahead of
                        # the input-audio gate, so release them first.
                        while self.index < len(self.events) and self.events[self.index]["direction"] == "receive":
                            entry = self.events[self.index]
                            if entry["audio_bytes"] > self.audio_bytes:
                                self.forced.append((entry["message"]["type"], entry["audio_bytes"] - self.audio_bytes))
                            self.index += 1
                            await self._deliver(entry)
                        assert self.index < len(self.events), ("unexpected client event", message["type"])
                        entry = self.events[self.index]
                        assert entry["direction"] == "send", (message["type"], entry["message"]["type"])
                        self._match(message, entry["message"])
                        self.index += 1
                        if message["type"] == "session.close":
                            # A closing client stops sending audio; the final
                            # usage and session.closed follow the close itself.
                            self.audio_bytes = float("inf")
                    await self._pump()
                    if self.index >= len(self.events):
                        break
        except Exception as error:
            self.error = error
        finally:
            await self.client.close()
        return self.client

    async def __aexit__(self, *exc):
        if self.record:
            self.compact(self.events)
        if not self.record and self.error is None and self.index < len(self.events):
            remaining = self.events[self.index]
            self.error = AssertionError(
                f"unused recorded traffic at {self.index}: {remaining['direction']} {remaining['message']['type']}"
            )
        await super().__aexit__(*exc)

    async def _record_live(self, request):
        if self.route == "inference":
            from livekit.agents.inference._utils import get_default_inference_url

            url = get_default_inference_url().replace("https://", "wss://").rstrip("/") + "/live/sessions"
            query = {"model": request.query["model"]}
            # The client signed a short-lived token with the recording credentials.
            headers = {
                name: value
                for name, value in request.headers.items()
                if name.lower() == "authorization" or name.lower().startswith("x-livekit-")
            }
        else:
            url = "wss://api.openai.com/v1/live/sessions"
            query = {}
            headers = {"Authorization": "Bearer " + self.recording_key()}
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(url, params=query, headers=headers) as upstream:

                async def caller():
                    async for item in self.client:
                        if item.type != aiohttp.WSMsgType.TEXT:
                            continue
                        message = json.loads(item.data)
                        if (count := self._input_bytes(message)) is not None:
                            self.audio_bytes += count
                        else:
                            self.events.append(
                                {"direction": "send", "audio_bytes": self.audio_bytes, "message": _sanitize(message)}
                            )
                        await upstream.send_str(item.data)

                async def provider():
                    async for item in upstream:
                        if item.type == aiohttp.WSMsgType.TEXT:
                            message = json.loads(item.data)
                            self.events.append(
                                {
                                    "direction": "receive",
                                    "audio_bytes": self.audio_bytes,
                                    "message": _sanitize(message),
                                }
                            )
                            await self.client.send_str(item.data)

                tasks = [asyncio.create_task(caller()), asyncio.create_task(provider())]
                try:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
