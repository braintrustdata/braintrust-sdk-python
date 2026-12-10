"""Persistence-time redaction for the two hosted Simulation API cassettes."""

import gzip
import json
import os
import re
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit
from uuid import UUID

import pytest

from .span_identifier_v3 import SpanObjectTypeV3
from .span_identifier_v4 import SpanComponentsV4


ORIGIN = "https://simulation.invalid"
PROJECT, USER, ORG, EXPERIMENT, FUNCTION, CONVERSATION = (str(UUID(int=i)) for i in range(1, 7))
PARENT = SpanComponentsV4(
    SpanObjectTypeV3.EXPERIMENT, object_id=EXPERIMENT, row_id="row", span_id="span", root_span_id="span"
).to_str()


def select(obj, *keys):
    return {key: obj[key] for key in keys if key in obj}


class Recording:
    """Keep fields used by the SDK. Map identities before they reach VCR's YAML serializer."""

    def __init__(self, project, slug=None):
        self.originals = {PROJECT: project}
        if slug is not None:
            self.bind("saved-livekit", slug)
        self.turns = {}

    def bind(self, placeholder, value):
        if placeholder in self.originals and self.originals[placeholder] != value:
            raise ValueError("Inconsistent recording identity")
        # Distinct native UUIDs must remain distinct across the wire.
        if placeholder in (PROJECT, USER, ORG, EXPERIMENT, FUNCTION, CONVERSATION) and any(
            self.originals.get(other) == value
            for other in (PROJECT, USER, ORG, EXPERIMENT, FUNCTION, CONVERSATION)
            if other != placeholder
        ):
            raise ValueError("Recording identity collision")
        self.originals[placeholder] = value
        return placeholder

    def expected(self, placeholder, value):
        if placeholder not in self.originals or self.originals[placeholder] != value:
            raise ValueError("Unexpected recording identity")
        return placeholder

    def alias(self, obj, key, placeholder):
        if obj.get(key) is not None:
            obj[key] = self.bind(placeholder, obj[key])

    def uri(self, method, url):
        if url.fragment:
            raise ValueError("Unexpected simulation URI fragment")
        parts = [unquote(part) for part in url.path.split("/")]
        if parts == ["", "v1", "function"] and method == "GET":
            try:
                params = parse_qsl(url.query, keep_blank_values=True, strict_parsing=True)
            except ValueError:
                raise ValueError("Invalid saved connection query") from None
            if sorted(k for k, _ in params) != ["project_id", "slug"]:
                raise ValueError("Unexpected saved connection query")
            return (
                ORIGIN
                + "/v1/function?"
                + urlencode(
                    [(k, self.expected(PROJECT if k == "project_id" else "saved-livekit", v)) for k, v in params]
                )
            )
        if url.query:
            raise ValueError("Unexpected simulation URI components")
        if method == "GET" and len(parts) == 4 and parts[:3] == ["", "v1", "experiment"]:
            parts[3] = self.expected(EXPERIMENT, parts[3])
        elif method == "GET" and len(parts) == 4 and parts[:3] == ["", "v1", "function"]:
            parts[3] = self.expected(FUNCTION, parts[3])
        elif parts[:3] == ["", "v1", "project"] and len(parts) >= 4:
            parts[3] = self.expected(PROJECT, parts[3])
            if method == "GET" and len(parts) == 6 and parts[4] == "simulated_user":
                parts[5] = self.expected(USER, parts[5])
            elif not ((len(parts) == 4 and method == "GET") or (parts[4:] == ["simulated_user"] and method == "POST")):
                raise ValueError("Unexpected project recording endpoint")
        elif method == "GET" and len(parts) == 4 and parts[0:2] == ["", "conversations"] and parts[3] == "events":
            parts[2] = self.expected(CONVERSATION, parts[2])
        elif not (method == "POST" and parts == ["", "conversations"]):
            raise ValueError("Unexpected simulation recording endpoint")
        return ORIGIN + "/".join(parts)

    def redact_event(self, line):
        if not line.startswith("data:"):
            if line.strip() and not re.fullmatch(r"(?:event: conversation|id: [0-9]+|:)", line.rstrip("\r\n")):
                raise ValueError("Unexpected simulation SSE frame")
            return line
        data = select(json.loads(line[5:]), "conversation_id", "version", "status", "output")
        if "conversation_id" in data:
            data["conversation_id"] = self.expected(CONVERSATION, data["conversation_id"])
        output = data.get("output")
        if output is not None:
            data["output"] = select(output, "transcript", "reason")
            for turn in data["output"].get("transcript", []):
                keep = select(turn, "id", "speaker", "text")
                turn.clear()
                turn.update(keep)
                if "id" in turn:
                    turn["id"] = self.turns.setdefault(turn["id"], str(UUID(int=100 + len(self.turns))))
        return "data: " + json.dumps(data) + line[len(line.rstrip("\r\n")) :]

    def scrub(self, request, response):
        url = urlsplit(request.uri)
        path = url.path
        request.uri = self.uri(request.method, url)
        raw = response["body"]["string"]
        if isinstance(raw, bytes):
            raw = (gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw).decode()
        if path.endswith("/events"):
            body = "".join(self.redact_event(line) for line in raw.splitlines(keepends=True))
        else:
            data = json.loads(raw)
            if "/simulated_user" in path:
                data = select(data, "id", "project_id", "org_id", "created", "name", "instructions", "goal", "voice")
                self.alias(data, "id", USER)
                self.alias(data, "org_id", ORG)
                self.alias(data, "project_id", PROJECT)
            elif "/experiment/" in path:
                data = select(data, "id", "project_id")
                self.alias(data, "id", EXPERIMENT)
                self.alias(data, "project_id", PROJECT)
            elif "/project/" in path:
                data = select(data, "id", "name")
                self.alias(data, "id", PROJECT)
                self.alias(data, "name", "example project")
            elif path.endswith("/function") or path.startswith("/v1/function/"):
                if path.endswith("/function"):
                    (row,) = data["objects"]
                else:
                    row = data
                row = select(row, "id", "project_id", "function_type", "slug", "_xact_id", "function_data")
                self.alias(row, "id", FUNCTION)
                self.alias(row, "project_id", PROJECT)
                self.alias(row, "slug", "saved-livekit")
                self.alias(row, "_xact_id", "7")
                definition = select(row["function_data"], "type", "config")
                config = select(definition["config"], "initiator", "modality", "timeout_seconds", "agent")
                agent = select(config["agent"], "type", "agent_name", "server_url")
                self.alias(agent, "agent_name", "worker")
                self.alias(agent, "server_url", "wss://agent.invalid")
                config["agent"] = agent
                definition["config"] = config
                row["function_data"] = definition
                data = {"objects": [row]} if path.endswith("/function") else row
            elif path.endswith("/conversations"):
                data = select(data, "conversation_id")
                self.alias(data, "conversation_id", CONVERSATION)
            else:
                raise ValueError("Unexpected simulation recording endpoint")
            body = json.dumps(data)
        if request.body:
            payload = json.loads(request.body)
            if path == "/conversations":
                for key, placeholder in (("project_id", PROJECT), ("function_id", FUNCTION), ("parent", PARENT)):
                    payload[key] = self.expected(placeholder, payload[key])
                if "version" in payload:
                    payload["version"] = self.expected("7", payload["version"])
            request.body = json.dumps(payload).encode()
        request.headers = {k: v for k, v in request.headers.items() if k.lower() in {"content-type", "accept"}}
        response["headers"] = {k: v for k, v in response["headers"].items() if k.lower() == "content-type"}
        response["body"] = {"string": body.encode()}
        return request, response


@contextmanager
def capture_live_stream(cassette):
    """Record precisely the chunks consumed by the SDK, without waiting for peer EOF."""
    from vcr.stubs import aiohttp_stubs

    pending = []
    original = aiohttp_stubs.record_response

    async def record_response(active, request, response):
        if active is not cassette or request.method != "GET" or not urlsplit(request.uri).path.endswith("/events"):
            return await original(active, request, response)
        stream = response.content
        chunks = bytearray()

        class Reader:
            def __getattr__(self, name):
                return getattr(stream, name)

            async def iter_any(self):
                async for chunk in stream.iter_any():
                    chunks.extend(chunk)
                    yield chunk

        response.content = Reader()
        pending.append((request, response.status, response.reason, response.headers["Content-Type"], chunks))

    with patch.object(aiohttp_stubs, "record_response", record_response):
        yield
    for request, code, message, media_type, chunks in pending:
        cassette.append(
            request,
            {
                "status": {"code": code, "message": message},
                "headers": {"Content-Type": [media_type]},
                "body": {"string": bytes(chunks)},
            },
        )


def check_redaction(path, secrets):
    """Inspect decoded fields as well as headers; reject unexpected identifiers or links."""
    import yaml

    ids = {PROJECT, USER, ORG, EXPERIMENT, FUNCTION, CONVERSATION}
    for exchange in yaml.safe_load(path.read_bytes())["interactions"]:
        request, response = exchange["request"], exchange["response"]
        assert set(map(str.lower, request["headers"])) <= {"content-type", "accept"}
        assert set(map(str.lower, response["headers"])) == {"content-type"}
        assert urlsplit(request["uri"]).netloc == "simulation.invalid"
        body = response["body"]["string"]
        if isinstance(body, bytes):
            body = body.decode()
        if urlsplit(request["uri"]).path.endswith("/events"):
            for line in body.splitlines():
                if line.startswith("data:"):
                    for turn in (json.loads(line[5:]).get("output") or {}).get("transcript", []):
                        assert 100 <= UUID(turn["id"]).int < 1000
                        ids.add(turn["id"])
        fields = "\n".join([request["uri"], request["body"] or "", body])
        if any(secret in fields for secret in secrets):
            raise ValueError("Private recording configuration found in cassette")
        if re.search(
            r"(?i)bearer |cookie:|x-amz-|x-goog-|signature=|access_token|(?:https?|wss?)://(?!simulation\.invalid\b|agent\.invalid\b)|[\w.+-]+@[\w.-]+\.[a-z]+",
            fields,
        ):
            raise ValueError("Unexpected credential, address or URL in cassette")
        for value in re.findall(r"(?i)\b[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}\b", fields):
            if value not in ids:
                raise ValueError("Unmapped identifier in cassette")


class RecordingPublication:
    """Publish only after pytest has reported both tests, including their teardown."""

    def __init__(self, module_id):
        self.required = {
            module_id + "::" + name for name in ("test_create_simulated_user_replay", "test_saved_simulation_replay")
        }
        self.passed = set()
        self.ready = []
        self.cleaned = False

    def pytest_runtest_logreport(self, report):
        if report.nodeid in self.required and report.passed:
            self.passed.add((report.nodeid, report.when))

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_sessionfinish(self, session):
        # Run the other session-finish hooks first. An exception raised at
        # yield propagates before any file replacement.
        result = yield
        required = {(name, phase) for name in self.required for phase in ("setup", "call", "teardown")}
        if session.exitstatus == 0 and self.passed == required and self.cleaned and len(self.ready) == 2:
            self.install()
        return result

    def install(self):
        (first, target), (second, other) = self.ready
        with TemporaryDirectory(dir=target.parent) as tmp:
            work = Path(tmp)
            shutil.copy2(first, work / "first")
            shutil.copy2(second, work / "second")
            prior = work / "prior"
            if target.exists():
                shutil.copy2(target, prior)
            os.replace(work / "first", target)
            try:
                os.replace(work / "second", other)
            except BaseException:
                if prior.exists():
                    os.replace(prior, target)
                else:
                    target.unlink()
                raise
