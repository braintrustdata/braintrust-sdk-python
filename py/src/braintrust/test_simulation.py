import asyncio
import builtins
import io
import json
import multiprocessing
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from http.client import parse_headers
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import aiohttp
import braintrust
import pytest
import requests
from braintrust import simulation
from braintrust.api._transport import HTTPConnection
from braintrust.span_identifier_v3 import SpanObjectTypeV3
from braintrust.span_identifier_v4 import SpanComponentsV4
from requests.adapters import HTTPAdapter


USER = "00000000-0000-4000-8000-000000000002"
CONNECTION = "00000000-0000-4000-8000-000000000003"
# Upper bound for steps that should finish promptly. Loaded Windows runners can
# stall loopback setup for seconds, so this only bounds a hang and never paces a test.
LIVENESS = 30


@pytest.mark.parametrize(
    "error",
    [
        ModuleNotFoundError("No module named 'aiohttp'", name="aiohttp"),
        ModuleNotFoundError("No module named 'yarl'", name="yarl"),
        ModuleNotFoundError("Missing extension", name="aiohttp._http_parser"),
        ModuleNotFoundError("No module named 'aiohttp'"),
        ImportError("dlopen failed: incompatible architecture", name="aiohttp"),
    ],
)
def test_simulate_conversation_transport_import_failure(monkeypatch, error):
    install = 'python -m pip install "braintrust[simulation]"'
    assert install in (braintrust.simulate_conversation.__doc__ or "")
    original_import = builtins.__import__

    def import_with_failure(name, *args, **kwargs):
        if name == "aiohttp":
            raise error
        return original_import(name, *args, **kwargs)

    prepare = Mock(side_effect=AssertionError("unexpected lookup"))
    launch = Mock(side_effect=AssertionError("unexpected launch"))
    monkeypatch.setattr(simulation, "_prepare", prepare)
    monkeypatch.setattr(simulation, "_start", launch)
    monkeypatch.setattr(builtins, "__import__", import_with_failure)
    with pytest.raises(ImportError) as caught:
        asyncio.run(
            braintrust.simulate_conversation(
                user=braintrust.get_simulated_user(USER, {}),
                agent="Order support",
                connection=braintrust.simulation_connection_info(slug="saved-connection"),
                hooks=Mock(),
                pacing="realtime",
            )
        )

    prepare.assert_not_called()
    launch.assert_not_called()
    if isinstance(error, ModuleNotFoundError) and error.name == "aiohttp":
        assert install in str(caught.value)
        assert caught.value.__cause__ is error
    else:
        assert caught.value is error
        assert install not in str(caught.value)
        # An explicit "raise error" would insert a second transport frame.
        frames = [frame.name for frame in traceback.extract_tb(caught.value.__traceback__)]
        assert frames.count("_simulation_transport") == 1
        assert frames[-1] == "import_with_failure"


def diagnostics(error):
    # Python 3.10 creates a new CancelledError when retrieving a cancelled
    # task's result and chains the annotated original exception as its context.
    messages = []
    while error is not None:
        messages.extend([str(error), *getattr(error, "__notes__", [])])
        error = error.__context__
    return " ".join(messages)


def event_bytes(snapshot):
    return b"event: conversation\ndata: " + json.dumps(snapshot).encode() + b"\n\n"


def stream_response(data):
    response = requests.Response()
    response.status_code = 200
    response.headers["Content-Type"] = "text/event-stream; charset=utf-8"
    response.raw = io.BytesIO(data) if isinstance(data, bytes) else data
    return response


@pytest.fixture
def request_events(monkeypatch):
    """Feed the adapter fault scenarios into the real frame and field parsers."""

    @asynccontextmanager
    async def events(client, path):
        try:
            response = client.get(path + "/events", stream=True)
        except requests.exceptions.ChunkedEncodingError as error:
            raise aiohttp.ClientPayloadError("dropped stream") from error
        except requests.ConnectionError as error:
            raise aiohttp.ClientConnectionError("stream unavailable") from error
        try:
            response.raise_for_status()

            async def chunks():
                for chunk in response.iter_content(chunk_size=512):
                    yield chunk

            yield chunks()
        finally:
            response.close()

    monkeypatch.setattr(simulation, "_event_chunks", events)


def test_saved_voice_call(monkeypatch, request_events):
    project = "demo"
    persona = {
        "id": USER,
        "project_id": project,
        "name": "Shopper",
        "instructions": "{{order}}",
        "goal": "Deprecated saved behavior",
        "voice": {"type": "cascade", "persona": {"voice": "emma"}},
    }
    destination = {"type": "livekit", "server_url": "wss://example.test", "agent_name": "worker"}
    config = {
        "project_id": project,
        "name": "staging",
        "id": CONNECTION,
        "_xact_id": "42",
        "function_type": "task",
        "function_data": {"type": "conversation", "config": {"agent": destination}},
    }
    monkeypatch.setenv("SIMULATION_PROJECT_ID", project)
    with pytest.raises(ValueError, match="UUID"):
        braintrust.get_simulated_user("shopper", {})
    monkeypatch.setenv("LIVEKIT_AGENT_NAME", "worker")
    monkeypatch.setenv("LIVEKIT_URL", destination["server_url"])
    client = Mock()
    client.session.auth = None
    client.session.trust_env = False
    monkeypatch.setattr(simulation, "SimulationHTTPConnection", lambda *args, **kwargs: client)
    client.post.return_value.status_code = 200
    monkeypatch.setattr(simulation, "_authenticated_connection", lambda state: client)

    def get(path, params=None, timeout=None, **kwargs):
        if path.endswith("/events"):
            return stream_response(event_bytes({"status": "succeeded", "output": {"reason": "finished"}}))
        response = Mock()
        if path.startswith("/v1/experiment/"):
            body = {"project_id": project}
        elif path == "/v1/project/demo":
            body = {"id": project, "name": "demo"}
        elif path.endswith("/simulated_user/" + USER):
            body = persona
        elif path.endswith("/run"):
            body = {"status": "succeeded", "output": {"reason": "finished"}}
        else:
            assert params is not None
            rows = [config]
            body = {"objects": [] if "starting_after" in params else rows}
        response.json.return_value = body
        return response

    client.get.side_effect = get
    client.post.return_value.json.return_value = {"conversation_id": "run"}
    hooks = Mock()
    parent = SpanComponentsV4(
        SpanObjectTypeV3.EXPERIMENT,
        object_id="00000000-0000-0000-0000-000000000001",
        row_id="row",
        span_id="span",
        root_span_id="trace",
    ).to_str()
    hooks.span.export.return_value = parent
    args: dict[str, Any] = dict(
        user=braintrust.get_simulated_user(USER, {"order": "123"}),
        agent="Support",
        connection=braintrust.simulation_connection_info(via={"livekit": {"connection": "staging"}}),
        pacing="realtime",
        hooks=hooks,
    )
    with pytest.raises(ValueError):
        asyncio.run(braintrust.simulate_conversation(**{**args, "pacing": "accelerated"}))
    client.post.assert_not_called()
    assert asyncio.run(braintrust.simulate_conversation(**args)) == {"reason": "finished"}
    body = client.post.call_args.kwargs["json"]
    assert body == {
        "function_id": CONNECTION,
        "project_id": "demo",
        "parent": parent,
        "version": "42",
        "input": {
            "scenario": {"order": "123"},
            "simulated_user": {
                "name": "Shopper",
                "instructions": "{{order}}",
                "voice": {"type": "cascade", "persona": {"voice": "emma"}},
            },
        },
    }
    second = {**config, "id": "f2", "slug": "second", "name": "same agent elsewhere", "_xact_id": "43"}
    config["slug"] = "first"
    saved_get = client.get.side_effect

    def both(path, params=None, **kwargs):
        if path == "/v1/function":
            assert params is not None
            result = Mock()
            if "slug" not in params:
                return saved_get(path, params=params, **kwargs)
            result.json.return_value = {
                "objects": [row for row in (config, second) if row.get("slug") == params["slug"]]
            }
            return result
        return saved_get(path, params=params, **kwargs)

    client.get.side_effect = both
    for slug, label, function, version in [
        ("first", "New label", CONNECTION, "42"),
        ("second", "New label", "f2", "43"),
    ]:
        asyncio.run(
            braintrust.simulate_conversation(
                **{**args, "connection": braintrust.simulation_connection_info(slug=slug), "agent": label}
            )
        )
        body = client.post.call_args.kwargs["json"]
        assert (body["function_id"], body["version"]) == (function, version)
        assert "agent" not in body and hooks.span.log.call_args.kwargs["metadata"]["agent"] == label

    for field in ("project_id", "id"):
        with monkeypatch.context() as patch:
            patch.setitem(persona, field, "different")
            with pytest.raises(ValueError, match="Saved user identity"):
                asyncio.run(braintrust.simulate_conversation(**args))

    def direct(path, **kwargs):
        if path == "/v1/function/" + CONNECTION:
            response = Mock()
            response.json.return_value = config
            return response
        return saved_get(path, **kwargs)

    client.get.side_effect = direct
    args["connection"] = braintrust.simulation_connection_info(id=CONNECTION)
    for key, invalid in [
        ("id", "unexpected"),
        ("project_id", "other"),
        ("function_type", "scorer"),
        ("function_data", {"type": "conversation", "config": {"agent": {"type": "websocket"}}}),
        ("_xact_id", ""),
    ]:
        with monkeypatch.context() as patch:
            patch.setitem(config, key, invalid)
            with pytest.raises(ValueError):
                asyncio.run(braintrust.simulate_conversation(**args))
    assert client.post.call_count == 3
    monkeypatch.setenv("SIMULATION_PROJECT_ID", "other")
    with pytest.raises(ValueError, match="project ID"):
        asyncio.run(braintrust.simulate_conversation(**args))
    monkeypatch.setenv("SIMULATION_PROJECT_ID", project)
    monkeypatch.setenv("LIVEKIT_AGENT_NAME", "other")
    config["function_data"]["config"]["initiator"] = "simulated_user"
    monkeypatch.delenv("LIVEKIT_URL")
    asyncio.run(braintrust.simulate_conversation(**args))
    assert client.post.call_args.kwargs["json"] == {**body, "function_id": CONNECTION, "version": "42"}
    assert client.post.call_count == 4
    assert sum(c.args[0] == "/v1/function/" + CONNECTION for c in client.get.call_args_list) == 6


@pytest.mark.parametrize("matches", [[], [1, 2]])
def test_ambiguous_or_missing_selection(matches):
    with pytest.raises(ValueError, match="Expected one match"):
        simulation._unique(matches, "staging")


@pytest.fixture
def launch(monkeypatch, request_events):
    auth = HTTPConnection("https://example.invalid")
    auth.make_long_lived()
    auth.set_token("synthetic")
    body = {"project_id": "project", "function_id": "function"}
    monkeypatch.setattr(simulation, "_prepare", lambda *args: (auth, body, 2))
    monkeypatch.setattr(simulation, "_POLL", 0.001)
    # Cleanup normally confirms within a few polls. A tight window lets a slow
    # runner time out before the terminal poll; only timeout cases shorten it.
    monkeypatch.setattr(simulation, "_CLEANUP", LIVENESS)
    calls = []

    def run(handler, span=None):
        def send(adapter, request, **kwargs):
            method = request.method
            path = request.url.split(".invalid")[1]
            calls.append((method, path))
            status, data = handler(method, path)
            if path.endswith("/events") and status == 200:
                return stream_response(event_bytes(data) if isinstance(data, dict) else data)
            r = requests.Response()
            r.status_code = status
            r._content = json.dumps(data).encode()
            r._content_consumed = True
            return r

        monkeypatch.setattr(HTTPAdapter, "send", send)
        return simulation.simulate_conversation(
            user=get_user(),
            agent="Support",
            connection=braintrust.simulation_connection_info(via={"livekit": {"connection": "foo"}}),
            hooks=Mock(span=span or Mock()),
            pacing="realtime",
        )

    yield run, calls
    auth.close()


def get_user():
    return braintrust.get_simulated_user(USER, {})


def test_never_replays_unknown_launch(launch):
    run, calls = launch

    def lost(*args):
        raise requests.ReadTimeout("synthetic")

    with pytest.raises(RuntimeError, match="acknowledgement unknown for project"):
        asyncio.run(run(lost))
    assert calls == [("POST", "/conversations")]


@pytest.mark.parametrize(
    "failure", ["get", "http", "snapshot", "span", "deny", "cleanup_exception", "cleanup_timeout"]
)
def test_known_run_cleanup(launch, monkeypatch, failure):
    run, calls = launch
    if failure == "cleanup_timeout":
        monkeypatch.setattr(simulation, "_CLEANUP", 0.025)
    cancelled = False
    polls = 0

    def server(method, path):
        nonlocal cancelled, polls
        if path == "/conversations":
            return 200, {"conversation_id": "owned"}
        if path.endswith("cancel"):
            cancelled = True
            if failure == "deny":
                return 403, {}
            if failure == "cleanup_exception":
                raise requests.ConnectionError("cleanup failed")
            return 200, {"status": "cancelling"}
        if cancelled:
            polls += 1
            return 200, {"status": "cancelling" if polls == 1 or failure == "cleanup_timeout" else "canceled"}
        if failure == "snapshot":
            return 200, {"status": "garbage"}
        if failure == "http":
            return 503, {}
        raise requests.ConnectionError("observe failed")

    span = Mock()
    if failure == "span":
        span.log.side_effect = LookupError("span failed")
    kind = {"span": LookupError, "snapshot": ValueError, "http": requests.HTTPError}.get(
        failure, requests.ConnectionError
    )
    with pytest.raises(kind) as caught:
        asyncio.run(run(server, span))
    detail = " ".join(getattr(caught.value, "__notes__", []) or list(map(str, caught.value.args)))
    assert "owned" in detail
    assert cancelled
    if failure in ("deny", "cleanup_exception", "cleanup_timeout"):
        assert "unconfirmed" in detail
    else:
        assert polls == 2 and "canceled" in detail
    if failure == "get":
        assert calls[:3] == [
            ("POST", "/conversations"),
            ("GET", "/conversations/owned/events"),
            ("GET", "/conversations/owned"),
        ]


@pytest.mark.parametrize(
    "snapshot,expected",
    [
        ({"status": "failed", "error": "backend failure"}, "backend failure"),
        ({"status": "succeeded", "output": {"recording_error": "encoder"}}, "Recording failed"),
    ],
)
def test_terminal_failure(launch, snapshot, expected):
    run, calls = launch
    with pytest.raises(RuntimeError, match=expected):
        asyncio.run(run(lambda method, path: (200, {"conversation_id": "owned"} if method == "POST" else snapshot)))
    assert len(calls) == 2


@pytest.mark.parametrize("phase", ["lookup", "post", "timeout"])
def test_interrupted_start(launch, monkeypatch, phase):
    run, calls = launch
    entered = threading.Event()
    release = threading.Event()
    prepare = simulation._prepare

    def lookup(*args):
        if phase == "lookup":
            entered.set()
            assert release.wait(1)
        auth, body, _ = prepare(*args)
        return auth, body, 0 if phase == "timeout" else 1

    monkeypatch.setattr(simulation, "_prepare", lookup)
    monkeypatch.setattr(simulation, "_FINALIZATION", 0.04 if phase == "timeout" else 1.0)

    def server(method, path):
        if path == "/conversations":
            entered.set()
            assert release.wait(1)
            return 200, {"conversation_id": "late"}
        return 200, {"status": "canceled" if method == "GET" else "cancelling"}

    async def scenario():
        task = asyncio.create_task(run(server))
        assert await asyncio.to_thread(entered.wait, 1)
        if phase != "timeout":
            task.cancel()
        await asyncio.sleep(0.08 if phase == "timeout" else 0.01)
        release.set()
        with pytest.raises(TimeoutError if phase == "timeout" else asyncio.CancelledError) as caught:
            await task
        if phase != "lookup":
            assert "late" in diagnostics(caught.value)

    asyncio.run(scenario())
    if phase == "lookup":
        assert not calls
    else:
        assert ("POST", "/conversations/late/cancel") in calls and calls[-1] == ("GET", "/conversations/late")


def test_lookup_timeout_prevents_launch(launch, monkeypatch):
    run, calls = launch
    release = threading.Event()
    original = simulation._prepare

    def lookup(*args):
        assert release.wait(1)
        return original(*args)

    monkeypatch.setattr(simulation, "_prepare", lookup)
    monkeypatch.setattr(simulation, "_SETUP", 0.01)

    async def scenario():
        try:
            with pytest.raises(asyncio.TimeoutError):
                await run(lambda *args: (200, {}))
        finally:
            release.set()

    asyncio.run(scenario())
    assert calls == []


def test_event_stream_parser_and_completion(launch):
    run, calls = launch
    # Long UTF-8 data spans multiple request chunks; multiline data and comments
    # exercise the same SSE parser used by streamed SDK function invocation.
    data = (
        b": heartbeat\r\n\r\nevent: other\ndata: ignored\n\n"
        + event_bytes({"status": "running"})
        + b'id: 5\r\nevent: conversation\r\ndata: {"status":"succeeded",\r\ndata: "output":'
        + json.dumps({"text": "é" * 700}, ensure_ascii=False).encode()
        + b"}\r\n\r\n"
    )
    result = asyncio.run(run(lambda method, path: (200, {"conversation_id": "owned"} if method == "POST" else data)))
    assert result == {"text": "é" * 700}
    assert calls == [("POST", "/conversations"), ("GET", "/conversations/owned/events")]


@pytest.mark.parametrize("fault", ["eof", "disconnect"])
def test_lost_stream_recovers_existing_run(launch, fault):
    run, calls = launch

    def server(method, path):
        if method == "POST":
            return 200, {"conversation_id": "owned"}
        if path.endswith("/events"):
            if fault == "disconnect":
                raise requests.exceptions.ChunkedEncodingError("dropped")
            return 200, event_bytes({"status": "running"})
        return (
            (200, {"status": "running"}) if len(calls) == 3 else (200, {"status": "succeeded", "output": {"ok": True}})
        )

    assert asyncio.run(run(server)) == {"ok": True}
    assert calls == [
        ("POST", "/conversations"),
        ("GET", "/conversations/owned/events"),
        ("GET", "/conversations/owned"),
        ("GET", "/conversations/owned"),
    ]


def test_error_event_cleans_up(launch):
    run, calls = launch

    def server(method, path):
        if path == "/conversations":
            return 200, {"conversation_id": "owned"}
        if path.endswith("/events"):
            return 200, b'event: error\ndata: "subscription failed"\n\n'
        return 200, {"status": "cancelling" if method == "POST" else "canceled"}

    with pytest.raises(RuntimeError, match="subscription failed"):
        asyncio.run(run(server))
    assert calls[-2:] == [("POST", "/conversations/owned/cancel"), ("GET", "/conversations/owned")]


def test_dropped_stream_recovery_obeys_deadline(launch, monkeypatch):
    run, calls = launch
    prepare = simulation._prepare
    monkeypatch.setattr(simulation, "_prepare", lambda *args: (*prepare(*args)[:2], 0))
    monkeypatch.setattr(simulation, "_FINALIZATION", 0.05)
    cancelled = False

    def server(method, path):
        nonlocal cancelled
        if path == "/conversations":
            return 200, {"conversation_id": "owned"}
        if path.endswith("/events"):
            return 200, b""
        if path.endswith("/cancel"):
            cancelled = True
        return 200, {"status": "canceled" if cancelled else "running"}

    with pytest.raises(TimeoutError):
        asyncio.run(run(server))
    assert cancelled and calls.count(("POST", "/conversations")) == 1
    assert calls[-1] == ("GET", "/conversations/owned")


@pytest.mark.parametrize(
    "tail",
    [
        b'event: conversation\ndata: {"stat',
        event_bytes({"status": "succeeded", "output": {"wrong": True}}).rstrip(b"\n") + b"\n",
        b'event: conversation\ndata: {"text":"\xe2\x82',
    ],
)
@pytest.mark.parametrize("ending", ["eof", "disconnect"])
def test_unterminated_tail_recovers_by_id(launch, tail, ending):
    class LostAfterBytes(io.BytesIO):
        def read(self, size=-1):
            chunk = super().read(size)
            if not chunk:
                raise aiohttp.ClientPayloadError("connection lost after partial event")
            return chunk

    run, calls = launch

    def server(method, path):
        if method == "POST":
            return 200, {"conversation_id": "owned"}
        if path.endswith("/events"):
            data = event_bytes({"status": "running"}) + tail
            return 200, data if ending == "eof" else LostAfterBytes(data)
        return 200, {"status": "succeeded", "output": {"verified": True}}

    assert asyncio.run(run(server)) == {"verified": True}
    assert calls == [
        ("POST", "/conversations"),
        ("GET", "/conversations/owned/events"),
        ("GET", "/conversations/owned"),
    ]


def test_framed_bad_json_cleans_up(launch):
    run, calls = launch

    def server(method, path):
        if path == "/conversations":
            return 200, {"conversation_id": "owned"}
        if path.endswith("/events"):
            return 200, b'event: conversation\ndata: {"stat\n\n'
        return 200, {"status": "cancelling" if method == "POST" else "canceled"}

    with pytest.raises(json.JSONDecodeError):
        asyncio.run(run(server))
    assert calls[-2:] == [("POST", "/conversations/owned/cancel"), ("GET", "/conversations/owned")]


def test_mixed_newlines_and_split_utf8():
    async def chunks():
        for byte in 'event: conversation\rdata: {"text":"café"}\r\n\r'.encode():
            yield bytes([byte])

    async def read():
        return [frame async for frame in simulation._complete_frames(chunks())]

    [frame] = asyncio.run(read())
    [event] = list(simulation.SSEClient([frame]).events())
    assert event.event == "conversation" and json.loads(event.data) == {"text": "café"}


@pytest.mark.parametrize("peer", ["withhold_headers", "trickle_headers", "trickle_comments", "stall_body"])
@pytest.mark.parametrize("interrupt", ["cancel", "deadline"])
def test_loopback_subscription_interrupt(monkeypatch, peer, interrupt):
    readers = []
    threads = []
    subscribe = simulation._subscribe

    async def track_reader(*args):
        readers.append(asyncio.current_task())
        threads.append(threading.current_thread())
        return await subscribe(*args)

    monkeypatch.setattr(simulation, "_subscribe", track_reader)

    async def scenario():
        entered = asyncio.Event()
        disconnected = asyncio.Event()
        release = asyncio.Event()
        calls = []
        launch_bodies = []
        handlers = set()

        async def serve(reader, writer):
            handler = asyncio.current_task()
            handlers.add(handler)
            try:
                request = await reader.readuntil(b"\r\n\r\n")
                request_line, header_bytes = request.split(b"\r\n", 1)
                method, path, _ = request_line.decode().split()
                headers = parse_headers(io.BytesIO(header_bytes))
                # Closing with an unread POST body can reset the Windows socket.
                request_body = await reader.readexactly(int(headers.get("Content-Length", "0")))
                if path == "/conversations":
                    launch_bodies.append(json.loads(request_body))
                calls.append((method, path))
                if path.endswith("/events"):
                    if peer == "trickle_headers":
                        writer.write(b"HTTP/1.1 200 OK\r\nX-Pending: ")
                    if peer in ("trickle_comments", "stall_body"):
                        writer.write(
                            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                        )
                    await writer.drain()
                    entered.set()
                    eof = asyncio.create_task(reader.read(1))
                    try:
                        while not eof.done():
                            if peer.startswith("trickle"):
                                writer.write(b" " if peer == "trickle_headers" else b":\n\n")
                                await writer.drain()
                            await asyncio.wait([eof], timeout=0.01)
                        assert await eof == b""
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        eof.cancel()
                        await asyncio.gather(eof, return_exceptions=True)
                    disconnected.set()
                    await release.wait()
                    return
                body = (
                    {"conversation_id": "owned"}
                    if path == "/conversations"
                    else {"status": "cancelling" if method == "POST" else "canceled"}
                )
                data = json.dumps(body).encode()
                writer.write(
                    b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: "
                    + str(len(data)).encode()
                    + b"\r\n\r\n"
                    + data
                )
                await writer.drain()
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except ConnectionResetError:
                    pass
                handlers.discard(handler)

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            auth = HTTPConnection(f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
            auth.session.trust_env = False
            auth.set_token("synthetic")
            monkeypatch.setattr(
                simulation, "_prepare", lambda *args: (auth, {"project_id": "p", "function_id": "f"}, 0)
            )
            # The deadline starts at launch, before the subscription opens. A short real
            # budget let a slow runner expire it before the reader connected. Keep it out
            # of reach and advance the simulation clock past it once the peer is attached.
            finalization = 3600
            skew = 0.0
            monkeypatch.setattr(simulation, "_FINALIZATION", finalization)
            monkeypatch.setattr(
                simulation, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + skew, sleep=time.sleep)
            )
            task = asyncio.create_task(
                simulation.simulate_conversation(
                    user=get_user(),
                    agent="demo",
                    connection=braintrust.simulation_connection_info(via={"livekit": {"connection": "unused"}}),
                    hooks=Mock(),
                    pacing="realtime",
                )
            )
            connected = asyncio.create_task(entered.wait())
            try:
                done, _ = await asyncio.wait({connected, task}, timeout=LIVENESS, return_when=asyncio.FIRST_COMPLETED)
                if task in done:
                    task.result()
                    pytest.fail("simulation finished before the subscription was interrupted")
                assert connected in done, f"subscriber did not connect; server received {calls!r}"
                if interrupt == "cancel":
                    task.cancel()
                else:
                    skew = finalization
                # Stay below the 15s stream read timeout, which would end a stalled
                # reader by itself and hide an interrupt that never reached it.
                done, _ = await asyncio.wait([task], timeout=10)
                assert task in done, "owner did not finish while subscriber peer remained open"
                with pytest.raises(asyncio.CancelledError if interrupt == "cancel" else TimeoutError) as error:
                    task.result()
                assert "owned: canceled" in diagnostics(error.value)
                await asyncio.wait_for(disconnected.wait(), LIVENESS)
                [reader] = readers
                assert reader.done() and reader.get_loop().is_closed()
                assert (
                    await asyncio.wait_for(asyncio.wrap_future(owners.submit(threading.current_thread)), LIVENESS)
                    is threads[0]
                )
                assert calls == [
                    ("POST", "/conversations"),
                    ("GET", "/conversations/owned/events"),
                    ("POST", "/conversations/owned/cancel"),
                    ("GET", "/conversations/owned"),
                ]
                assert launch_bodies == [{"project_id": "p", "function_id": "f"}]
            finally:
                release.set()
                server.close()
                for handler in list(handlers):
                    handler.cancel()
                await asyncio.gather(*list(handlers), return_exceptions=True)
                connected.cancel()
                task.cancel()
                await asyncio.gather(connected, task, return_exceptions=True)
                auth.close()

    with ThreadPoolExecutor(1) as owners:
        monkeypatch.setattr(simulation, "_OWNERS", owners)
        asyncio.run(scenario())
    [owner_thread] = threads
    assert not owner_thread.is_alive()


def test_effective_persona_is_per_row():
    voice = {"type": "cascade", "persona": {"voice": "emma"}, "max_turns": 4}
    saved = {"name": "Shopper", "goal": "Find {{day}}", "instructions": "Speak briefly", "voice": voice}
    overrides = {"instructions": "Ask politely", "voice": {**voice, "persona": {"voice": "noah"}}}
    facts = {"nested": {"day": "Friday"}}
    user = braintrust.get_simulated_user(USER, facts=facts, overrides=overrides)
    overrides["voice"]["persona"]["voice"] = "oliver"
    facts["nested"]["day"] = "Monday"
    assert user.facts["nested"]["day"] == "Friday"
    config = simulation._effective_persona(saved, user.overrides)
    assert config["instructions"] == "Ask politely"
    assert "goal" not in config
    assert config["voice"]["persona"]["voice"] == "noah"
    assert simulation._effective_persona(saved, {})["instructions"] == "Speak briefly"
    assert saved["instructions"] == "Speak briefly" and voice["persona"]["voice"] == "emma"


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": "x"},
        {"project_id": "x"},
        {"token": "x"},
        {"goal": "deprecated"},
        {"instructions": None},
        {"voice": {"type": "realtime", "max_turns": 2}},
        {"voice": {"type": "cascade", "persona": {"voice": "emma", "key": "secret"}}},
    ],
)
def test_invalid_override_is_rejected_before_lookup(overrides):
    with pytest.raises(ValueError):
        braintrust.get_simulated_user(USER, {}, overrides=overrides)


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"slug": ""},
        {"slug": 4},
        {"id": "name"},
        {"id": USER, "slug": "name"},
        {"id": USER, "via": {}},
        {"via": {"livekit": {"connection": "x"}}, "slug": "x"},
    ],
)
def test_connection_requires_one_selector(value):
    with pytest.raises(ValueError):
        braintrust.simulation_connection_info(**value)


def test_public_simulation_exports():
    assert vars(braintrust)["simulate_conversation"] is vars(simulation)["simulate_conversation"]
    assert not hasattr(braintrust, "simulate")
    assert not hasattr(simulation, "simulate")
    assert braintrust.simulation_connection_info is simulation.simulation_connection_info
    assert not hasattr(braintrust, "connect")
    assert not hasattr(simulation, "connect")


def test_connection_slug_exact_keyed_request():
    client = Mock()
    client.session.auth = None
    client.session.trust_env = False
    correct = {
        "project_id": "p",
        "id": "f",
        "name": "support-staging",
        "slug": "livekit-1",
        "function_type": "task",
        "function_data": {"type": "conversation", "config": {"agent": {"type": "livekit"}}},
    }
    other = {**correct, "project_id": "other", "id": "other"}

    def select(slug, rows):
        client.reset_mock()
        client.get.return_value.json.return_value = {"objects": rows}
        client.get.side_effect = [client.get.return_value]
        try:
            return simulation._resolve_connection(client, "p", braintrust.simulation_connection_info(slug=slug))
        finally:
            client.get.assert_called_once_with(
                "/v1/function",
                params={"project_id": "p", "slug": slug},
                timeout=simulation._REQUEST,
                allow_redirects=False,
            )

    assert select("livekit-1", [correct]) == correct
    for slug, rows in [
        ("livekit-1", []),
        ("livekit-1", [other]),
        ("livekit-1", [correct, other]),
        ("support-staging", [correct]),
        ("f", [correct]),
        ("livekit-1", [correct, correct]),
        ("livekit-1", [{**correct, "function_type": "scorer"}]),
        ("livekit-1", [{**correct, "function_data": {"type": "conversation", "config": {"modality": "text"}}}]),
    ]:
        with pytest.raises(ValueError):
            select(slug, rows)


@pytest.mark.parametrize(
    "mode", ["success", "invalid_request", "forbidden", "timeout", "redirect", "server", "invalid_ack"]
)
def test_persistent_creation_single_send(monkeypatch, mode):
    project = "00000000-0000-4000-8000-000000000001"
    persona = {
        "name": "shopper",
        "instructions": "ask",
        "voice": {"type": "cascade", "persona": {"voice": "emma"}},
    }
    row = {
        **persona,
        "goal": "legacy",
        "id": "00000000-0000-4000-8000-000000000002",
        "org_id": project,
        "project_id": project,
        "created": "2026-01-01T00:00:00Z",
    }
    calls = []
    monkeypatch.setattr(simulation._internal_get_global_state(), "login", lambda: None)
    auth = HTTPConnection("https://example.test")
    auth.set_token("test")
    monkeypatch.setattr(simulation._internal_get_global_state(), "api_conn", lambda: auth)

    def send(adapter, request, **kwargs):
        calls.append(request)
        assert adapter.max_retries.total == 0
        assert request.method == "POST" and request.path_url == f"/v1/project/{project}/simulated_user"
        assert json.loads(request.body) == persona
        if mode == "timeout":
            raise requests.ReadTimeout()
        response = requests.Response()
        response.status_code = {"forbidden": 403, "redirect": 307, "server": 500}.get(mode, 200)
        response.request = request
        response.url = request.url
        response.headers["Location"] = "https://example.test/replay"
        response._content = json.dumps({} if mode == "invalid_ack" else row).encode()
        return response

    monkeypatch.setattr(HTTPAdapter, "send", send)
    if mode == "invalid_request":
        with pytest.raises(ValueError):
            asyncio.run(braintrust.create_simulated_user(project_id=project, **persona, goal="legacy"))
        assert calls == []
        return
    op = braintrust.create_simulated_user(project_id=project, **persona)
    if mode == "success":
        assert asyncio.run(op) == row
    elif mode == "forbidden":
        with pytest.raises(requests.HTTPError):
            asyncio.run(op)
    else:
        with pytest.raises(RuntimeError, match="acknowledgement unknown"):
            asyncio.run(op)
    assert len(calls) == 1


def test_uuid_reuse_concurrent_rows(monkeypatch):
    uid = "00000000-0000-4000-8000-000000000002"
    project = "project"
    saved = {
        "project_id": project,
        "id": uid,
        "name": "Shopper",
        "goal": "Find day",
        "instructions": "Ask",
        "voice": {"type": "cascade", "persona": {"voice": "emma"}},
    }
    connection = {
        "id": "f",
        "_xact_id": "42",
        "function_data": {"config": {"agent": {"agent_name": "x", "server_url": "x"}}},
    }
    parent = SpanComponentsV4(
        SpanObjectTypeV3.EXPERIMENT, object_id=uid, row_id="row", span_id="span", root_span_id="trace"
    ).to_str()
    monkeypatch.setattr(simulation, "_authenticated_connection", lambda state: None)
    monkeypatch.setattr(simulation, "_resolve_connection", lambda *args: connection)
    monkeypatch.setenv("LIVEKIT_AGENT_NAME", "x")
    monkeypatch.setenv("LIVEKIT_URL", "x")
    monkeypatch.delenv("SIMULATION_PROJECT", raising=False)
    monkeypatch.delenv("SIMULATION_PROJECT_ID", raising=False)

    def get(client, path):
        return {
            f"/v1/experiment/{uid}": {"project_id": project},
            f"/v1/project/{project}": {"id": project, "name": "P"},
            f"/v1/project/{project}/simulated_user/{uid}": saved,
        }[path]

    monkeypatch.setattr(simulation, "_get", get)
    user = braintrust.get_simulated_user(uid, {"nested": []})

    span = Mock()
    span.export.return_value = parent

    def prepare(_):
        return simulation._prepare(user, braintrust.simulation_connection_info(slug="s"), span)[1]["input"]

    with ThreadPoolExecutor(2) as pool:
        a, b = list(pool.map(prepare, range(2)))
    a["scenario"]["nested"].append("changed")
    a["simulated_user"]["voice"]["persona"]["voice"] = "noah"
    assert b["scenario"] == user.facts == {"nested": []}
    assert b["simulated_user"]["voice"] == saved["voice"] == {"type": "cascade", "persona": {"voice": "emma"}}
    saved["project_id"] = "other"
    with pytest.raises(ValueError, match="identity"):
        prepare(0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_voice_rejected_before_authentication(monkeypatch, bad):
    login = Mock(side_effect=AssertionError("invalid persona reached login"))
    send = Mock(side_effect=AssertionError("invalid persona reached HTTP"))
    monkeypatch.setattr(simulation._internal_get_global_state(), "login", login)
    monkeypatch.setattr(HTTPAdapter, "send", send)
    voice = {"type": "cascade", "persona": {"voice": "emma"}, "ambience": {"scene": "office", "offset_db": bad}}
    with pytest.raises(ValueError, match=r"voice\.ambience\.offset_db"):
        braintrust.get_simulated_user(USER, {}, overrides={"voice": voice})
    with pytest.raises(ValueError, match=r"voice\.ambience\.offset_db"):
        asyncio.run(
            braintrust.create_simulated_user(
                project_id="00000000-0000-4000-8000-000000000001", name="shopper", instructions="ask", voice=voice
            )
        )
    login.assert_not_called()
    send.assert_not_called()


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf"), object(), "cycle"])
def test_invalid_scenario_before_lookup(monkeypatch, invalid):
    if invalid == "cycle":
        invalid = []
        invalid.append(invalid)
    facts = {"order": {"private-marker": [invalid]}}
    auth = Mock(side_effect=AssertionError("unexpected login"))
    send = Mock(side_effect=AssertionError("unexpected HTTP"))
    monkeypatch.setattr(simulation, "_authenticated_connection", auth)
    monkeypatch.setattr(HTTPAdapter, "send", send)
    with pytest.raises(ValueError, match="scenario") as caught:
        braintrust.get_simulated_user(USER, facts)
    assert "private-marker" not in str(caught.value)
    user = get_user()
    user.facts.update(facts)
    with pytest.raises(ValueError, match="scenario"):
        asyncio.run(
            braintrust.simulate_conversation(
                user=user,
                connection=braintrust.simulation_connection_info(slug="s"),
                agent="A",
                hooks=Mock(),
                pacing="realtime",
            )
        )
    auth.assert_not_called()
    send.assert_not_called()


def test_request_encoding_failure_and_unreadable_acknowledgement(monkeypatch):
    client = HTTPConnection("https://example.invalid")
    body = {"project_id": "p", "function_id": "f", "input": {"scenario": {"private": float("nan")}}}
    reply = requests.Response()
    reply.status_code = 200
    reply._content = b"invalid acknowledgement"
    send = Mock(return_value=reply)
    monkeypatch.setattr(HTTPAdapter, "send", send)
    try:
        with pytest.raises(ValueError, match="launch body"):
            simulation._start(client, body)
        send.assert_not_called()
        body["input"]["scenario"]["private"] = 1
        with pytest.raises(RuntimeError, match="acknowledgement unknown"):
            simulation._start(client, body)
        send.assert_called_once()
    finally:
        client.close()


def test_owner_admission_and_eval_timeout(launch, monkeypatch):
    run, _ = launch
    first = threading.Event()
    release = threading.Event()
    submissions = []
    original_prepare = simulation._prepare

    def prepare(*args):
        auth, body, _ = original_prepare(*args)
        return auth, body, 3 if not submissions else 0.18

    monkeypatch.setattr(simulation, "_prepare", prepare)
    monkeypatch.setattr(simulation, "_FINALIZATION", 0.03)
    starts = []
    windows = []
    observe = simulation._observe

    def observed(client, path, deadline, stop):
        windows.append(deadline - starts[-1])
        return observe(client, path, deadline, stop)

    monkeypatch.setattr(simulation, "_observe", observed)

    def server(method, path):
        if path == "/conversations":
            starts.append(simulation.time.monotonic())
            return 200, {"conversation_id": str(len(starts))}
        if path == "/conversations/1/events":
            first.set()
            assert release.wait(3)
        return 200, {"status": "succeeded", "output": {"ok": True}}

    async def scenario():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
        held = asyncio.create_task(run(server))
        try:
            while not first.is_set():
                await asyncio.sleep(0.005)
            assert await asyncio.wait_for(asyncio.to_thread(lambda: True), 0.5)
            queued = asyncio.create_task(run(server))
            while len(submissions) < 2:
                await asyncio.sleep(0.005)
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued

            async def task(input):
                return await run(server)

            with pytest.raises(asyncio.TimeoutError, match="Evaluator timed out"):
                await braintrust.EvalAsync(
                    "offline", data=[{"input": 1}], task=task, scores=[], no_send_logs=True, timeout=0.08
                )
            following = asyncio.create_task(run(server))
            while len(submissions) < 4:
                await asyncio.sleep(0.005)
            await asyncio.sleep(0.22)
            assert len(starts) == 1
        finally:
            release.set()
            await asyncio.gather(held, return_exceptions=True)
        assert await following == {"ok": True}

    with ThreadPoolExecutor(1) as owners:
        submit = owners.submit

        def enqueue(*args):
            submissions.append(True)
            return submit(*args)

        monkeypatch.setattr(owners, "submit", enqueue)
        monkeypatch.setattr(simulation, "_OWNERS", owners)
        asyncio.run(asyncio.wait_for(scenario(), 5))
    assert len(submissions) == 4
    assert len(starts) == 2 and len(windows) == 2
    assert windows[1] == pytest.approx(0.21, abs=0.025)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_first_simulation_after_fork_uses_child_worker(launch, monkeypatch):
    # Route the synthetic peer directly. macOS system proxy discovery is unsafe after fork.
    monkeypatch.setenv("no_proxy", "example.invalid")
    run, calls = launch

    def server(method, path):
        if path == "/conversations":
            return 200, {"conversation_id": "owned"}
        return 200, {"status": "succeeded", "output": {"pid": os.getpid()}}

    def run_once():
        calls.clear()
        assert asyncio.run(run(server)) == {"pid": os.getpid()}
        assert calls == [("POST", "/conversations"), ("GET", "/conversations/owned/events")]

    run_once()  # Warm an owner and close the parent's event loop before forking.
    child = multiprocessing.get_context("fork").Process(target=run_once)
    child.start()
    try:
        child.join(timeout=5)
        assert child.exitcode == 0, "first child simulation hung or failed"
    finally:
        if child.is_alive():
            child.kill()
        child.join()
        child.close()
