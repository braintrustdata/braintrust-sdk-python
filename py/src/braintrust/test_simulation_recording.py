"""Loopback-only tests for the recording instrument. No hosted fixtures are generated."""

import asyncio
import inspect
from contextlib import closing, suppress
from types import SimpleNamespace

import pytest
import requests
from vcr.cassette import Cassette

from . import simulation
from ._test_simulation_recording import capture_live_stream


@pytest.mark.parametrize("cancel", [False, True], ids=["terminal-before-eof", "cancel-with-peer-open"])
def test_record_in_progress_stream(vcr, tmp_path, cancel, monkeypatch):
    if "before_save_interaction" not in inspect.signature(Cassette).parameters:
        pytest.skip("Live recording requires VCR.py with before_save_interaction")

    async def exercise():
        sent, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        consumed = asyncio.Event()
        original = simulation._complete_frames

        async def frames(chunks):
            async for frame in original(chunks):
                consumed.set()
                yield frame

        monkeypatch.setattr(simulation, "_complete_frames", frames)
        first = b':\n\nevent: conversation\ndata: {"status":"running"}\n\n'
        last = b'event: conversation\ndata: {"status":"failed"}\n\n'

        async def peer(reader, writer):
            try:
                await reader.readuntil(b"\r\n\r\n")
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
                writer.write(first)
                if not cancel:
                    writer.write(last)
                await writer.drain()
                sent.set()
                # EOF stays under test control, even after SDK cancellation.
                await release.wait()
            finally:
                writer.close()
                with suppress(ConnectionResetError):
                    await writer.wait_closed()
                closed.set()

        server = await asyncio.start_server(peer, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            with closing(requests.Session()) as session:
                client = SimpleNamespace(
                    base_url=f"http://127.0.0.1:{port}", session=session, stream_proxy=None, stream_ssl=True
                )
                with vcr.use_cassette(str(tmp_path / "loopback"), record_mode="all") as tape:
                    with capture_live_stream(tape):
                        observer = asyncio.create_task(simulation._subscribe(client, "/conversations/test"))
                        try:
                            await asyncio.wait_for(sent.wait(), 3)
                            if cancel:
                                await asyncio.wait_for(consumed.wait(), 3)
                                observer.cancel()
                                with pytest.raises(asyncio.CancelledError):
                                    await asyncio.wait_for(observer, 3)
                            else:
                                assert await asyncio.wait_for(observer, 3) == {"status": "failed"}
                            assert not closed.is_set()
                        finally:
                            observer.cancel()
                            await asyncio.gather(observer, return_exceptions=True)
                    if not cancel:
                        assert len(tape) == 1
                        assert tape.responses[0]["body"]["string"] == first + last
        finally:
            release.set()
            server.close()
            await server.wait_closed()
            if sent.is_set():
                await asyncio.wait_for(closed.wait(), 3)

    asyncio.run(exercise())


def test_saved_recording_matches_lookup_and_launch_body(vcr):
    """A different saved ID or order must not match the recorded successful exchange."""
    import json
    from copy import deepcopy

    from vcr.request import Request

    with vcr.use_cassette(
        "test_saved_simulation_replay", record_mode="none", match_on=["method", "uri", "body"]
    ) as tape:
        lookup, launch = tape.requests[2], tape.requests[4]
        assert tape.can_play_response_for(lookup) and tape.can_play_response_for(launch)
        other_user = Request(lookup.method, lookup.uri.rsplit("/", 1)[0] + "/other-user", None, lookup.headers)
        assert not tape.can_play_response_for(other_user)
        connection = tape.requests[3]
        other_connection = Request("GET", connection.uri.rsplit("/", 1)[0] + "/other-function", None, {})
        assert not tape.can_play_response_for(other_connection)
        other_order = deepcopy(launch)
        payload = json.loads(launch.body)
        payload["input"]["scenario"]["order_id"] = "1234"
        other_order.body = json.dumps(payload)
        assert not tape.can_play_response_for(other_order)


@pytest.mark.parametrize("slug", ["function", "team/api + voice"])
def test_recorded_function_query_changes_only_values(slug):
    from urllib.parse import urlencode, urlsplit

    from ._test_simulation_recording import ORIGIN, PROJECT, Recording

    recorder = Recording("private-project", slug)
    url = "https://example.invalid/v1/function?" + urlencode({"project_id": "private-project", "slug": slug})
    assert recorder.uri("GET", urlsplit(url)) == f"{ORIGIN}/v1/function?project_id={PROJECT}&slug=saved-livekit"
    with pytest.raises(ValueError, match="identity"):
        recorder.uri("GET", urlsplit(url + "different"))


def test_recorded_function_id_must_match_selected_connection():
    from urllib.parse import urlsplit

    from ._test_simulation_recording import FUNCTION, ORIGIN, Recording

    recorder = Recording("private-project")
    recorder.bind(FUNCTION, "private-function")
    assert recorder.uri("GET", urlsplit("/v1/function/private-function")) == f"{ORIGIN}/v1/function/{FUNCTION}"
    with pytest.raises(ValueError, match="identity"):
        recorder.uri("GET", urlsplit("/v1/function/another"))


def test_recorded_conversation_identity_comes_from_acknowledgement():
    import json

    from vcr.request import Request

    from ._test_simulation_recording import CONVERSATION, FUNCTION, ORG, PARENT, Recording

    recorder = Recording("project", "function")
    recorder.bind(FUNCTION, "fn")
    recorder.bind(PARENT, "parent")
    data = 'data: {"conversation_id":"acknowledged","status":"running"}\n'
    with pytest.raises(ValueError, match="identity"):
        recorder.redact_event(data)
    req = Request(
        "POST",
        "https://example.invalid/conversations",
        json.dumps(dict(project_id="project", function_id="fn", parent="parent")),
        {},
    )
    recorder.scrub(req, {"body": {"string": '{"conversation_id":"acknowledged"}'}, "headers": {}})
    assert CONVERSATION in recorder.redact_event(data)
    with pytest.raises(ValueError, match="identity"):
        recorder.redact_event(data.replace("acknowledged", "different").replace("running", "succeeded"))
    assert CONVERSATION in recorder.redact_event(data)
    with pytest.raises(ValueError, match="collision"):
        recorder.bind(ORG, "project")


def test_second_replace_failure_restores_original_pair(tmp_path, monkeypatch):
    import os

    from ._test_simulation_recording import RecordingPublication

    publication = RecordingPublication("module")
    for i in (1, 2):
        source, target = tmp_path / f"source{i}", tmp_path / f"target{i}"
        source.write_text(f"new{i}")
        target.write_text(f"old{i}")
        publication.ready.append((source, target))
    replace = os.replace

    def fail_second(src, dst):
        if dst == tmp_path / "target2":
            raise OSError("Second replace failed")
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_second)
    with pytest.raises(OSError, match="Second replace failed"):
        publication.install()
    assert [(tmp_path / f"target{i}").read_text() for i in (1, 2)] == ["old1", "old2"]


@pytest.mark.parametrize("fault", ["create", "flush", "teardown", "junit", "late-status", "none"])
def test_publication_waits_for_actual_pytest_outcomes(tmp_path, fault, monkeypatch):
    """Run the actual two pytest items and known-ID teardown with local doubles for remote services."""
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    # Use a child pytest session so real assertion/teardown failures and the
    # session-finish hook run without failing the outer test or touching repository fixtures.
    shutil.copyfile(Path(__file__).with_name("_test_simulation_publication.py"), tmp_path / "test_pair.py")
    names = ["test_create_simulated_user_replay", "test_saved_simulation_replay"]
    for name in names:
        (tmp_path / name).write_text("prior pair")
        (tmp_path / ("staged-" + name)).write_text("staged pair")
    monkeypatch.setenv("TEST_PAIR_FAULT", fault)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("PYTEST_PLUGINS", raising=False)
    monkeypatch.setenv(
        "PYTHONPATH", str(Path(__file__).resolve().parents[1]) + os.pathsep + os.getenv("PYTHONPATH", "")
    )
    options = []
    if fault == "junit":
        (tmp_path / "nondirectory").touch()
        options.append("--junitxml=nondirectory/results.xml")
    if fault == "late-status":
        (tmp_path / "conftest.py").write_text(
            "import pytest\n"
            "@pytest.hookimpl(trylast=True)\n"
            "def pytest_sessionfinish(session):\n"
            "    session.exitstatus = pytest.ExitCode.TESTS_FAILED\n"
        )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *options, "test_pair.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == (0 if fault == "none" else 1), result.stdout + result.stderr
    assert (tmp_path / "ran").exists() and (tmp_path / "cleanup").read_text() == "deleted"
    assert [(tmp_path / name).read_text() for name in names] == [
        "staged pair" if fault == "none" else "prior pair"
    ] * 2
