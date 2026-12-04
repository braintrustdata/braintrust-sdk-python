"""Hosted Simulation API wire recordings. See examples/simulation/RECORDING.md."""

import asyncio
import inspect
import ipaddress
import json
import os
import socket
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import pytest
from vcr.cassette import Cassette
from vcr.errors import CannotOverwriteExistingCassetteException

from . import create_simulated_user, get_simulated_user, init, simulation
from ._test_simulation_recording import (
    EXPERIMENT,
    ORIGIN,
    PARENT,
    PROJECT,
    Recording,
    RecordingPublication,
    capture_live_stream,
    check_redaction,
)
from .api._transport import HTTPConnection


PERSONA = {
    "name": "Order status example",
    "instructions": "You are Robin. Ask in English when order {{order_id}} will arrive. Thank the agent and end the call after the answer.",
    "goal": "Learn the delivery day for order {{order_id}}.",
    "voice": {"type": "cascade", "persona": {"voice": "noah"}, "max_turns": 4},
}
FACTS = {"order_id": "5182"}


@pytest.fixture(scope="module")
def scenario(request, vcr, vcr_cassette_dir, tmp_path_factory):
    live = os.getenv("BRAINTRUST_RECORD_SIMULATION") == "1"
    if request.config.getoption("disable_vcr"):
        pytest.fail("These simulation tests require VCR")
    state = simulation._internal_get_global_state()
    with pytest.MonkeyPatch.context() as patch:
        if live:
            from dotenv import load_dotenv

            if request.config.getoption("vcr_record") != "all" or "PYTEST_XDIST_WORKER" in os.environ:
                pytest.fail("Record serially with --vcr-record=all")
            if "before_save_interaction" not in inspect.signature(Cassette).parameters:
                pytest.fail("Recording requires VCR.py 9.4.2 or newer")
            load_dotenv(Path(os.environ["VOICE_AGENT_ENV"]).resolve(strict=True), override=False)
            project = str(UUID(os.environ["SIMULATION_PROJECT_ID"]))
            slug = os.environ["SIMULATION_CONNECTION_SLUG"]
            assert slug and os.environ["LIVEKIT_AGENT_NAME"] and os.environ["LIVEKIT_URL"]
            state.login()
            client = state.api_conn()
        else:

            def guarded_connect(connect):
                def offline(sock, address):
                    # Windows implements asyncio's socketpair using TCP loopback.
                    if sock.family in (socket.AF_INET, socket.AF_INET6):
                        try:
                            local = ipaddress.ip_address(address[0]).is_loopback
                        except ValueError:
                            local = False
                        if not local:
                            raise AssertionError("External sockets are disabled for simulation replay")
                    return connect(sock, address)

                return offline

            for method in ("connect", "connect_ex"):
                patch.setattr(socket.socket, method, guarded_connect(getattr(socket.socket, method)))
            project, slug = PROJECT, "saved-livekit"
            patch.setenv("SIMULATION_PROJECT_ID", project)
            patch.setenv("SIMULATION_PROJECT", "example project")
            patch.setenv("LIVEKIT_AGENT_NAME", "worker")
            patch.setenv("LIVEKIT_URL", "wss://agent.invalid")
            client = HTTPConnection(ORIGIN)
            client.session.trust_env = False
            client.set_token("offline")
            patch.setattr(state, "login", lambda: None)
            patch.setattr(state, "api_conn", lambda: client)
        recording = Recording(project, slug)
        directory = Path(vcr_cassette_dir)
        staging = tmp_path_factory.mktemp("simulation-recording") if live else directory

        publication = RecordingPublication(request.node.nodeid)
        if live:
            request.config.pluginmanager.register(publication)

        @contextmanager
        def capture(name, expected):
            options = {"record_mode": "none", "match_on": ["method", "uri", "body"]}
            if live:
                options.update(
                    record_mode="all",
                    record_on_exception=False,
                    decode_compressed_response=False,
                    before_save_interaction=recording.scrub,
                    before_record_request=lambda req: (
                        req
                        if (
                            urlsplit(req.uri).netloc == urlsplit(client.base_url).netloc
                            and urlsplit(req.uri).path.startswith(
                                ("/v1/experiment/", "/v1/project/", "/v1/function", "/conversations")
                            )
                        )
                        else None
                    ),
                )
            filename = name + ".yaml"
            with vcr.use_cassette(str(staging / filename), **options) as cassette:
                with capture_live_stream(cassette) if live else nullcontext():
                    yield cassette
                assert len(cassette) == expected
                if name == "test_saved_simulation_replay":
                    assert [r.method for r in cassette.requests] == ["GET", "GET", "GET", "GET", "POST", "GET"]
                    assert urlsplit(cassette.requests[-1].uri).path.endswith("/events")
                    stream = cassette.responses[-1]["body"]["string"]
                    if isinstance(stream, bytes):
                        stream = stream.decode()
                    assert "event: conversation" in stream
                    assert any(
                        json.loads(line[5:]).get("status") == "succeeded"
                        for line in stream.splitlines()
                        if line.startswith("data:")
                    )
                if not live:
                    assert cassette.all_played
            secrets = [
                value
                for key, value in os.environ.items()
                if live
                and len(value) >= 8
                and key.startswith(("BRAINTRUST_", "LIVEKIT_", "OPENAI_"))
                and any(marker in key for marker in ("KEY", "TOKEN", "SECRET", "URL", "PASSWORD"))
            ]
            check_redaction(staging / filename, secrets)
            if live:
                publication.ready.append((staging / filename, directory / filename))

        try:
            yield SimpleNamespace(
                live=live,
                project=project,
                slug=slug,
                state=state,
                client=client,
                recording=recording,
                capture=capture,
                publication=publication,
            )
        finally:
            if not live:
                client.close()


@pytest.fixture(scope="module")
def saved(scenario):
    row = None
    try:
        with scenario.capture("test_create_simulated_user_replay", 1):
            if not scenario.live:
                with pytest.raises(CannotOverwriteExistingCassetteException):
                    asyncio.run(create_simulated_user(project_id=scenario.project, **{**PERSONA, "name": "Different"}))
            row = asyncio.run(create_simulated_user(project_id=scenario.project, **PERSONA))
        yield row
    finally:
        if scenario.live and row is not None:
            assert row["project_id"] == scenario.project
            path = f"/v1/project/{scenario.project}/simulated_user/{UUID(row['id'])}"
            print(f"Cleaning up saved user {row['id']}")
            deleted = scenario.client.delete(path, json={}, timeout=15, allow_redirects=False)
            deleted.raise_for_status()
            missing = scenario.client.get(path, timeout=15, allow_redirects=False)
            assert missing.status_code == 404
            scenario.publication.cleaned = True


def test_create_simulated_user_replay(scenario, saved):
    assert saved["project_id"] == scenario.project and saved["name"] == PERSONA["name"]
    assert saved["voice"] == PERSONA["voice"]
    assert get_simulated_user(saved["id"], FACTS).slug == saved["id"]


def test_saved_simulation_replay(scenario, saved):
    if scenario.live:
        experiment = init(
            project_id=scenario.project,
            experiment=f"simulation-recording-{uuid4()}",
            set_current=False,
            state=scenario.state,
        )
        scope = experiment.start_span(name="Order status simulation", input=FACTS)
    else:
        span = Mock()
        span.state = scenario.state
        span.export.return_value = PARENT
        scope = nullcontext(span)
    with scope as span:
        if scenario.live:
            scenario.recording.bind(EXPERIMENT, experiment.id)
            scenario.recording.bind(PARENT, span.export())
            print(f"Recording row: {span.permalink()}")
            experiment.flush()
        with scenario.capture("test_saved_simulation_replay", 6) as cassette:
            output = asyncio.run(
                simulation.simulate(
                    user=get_simulated_user(saved["id"], FACTS),
                    agent="Order support",
                    initiator="agent",
                    connection=simulation.connect(slug=scenario.slug),
                    hooks=SimpleNamespace(span=span),
                    pacing="realtime",
                )
            )
            assert any(
                turn["speaker"] == "caller" and FACTS["order_id"] in turn["text"] for turn in output["transcript"]
            )
        span.log(output=output)
    if scenario.live:
        experiment.flush()
