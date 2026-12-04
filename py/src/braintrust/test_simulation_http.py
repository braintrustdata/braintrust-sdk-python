"""Offline route and authentication policy checks for the Python Simulation API."""

import asyncio
import base64
import json
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest
import requests
from requests.adapters import HTTPAdapter

from . import simulation
from ._simulation_http import SimulationHTTPConnection
from .api._transport import HTTPConnection
from .logger import BraintrustState
from .span_identifier_v3 import SpanObjectTypeV3
from .span_identifier_v4 import SpanComponentsV4


PROJECT = "00000000-0000-4000-8000-000000000001"
USER = "00000000-0000-4000-8000-000000000002"
PERSONA = {"name": "Shopper", "instructions": "Ask", "voice": {"type": "cascade", "persona": {"voice": "noah"}}}


def netrc_file(monkeypatch, tmp_path, host):
    path = tmp_path / "netrc"
    path.write_text(f"machine {host} login fake password example\n")
    path.chmod(0o600)
    monkeypatch.setenv("NETRC", str(path))


@pytest.mark.parametrize("host", ["app.invalid", "api.invalid"])
def test_matching_netrc_stops_before_send(monkeypatch, tmp_path, host):
    netrc_file(monkeypatch, tmp_path, host)
    monkeypatch.setenv("BRAINTRUST_APP_URL", "https://app.invalid")
    with closing(HTTPConnection("https://api.invalid")) as source:
        source.set_token("sdk-token")
        probe = source.session.prepare_request(requests.Request("GET", f"https://{host}"))
        assert probe.headers["Authorization"] == "Basic " + base64.b64encode(b"fake:example").decode()
        login = Mock()
        state = Mock(logged_in=False)
        monkeypatch.setattr(simulation, "_internal_get_global_state", lambda: state)
        state.login = login
        state.api_conn.return_value = source
        send = Mock(side_effect=AssertionError("unexpected write"))
        monkeypatch.setattr(HTTPAdapter, "send", send)
        with pytest.raises(ValueError, match="netrc"):
            asyncio.run(simulation.create_simulated_user(project_id=PROJECT, **PERSONA))
        assert login.call_count == int(host == "api.invalid")
        send.assert_not_called()


@pytest.mark.parametrize("logged_in", [False, True])
def test_eval_state_checks_matching_netrc_before_send(monkeypatch, tmp_path, logged_in):
    host = "eval-api.invalid" if logged_in else "eval-app.invalid"
    netrc_file(monkeypatch, tmp_path, host)
    monkeypatch.setenv("BRAINTRUST_APP_URL", "https://eval-app.invalid")
    global_access = Mock(side_effect=AssertionError("unexpected global login"))
    monkeypatch.setattr(simulation, "_internal_get_global_state", global_access)
    send = Mock(side_effect=AssertionError("unexpected HTTP"))
    monkeypatch.setattr(HTTPAdapter, "send", send)
    state = BraintrustState()
    state.logged_in = logged_in
    state.api_url = "https://eval-api.invalid"
    hooks = Mock()
    hooks.span.state = state
    hooks.span.export.return_value = SpanComponentsV4(
        SpanObjectTypeV3.EXPERIMENT, object_id=PROJECT, row_id="row", span_id="span", root_span_id="root"
    ).to_str()
    with closing(state.api_conn()), pytest.raises(ValueError, match="netrc"):
        asyncio.run(
            simulation.simulate(
                user=simulation.get_simulated_user(USER, {}),
                connection=simulation.connect(slug="saved"),
                agent="label",
                initiator="agent",
                pacing="realtime",
                hooks=hooks,
            )
        )
    global_access.assert_not_called()
    send.assert_not_called()


@pytest.mark.parametrize(
    "mode",
    [
        "custom write adapter",
        "scheme adapter",
        "descendant adapter",
        "client cert",
        "TLS verification",
        "HTTPS proxy",
        "CA path",
    ],
)
def test_observation_policy_checked_before_launch(monkeypatch, mode):
    with closing(HTTPConnection("https://api.invalid")) as source:
        source.set_token("test")
        source.session.trust_env = False
        if "adapter" in mode:
            prefix = "/conversations" if mode.startswith("custom") else "/conversations/run/events"
            source.session.mount(
                "https://" if mode == "scheme adapter" else source.base_url + prefix, HTTPAdapter(max_retries=4)
            )
        elif mode == "client cert":
            source.session.cert = "client.pem"
        elif mode == "TLS verification":
            source.session.verify = False
        elif mode == "CA path":
            source.session.verify = "/nonexistent/simulation-test-ca.pem"
        else:
            source.session.proxies = {"https": "https://proxy.invalid"}
        send = Mock(side_effect=AssertionError("unexpected write"))
        monkeypatch.setattr(HTTPAdapter, "send", send)
        with pytest.raises(ValueError, match="adapter|TLS|proxy|CA"):
            simulation._run(source, {}, 0, threading.Event(), Mock(), "label", simulation._Ownership())
        send.assert_not_called()


@pytest.mark.parametrize("other_login", [False, True])
def test_scoped_proxy_and_bearer_on_wire(monkeypatch, tmp_path, other_login):
    netrc_file(monkeypatch, tmp_path, "unrelated.invalid")
    scenario = {"order": 123, "details": [None, True, {"quantity": 2}]}
    user = simulation.get_simulated_user(USER, scenario)
    calls = []
    output = {"transcript": [{"speaker": "caller", "text": "Where is order 123?"}]}
    destination = {"type": "livekit", "agent_name": "worker", "server_url": "wss://agent.invalid"}
    row = {**PERSONA, "project_id": PROJECT, "id": USER, "created": "2026-01-01", "org_id": PROJECT}
    connection = {
        "project_id": PROJECT,
        "slug": "saved",
        "function_type": "task",
        "id": "fn",
        "_xact_id": "7",
        "function_data": {"type": "conversation", "config": {"agent": destination}},
    }

    class Proxy(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def reply(self):
            url = urlsplit(self.path)
            payload = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            calls.append((self.command, url, self.headers, json.loads(payload) if payload else None))
            path = url.path.removeprefix("/sdk")
            data = {
                "/v1/experiment/" + PROJECT: {"project_id": PROJECT},
                "/v1/project/" + PROJECT: {"id": PROJECT, "name": "shop"},
                f"/v1/project/{PROJECT}/simulated_user": row,
                f"/v1/project/{PROJECT}/simulated_user/{USER}": row,
                "/v1/function": {"objects": [connection]},
                "/conversations": {"conversation_id": "owned"},
                "/conversations/owned": {"status": "canceled" if other_login else "succeeded", "output": output},
                "/conversations/owned/cancel": {"status": "cancelling"},
            }
            if path.startswith("/v1/experiment/"):
                user.facts["details"].clear()  # Mutate after setup took the effective snapshot.
            if path.endswith("/events"):
                # A complete named running event followed by disconnect triggers same-ID recovery.
                body = b'event: conversation\ndata: {"status":"running"}\n\n'
                if other_login:
                    body = b"event: conversation\ndata: invalid\n\n"
                mime = "text/event-stream"
            else:
                body = json.dumps(data[path]).encode()
                mime = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = reply

    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Proxy) as server,
        closing(HTTPConnection("http://api.invalid/sdk")) as source,
    ):
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            source.set_token("sdk-token")
            source.session.cookies.set("test_scope", "owned", domain="api.invalid", path="/sdk/conversations/owned")
            source.session.mount("http://unrelated.invalid/", HTTPAdapter())
            monkeypatch.setenv("http_proxy", f"http://test:example@127.0.0.1:{server.server_port}")
            monkeypatch.setenv("no_proxy", "localhost")
            monkeypatch.setenv("LIVEKIT_AGENT_NAME", "worker")
            monkeypatch.setenv("LIVEKIT_URL", destination["server_url"])
            monkeypatch.setattr(simulation._internal_get_global_state(), "login", lambda: None)
            monkeypatch.setattr(simulation._internal_get_global_state(), "api_conn", lambda: source)
            saved = asyncio.run(simulation.create_simulated_user(project_id=PROJECT, **PERSONA))
            parent = SpanComponentsV4(
                SpanObjectTypeV3.EXPERIMENT, object_id=PROJECT, row_id="row", span_id="span", root_span_id="root"
            ).to_str()
            hooks = Mock()
            eval_state = BraintrustState()
            eval_state.logged_in = True
            eval_state._api_conn = source
            hooks.span.state = eval_state
            hooks.span.export.return_value = parent
            default_state = simulation._internal_get_global_state()
            monkeypatch.setattr(default_state, "logged_in", other_login)
            monkeypatch.setattr(default_state, "api_url", "https://other.invalid")
            monkeypatch.setattr(default_state, "login_token", "different-token" if other_login else None)
            global_login = Mock(side_effect=AssertionError("unexpected global login"))
            global_conn = Mock(side_effect=AssertionError("unexpected global route"))
            monkeypatch.setattr(default_state, "login", global_login)
            monkeypatch.setattr(default_state, "api_conn", global_conn)
            call = simulation.simulate(
                user=user,
                connection=simulation.connect(slug="saved"),
                agent="label",
                initiator="agent",
                pacing="realtime",
                hooks=hooks,
            )
            assert saved["id"] == user.slug
            if other_login:
                with pytest.raises(json.JSONDecodeError):
                    asyncio.run(call)
            else:
                assert asyncio.run(call) == output
            global_login.assert_not_called()
            global_conn.assert_not_called()
            assert [url.path.removeprefix("/sdk") for _, url, _, _ in calls] == [
                f"/v1/project/{PROJECT}/simulated_user",
                f"/v1/experiment/{PROJECT}",
                f"/v1/project/{PROJECT}",
                f"/v1/project/{PROJECT}/simulated_user/{USER}",
                "/v1/function",
                "/conversations",
                "/conversations/owned/events",
                *(["/conversations/owned/cancel"] if other_login else []),
                "/conversations/owned",
            ]
            assert calls[4][1].query == f"project_id={PROJECT}&slug=saved"
            assert calls[5][3] == {
                "project_id": PROJECT,
                "function_id": "fn",
                "version": "7",
                "parent": parent,
                "input": {"scenario": scenario, "simulated_user": PERSONA},
            }
            for _, url, headers, _ in calls:
                assert headers.get("Cookie") == (
                    "test_scope=owned" if url.path.startswith("/sdk/conversations/owned") else None
                )
                assert url.hostname == "api.invalid"
                assert headers["Authorization"] == "Bearer sdk-token"
                assert headers["Proxy-Authorization"] == "Basic " + base64.b64encode(b"test:example").decode()
            monkeypatch.setenv("no_proxy", "api.invalid")
            with closing(SimulationHTTPConnection(source, "/conversations", observe=True)) as client:
                assert client.stream_proxy is None
        finally:
            server.shutdown()
            thread.join(2)
            assert not thread.is_alive()


def test_injected_adapter_cannot_replay_create_or_lose_ownership(monkeypatch, tmp_path):
    netrc_file(monkeypatch, tmp_path, "unrelated.invalid")
    adapter = HTTPAdapter(max_retries=4)
    send = Mock(side_effect=AssertionError("injected write adapter reached"))
    close = Mock(wraps=adapter.close)
    monkeypatch.setattr(adapter, "send", send)
    monkeypatch.setattr(adapter, "close", close)
    try:
        with closing(HTTPConnection("https://api.invalid", adapter=adapter)) as source:
            source.set_token("test")
            monkeypatch.setattr(simulation._internal_get_global_state(), "login", lambda: None)
            monkeypatch.setattr(simulation._internal_get_global_state(), "api_conn", lambda: source)
            with pytest.raises(ValueError, match="custom HTTP adapter"):
                asyncio.run(simulation.create_simulated_user(project_id=PROJECT, **PERSONA))
            send.assert_not_called()
        close.assert_not_called()
    finally:
        adapter.close()
