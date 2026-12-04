"""Python Simulation API for running a saved LiveKit conversation from an eval task."""

# PEP 810: defer the event loop and persona validators until a simulation API uses them.
__lazy_modules__ = {"asyncio", "braintrust._simulation_persona"}

import asyncio
import json
import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import copy_context
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote
from uuid import UUID

import requests
from sseclient import SSEClient

from ._simulation_http import SimulationHTTPConnection, check_bearer_route
from ._simulation_persona import validated
from .env import resolve_app_url
from .logger import _internal_get_global_state
from .span_identifier_v3 import SpanObjectTypeV3
from .span_identifier_v4 import SpanComponentsV4


@dataclass(frozen=True)
class SimulatedUser:
    slug: str
    facts: dict[str, Any]
    overrides: dict[str, Any] = field(default_factory=dict)


def get_simulated_user(slug: str, facts: dict[str, Any], *, overrides: dict[str, Any] | None = None) -> SimulatedUser:
    """Describe a saved simulated user for a future call to simulate().

    :param slug: Saved user UUID, or a key in the SIMULATION_USER_ALIASES JSON mapping
        to a unique saved name or ID in the experiment project.
    :param facts: Scenario fields for the hosted instruction template.
    :param overrides: Per-run replacements for instructions, goal, or the complete
        cascade voice object. Omitted fields inherit the saved configuration.
        Empty or null replacements cannot clear fields.
    :returns: A deferred descriptor with independent copies of the scenario and overrides.
    """
    if not isinstance(slug, str) or not slug.strip() or not isinstance(facts, dict):
        raise ValueError("Expected a saved user ID or alias and a scenario dictionary")
    return SimulatedUser(slug, _scenario(facts), validated({} if overrides is None else overrides, patch=True))


def _scenario(facts):
    try:
        snapshot = deepcopy(facts)
        json.dumps(snapshot, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise ValueError("Simulation scenario facts must be encodable as finite JSON") from None
    return snapshot


def _effective_persona(saved, overrides):
    config = validated(
        {
            **{k: saved[k] for k in ("name", "instructions", "goal", "voice") if k in saved},
            **validated(overrides, patch=True),
        }
    )
    if "goal" in config:
        # The current hosted renderer only expands instructions against the scenario.
        config["instructions"] += "\n\nGoal: " + config["goal"]
    return config


@dataclass(frozen=True)
class LiveKitConnection:
    name: str | None = None
    slug: str | None = None


def connect(*, via: dict[str, dict[str, str]] | None = None, slug: str | None = None) -> LiveKitConnection:
    """Describe one saved LiveKit connection without contacting the service.

    :param slug: Exact saved connection function slug within the eval project.
    :param via: Alternative display-name selector, e.g. {"livekit": {"connection": "support-staging"}}.
    :returns: A deferred connection descriptor. Supply exactly one selector.
    """
    if (via is None) == (slug is None):
        raise ValueError("Specify exactly one of via or slug")
    if slug is not None:
        if not isinstance(slug, str) or not slug.strip():
            raise ValueError("Expected a nonblank saved connection slug")
        return LiveKitConnection(slug=slug)
    if (
        not isinstance(via, dict)
        or set(via) != {"livekit"}
        or not isinstance(via["livekit"], dict)
        or set(via["livekit"]) != {"connection"}
    ):
        raise ValueError("Expected a named LiveKit connection")
    name = via["livekit"]["connection"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a named LiveKit connection")
    return LiveKitConnection(name=name)


def _uuid(value):
    try:
        return str(UUID(value))
    except (AttributeError, ValueError, TypeError):
        return None


def _authenticated_connection(state):
    if not state.logged_in:
        check_bearer_route(resolve_app_url())
    state.login()
    return state.api_conn()


def _check_read_auth(client):
    if client.session.trust_env:
        check_bearer_route(client.base_url)
    if client.session.auth:
        raise ValueError("Simulation requires SDK bearer authentication instead of session authentication")


def _create(project_id, persona, stopped):
    path = f"/v1/project/{project_id}/simulated_user"
    client = SimulationHTTPConnection(_authenticated_connection(_internal_get_global_state()), path, observe=False)
    try:
        if stopped.is_set():
            raise asyncio.CancelledError()
        response = client.post(path, json=persona, timeout=_REQUEST, allow_redirects=False)
        if 400 <= response.status_code < 500:
            response.raise_for_status()
        if not 200 <= response.status_code < 300:
            raise ValueError("Unexpected create HTTP status")
        row = response.json()
        if (
            not isinstance(row, dict)
            or row.get("project_id") != project_id
            or not _uuid(row.get("id"))
            or not _uuid(row.get("org_id"))
            or not isinstance(row.get("created"), str)
            or not row["created"]
        ):
            raise ValueError("Invalid saved identity")
        validated({k: row[k] for k in ("name", "goal", "instructions", "voice") if k in row})
        return row
    except requests.HTTPError:
        raise
    except (requests.RequestException, ValueError, TypeError) as error:
        raise RuntimeError(
            f"Simulated user creation acknowledgement unknown in project {project_id}. Inspect the saved users before retrying."
        ) from error
    finally:
        client.close()


async def create_simulated_user(*, project_id: str, **persona) -> dict[str, Any]:
    """Create a persistent simulated user with a single project-scoped POST.

    :param project_id: UUID of the project that will own the saved user.
    :param persona: Name, instructions, and a complete cascade voice object, plus an
        optional goal. The request creates a new row even if its name already exists.
    :returns: The native saved row, including id, project_id, org_id, and created.
        Pass its id to get_simulated_user(). If acknowledgement is uncertain,
        inspect the saved users before attempting another create.
    """
    project = _uuid(project_id)
    if not project:
        raise ValueError("Expected project UUID")
    stopped = threading.Event()
    owner = asyncio.create_task(asyncio.to_thread(_create, project, validated(persona), stopped))
    try:
        return await asyncio.shield(owner)
    except asyncio.CancelledError as primary:
        stopped.set()
        try:
            row = await asyncio.wait_for(asyncio.shield(owner), _REQUEST + 1)
            _note(primary, f"Created simulated user {row['id']} in project {project}")
        except BaseException:
            owner.add_done_callback(lambda task: None if task.cancelled() else task.exception())
            _note(primary, f"Creation outcome unconfirmed in project {project}. Inspect saved users before retrying.")
        raise


def _objects(client, path, **params):
    _check_read_auth(client)
    while True:
        response = client.get(path, params=params, timeout=20, allow_redirects=False)
        response.raise_for_status()
        rows = response.json()["objects"]
        if not rows:
            return
        yield from rows
        params["starting_after"] = rows[-1]["id"]


def _unique(rows, name):
    matches = list(rows)
    if len(matches) != 1:
        raise ValueError(f"Expected one match for {name!r}, found {len(matches)}")
    return matches[0]


_POLL = 1.0
_REQUEST = 10.0
_SETUP = 120.0
_FINALIZATION = 120.0
_CLEANUP = 20.0
_TERMINAL = {"succeeded", "failed", "canceled"}
_ACTIVE = {"starting", "running", "finalizing", "cancelling"}
_log = logging.getLogger(__name__)


def _reset_owner_pool():
    global _OWNERS
    # Threads start on demand. A forked child must never use or shut down the
    # inherited executor: its idle count refers to workers in the parent.
    _OWNERS = ThreadPoolExecutor(max_workers=16, thread_name_prefix="braintrust-simulation")


_reset_owner_pool()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_owner_pool)


def resolve_simulation_project(name):
    """Resolve the simulation project before constructing its experiment."""
    client = _authenticated_connection(_internal_get_global_state())
    project = _unique((r for r in _objects(client, "/v1/project", project_name=name) if r["name"] == name), name)
    _check_project(project)
    return project["id"]


def _check_project(project):
    if os.getenv("SIMULATION_PROJECT_ID", project["id"]) != project["id"]:
        raise ValueError("Configured project ID conflicts with the resolved project")
    if os.getenv("SIMULATION_PROJECT", project["name"]) != project["name"]:
        raise ValueError("Configured project name conflicts with the resolved project")


def _get(client, path, **kwargs):
    _check_read_auth(client)
    response = client.get(path, timeout=_REQUEST, allow_redirects=False, **kwargs)
    response.raise_for_status()
    return response.json()


def _resolve_connection(client, project, connection):
    def supported(row):
        data = row.get("function_data") or {}
        config = data.get("config") or {}
        return (
            row.get("function_type") == "task"
            and data.get("type") == "conversation"
            and config.get("modality", "voice") == "voice"
            and (config.get("agent") or {}).get("type") == "livekit"
        )

    if connection.slug is None:
        rows = _objects(client, "/v1/function", project_id=project)
        return _unique(
            (
                row
                for row in rows
                if row["project_id"] == project and row.get("name") == connection.name and supported(row)
            ),
            connection.name,
        )

    result = _get(client, "/v1/function", params={"project_id": project, "slug": connection.slug})
    row = _unique(result["objects"], connection.slug)
    if row.get("project_id") != project or row.get("slug") != connection.slug:
        raise ValueError("Saved connection differs from requested project or slug")
    if not supported(row):
        raise ValueError("Saved connection slug does not identify a LiveKit voice task")
    return row


def _prepare(user, connection, initiator, span):
    scenario = _scenario(user.facts)
    parent = span.export()
    components = SpanComponentsV4.from_str(parent)
    if components.object_type != SpanObjectTypeV3.EXPERIMENT or not components.object_id or not components.row_id:
        raise ValueError("Simulation requires a resolved experiment span parent")
    client = _authenticated_connection(span.state)
    experiment = _get(client, "/v1/experiment/" + quote(components.object_id, safe=""))
    project = experiment["project_id"]
    _check_project(_get(client, "/v1/project/" + quote(project, safe="")))
    path = f"/v1/project/{project}/simulated_user"
    user_id = _uuid(user.slug)
    if user_id:
        persona = _get(client, f"{path}/{user_id}")
        if persona.get("project_id") != project or persona.get("id") != user_id:
            raise ValueError("Saved user identity differs from requested project or ID")
    else:
        alias = json.loads(os.environ.get("SIMULATION_USER_ALIASES", "{}"))[user.slug]
        persona = _unique(
            (p for p in _objects(client, path) if p["project_id"] == project and alias in (p["name"], p["id"])), alias
        )
    saved = _resolve_connection(client, project, connection)
    config = saved["function_data"]["config"]
    destination = config["agent"]
    if not destination.get("agent_name") or destination["agent_name"] != os.environ["LIVEKIT_AGENT_NAME"]:
        raise ValueError("Saved agent_name differs from worker registration")
    if destination["server_url"].rstrip("/") != os.environ["LIVEKIT_URL"].rstrip("/"):
        raise ValueError("Saved LiveKit deployment differs from worker deployment")
    if initiator != config.get("initiator", "agent"):
        raise ValueError("Requested initiator differs from saved connection")
    body = {
        "project_id": project,
        "function_id": saved["id"],
        "parent": parent,
        "input": {
            "simulated_user": _effective_persona(persona, user.overrides),
            "scenario": scenario,
        },
    }
    if saved.get("_xact_id"):
        body["version"] = saved["_xact_id"]
    return client, body, config.get("timeout_seconds", 600)


def _note(error, detail):
    if hasattr(error, "add_note"):
        error.add_note(detail)
    else:  # Python 3.10
        error.args = (*error.args, detail)
    _log.warning("%s", detail)


def _start(client, body):
    context = f"project {body['project_id']}, function {body['function_id']}"
    response = None
    try:
        response = client.post("/conversations", json=body, timeout=_REQUEST, allow_redirects=False)
        if 400 <= response.status_code < 500:
            response.raise_for_status()
        if not 200 <= response.status_code < 300:
            raise ValueError(f"Unexpected launch HTTP status {response.status_code}")
        run_id = response.json()["conversation_id"]
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("Invalid conversation ID")
        return run_id
    except requests.HTTPError:
        raise
    except (requests.RequestException, ValueError, KeyError, TypeError) as error:
        if response is None and isinstance(error, requests.exceptions.InvalidJSONError):
            # Requests rejected the outgoing JSON during preparation. Invalid JSON
            # in a received acknowledgement still leaves acceptance unknown.
            raise ValueError("Conversation launch body cannot be encoded as JSON") from None
        raise RuntimeError(
            f"Launch acknowledgement unknown for {context}. Inspect the eval trace before retrying."
        ) from error


def _snapshot(client, path):
    # Only a read keyed by the acknowledged ID is safe to repeat.
    try:
        snapshot = _get(client, path)
    except (requests.ConnectionError, requests.Timeout):
        snapshot = _get(client, path)
    return _validate_snapshot(snapshot)


def _validate_snapshot(snapshot):
    if not isinstance(snapshot, dict) or snapshot.get("status") not in _ACTIVE | _TERMINAL:
        raise ValueError("Invalid conversation snapshot")
    return snapshot


def _simulation_transport():
    try:
        import aiohttp
    except ModuleNotFoundError as error:
        if error.name != "aiohttp":
            raise
        raise ImportError(
            'To run a simulation, install the extra with: python -m pip install "braintrust[simulation]"'
        ) from error
    return aiohttp


@asynccontextmanager
async def _event_chunks(client, path):
    aiohttp = _simulation_transport()
    timeout = aiohttp.ClientTimeout(total=None, connect=_REQUEST, sock_read=15)
    url = client.base_url.rstrip("/") + path + "/events"
    request = requests.Request("GET", url, headers={"Accept": "text/event-stream"})
    headers = client.session.prepare_request(request).headers
    # Let the streaming client advertise only codecs it can decode itself.
    headers.pop("Accept-Encoding", None)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:
        async with session.get(
            url,
            headers=headers,
            allow_redirects=False,
            proxy=client.stream_proxy,
            ssl=client.stream_ssl,
        ) as response:
            response.raise_for_status()
            if response.status != 200 or response.content_type != "text/event-stream":
                raise ValueError("Expected a conversation event stream")
            yield response.content.iter_any()


async def _complete_frames(chunks):
    # Normalize SSE line endings across transport chunks, retaining undecoded bytes.
    # sseclient dispatches residual data at EOF; feed it only delimited frames.
    pending = bytearray()
    skip_lf = False
    async for chunk in chunks:
        if not chunk:
            continue
        if skip_lf and chunk.startswith(b"\n"):
            chunk = chunk[1:]
            if not chunk:
                skip_lf = False
                continue
        skip_lf = chunk.endswith(b"\r")
        normalized = chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        start = max(0, len(pending) - 1)
        pending.extend(normalized)
        offset = 0
        while (end := pending.find(b"\n\n", start)) != -1:
            yield bytes(pending[offset : end + 2])
            offset = start = end + 2
        del pending[:offset]
        # Check for cancellation even if the transport already buffered more chunks.
        await asyncio.sleep(0)


async def _subscribe(client, path):
    aiohttp = _simulation_transport()
    try:
        async with _event_chunks(client, path) as chunks:
            async for frame in _complete_frames(chunks):
                for event in SSEClient([frame]).events():
                    if event.event == "error":
                        raise RuntimeError(f"Conversation observation error: {event.data}")
                    if event.event == "conversation":
                        snapshot = _validate_snapshot(json.loads(event.data))
                        if snapshot["status"] in _TERMINAL:
                            return snapshot

    except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, asyncio.TimeoutError):
        pass
    return None


class _ObservationTimeout(TimeoutError):
    # Older asyncio executor bridges reconstruct an exact TimeoutError, losing
    # the conversation ID and cleanup notes attached by the owner thread.
    pass


async def _interruptible_subscription(client, path, deadline, stop):
    reader = asyncio.create_task(_subscribe(client, path))
    try:
        while not stop.is_set() and (remaining := deadline - time.monotonic()) > 0:
            done, _ = await asyncio.wait({reader}, timeout=min(remaining, 0.05))
            if done:
                return reader.result()
        raise _ObservationTimeout("Conversation observation stopped")
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)


def _observe(client, path, deadline, stop):
    if stop.is_set() or time.monotonic() >= deadline:
        raise _ObservationTimeout("Conversation observation stopped")
    # Run the async socket on the existing owner thread. Cancellation unwinds both
    # connection contexts, and the reader has exited before same-ID cleanup starts.
    snapshot = asyncio.run(_interruptible_subscription(client, path, deadline, stop))
    if snapshot is not None:
        return snapshot

    # EOF or a disconnected subscription is ambiguous. Recover the existing ID
    # with bounded reads until the original deadline; never replay the start POST.
    while True:
        if stop.is_set() or time.monotonic() >= deadline:
            raise _ObservationTimeout("Conversation observation stopped")
        snapshot = _snapshot(client, path)
        if snapshot["status"] in _TERMINAL:
            return snapshot
        stop.wait(min(_POLL, max(0, deadline - time.monotonic())))


def _cancel(client, path):
    deadline = time.monotonic() + _CLEANUP
    response = client.post(path + "/cancel", timeout=_REQUEST, allow_redirects=False)
    response.raise_for_status()
    if not 200 <= response.status_code < 300:
        raise RuntimeError(f"cancel HTTP {response.status_code}")
    while time.monotonic() < deadline:
        status = _snapshot(client, path)["status"]
        if status in _TERMINAL:
            return status
        time.sleep(_POLL)
    raise TimeoutError("cancel accepted, terminal status unconfirmed")


@dataclass
class _Ownership:
    run_id: str | None = None
    admitted: Future[float] = field(default_factory=Future)
    launching: Future[float] = field(default_factory=Future)


def _run(auth, body, duration, stop, span, agent, ownership):
    # Own the acknowledgement and cleanup on this thread even if the awaiting task leaves.
    # A fresh default connection has zero transport retries, including for read timeouts.
    setup_deadline = time.monotonic() + _SETUP
    ownership.admitted.set_result(setup_deadline)
    client = SimulationHTTPConnection(auth, "/conversations", observe=True)
    try:
        now = time.monotonic()
        if stop.is_set() or now >= setup_deadline:
            raise TimeoutError("Stopped before launch")
        deadline = now + duration + _FINALIZATION
        ownership.launching.set_result(deadline)
        run_id = _start(client, body)
        ownership.run_id = run_id
        path = "/conversations/" + quote(run_id, safe="")
        terminal = None
        try:
            span.log(metadata={"agent": agent, "conversation_id": run_id})
            snapshot = _observe(client, path, deadline, stop)
            terminal = snapshot["status"]
            if terminal != "succeeded":
                raise RuntimeError(f"Conversation {run_id}: {snapshot.get('error') or terminal}")
            output = snapshot["output"]
            if output.get("recording_error"):
                raise RuntimeError(f"Recording failed for {run_id}: {output['recording_error']}")
            return output
        except BaseException as primary:
            if terminal is None:
                try:
                    terminal = _cancel(client, path)
                except Exception as cleanup:
                    terminal = f"cleanup unconfirmed ({type(cleanup).__name__}: {cleanup})"
            _note(primary, f"Conversation {run_id}: {terminal}")
            raise
    finally:
        client.close()


async def simulate(
    *, user: SimulatedUser, agent: str, initiator: str, connection: LiveKitConnection, hooks, pacing: str
):
    """Run one hosted voice conversation under the current eval task.

    Install the optional transport with ``python -m pip install "braintrust[simulation]"``.

    :param user: Deferred saved user and scenario from get_simulated_user().
    :param agent: Required trace label independent of the connection used for routing.
    :param initiator: "agent" or "simulated_user", matching the saved connection.
    :param connection: Saved connection descriptor from connect().
    :param hooks: Eval task hooks with the experiment span that parents the conversation.
    :param pacing: "realtime" for real-time voice pacing.
    :returns: The successful hosted output dictionary. Its transcript contains caller
        turns and does not establish the agent's reply or spoken timing.
    """
    if pacing != "realtime" or initiator not in ("agent", "simulated_user"):
        raise ValueError("Expected realtime pacing and an agent or simulated_user initiator")
    _simulation_transport()  # Fail before launch if the optional dependency is missing.
    span = hooks.span
    # This lookup has no launch side effect, even if its thread finishes after cancellation.
    auth, body, duration = await asyncio.wait_for(
        asyncio.to_thread(_prepare, user, connection, initiator, span), _SETUP
    )
    stop = threading.Event()
    ownership = _Ownership()
    submitted = _OWNERS.submit(copy_context().run, _run, auth, body, duration, stop, span, agent, ownership)
    owner = asyncio.wrap_future(submitted)
    try:
        # The caller/eval can cancel while queued. Only an admitted owner starts
        # its prelaunch watchdog, then the saved call duration and finalization grace.
        setup_deadline = await asyncio.shield(asyncio.wrap_future(ownership.admitted))
        launch = asyncio.wrap_future(ownership.launching)
        done, _ = await asyncio.wait(
            {launch, owner}, timeout=max(0, setup_deadline - time.monotonic()), return_when=asyncio.FIRST_COMPLETED
        )
        if owner in done:
            return owner.result()
        if launch not in done:
            raise TimeoutError("Stopped before launch")
        deadline = launch.result()
        done, _ = await asyncio.wait({owner}, timeout=max(0, deadline - time.monotonic()))
        if not done:
            raise TimeoutError("Conversation deadline exceeded")
        return owner.result()
    except (asyncio.CancelledError, TimeoutError) as primary:
        if owner.done() and not owner.cancelled() and owner.exception() is primary:
            raise
        stop.set()
        if submitted.cancel():  # Never admitted; there is no remote ID to clean up.
            raise
        try:
            await asyncio.wait_for(asyncio.shield(owner), _CLEANUP + 3 * _REQUEST + _POLL)
        except BaseException as completion:
            if owner.done() and not owner.cancelled():
                _note(primary, " ".join([str(completion), *getattr(completion, "__notes__", [])]))
            else:
                identity = ownership.run_id or "unacknowledged"
                _note(primary, f"Conversation {identity}: outcome pending; inspect the eval trace before retrying.")
                owner.add_done_callback(_observe_owner)
        else:
            _note(primary, f"Conversation {ownership.run_id}: succeeded")
        raise


def _observe_owner(owner):
    if not owner.cancelled() and (error := owner.exception()) is not None:
        _log.warning("Late simulation outcome: %s", error)
