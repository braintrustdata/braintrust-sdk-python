"""Isolated pytest child module exercising the actual recording tests with local doubles."""

import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from braintrust import test_simulation_replay as wire
from braintrust._test_simulation_recording import FUNCTION, PROJECT, USER, Recording, RecordingPublication


# Collect the shipped test functions and their shared cleanup fixture in the child.
saved = wire.saved
test_create_simulated_user_replay = wire.test_create_simulated_user_replay
test_saved_simulation_replay = wire.test_saved_simulation_replay


@pytest.fixture(scope="module")
def scenario(request):
    fault = os.environ["TEST_PAIR_FAULT"]
    publication = RecordingPublication(request.node.nodeid)
    request.config.pluginmanager.register(publication)
    client = MagicMock()

    def cleanup(path, **kwargs):
        assert path == f"/v1/project/{PROJECT}/simulated_user/{USER}"
        Path("cleanup").write_text("deleted")
        return SimpleNamespace(status_code=404)

    client.get.side_effect = cleanup

    @contextmanager
    def capture(name, expected):
        yield
        publication.ready.append((Path("staged-" + name), Path(name)))

    async def create(**kwargs):
        return dict(
            wire.PERSONA, name="different" if fault == "create" else wire.PERSONA["name"], project_id=PROJECT, id=USER
        )

    async def run(**kwargs):
        Path("ran").touch()
        return dict(transcript=[dict(speaker="caller", text="order 5182")])

    experiment = MagicMock()
    experiment.id = "experiment"
    experiment.start_span.return_value.__enter__.return_value.export.return_value = "parent"
    if fault == "flush":
        experiment.flush.side_effect = [None, RuntimeError("Final flush failed")]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(wire, "create_simulated_user", create)
        patch.setattr(wire, "init", lambda **kwargs: experiment)
        patch.setattr(wire.simulation, "simulate_conversation", run)
        yield SimpleNamespace(
            live=True,
            function=FUNCTION,
            project=PROJECT,
            state=None,
            client=client,
            capture=capture,
            recording=Recording(PROJECT, "slug"),
            publication=publication,
        )


@pytest.fixture(autouse=True)
def finalizer(request):
    yield
    if os.environ["TEST_PAIR_FAULT"] == "teardown" and request.node.name == "test_saved_simulation_replay":
        raise RuntimeError("Second test teardown failed")
