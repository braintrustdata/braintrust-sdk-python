import asyncio
import gc
import logging
import os
import sys
import textwrap
import threading
import time
import weakref
from array import array
from types import SimpleNamespace

import pytest
from braintrust import logger
from braintrust._audio import connection as module
from braintrust._audio._test_api import braintrust_api, merged
from braintrust._audio.connection import (
    ConnectionAudio,
    connection_input,
)
from braintrust._audio.session import AudioSessionRecorder
from braintrust._audio.worker import _DaemonThreads, background_loop
from braintrust.integrations.test_utils import run_in_subprocess
from braintrust.test_helpers import init_test_logger


# 20 ms at 48 kHz, the recorder's own rate, so samples come back unchanged.
RATE, SAMPLES = 48000, 960
MESSAGES = [{"role": "user", "content": "Hello"}]


@pytest.fixture
def memory(monkeypatch):
    # init_test_logger replaces this global; restore it after each test.
    monkeypatch.setattr(logger, "_compute_logger_metadata", logger._compute_logger_metadata)
    init_test_logger("connection-audio-tests")
    with logger._internal_with_memory_background_logger() as bgl:
        # The override above is per thread, and recordings have their own.
        monkeypatch.setattr(logger._state, "_global_bg_logger", logger.LazyValue(lambda: bgl, use_mutex=False))
        yield bgl


@pytest.fixture(autouse=True)
def files(monkeypatch):
    """Uploaded files, as raw PCM whether or not PyAV is installed."""
    uploaded = []

    def upload(attachment):
        uploaded.append(attachment.data)
        return {"upload_status": "done"}

    monkeypatch.setattr("braintrust._audio.session.encoding_stack", lambda *args, **kwargs: ())
    monkeypatch.setattr(logger.Attachment, "upload", upload)
    return uploaded


def tone(value, samples=SAMPLES):
    return array("h", [value]).tobytes() * samples


def finish(audio):
    audio.finish().result(10)


def warnings(caplog):
    return [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_input_shape():
    assert connection_input(MESSAGES, audio=False) is MESSAGES
    assert connection_input(MESSAGES, audio=True) == {"messages": MESSAGES}


@pytest.fixture
def encoder_loads(monkeypatch):
    """Attempts to load the encoder, which all fail."""
    attempts = []

    def fail(config):
        attempts.append(config)
        raise OSError("libavcodec could not be loaded")

    monkeypatch.setattr(module, "create_stack", fail)
    module._load_encoder.cache_clear()
    yield attempts
    module._load_encoder.cache_clear()


@pytest.mark.parametrize("user, agent, attempts", [(False, False, 0), (True, False, 1), (False, True, 1)])
def test_prepare_tries_to_load_the_encoder_once_if_recording(encoder_loads, caplog, user, agent, attempts):
    # An application may wrap a client for every request, and a failed import isn't remembered by Python.
    for _ in range(3):
        ConnectionAudio.prepare(user=user, agent=agent)
    assert len(encoder_loads) == attempts and not warnings(caplog)


def test_nothing_to_record_never_builds_a_recorder(memory, monkeypatch):
    built = []
    monkeypatch.setattr(module, "AudioSessionRecorder", lambda *args, **kwargs: built.append(args))
    span = logger.start_span(name="connection")
    memory.pop()
    assert ConnectionAudio.start(span, user=False, agent=False) is None
    assert ConnectionAudio.start(logger.NOOP_SPAN, user=True, agent=True) is None
    assert not built and not memory.pop()


def test_both_directions_share_one_recording_on_the_connection_span(memory, files):
    span = logger.start_span(name="connection", input=connection_input(MESSAGES, audio=True))
    audio = ConnectionAudio.start(span, user=True, agent=True)

    # Both directions start with silence. Some Windows clocks only move every 16 ms.
    time.sleep(0.05)
    # No event loop here, and each direction on its own thread.
    speakers = [
        threading.Thread(target=lambda add=add, value=value: [add(tone(value), RATE) for _ in range(10)])
        for add, value in ((audio.sent, 1000), (audio.received, -2000))
    ]
    for speaker in speakers:
        speaker.start()
    for speaker in speakers:
        speaker.join()
    span.end(end_time=1234.5)
    finish(audio)

    (row,) = memory.pop()
    assert row["metrics"]["end"] == 1234.5
    assert row["input"]["messages"] == MESSAGES
    assert list(row["input"]["audio"]) == ["part-0"]
    metadata = row["metadata"]
    assert metadata["audio.sources"] == {
        "provider-input": {"label": "Audio sent"},
        "provider-output": {"label": "Audio received"},
    }
    segment = metadata["audio.segments"]["part-0"]
    assert (segment["state"], segment["attachment"]) == ("ready", {"ref": "/input/audio/part-0"})
    assert segment["channels"] == {"0": {"sources": ["provider-input"]}, "1": {"sources": ["provider-output"]}}

    (pcm,) = files
    samples = array("h", pcm)
    assert set(samples[0::2]) == {0, 1000} and samples[0::2].count(1000) >= 10 * SAMPLES - 10
    assert set(samples[1::2]) == {0, -2000} and samples[1::2].count(-2000) >= 10 * SAMPLES - 10


@pytest.mark.parametrize("user, value, source", [(True, 1000, "provider-input"), (False, -2000, "provider-output")])
def test_only_the_opted_in_direction_is_recorded(memory, files, monkeypatch, caplog, user, value, source):
    queued, record = [], ConnectionAudio._record

    def remember(self, source, *args):
        queued.append(source)
        record(self, source, *args)

    monkeypatch.setattr(ConnectionAudio, "_record", remember)
    span = logger.start_span(name="connection")
    audio = ConnectionAudio.start(span, user=user, agent=not user)
    audio.sent(tone(1000), RATE)
    audio.received(tone(-2000), RATE)
    span.end()
    finish(audio)

    (row,) = memory.pop()
    assert list(row["metadata"]["audio.sources"]) == [source]
    # The other direction isn't even queued, and leaving it out is nothing to warn about.
    assert queued == [source] and not warnings(caplog)
    # One channel, with nothing of the other direction in it.
    (pcm,) = files
    assert set(array("h", pcm)) <= {0, value} and value in array("h", pcm)


def test_an_odd_last_byte_is_dropped(memory, files, caplog):
    audio = ConnectionAudio.start(logger.start_span(name="connection"), user=False, agent=True)
    for pcm in (tone(5) + b"\1", b"\1", b"", memoryview(tone(5))):
        audio.received(pcm, RATE)
    audio.received(tone(5) + b"\1\1", RATE, channels=2)
    finish(audio)
    (pcm,) = files
    assert array("h", pcm).count(5) >= 2.5 * SAMPLES - 5
    assert not warnings(caplog)


def test_audio_after_finish_is_ignored(memory, files):
    audio = ConnectionAudio.start(logger.start_span(name="connection"), user=True, agent=False)
    audio.sent(tone(1), RATE)
    finished = audio.finish()
    audio.sent(tone(2), RATE)
    assert audio.finish() is finished
    finished.result(10)
    (pcm,) = files
    assert 2 not in array("h", pcm)


def broken(*args, **kwargs):
    raise RuntimeError("recording broke")


def fails_to_start(monkeypatch):
    monkeypatch.setattr(module, "AudioSessionRecorder", broken)


def fails_mid_call(monkeypatch):
    monkeypatch.setattr(AudioSessionRecorder, "record_stream", broken)


def fails_to_upload(monkeypatch):
    monkeypatch.setattr(logger.Attachment, "upload", broken)


def fails_to_finish(monkeypatch):
    monkeypatch.setattr(AudioSessionRecorder, "finish", broken)


@pytest.mark.parametrize("break_it", [fails_to_start, fails_mid_call, fails_to_upload, fails_to_finish])
def test_failures_stay_out_of_the_connection_and_its_span(memory, monkeypatch, caplog, break_it):
    break_it(monkeypatch)
    span = logger.start_span(name="connection", input=connection_input(MESSAGES, audio=True))
    audio = ConnectionAudio.start(span, user=True, agent=True)
    assert (audio is None) == (break_it is fails_to_start)
    if audio is not None:
        for _ in range(5):
            audio.sent(tone(1), RATE)
            audio.received(tone(2), RATE)
    span.log(metrics={"usage_seconds": 7})
    span.end()
    if audio is not None:
        finish(audio)

    (row,) = memory.pop()
    assert row["input"] == {"messages": MESSAGES}
    assert row["metrics"]["usage_seconds"] == 7 and row["metrics"]["end"]
    # The recorder reports a failed upload on the span itself.
    assert len(warnings(caplog)) == (0 if break_it is fails_to_upload else 1)
    if break_it is fails_to_upload:
        assert row["metadata"]["audio.segments"]["part-0"]["state"] == "omitted"


def test_the_ended_span_is_delivered_before_the_last_file(memory, monkeypatch):
    order = []

    def flush(*args, **kwargs):
        if not order:
            # Long enough for an upload that didn't wait to get ahead.
            time.sleep(0.3)
        order.append("flush")

    def upload(attachment):
        order.append("upload")
        return {"upload_status": "done"}

    monkeypatch.setattr(type(memory), "flush", flush)
    monkeypatch.setattr(logger.Attachment, "upload", upload)
    span = logger.start_span(name="connection")
    audio = ConnectionAudio.start(span, user=True, agent=False)
    audio.sent(tone(1), RATE)
    span.end()
    finish(audio)
    assert order == ["flush", "upload", "flush"]


def test_a_stuck_delivery_does_not_stop_the_recording(memory, monkeypatch, files):
    release, flushes = threading.Event(), []

    def flush(*args, **kwargs):
        flushes.append(threading.current_thread())
        if len(flushes) == 1:
            release.wait(20)

    monkeypatch.setattr(module, "_EXIT_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(type(memory), "flush", flush)
    try:
        audio = ConnectionAudio.start(logger.start_span(name="connection"), user=True, agent=False)
        audio.sent(tone(1), RATE)
        finish(audio)
        assert len(files) == 1
    finally:
        release.set()


def test_a_failed_delivery_is_logged_and_does_not_stop_the_recording(memory, monkeypatch, files, caplog):
    monkeypatch.setattr(type(memory), "flush", broken)
    audio = ConnectionAudio.start(logger.start_span(name="connection"), user=True, agent=False)
    audio.sent(tone(1), RATE)
    finish(audio)
    assert len(files) == 1
    # It sends everything the application has logged, so the error can be about the application's own data.
    assert "recording broke" in caplog.text


def test_a_recording_nobody_finishes_is_released(memory):
    audio = ConnectionAudio.start(logger.start_span(name="connection"), user=True, agent=False)
    audio.sent(tone(1), RATE)
    # Let the loop take the audio, which refers to the recording until then.
    asyncio.run_coroutine_threadsafe(asyncio.sleep(0), background_loop()).result(5)
    released, before = weakref.ref(audio), len(module._started)
    del audio
    gc.collect()
    assert released() is None and len(module._started) < before


def run_script(code, *, hang=None, limit=2):
    """Run a script that ends normally. Return what it delivered and how long it stayed after its last line."""
    prelude = f"""
import logging, os, sys, threading, time
from braintrust import init_logger, start_span
from braintrust._audio import connection
from braintrust._audio.connection import ConnectionAudio

logging.basicConfig(level=logging.WARNING)
connection._EXIT_TIMEOUT_SECONDS = {limit}
init_logger(project="exit", project_id="project")

def close(name, seconds=1):
    span = start_span(name=name)
    audio = ConnectionAudio.start(span, user=True, agent=True)
    audio.sent(bytes(48000 * seconds), 24000)
    span.log(metrics={{"usage_seconds": 7}})
    span.end()
    started = time.monotonic()
    audio.finish()
    print("finish", time.monotonic() - started, flush=True)
    return audio

"""
    with braintrust_api(hang=hang) as api:
        result = run_in_subprocess(
            prelude + textwrap.dedent(code) + '\nprint("last", time.time(), flush=True)', env=api.env
        )
        ended = time.time()
    # Without PyAV the recorder says once that it stores raw PCM.
    noise = [line for line in result.stderr.splitlines() if "PyAV" not in line and "fork" not in line]
    assert result.returncode == 0 and not noise, result.stderr
    printed = [line.split() for line in result.stdout.splitlines()]
    assert all(float(line[1]) < 0.5 for line in printed if line[0] == "finish")
    (last,) = [float(line[1]) for line in printed if line[0] == "last"]
    return SimpleNamespace(rows=api.rows, files=api.files, stayed=ended - last, printed=printed)


def test_short_script_keeps_its_last_file():
    ran = run_script("close('one')", limit=30)
    one = merged(ran.rows, "one")
    assert one.metrics["usage_seconds"] == 7 and one.metrics["end"]
    # The link arrives too, so the trace can find the file.
    assert len(ran.files) == 1 and list(one.input["audio"]) == ["part-0"]
    assert one.metadata["audio.segments"]["part-0"]["state"] == "ready"


def test_exit_saves_a_recording_nobody_finished():
    """Whenever the caller's own exit handler was registered, and whatever it forgets."""
    ran = run_script(
        """
        import atexit

        spans = []
        atexit.register(lambda: [span.end() for span in spans])
        assert ConnectionAudio.start(start_span(name="off"), user=False, agent=False) is None
        spans.append(start_span(name="one"))
        audio = ConnectionAudio.start(spans[0], user=True, agent=False)
        audio.sent(bytes(48000), 24000)
        spans[0].log(metrics={"usage_seconds": 7})
        """,
        limit=30,
    )
    one = merged(ran.rows, "one")
    assert one.metrics["usage_seconds"] == 7 and one.metrics["end"]
    assert len(ran.files) == 1 and list(one.input["audio"]) == ["part-0"]


def test_exit_without_pending_recordings_does_not_wait():
    assert run_script("close('one').finish().result(10)", limit=30).stayed < 1.5


def test_hung_upload_does_not_hold_the_process_past_the_limit():
    ran = run_script("close('one')", hang="/attachment")
    assert 1.5 < ran.stayed < 5
    assert merged(ran.rows, "one").metrics["usage_seconds"] == 7


def test_pending_recordings_share_one_limit():
    ran = run_script("for name in 'abcde': close(name)", hang="/attachment")
    assert 1.5 < ran.stayed < 5
    assert all(merged(ran.rows, name).metrics["usage_seconds"] == 7 for name in "abcde")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork()")
def test_forked_child_exits_without_waiting_for_its_parents_recordings():
    ran = run_script(
        """
        from braintrust.logger import Attachment

        # The last file starts once the ended span is sent. Forking while the logger sends would
        # copy its lock, held by a thread that the child doesn't have.
        uploading = threading.Event()
        Attachment.upload = lambda attachment: uploading.set() or time.sleep(20)
        close('one')
        assert uploading.wait(10)
        started = time.monotonic()
        child = os.fork()
        if child == 0:
            # A normal exit, with exit handlers. It inherited no thread that could finish the recording.
            sys.exit()
        os.waitpid(child, 0)
        print("child", time.monotonic() - started, flush=True)
        """
    )
    (child,) = [float(line[1]) for line in ran.printed if line[0] == "child"]
    assert child < 1 and 1 < ran.stayed < 5


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork()")
def test_forked_child_waits_once_for_its_own_recordings():
    """A child of ``os.fork()`` keeps its parent's exit handlers."""
    # Nothing is sent, because macOS can crash a forked child that opens an HTTP connection.
    result = run_in_subprocess(
        """
        import os, sys, time
        from braintrust import logger
        from braintrust._audio import connection, session
        from braintrust._audio.connection import ConnectionAudio
        from braintrust.test_helpers import init_test_logger

        init_test_logger("fork")
        memory = logger._MemoryBackgroundLogger()
        logger._state._global_bg_logger = logger.LazyValue(lambda: memory, use_mutex=False)
        session.encoding_stack = lambda *args, **kwargs: ()
        connection._EXIT_TIMEOUT_SECONDS = 2
        logger.Attachment.upload = lambda self: {"upload_status": "done"}

        def record():
            audio = ConnectionAudio.start(logger.start_span(name="call"), user=True, agent=False)
            audio.sent(bytes(960), 48000)
            return audio.finish()

        record().result(5)
        started = time.monotonic()
        child = os.fork()
        if child == 0:
            logger.Attachment.upload = lambda self: time.sleep(20)
            record()
            sys.exit()
        _, status = os.waitpid(child, 0)
        print("child", status, time.monotonic() - started, flush=True)
        """
    )
    _, status, waited = result.stdout.split()
    assert status == "0", result.stderr
    # The limit is 2 seconds.
    assert 1.5 < float(waited) < 3.5


def test_work_runs_even_if_no_thread_can_start(monkeypatch):
    """Some Python versions refuse new threads while exiting."""
    monkeypatch.setattr(threading.Thread, "start", broken)
    assert _DaemonThreads().submit(lambda: threading.current_thread()).result(0) is threading.current_thread()


def test_background_loop_is_shared_and_never_holds_the_process_open():
    loop = background_loop()
    assert background_loop() is loop and loop.is_running()

    async def where():
        return threading.current_thread()

    thread = asyncio.run_coroutine_threadsafe(where(), loop).result(5)
    assert thread.daemon and thread is not threading.current_thread()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork()")
def test_forked_child_records_nothing_of_its_parents_and_can_start_its_own():
    # In a fresh process, because forking copies whatever the test runner is doing.
    result = run_in_subprocess(
        """
        import os
        from braintrust import logger
        from braintrust._audio import session
        from braintrust._audio.connection import ConnectionAudio
        from braintrust.test_helpers import init_test_logger

        init_test_logger("fork")
        memory = logger._MemoryBackgroundLogger()
        logger._state._global_bg_logger = logger.LazyValue(lambda: memory, use_mutex=False)
        session.encoding_stack = lambda *args, **kwargs: ()
        logger.Attachment.upload = lambda self: {"upload_status": "done"}

        def segments(audio):
            audio.sent(bytes(960), 48000)
            audio.finish().result(5)
            return sum(len(row["metadata"].get("audio.segments", {})) for row in memory.pop())

        audio = ConnectionAudio.start(logger.start_span(name="parent"), user=True, agent=False)
        child = os.fork()
        if child == 0:
            memory.pop()
            print("child, parent's recording", segments(audio), flush=True)
            # Nothing piles up for a thread that this process doesn't have.
            print("child, waiting", len(audio._loop._ready), flush=True)
            own = ConnectionAudio.start(logger.start_span(name="child"), user=True, agent=False)
            print("child, own recording", segments(own), flush=True)
            os._exit(0)
        os.waitpid(child, 0)
        print("parent", segments(audio), flush=True)
        """
    )
    assert "child, parent's recording 0" in result.stdout, result.stderr
    assert "child, waiting 0" in result.stdout, result.stderr
    assert "child, own recording 1" in result.stdout, result.stderr
    assert "parent 1" in result.stdout, result.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork()")
def test_forked_child_never_waits_for_its_parents_threads():
    """A fork copies locks as they are, and the parent's unfinished work never completes in the child."""
    result = run_in_subprocess(
        """
        import os, threading
        from braintrust import logger
        from braintrust._audio import worker
        from braintrust._audio.connection import ConnectionAudio
        from braintrust.test_helpers import init_test_logger

        init_test_logger("fork")
        memory = logger._MemoryBackgroundLogger()
        logger._state._global_bg_logger = logger.LazyValue(lambda: memory, use_mutex=False)
        release = threading.Event()

        def start():
            return ConnectionAudio.start(logger.start_span(name="parent"), user=True, agent=False)

        def in_child(name, check):
            child = os.fork()
            if child == 0:
                thread = threading.Thread(target=check, daemon=True)
                thread.start()
                thread.join(3)
                print(name, "blocked" if thread.is_alive() else "returned", flush=True)
                os._exit(0)
            os.waitpid(child, 0)

        audio = start()
        with audio._lock:
            in_child("finish", lambda: audio.finish().result())
        with worker._lock:
            in_child("background_loop", worker.background_loop)
        finishing = start()
        finishing._span.flush = lambda: release.wait(20)
        finishing.finish()
        in_child("already finishing", lambda: finishing.finish().result())
        release.set()
        """
    )
    for name in ("finish", "background_loop", "already finishing"):
        assert f"{name} returned" in result.stdout, result.stdout + result.stderr


@pytest.mark.skipif(
    sys.version_info < (3, 13) or not hasattr(os, "fork"),
    reason="forked multiprocessing workers run no exit handlers before Python 3.13",
)
def test_forked_worker_saves_its_recording_after_its_parent_recorded():
    """A worker starts without its parent's exit handlers, so it needs its own."""
    result = run_in_subprocess(
        """
        import atexit, multiprocessing
        from braintrust import logger
        from braintrust._audio import session
        from braintrust._audio.connection import ConnectionAudio
        from braintrust.test_helpers import init_test_logger

        init_test_logger("fork")
        memory = logger._MemoryBackgroundLogger()
        logger._state._global_bg_logger = logger.LazyValue(lambda: memory, use_mutex=False)
        session.encoding_stack = lambda *args, **kwargs: ()
        logger.Attachment.upload = lambda self: {"upload_status": "done"}

        def work():
            memory.pop()
            atexit.register(lambda: print("worker", memory.pop()[0]["input"]["audio"].keys(), flush=True))
            audio = ConnectionAudio.start(logger.start_span(name="worker"), user=True, agent=False)
            audio.sent(bytes(960), 48000)
            audio.finish()

        ConnectionAudio.start(logger.start_span(name="parent"), user=True, agent=False).finish().result(5)
        worker = multiprocessing.get_context("fork").Process(target=work)
        worker.start()
        worker.join(20)
        """
    )
    assert "worker dict_keys(['part-0'])" in result.stdout, result.stdout + result.stderr
