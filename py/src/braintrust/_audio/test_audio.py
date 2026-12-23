import asyncio
import io
import math
import random
import subprocess
import sys
import threading
import wave
from array import array
from dataclasses import replace
from fractions import Fraction
from functools import partial
from itertools import permutations
from types import MappingProxyType

import pytest
from braintrust._audio import recorder as recorder_module
from braintrust._audio.config import AudioEncoding, AudioRecordingOptions
from braintrust._audio.middleware import encoding_stack, run_middleware
from braintrust._audio.recorder import AudioRecorder
from braintrust._audio.types import AudioChannel, AudioResult, SegmentMeta
from braintrust._audio.worker import run_native


def pcm(values):
    return array("h", values).tobytes()


def recorder(*, duration=0.01, threshold=1024 * 1024, middleware=(), on_segment=None, max_duration=None):
    segments, omitted = [], []

    async def collect(result):
        segments.append(result)
        if on_segment is not None:
            await on_segment(result)

    instance = AudioRecorder(
        sources=("input", "output"),
        options=AudioRecordingOptions(
            segment_duration_seconds=duration,
            flush_threshold_bytes=threshold,
            max_duration_seconds=max_duration,
        ),
        middleware=middleware,
        on_segment=collect,
        on_omitted=lambda *args: omitted.append(args),
    )
    return instance, segments, omitted


@pytest.mark.asyncio
@pytest.mark.parametrize("rate", [16000, 24000, 44100, 48000])
async def test_packet_splits_keep_exact_phase_and_length(rate):
    async def record(split):
        instance, segments, omitted = recorder()
        count = rate // 5
        values = [i % 1000 for i in range(count)]
        for start in range(0, count, split):
            instance.record(
                "input",
                pcm(values[start : start + split]),
                sample_rate_hz=rate,
                channels=1,
                offset_ns=Fraction(start * 1_000_000_000, rate),
            )
        instance.advance(200_000_000)
        await instance.finish()
        assert not omitted
        assert sum(s.meta.sample_count for s in segments) == 9600
        return b"".join(s.data for s in segments)

    assert await record(137) == await record(rate)


@pytest.mark.asyncio
@pytest.mark.parametrize("advance", [False, True])
@pytest.mark.parametrize("count", [480, 960])
async def test_duration_limit_waits_for_all_sources(advance, count):
    instance, segments, omitted = recorder(max_duration=0.01)
    assert instance.record("input", pcm([100] * count), sample_rate_hz=48000, channels=1, offset_ns=0)
    assert instance.record("output", pcm([200] * 480), sample_rate_hz=48000, channels=1, offset_ns=0)
    assert not instance.record("output", pcm([300] * 480), sample_rate_hz=48000, channels=1, offset_ns=10_000_000)
    if advance:
        instance.advance(10_000_000)
        assert instance.reason == "duration_limit"
        assert not instance.record("input", pcm([400]), sample_rate_hz=48000, channels=1, offset_ns=10_000_000)
    result = await instance.finish()
    samples = array("h")
    samples.frombytes(b"".join(s.data for s in segments))
    assert samples == array("h", [100, 200] * 480)
    assert result.reason == "duration_limit"
    assert not omitted


@pytest.mark.asyncio
@pytest.mark.parametrize("rate", [16000, 24000, 44100, 48000])
@pytest.mark.parametrize("threshold", [1, 1024 * 1024])
async def test_progressive_resampling_waits_for_packet_lookahead(rate, threshold):
    async def record(progressive):
        instance, segments, omitted = recorder(threshold=threshold)
        for index, value in enumerate((0, 10000, -10000)):
            assert instance.record(
                "input",
                pcm([value] * (rate // 100)),
                sample_rate_hz=rate,
                channels=1,
                offset_ns=index * 10_000_000,
            )
            if progressive:
                instance.advance((index + 1) * 10_000_000)
                if instance._task is not None:
                    await instance._task
                if index == 1:
                    assert segments  # Lookahead releases audio before finish.
        await instance.finish()
        assert not omitted
        return b"".join(s.data for s in segments)

    assert await record(True) == await record(False)


@pytest.mark.asyncio
@pytest.mark.parametrize("order", list(permutations(range(3))))
@pytest.mark.parametrize("progressive", [False, True])
async def test_resampling_is_independent_of_packet_arrival_order(order, progressive):
    async def record(indices):
        instance, segments, omitted = recorder()
        for index in indices:
            assert instance.record(
                "input",
                pcm([index * 10000] * 240),
                sample_rate_hz=24000,
                channels=1,
                offset_ns=index * 10_000_000,
            )
        if progressive:
            instance.advance(20_000_000)
            await instance._task
            assert len(segments) == 2  # Both boundaries have contiguous lookahead.
        await instance.finish()
        assert not omitted
        return b"".join(s.data for s in segments)

    expected = await record(range(3))
    samples = array("h")
    samples.frombytes(expected)
    assert samples[959 * 2] == 15000
    assert await record(order) == expected


@pytest.mark.asyncio
async def test_resampling_tail_released_when_watermark_passes_packet_end():
    instance, segments, omitted = recorder()
    instance.record("input", pcm([100] * 240), sample_rate_hz=24000, channels=1, offset_ns=0)
    instance.advance(10_000_000)
    if instance._task is not None:
        await instance._task
    assert not segments
    # No contiguous packet can arrive once the watermark passes its start.
    instance.advance(10_100_000)
    await instance._task
    assert len(segments) == 1
    samples = array("h")
    samples.frombytes(segments[0].data)
    assert samples == array("h", [100, 0] * 480)
    await instance.finish()
    assert not omitted


@pytest.mark.asyncio
async def test_unavailable_audio_is_clamped_to_duration_limit():
    instance, segments, omitted = recorder(max_duration=0.01)
    instance.unavailable(0, 20_000_000, "unavailable")
    instance.unavailable(20_000_000, 30_000_000, "unavailable")
    result = await instance.finish()
    assert not segments
    assert len(omitted) == 1
    assert omitted[0][0].sample_count == 480
    assert result.reason == "duration_limit"


@pytest.mark.asyncio
async def test_sparse_timeline_downmix_and_channel_alignment():
    instance, segments, omitted = recorder(duration=0.1)
    instance.record("input", pcm([200, 400] * 480), sample_rate_hz=48000, channels=2, offset_ns=5_000_000)
    instance.record("output", pcm([800] * 240), sample_rate_hz=24000, channels=1, offset_ns=20_000_000)
    await instance.finish()
    samples = array("h")
    samples.frombytes(segments[0].data)
    assert len(samples) == 1440 * 2
    assert samples[240 * 2 : 720 * 2 : 2] == array("h", [300] * 480)
    assert samples[960 * 2 + 1 :: 2] == array("h", [800] * 480)
    assert samples[: 240 * 2] == array("h", [0] * 480)
    assert not omitted


@pytest.mark.asyncio
async def test_size_threshold_waits_for_watermark_and_congestion_preserves_samples():
    gate = asyncio.Event()

    async def slow_upload(_):
        await gate.wait()

    instance, segments, omitted = recorder(duration=60, threshold=32, on_segment=slow_upload)
    for index in range(10):
        instance.record("input", pcm([index] * 480), sample_rate_hz=48000, channels=1, offset_ns=index * 10_000_000)
    await asyncio.sleep(0)
    assert not segments
    instance.advance(50_000_000)
    for _ in range(50):
        if segments:
            break
        await asyncio.sleep(0.005)
    assert len(segments) == 1
    for index in range(10, 20):
        instance.record("input", pcm([index] * 480), sample_rate_hz=48000, channels=1, offset_ns=index * 10_000_000)
    instance.advance(200_000_000)
    gate.set()
    await instance.finish()
    samples = array("h")
    samples.frombytes(b"".join(s.data for s in segments))
    assert samples[::2] == array("h", (value for index in range(20) for value in [index] * 480))
    assert not omitted


async def run_inline(function, *args, **options):
    """Stand in for the worker pool so that recorders under comparison never race."""
    return function(*args)


async def settle():
    for _ in range(20):
        await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("duration", "threshold", "marker_ms", "saved_samples"),
    [
        pytest.param(60, 32 * 1024 * 1024, None, 0, id="filling-a-segment"),
        pytest.param(10, 32 * 1024 * 1024, 5_050, 0, id="late-marker-past-segment-duration"),
        # Playback pauses at 5 s and holds the marker there. Its last sample
        # waits for the next frame, so nothing more is saved, however much the
        # other source buffers.
        pytest.param(5, 32 * 1024 * 1024, 5_000, 0, id="pause-holds-segment-boundary"),
        pytest.param(60, 96_000, 5_000, 5 * 48000 - 5, id="pause-holds-bytes-over-threshold"),
    ],
)
async def test_recording_a_frame_does_not_revisit_the_buffer(
    monkeypatch, duration, threshold, marker_ms, saved_samples
):
    visited = set()

    class Visited(recorder_module.Packet):
        def __getattribute__(self, name):
            visited.add(id(self))
            return super().__getattribute__(name)

    monkeypatch.setattr(recorder_module, "Packet", Visited)
    monkeypatch.setattr(recorder_module, "run_native", run_inline)
    instance, _, omitted = recorder(duration=duration, threshold=threshold)
    frame = pcm([100] * 800)
    for start_ms in range(0, 59_000, 100):
        for source in ("input", "output"):
            if source == "output" and start_ms == marker_ms:
                continue
            visited.clear()
            instance.record(source, frame, sample_rate_hz=8000, channels=1, offset_ns=start_ms * 1_000_000)
            instance.advance(min(start_ms, marker_ms or start_ms) * 1_000_000)
            # Finding a position in 1,180 frames takes about 11 visits.
            assert len(visited) <= 50, f"One frame visited {len(visited)} buffered frames at {start_ms} ms"
            await settle()  # Processing a finished segment is not per-frame work.
    assert instance.buffered_bytes > 50 * len(frame)
    await instance.abort("test_complete")
    assert instance.buffered_bytes == 0
    assert [meta.start_sample for meta, _ in omitted] == [saved_samples]


def cut_by_full_scan(instance):
    """Decide the next cut from every buffered packet, as the definition of correct."""
    eligible = min(instance._end, instance._watermark)
    if not instance._finishing and instance.reason != "duration_limit":
        following = {}
        for packet in reversed(instance._packets):
            if instance._watermark <= packet.end and not recorder_module._continues(
                packet, following.get(packet.source)
            ):
                last_sample = packet.start + Fraction((packet.count - 1) * 48000, packet.rate)
                eligible = min(eligible, math.floor(last_sample) + 1)
            following[packet.source] = packet
    target = instance._sealed + max(1, round(instance.options.segment_duration_seconds * 48000))
    if eligible <= instance._sealed:
        return None
    if eligible >= target:
        return target
    buffered = sum(len(packet.data) for packet in instance._packets)
    return eligible if instance._finishing or buffered >= instance.options.flush_threshold_bytes else None


def random_call(rng):
    """Yield recorder operations: jitter, gaps, overlap, resampling, silence and failures."""
    ends = {"input": Fraction(0), "output": Fraction(0)}
    formats = {source: (rng.choice([8000, 16000, 24000, 44100, 48000]), rng.choice([1, 1, 2])) for source in ends}
    sources = rng.choice([("input", "output"), ("input", "output"), ("input",)])
    late = rng.random() < 0.3
    for _ in range(80):
        action = rng.random()
        if action < 0.55:
            source = rng.choice(sources)
            if rng.random() < 0.05:
                formats[source] = (rng.choice([8000, 24000, 48000]), rng.choice([1, 2]))
            rate, channels = formats[source]
            count = rng.choice([1, rate // 1000, rate // 200, rate // 100, rate // 100, rate // 20])
            start = ends[source]
            placement = rng.random()
            if placement < 0.15:
                start += rng.randrange(1, 15_000_000)
            elif placement < 0.3:
                start = max(Fraction(0), start - rng.randrange(1, 15_000_000))
            duration = Fraction(count * 1_000_000_000, rate)
            frames = [(start, count)]
            if rng.random() < 0.15:  # The second frame arrives first.
                frames.insert(0, (start + duration, count))
            for offset, samples in frames:
                data = pcm([rng.randrange(-9000, 9000) for _ in range(samples * channels)])
                yield "record", (source, data), {"sample_rate_hz": rate, "channels": channels, "offset_ns": offset}
                ends[source] = max(ends[source], offset + duration)
        elif action < 0.85:
            if not late or rng.random() < 0.1:
                through = rng.choice([min, max])(ends[source] for source in sources)
                yield "advance", (rng.choice([through, round(through), max(0, through - 1_000_000)]),), {}
        elif action < 0.9:
            start = max(ends.values()) + rng.randrange(-5_000_000, 5_000_000)
            yield "unavailable", (start, start + rng.randrange(1, 12_000_000), "unavailable"), {}
        elif action < 0.98:
            yield rng.choice(["hold_uploads", "release_uploads", "release_uploads"]), (), {}
        elif action < 0.985:
            yield "fail_uploads", (), {}
        elif action < 0.99:
            yield "discard", ("privacy_restricted",), {}
    if rng.random() < 0.15:
        yield "abort", ("shutdown_timeout",), {}
    else:
        yield "finish", (), {}


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(60))
async def test_cuts_and_output_match_a_full_scan_of_the_buffer(monkeypatch, seed):
    monkeypatch.setattr(recorder_module, "run_native", run_inline)

    async def record(full_scan):
        rng = random.Random(seed)
        uploads = asyncio.Event()
        uploads.set()
        failing = False

        async def upload(_):
            await uploads.wait()
            if failing:
                raise RuntimeError("upload failed")

        instance, segments, omitted = recorder(
            duration=rng.choice([0.005, 0.02, 0.05]),
            threshold=rng.choice([1, 2000, 20_000, 1024 * 1024]),
            max_duration=rng.choice([None, None, None, 0.1]),
            on_segment=upload,
        )
        if full_scan:
            monkeypatch.setattr(instance, "_cut", lambda: cut_by_full_scan(instance))
        history = []
        for operation, args, kwargs in random_call(rng):
            outcome = None
            if operation == "hold_uploads":
                uploads.clear()
            elif operation == "release_uploads":
                uploads.set()
            elif operation == "fail_uploads":
                failing = True
            else:
                if operation == "finish":
                    uploads.set()
                try:
                    outcome = getattr(instance, operation)(*args, **kwargs)
                    if asyncio.iscoroutine(outcome):
                        outcome = await outcome
                except ValueError as error:
                    outcome = str(error)
            await settle()
            assert instance.buffered_bytes == sum(len(packet.data) for packet in instance._packets)
            history.append((operation, outcome, instance.buffered_bytes, len(segments), len(omitted)))
        return history, segments, omitted, instance.reason

    assert await record(full_scan=False) == await record(full_scan=True)


@pytest.mark.asyncio
async def test_finish_processes_audio_queued_behind_a_slow_upload():
    release = asyncio.Event()
    uploading = asyncio.Event()

    async def slow_upload(_):
        uploading.set()
        await release.wait()

    instance, segments, omitted = recorder(duration=0.01, on_segment=slow_upload)
    for index in range(4):
        # The last frame is too short to fill a segment.
        data = pcm([index + 1] * (480 if index < 3 else 240))
        instance.record("input", data, sample_rate_hz=48000, channels=1, offset_ns=index * 10_000_000)
    instance.advance(35_000_000)
    await asyncio.wait_for(uploading.wait(), 5)
    finishing = asyncio.create_task(instance.finish())
    await settle()
    assert len(segments) == 1
    release.set()
    result = await asyncio.wait_for(finishing, 5)
    assert result.segments == 4
    assert [(segment.meta.index, segment.meta.sample_count) for segment in segments] == [
        (0, 480),
        (1, 480),
        (2, 480),
        (3, 240),
    ]
    assert [array("h", segment.data)[0] for segment in segments] == [1, 2, 3, 4]
    assert instance.buffered_bytes == 0
    assert not omitted


@pytest.mark.parametrize("mapping", [dict, MappingProxyType])
def test_segment_attributes_are_reused_and_isolated_from_caller_mutations(mapping):
    attributes = {"nested": {"list": [1]}}
    meta = SegmentMeta(0, 0, 48, 48000, (AudioChannel(("input",)),), attributes=mapping(attributes))
    changed = replace(meta, mime_type="audio/wav")
    assert changed.attributes is meta.attributes

    attributes["nested"]["list"].append(2)
    attributes["extra"] = True
    assert meta.attributes == {"nested": {"list": (1,)}}
    with pytest.raises(TypeError):
        meta.attributes["extra"] = True
    with pytest.raises(TypeError):
        meta.attributes["nested"]["extra"] = True
    with pytest.raises(TypeError):
        meta.attributes["nested"]["list"][0] = 2

    replacement = {"nested": {"list": [3]}}
    changed = replace(meta, attributes=mapping(replacement))
    replacement["nested"]["list"].append(4)
    assert changed.attributes is not meta.attributes
    assert changed.attributes == {"nested": {"list": (3,)}}


@pytest.mark.asyncio
async def test_middleware_rejects_calling_next_twice():
    meta = SegmentMeta(0, 0, 48, 48000, (AudioChannel(("input",)),))

    async def twice(data, current, next):
        await next(data, current)
        return await next(data, current)

    with pytest.raises(ValueError, match="more than once"):
        await run_middleware((twice,), bytes(96), meta)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "sample_count", "message"),
    [
        (None, 48, "final bytes"),
        (bytearray(96), 48, "final bytes"),
        (bytes(94), 48, "PCM byte length"),
        (bytes(96), 49, "identity, placement"),
    ],
)
async def test_middleware_validates_final_result_after_nested_layers(data, sample_count, message):
    meta = SegmentMeta(0, 0, 48, 48000, (AudioChannel(("input",)),))

    async def passthrough(data, current, next):
        return await next(data, current)

    async def invalid(payload, current, next):
        return None if data is None else AudioResult(data, replace(current, sample_count=sample_count))

    with pytest.raises(ValueError, match=message):
        await run_middleware((passthrough, passthrough, invalid), bytes(96), meta)


@pytest.mark.asyncio
async def test_middleware_rejects_invalid_metadata_before_calling_downstream():
    meta = SegmentMeta(0, 0, 48, 48000, (AudioChannel(("input",)),))

    async def invalid(data, current, next):
        return await next(data, replace(current, sample_count=49))

    async def downstream(data, current, next):
        pytest.fail("Invalid segment metadata reached downstream middleware")

    with pytest.raises(ValueError, match="identity, placement"):
        await run_middleware((invalid, downstream), bytes(96), meta)


@pytest.mark.asyncio
async def test_wav_requires_no_optional_backend_and_preserves_tiny_tail():
    meta = SegmentMeta(0, 0, 137, 48000, (AudioChannel(("input",)),))
    result = await run_middleware(encoding_stack(AudioEncoding(codec="pcm", container="wav")), pcm(range(137)), meta)
    with wave.open(io.BytesIO(result.data)) as decoded:
        assert decoded.getnframes() == 137
        assert decoded.readframes(137) == pcm(range(137))


@pytest.mark.asyncio
async def test_native_work_completes_after_awaiter_cancellation():
    started, release, completed = threading.Event(), threading.Event(), threading.Event()
    payload = bytearray(b"owned")

    def native(data):
        started.set()
        release.wait(5)
        assert data == b"owned"
        completed.set()

    task = asyncio.create_task(run_native(native, payload))
    await asyncio.to_thread(started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    assert await asyncio.to_thread(completed.wait, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("starts_segment", [False, True])
@pytest.mark.parametrize("separate_loop", [False, True])
async def test_native_worker_admits_waiting_sessions_in_order_and_removes_cancelled_waiters(
    separate_loop, starts_segment
):
    run = partial(run_native, starts_segment=starts_segment)
    started = [threading.Event() for _ in range(4)]
    release = [threading.Event() for _ in range(3)]
    loop = asyncio.get_running_loop()
    queued = asyncio.Event()

    async def first_waiter():
        task = asyncio.create_task(run(blocking, 2))
        # Notify after the task has had a turn to request admission on its loop.
        asyncio.get_running_loop().call_soon(loop.call_soon_threadsafe, queued.set)
        return await task

    def blocking(index):
        started[index].set()
        assert release[index].wait(5)

    tasks = [asyncio.create_task(run(blocking, index)) for index in range(2)]
    try:
        for event in started[:2]:
            assert await asyncio.to_thread(event.wait, 5)
        first = asyncio.create_task(
            asyncio.to_thread(asyncio.run, first_waiter()) if separate_loop else first_waiter()
        )
        tasks.append(first)
        await asyncio.wait_for(queued.wait(), 5)
        cancelled = asyncio.create_task(run(lambda: pytest.fail("Cancelled job was submitted")))
        last = asyncio.create_task(run(started[3].set))
        tasks.extend([cancelled, last])

        queue_ready = asyncio.Event()
        loop.call_soon(queue_ready.set)
        await asyncio.wait_for(queue_ready.wait(), 5)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        release[0].set()
        assert await asyncio.to_thread(started[2].wait, 5)
        assert not started[3].is_set()
        release[2].set()
        assert await asyncio.to_thread(started[3].wait, 5)
    finally:
        for event in release:
            event.set()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_mixed_segments_are_finished_before_new_ones_are_mixed(monkeypatch):
    order = []
    render = recorder_module.render
    monkeypatch.setattr(recorder_module, "render", lambda *args: order.append("mix") or render(*args))
    release = [threading.Event() for _ in range(2)]
    busy = [asyncio.create_task(run_native(event.wait, 5)) for event in release]
    await settle()

    instance, segments, _ = recorder(duration=60)
    instance.record("input", pcm([100] * 480), sample_rate_hz=48000, channels=1, offset_ns=0)
    waiting = [asyncio.create_task(instance.finish())]
    await settle()
    # Another call's segment was mixed earlier, and only now asks to be encoded.
    waiting.append(asyncio.create_task(run_native(order.append, "encode")))
    await settle()
    assert not order

    release[0].set()  # Free one worker, so that the jobs run one at a time.
    await asyncio.gather(*waiting)
    release[1].set()
    await asyncio.gather(*busy)
    assert order == ["encode", "mix"]
    assert segments


def test_options_reject_unsupported_configuration():
    with pytest.raises(ValueError):
        AudioEncoding(codec="opus/ogg")
    with pytest.raises(ValueError):
        AudioRecordingOptions(segment_duration_seconds=float("nan"))


@pytest.mark.asyncio
async def test_unavailable_audio_is_omitted_instead_of_encoded_as_silence():
    instance, segments, omitted = recorder(duration=0.01)
    instance.record("input", pcm([100] * 1440), sample_rate_hz=48000, channels=1, offset_ns=0)
    instance.unavailable(10_000_000, 20_000_000, "playback_timing_unavailable")
    instance.advance(30_000_000)
    await instance.finish()
    assert [segment.meta.index for segment in segments] == [0, 2]
    assert len(omitted) == 1
    assert omitted[0][0].placement() == {"start_offset_ms": 10, "duration_ms": 10}
    assert omitted[0][1] == "playback_timing_unavailable"


def test_missing_codec_warns_once_and_explicit_opus_fails(caplog, monkeypatch):
    from braintrust._audio import middleware

    monkeypatch.setattr(middleware, "_warned_missing_codec", False)
    monkeypatch.setitem(sys.modules, "av", None)
    assert encoding_stack(None) == ()
    assert encoding_stack(None) == ()
    assert len([record for record in caplog.records if "recording raw PCM" in record.message]) == 1
    with pytest.raises(ValueError, match=r"Install braintrust\[audio\]"):
        encoding_stack(AudioEncoding(codec="opus", container="ogg"))


def test_tracing_only_session_has_no_media_imports_or_audio_workers():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from braintrust.logger import NOOP_SPAN
from braintrust.audio import AudioEncoding, AudioRecordingOptions
from braintrust._audio.config import AudioEncoding as InternalEncoding
from braintrust._audio.config import AudioRecordingOptions as InternalOptions
from braintrust._audio.session import AudioSessionRecorder
assert AudioEncoding is InternalEncoding
assert AudioRecordingOptions is InternalOptions
options = AudioRecordingOptions(encoding=AudioEncoding(codec="pcm", container="wav"))
from braintrust._audio import worker
session = AudioSessionRecorder(NOOP_SPAN)
assert session.recorder is None
assert worker._executor is None
assert not {'av', 'livekit', 'numpy'} & sys.modules.keys()
""",
        ],
        check=True,
    )


@pytest.mark.asyncio
async def test_terminal_transform_failure_never_reencodes_omitted_tail_as_silence():
    async def fail(data, meta, next):
        raise RuntimeError("terminal codec failure")

    instance, segments, omitted = recorder(duration=0.01, middleware=(fail,))
    instance.record("input", pcm([100] * 1440), sample_rate_hz=48000, channels=1, offset_ns=0)
    instance.advance(30_000_000)
    await instance.finish()
    await instance.finish()
    assert not segments
    assert [meta.placement() for meta, _ in omitted] == [
        {"start_offset_ms": 0, "duration_ms": 10},
        {"start_offset_ms": 10, "duration_ms": 20},
    ]
