import asyncio
import contextlib
import time
from array import array

import pytest
from braintrust import logger
from braintrust._audio.config import AudioEncoding, AudioRecordingOptions
from braintrust.integrations.livekit_agents import setup_livekit_agents
from braintrust.integrations.livekit_agents.compat import STATE_ATTR


def named(rows, name):
    return [row for row in rows if row.get("span_attributes", {}).get("name") == name]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "full",
        "interrupted",
        "resumed",
        "handoff",
        "capture_cancel",
        "unknown_timing",
        "duplicate",
        "early_progress",
        "progress_only",
        "endpoints",
        "paused_endpoints",
    ],
)
async def test_actual_roomio_playback_records_only_confirmed_audio(rooms, memory_logger, monkeypatch, mode):
    from livekit import rtc
    from livekit.agents import Agent, AgentSession

    monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", "true")
    monkeypatch.delenv("BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS", raising=False)
    uploads: list[logger.Attachment] = []
    native_discarded_seconds = 0.0

    def upload(attachment: logger.Attachment) -> dict[str, str]:
        uploads.append(attachment)
        return {"upload_status": "done"}

    monkeypatch.setattr(logger.Attachment, "upload", upload)
    assert setup_livekit_agents(
        audio=AudioRecordingOptions(
            encoding=AudioEncoding(codec="pcm", container=None),
            segment_duration_seconds=0.1,
        )
    )

    async def audio():
        for _ in range(30):
            yield rtc.AudioFrame(
                data=array("h", [1200] * 480).tobytes(), sample_rate=24000, num_channels=1, samples_per_channel=480
            )

    session = AgentSession()
    try:
        await asyncio.wait_for(session.start(Agent(instructions="test"), room=rooms[0], record=False), 15)
        owner = getattr(session, STATE_ATTR)
        if mode == "resumed":
            leaf = owner.tap.next_in_chain
            while leaf.next_in_chain is not None:
                leaf = leaf.next_in_chain

            def observe_discard(_event):
                nonlocal native_discarded_seconds
                # RoomIO 1.8.10 intentionally drops the device queue on pause.
                # Observe its counter before the final callback resets it.
                native_discarded_seconds = max(native_discarded_seconds, leaf._source_discarded_duration)

            leaf.on("playback_progressed", observe_discard)
        if mode == "duplicate":
            owner.tap.off("playback_progressed", owner.tap._progressed)

            def twice(event):
                owner.tap._progressed(event)
                owner.tap._progressed(event)

            owner.tap.on("playback_progressed", twice)
        if mode == "early_progress":
            downstream = owner.tap.next_in_chain
            capture = downstream.capture_frame
            first = True

            async def delayed_ack(frame):
                nonlocal first
                await capture(frame)
                if first:
                    first = False
                    await asyncio.sleep(frame.duration + 0.03)
                    leaf = downstream
                    while leaf.next_in_chain is not None:
                        leaf = leaf.next_in_chain
                    # Report the actual native device playhead while the tap's
                    # capture acknowledgement is still outstanding.
                    leaf._report_run(
                        offset=leaf._source_pushed_duration - leaf._audio_source.queued_duration, ended_at=time.time()
                    )

            monkeypatch.setattr(downstream, "capture_frame", delayed_ack)
        if mode == "capture_cancel":
            # Rare transport race: the real sink accepted a frame, but its
            # caller is cancelled before the acknowledgement returns. Keep all
            # real RoomIO/RTC behavior and inject only the blocked return path.
            downstream = owner.tap.next_in_chain
            capture = downstream.capture_frame

            async def blocked_capture(frame):
                await capture(frame)
                await asyncio.Event().wait()

            monkeypatch.setattr(downstream, "capture_frame", blocked_capture)
        if mode == "unknown_timing":
            # Exercise the actual endpoint-only event path without a timing
            # signal at the adapter's sole observation point.
            owner.tap.off("playback_started", owner.tap._started)
            owner.tap.off("playback_progressed", owner.tap._progressed)
        if mode == "progress_only":
            owner.tap.off("playback_started", owner.tap._started)
        if mode in ("endpoints", "paused_endpoints"):
            owner.tap.off("playback_progressed", owner.tap._progressed)
        started = asyncio.Event()
        session.output.audio.on("playback_started", lambda _: started.set())
        handle = session.say("heard text", audio=audio())
        if mode in ("interrupted", "resumed", "capture_cancel", "paused_endpoints"):
            await asyncio.wait_for(started.wait(), 5)
            await asyncio.sleep(0.12)
            if mode in ("interrupted", "capture_cancel"):
                handle.interrupt(force=True)
            else:
                session.output.audio.pause()
                await asyncio.sleep(0.1)
                session.output.audio.resume()
        await asyncio.wait_for(handle.wait_for_playout(), 5)
        if mode == "handoff":
            replacement = Agent(instructions="Replacement agent")
            session.update_agent(replacement)
            # current_agent changes before the outgoing activity finishes
            # draining. Wait for the native handoff before scheduling speech.
            await asyncio.wait_for(asyncio.shield(session._update_activity_atask), 5)
            assert session.current_agent is replacement
            assert session.output.audio is owner.tap
            await asyncio.wait_for(session.say("second agent", audio=audio()).wait_for_playout(), 5)
    finally:
        await session.aclose()
    rows = memory_logger.pop()
    speech = named(rows, "agent_speech")
    if mode in ("capture_cancel", "unknown_timing", "paused_endpoints"):
        assert not speech
        segments = named(rows, "session")[0]["metadata"]["audio.segments"]
        assert any(segment["state"] == "omitted" for segment in segments.values())
        assert not any(
            segment.get("channels", {}).get("0", {}).get("sources") == ["agent-output"]
            for segment in segments.values()
        )
        return
    assert speech, rows
    selections = [selection for span in speech for selection in span["metadata"]["audio.selections"].values()]
    played_ms = sum(s["end_offset_ms"] - s["start_offset_ms"] for s in selections)
    if mode == "interrupted":
        assert all(span["metadata"]["contrib.livekit.interrupted"] for span in speech)
        assert named(rows, "agent_turn")[0]["metadata"]["turn.incomplete"]
        assert 0 < played_ms < 600
    elif mode in ("full", "handoff", "duplicate", "early_progress", "progress_only", "endpoints"):
        assert abs(played_ms - (1200 if mode == "handoff" else 600)) <= 2
    else:
        assert len(selections) >= 2
        # The pinned sink queues 200 ms plus an in-flight 50 ms native frame.
        assert 0 <= native_discarded_seconds <= 0.25
        expected_ms = 600 - native_discarded_seconds * 1000
        # Each rounded selection endpoint can contribute at most 0.5 ms.
        assert abs(played_ms - expected_ms) <= len(selections)
    root = named(rows, "session")[0]
    segments = root["metadata"]["audio.segments"]
    assert all(segment["state"] == "ready" for segment in segments.values()), segments
    assert len(uploads) == len(segments)
    assert all(
        segment["channels"] in ({"0": {"sources": ["agent-output"]}}, {"0": {"sources": []}})
        for segment in segments.values()
    )
    assert any(segment["channels"]["0"]["sources"] == ["agent-output"] for segment in segments.values())
    if mode in ("full", "resumed"):
        audible_samples = 0
        for attachment in uploads:
            identifier = attachment.reference["filename"].removesuffix(".pcm")
            segment = segments[identifier]
            samples = array("h")
            samples.frombytes(attachment.data)
            # Placement is rounded to milliseconds; allow one ms at each end.
            assert abs(len(samples) - segment["duration_ms"] * 48) <= 48
            assert set(samples) <= {0, 1200}
            for index, value in enumerate(samples):
                position_ms = segment["start_offset_ms"] + index / 48
                inside = any(
                    selection["start_offset_ms"] + 1 <= position_ms < selection["end_offset_ms"] - 1
                    for selection in selections
                )
                outside = all(
                    position_ms < selection["start_offset_ms"] - 1 or position_ms >= selection["end_offset_ms"] + 1
                    for selection in selections
                )
                if inside:
                    assert value == 1200
                if outside:
                    assert value == 0
                audible_samples += value == 1200
        # Supplied PCM is 14,400 samples at 24 kHz, normalized to 48 kHz.
        # Exclude only the independently observed native pause discard.
        expected_samples = round((0.6 - native_discarded_seconds) * 48000)
        assert abs(audible_samples - expected_samples) <= len(selections)
    # Conversation timestamps end before upload/drain and state ownership is gone.
    assert owner.native is None
    assert not hasattr(session, STATE_ATTR)


def spoken(value, frames):
    """Speech for ``session.say``: 20 ms frames whose samples all equal ``value``."""
    from livekit import rtc

    async def audio():
        for _ in range(frames):
            yield rtc.AudioFrame(
                data=array("h", [value] * 480).tobytes(), sample_rate=24000, num_channels=1, samples_per_channel=480
            )

    return audio()


async def finishes(speech, *, patience=1):
    """Whether LiveKit finishes a reply. A hung one never does."""
    await asyncio.wait([asyncio.ensure_future(speech.wait_for_playout())], timeout=patience)
    return speech.done()


# LiveKit itself waits forever for these, with or without Braintrust.
LIVEKIT_HANGS = {("refused_silently", False), ("ignored", True), ("finished_early", True), ("flushed_early", True)}


async def converse(case, *, transcribed=False, prepare=lambda session: None):
    """Everything an application sees of a reply its output mishandles, and of the next, normal one.

    A recorded provider can't make an output refuse, stall or finish at a chosen frame.
    """
    from livekit.agents import Agent, AgentSession
    from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities, TextOutput, _CaptureCancelledEvent
    from livekit.agents.voice.transcription.synchronizer import TranscriptSynchronizer

    class ApplicationOutput(AudioOutput):
        def __init__(self):
            super().__init__(label="app", capabilities=AudioOutputCapabilities(pause=False), sample_rate=24000)
            self.case = case
            self.error = ConnectionError("private payload")
            self.stalled = asyncio.Event()
            self.unreported = case == "interrupted_waiting_reported"
            self.accepted = 0

        async def stall(self):
            self.stalled.set()
            await asyncio.Event().wait()

        def finish(self, frames):
            self.on_playback_finished(playback_position=frames * 0.02, interrupted=not frames)

        async def capture_frame(self, frame):
            if self.case == "refused":
                raise self.error
            if self.case == "ignored":
                return
            if self.case.startswith("interrupted_waiting"):
                await self.stall()  # As LiveKit's room output does until someone listens.
            if self.unreported:
                # LiveKit's avatar output reports the canceled capture while the next one waits.
                self.unreported = False
                self._dispatch_playback_finished(_CaptureCancelledEvent(playback_position=0, interrupted=True))
            if self.case == "flushed_waiting" and not self.accepted:
                session.output.audio.flush()
            if self.case == "counted_late" and not self.accepted:
                self.late = asyncio.create_task(super().capture_frame(frame))
            else:
                if self.case == "counted_late":
                    await self.late
                await super().capture_frame(frame)
            self.accepted += 1
            if self.case.startswith("refused"):
                raise self.error
            if self.accepted > 1:
                return
            self.on_playback_started(created_at=time.time())
            if self.case == "interrupted":
                await self.stall()
            if self.case.startswith("finished_early"):
                await asyncio.sleep(frame.duration)
                self.finish(1)
            if self.case == "flushed_early":
                session.output.audio.flush()
                await asyncio.sleep(frame.duration * 2)
            if self.case == "finished_early_then_refused":
                raise self.error

        def flush(self):
            super().flush()
            accepted, self.accepted = self.accepted, 0
            if accepted and self.case != "refused_silently":
                heard = 0 if self.case.startswith("refused") else accepted
                asyncio.get_running_loop().call_later(heard * 0.02, self.finish, heard)

        def clear_buffer(self):
            pass

    class Captions(TextOutput):
        def __init__(self):
            super().__init__(label="captions", next_in_chain=None)

        async def capture_text(self, text):
            pass

        def flush(self):
            pass

    session, output, seen = AgentSession(), ApplicationOutput(), []
    session.output.audio = output
    if transcribed:
        synchronizer = TranscriptSynchronizer(next_in_chain_audio=output, next_in_chain_text=Captions())
        session.output.audio, session.output.transcription = synchronizer.audio_output, synchronizer.text_output
    await session.start(Agent(instructions="test"))
    prepare(session)
    audio = session.output.audio
    audio.on("playback_started", lambda _: seen.append("started"))
    audio.on("playback_finished", lambda event: seen.append(("finished", event.playback_position, event.interrupted)))
    capture, wait = audio.capture_frame, audio.wait_for_playout

    async def observed(frame):
        try:
            await capture(frame)
            seen.append(("captured", audio._pending_playback_count))
        except BaseException as error:
            seen.append("refused" if error is output.error else type(error))
            raise

    async def answered():
        event = await wait()
        seen.append(("waited", event.playback_position, event.interrupted, event.synchronized_transcript))
        return event

    audio.capture_frame, audio.wait_for_playout = observed, answered
    first = session.say("first reply", audio=spoken(1000, 3))
    if case.startswith("interrupted"):
        await asyncio.wait_for(output.stalled.wait(), 5)
        first.interrupt(force=True)
    patience = 0.5 if (case, transcribed) in LIVEKIT_HANGS else 1
    seen.append(("first", await finishes(first, patience=patience)))
    await asyncio.sleep(0.12)  # A frame that could not be recorded omits its whole segment. Start another.
    output.case, output.accepted = "recovered", 0
    second = session.say("second reply", audio=spoken(2000, 5))
    seen.append(("second", await finishes(second, patience=patience)))
    with pytest.MonkeyPatch.context() as patch:
        # LiveKit gives a hung reply 5 seconds before it closes without it.
        patch.setattr("livekit.agents.voice.speech_handle.INTERRUPTION_TIMEOUT", 0.1)
        await asyncio.wait_for(session.aclose(), 10)
    seen.append((audio.captured_playout_segments, audio._pending_playback_count))
    seen.append([(item.role, item.text_content, item.interrupted) for item in session.history.messages()])
    return seen


@pytest.fixture
def uploads(monkeypatch):
    uploads: list[logger.Attachment] = []
    monkeypatch.setattr(logger.Attachment, "upload", lambda self: uploads.append(self) or {"upload_status": "done"})
    return uploads


def trace_playback(monkeypatch, *, recorded):
    monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", str(recorded).lower())
    monkeypatch.delenv("BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS", raising=False)
    assert setup_livekit_agents(
        audio=AudioRecordingOptions(encoding=AudioEncoding(codec="pcm", container=None), segment_duration_seconds=0.1)
    )


@contextlib.contextmanager
def without_braintrust(monkeypatch):
    from livekit.agents import AgentSession

    with monkeypatch.context() as patch:
        patch.setattr(AgentSession, "start", AgentSession.start.__wrapped__)  # pylint: disable=no-member
        yield


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,transcribed,recorded",
    [
        pytest.param(
            case,
            transcribed,
            recorded,
            id=f"{case}-{'transcribed_output' if transcribed else 'output'}-{'recorded' if recorded else 'not_recorded'}",
        )
        for case in (
            "played",
            "counted_late",
            "interrupted_waiting",
            "interrupted_waiting_reported",
            "interrupted",
            "refused",
            "refused_once_counted",
            "refused_silently",
            "ignored",
            "finished_early",
            "finished_early_then_refused",
            "flushed_waiting",
            "flushed_early",
        )
        for transcribed in (False, True)
        for recorded in (True, False)
        if recorded or (case, transcribed) not in LIVEKIT_HANGS
    ],
)
async def test_application_sees_the_same_playback_as_without_braintrust(
    memory_logger, monkeypatch, uploads, case, transcribed, recorded
):
    trace_playback(monkeypatch, recorded=recorded)
    with without_braintrust(monkeypatch):
        alone = await converse(case, transcribed=transcribed)
    assert not memory_logger.pop()
    assert (("second", True) in alone) == ((case, transcribed) not in LIVEKIT_HANGS)

    assert await converse(case, transcribed=transcribed) == alone

    # The reply after it is traced, and recorded, in full.
    if (case, transcribed) in LIVEKIT_HANGS:
        return
    speech = named(memory_logger.pop(), "agent_speech")[-1]["metrics"]
    assert speech["end"] - speech["start"] == pytest.approx(0.1, abs=0.001)
    samples = array("h", b"".join(upload.data for upload in uploads))
    assert sum(value > 1500 for value in samples) == pytest.approx(4800 if recorded else 0, abs=5)
    if case in ("played", "counted_late"):
        assert sum(500 < value < 1500 for value in samples) == pytest.approx(2880 if recorded else 0, abs=5)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,heard",
    [
        ("replaced_midway", [3, 5, 5]),
        ("replaced_midway_then_interrupted", [3, 5, 5]),
        ("replaced_at_the_end", [3, None, 5]),
        ("replaced_once_it_goes_silent", [3, None, 5]),
        ("replaced_before_it_plays", [3, 0, 5]),
        ("interrupted_then_replaced_before_it_plays", [3, 0, 5]),
        # A reply that overlaps an earlier sound can't be placed, so it isn't recorded.
        ("sound_from_before_the_session", [0, 5, 5]),
    ],
)
async def test_replies_are_recorded_when_the_application_uses_its_output_directly(
    memory_logger, monkeypatch, uploads, case, heard
):
    """``heard`` is the number of frames recorded of each reply, or None if it depends on timing."""
    from livekit.agents import Agent, AgentSession
    from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities

    class Speaker(AudioOutput):
        def __init__(self):
            super().__init__(label="app", capabilities=AudioOutputCapabilities(pause=False), sample_rate=24000)
            self.frames = 0
            self.chiming = self.stuck = False
            self.playing = None

        def finish(self, position):
            self.playing = None
            self.on_playback_finished(playback_position=position, interrupted=not position)

        async def capture_frame(self, frame):
            if self.chiming:
                self.chiming = False
                self.finish(0.02)
            await super().capture_frame(frame)
            self.frames += 1
            if self.frames == 1 and not self.stuck:
                self.on_playback_started(created_at=time.time())

        def flush(self):
            super().flush()
            frames, self.frames = self.frames, 0
            if frames and not self.chiming and not self.stuck:
                self.playing = asyncio.get_running_loop().call_later(frames * 0.02, self.finish, frames * 0.02)

        def clear_buffer(self):
            if case == "replaced_once_it_goes_silent" and self.playing:
                self.playing.cancel()
            elif self.stuck:
                self.finish(0)

    async def reply():
        async for frame in spoken(2000, 2):
            yield frame
            if not speaker.stuck:
                await asyncio.sleep(0.02)
        if case.startswith("replaced_midway"):
            session.output.replace_audio_tail(Speaker())
        async for frame in spoken(2000, 3):
            yield frame
        if case == "replaced_at_the_end":
            session.output.replace_audio_tail(Speaker())
        replied.set()

    trace_playback(monkeypatch, recorded=True)
    session, speaker, replied = AgentSession(), Speaker(), asyncio.Event()
    if case == "sound_from_before_the_session":
        async for frame in spoken(500, 1):
            await speaker.capture_frame(frame)
        speaker.chiming = True
        speaker.flush()
    session.output.audio = speaker
    await session.start(Agent(instructions="test"))
    assert await finishes(session.say("first reply", audio=spoken(1000, 3)))
    await asyncio.sleep(0.1)
    speaker.stuck = case.endswith("before_it_plays")
    second = session.say("second reply", audio=reply())
    await asyncio.wait_for(replied.wait(), 5)
    await asyncio.sleep(0.02)  # LiveKit flushes the reply.
    if "interrupted" in case:
        second.interrupt(force=True)
    if case in ("replaced_once_it_goes_silent", "replaced_before_it_plays") or case.startswith("interrupted"):
        session.output.replace_audio_tail(Speaker())
    assert await finishes(second)
    await asyncio.sleep(0.1)
    assert await finishes(session.say("third reply", audio=spoken(3000, 5)))
    await asyncio.wait_for(session.aclose(), 10)
    said = ["first reply", "second reply", "third reply"]
    if case.startswith("interrupted"):
        said.remove("second reply")  # LiveKit leaves out a reply that was cut off before it was heard.
    assert [item.text_content for item in session.history.messages()] == said
    samples = array("h", b"".join(upload.data for upload in uploads))  # Recorded at 48 kHz.
    recorded = [sum(abs(sample - value) < 400 for sample in samples) / 960 for value in (1000, 2000, 3000)]
    for frames, expected in zip(recorded, heard):
        assert expected is None or frames == pytest.approx(expected, abs=0.5)
    spoke = named(memory_logger.pop(), "agent_speech")
    assert len(spoke) == sum(expected != 0 for expected in heard)


@pytest.mark.asyncio
@pytest.mark.parametrize("turns", [0, 4])
@pytest.mark.parametrize(
    "case",
    [
        "not_replaced",
        "after_an_earlier_sound",
        "canceled",
        "replaced",
        "replaced_twice",
        "replaced_by_a_busy_output",
        "replaced_and_put_back",
        "replaced_before_its_end",
        "silent_replaced",
        "silent_replaced_before_its_end",
    ],
)
async def test_livekit_learns_how_much_of_an_interrupted_reply_was_heard(
    memory_logger, monkeypatch, uploads, case, turns
):
    """At position 0, LiveKit deletes the reply from the conversation of a realtime model."""
    from livekit.agents import Agent, AgentSession
    from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities, _CaptureCancelledEvent

    class Speaker(AudioOutput):
        def __init__(self):
            super().__init__(label="app", capabilities=AudioOutputCapabilities(pause=False), sample_rate=24000)
            self.frames, self.started, self.playing = 0, None, None
            self.stuck = False

        def finish(self, position, interrupted):
            self.playing = None
            self.on_playback_finished(playback_position=position, interrupted=interrupted)

        async def capture_frame(self, frame):
            await super().capture_frame(frame)
            if self.stuck:
                self.stuck = False
                replied.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    # LiveKit's avatar output reports a canceled capture like this.
                    self._dispatch_playback_finished(_CaptureCancelledEvent(playback_position=0, interrupted=True))
            self.frames += 1
            if self.frames == 1:
                self.started = time.time()
                self.on_playback_started(created_at=self.started)

        def flush(self):
            super().flush()
            length, self.frames = self.frames * 0.02, 0
            if length:
                self.playing = asyncio.get_running_loop().call_later(length, self.finish, length, False)

        def clear_buffer(self):
            if self.playing is not None:
                self.playing.cancel()
                if not case.startswith("silent"):
                    self.finish(time.time() - self.started, True)

    async def reply():
        async for frame in spoken(2000, 40):
            yield frame
        if case.endswith("before_its_end"):
            await asyncio.sleep(0.1)
            session.output.replace_audio_tail(Speaker())
        replied.set()

    async def converse():
        speaker = original = Speaker()
        if case == "after_an_earlier_sound":
            async for frame in spoken(500, 1):
                await speaker.capture_frame(frame)
            speaker.flush()
            speaker.playing.cancel()
        session.output.audio = speaker
        await session.start(Agent(instructions="test"))
        if case == "replaced_and_put_back":
            speaker = Speaker()
            session.output.replace_audio_tail(speaker)
        audio = session.output.audio
        if case != "after_an_earlier_sound":
            assert await finishes(session.say("first reply", audio=spoken(1000, 10)))
            before = await audio.wait_for_playout()
            assert (before.playback_position, before.interrupted) == (pytest.approx(0.2), False)
        speaker.stuck = case == "canceled"
        second = session.say("second reply", audio=reply())
        await asyncio.wait_for(replied.wait(), 5)
        if case == "after_an_earlier_sound":
            await asyncio.sleep(0.02)
            speaker.on_playback_finished(playback_position=0.02, interrupted=False)
        await asyncio.sleep(0 if case.endswith("before_its_end") else 0.1)
        second.interrupt(force=True)
        played = time.time() - speaker.started
        for _ in range(turns):
            await asyncio.sleep(0)
        replacement = original if case == "replaced_and_put_back" else Speaker()
        if case == "replaced_by_a_busy_output":
            async for frame in spoken(500, 1):
                await replacement.capture_frame(frame)
            replacement.flush()
        if "replaced" in case and case != "not_replaced" and not case.endswith("before_its_end"):
            session.output.replace_audio_tail(replacement)
        if case == "replaced_twice":
            session.output.replace_audio_tail(Speaker())
        # LiveKit keeps asking the output it gave the reply to.
        if case == "canceled":
            await asyncio.sleep(0.01)
        heard = await asyncio.wait_for(audio.wait_for_playout(), 1)
        assert await finishes(second)
        assert await asyncio.wait_for(audio.wait_for_playout(), 1) == heard
        assert await finishes(session.say("third reply", audio=spoken(3000, 3)))
        after = await session.output.audio.wait_for_playout()
        assert (after.playback_position, after.interrupted) == (pytest.approx(0.06), False)
        await asyncio.wait_for(session.aclose(), 10)
        if case in ("canceled", "silent_replaced_before_its_end"):
            # It was not heard, or nothing says how much was. LiveKit must not get the position of another reply.
            played = 0
        assert heard.playback_position == pytest.approx(played, abs=0.05)

    trace_playback(monkeypatch, recorded=True)
    # LiveKit alone keeps waiting for an output that went silent.
    if not case.startswith("silent"):
        session, replied = AgentSession(), asyncio.Event()
        with without_braintrust(monkeypatch):
            await converse()
    session, replied = AgentSession(), asyncio.Event()
    await converse()


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["finished", "replaced", "canceled"])
async def test_waiting_for_playback_leaves_nothing_behind(memory_logger, monkeypatch, uploads, ends):
    from livekit.agents import Agent, AgentSession
    from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities

    class Speaker(AudioOutput):
        def __init__(self):
            super().__init__(label="app", capabilities=AudioOutputCapabilities(pause=False), sample_rate=24000)

        async def capture_frame(self, frame):
            await super().capture_frame(frame)

        def flush(self):
            super().flush()

        def clear_buffer(self):
            pass

    trace_playback(monkeypatch, recorded=True)
    session, speaker = AgentSession(), Speaker()
    session.output.audio = speaker
    await session.start(Agent(instructions="test"))
    audio = session.output.audio
    async for frame in spoken(1000, 1):
        await audio.capture_frame(frame)
    audio.flush()
    listeners, tasks = len(audio._events["playback_finished"]), asyncio.all_tasks()
    waiting = asyncio.ensure_future(audio.wait_for_playout())
    await asyncio.sleep(0.01)
    assert not waiting.done()
    if ends == "finished":
        speaker.on_playback_finished(playback_position=0.02, interrupted=False)
    elif ends == "replaced":
        session.output.replace_audio_tail(Speaker())
    else:
        waiting.cancel()
    await asyncio.wait([waiting], timeout=1)
    assert waiting.done() and waiting.cancelled() == (ends == "canceled")
    await asyncio.sleep(0.01)
    assert len(audio._events["playback_finished"]) == listeners
    assert asyncio.all_tasks() <= tasks
    await asyncio.wait_for(session.aclose(), 10)


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "not_recorded"])
async def test_reply_interrupted_before_anyone_listens_to_the_room(
    livekit_server, memory_logger, monkeypatch, uploads, recorded
):
    from livekit import rtc
    from livekit.agents import Agent, AgentSession

    from .conftest import LIVEKIT_URL, room_name, room_token

    async def replies():
        room, session, seen = rtc.Room(), AgentSession(), []
        try:
            await asyncio.wait_for(room.connect(LIVEKIT_URL, room_token(room_name(), "agent")), 15)
            await asyncio.wait_for(session.start(Agent(instructions="test"), room=room, record=False), 15)
            for text in ("first reply", "second reply"):
                # LiveKit's output holds the first frame, uncounted, until a participant subscribes.
                reply = session.say(text, audio=spoken(1000, 3))
                await asyncio.sleep(0.2)
                seen.append(reply.done())
                reply.interrupt(force=True)
                seen.append(await finishes(reply))
            await asyncio.wait_for(session.aclose(), 10)
            return seen
        finally:
            await room.disconnect()

    trace_playback(monkeypatch, recorded=recorded)
    with without_braintrust(monkeypatch):
        alone = await replies()
    assert alone[:2] == [False, True] and alone[-1]
    assert await replies() == alone
    assert not named(memory_logger.pop(), "agent_speech") and not uploads


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", ["agent_parent", "audio.record", "played", "end_playback", "advance"])
async def test_failure_to_observe_playback_never_reaches_the_application(
    memory_logger, monkeypatch, uploads, caplog, fails
):
    trace_playback(monkeypatch, recorded=True)
    expected = await converse("played")
    failures = []

    def fail(*args, **kwargs):
        failures.append(fails)
        raise RuntimeError("private payload")

    def break_tracing(session):
        owner = getattr(session, STATE_ATTR)
        *path, name = fails.split(".")
        monkeypatch.setattr(owner.audio if path else owner, name, fail)

    assert await converse("played", prepare=break_tracing) == expected
    assert len(failures) > 1
    warnings = [record.getMessage() for record in caplog.records if record.name == "braintrust"]
    assert warnings == ["Unable to observe LiveKit playback: RuntimeError"]
