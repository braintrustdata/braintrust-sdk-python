"""One session-output observation point, with staged/accepted/played ownership."""

import asyncio
import math
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction

from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities, PlaybackFinishedEvent

from .compat import detach_output


NS = 1_000_000_000


@dataclass
class Frame:
    offset: Fraction
    duration: Fraction
    rate: int
    channels: int
    data: bytes | None
    accepted: bool = False


@dataclass
class Run:
    parent: object
    queued_ns: int
    frames: list[Frame] = field(default_factory=list)
    duration: Fraction = Fraction(0)
    committed: Fraction = Fraction(0)
    progresses: deque = field(default_factory=deque)
    started: int | None = None
    played_end: int | None = None
    paused: bool = False
    finished: object = None
    capturing: int = 0
    output: object = None  # The application's output taking this run.
    counted_before: int = 0  # Replies counted before that output took this one.
    speech: object = None
    selections: dict = field(default_factory=dict)
    finalized: bool = False
    sample_clock: int = 1


class PlaybackTap(AudioOutput):
    """Observes the application's output, which still decides what counts as a reply.

    LiveKit waits for every reply its output counts to finish. An output may never
    count one it refuses, or one interrupted before it plays, so a count kept here
    could leave LiveKit waiting forever.
    """

    def __init__(self, output, owner):
        super().__init__(
            label="Braintrust recording",
            capabilities=AudioOutputCapabilities(pause=True),
            next_in_chain=output,
            sample_rate=output.sample_rate,
        )
        self.owner = owner
        self.original_output = output
        self.counting = output  # The application's output last given a frame.
        self.counted_earlier = 0
        self.last_finished: PlaybackFinishedEvent | None = None  # The end of a reply, until the next frame.
        self.runs: deque[Run] = deque()
        self.current: Run | None = None
        self.on("playback_started", self._started)
        self.on("playback_progressed", self._progressed)
        self.on("playback_finished", self._finished)

    @property
    def _application_output(self):
        # LiveKit puts a proxy between this tap and an output that has nothing below it.
        # The application can replace what is behind the proxy.
        downstream = self.next_in_chain
        return downstream if downstream is self.original_output else downstream.next_in_chain

    @property
    def captured_playout_segments(self):
        return self.counted_earlier + self.counting.captured_playout_segments

    @property
    def _pending_playback_count(self):
        return self._application_output._pending_playback_count

    async def wait_for_playout(self):
        # Like LiveKit alone, ask the output that took the reply, even once the application replaces it.
        output = self.counting
        if not output._pending_playback_count:
            return await output.wait_for_playout()
        if output is not self._application_output:
            # It may never finish the reply now. Unless LiveKit did, how much was heard is unknown.
            return self.last_finished or PlaybackFinishedEvent(playback_position=0, interrupted=True)
        finished = asyncio.ensure_future(output.wait_for_playout())
        replaced = asyncio.get_running_loop().create_future()

        def reported(event):
            # An output may never finish a reply once the application replaces it. LiveKit does so for it.
            if output is not self._application_output and not replaced.done():
                replaced.set_result(event)

        self.on("playback_finished", reported)
        try:
            await asyncio.wait((finished, replaced), return_when=asyncio.FIRST_COMPLETED)
            return (finished if finished.done() else replaced).result()
        finally:
            self.off("playback_finished", reported)
            finished.cancel()

    def on_playback_finished(self, **event):
        self.last_finished = PlaybackFinishedEvent(**event)
        self.emit("playback_finished", self.last_finished)

    def _event_run(self):
        return next((run for run in self.runs if run.finished is None), None)

    def _counted(self, run):
        """Whether the application's output has counted this run, and so will report its end."""
        return run.output is self._application_output and self.captured_playout_segments > run.counted_before

    def _stage(self, frame):
        if self.current is None:
            self.current = Run(self.owner.agent_parent(), self.owner.audio.elapsed_ns())
            from .tracing import _SYNTHESIS

            source = _SYNTHESIS.get()
            self.current.synthesis = getattr(source, "_braintrust_span", source)
            self.runs.append(self.current)
        run = self.current
        if run.output is not self._application_output:
            run.output, run.counted_before = self._application_output, self.captured_playout_segments
        run.sample_clock = math.lcm(run.sample_clock, frame.sample_rate)
        duration = Fraction(frame.samples_per_channel, frame.sample_rate)
        staged = Frame(
            run.duration,
            duration,
            frame.sample_rate,
            frame.num_channels,
            bytes(frame.data) if self.owner.capture_output() else None,
        )
        run.duration += duration
        run.frames.append(staged)
        run.capturing += 1
        return run, staged

    async def capture_frame(self, frame):
        output, self.last_finished = self._application_output, None
        if output is not self.counting:
            # The application replaced its output. Carry on from the count of the last one.
            self.counted_earlier += self.counting.captured_playout_segments - output.captured_playout_segments
            self.counting = output
        run = staged = None
        if self.owner is not None:
            with self.owner.contained():
                # Copy before awaiting the sink. It may reuse the native frame.
                run, staged = self._stage(frame)
        accepted = False
        try:
            await self.next_in_chain.capture_frame(frame)
            accepted = True
        finally:
            if run is not None:
                run.capturing -= 1
                staged.accepted = accepted
                if not accepted:
                    staged.data = None
                self._settle(run)

    def _settle(self, run):
        if self.owner is None:
            return  # The session closed while the output was taking a frame.
        with self.owner.contained():
            self._commit(run)
        with self.owner.contained():
            self._finalize(run)
        with self.owner.contained():
            self.owner.advance()

    def flush(self):
        run, self.current = self.current, None
        super().flush()
        self.next_in_chain.flush()
        if run is not None:
            self._settle(run)

    def clear_buffer(self):
        self.current = None
        self.next_in_chain.clear_buffer()
        super().clear_buffer()

    def pause(self):
        if (run := self._event_run()) is not None:
            run.paused = True
        return super().pause()

    def _started(self, event):
        with self.owner.contained():
            if (run := self._event_run()) is not None and run.started is None:
                run.started = self.owner.audio.from_wall(event.created_at)

    def _progressed(self, event):
        with self.owner.contained():
            if (run := self._event_run()) is not None:
                offset = Fraction(round(event.offset * run.sample_clock), run.sample_clock)
                end = Fraction(round((event.offset + event.duration) * run.sample_clock), run.sample_clock)
                if offset >= 0 and end > offset:
                    run.progresses.append((offset, end, self.owner.audio.from_wall(event.started_at)))
                    self._settle(run)

    def _finished(self, event):
        run = self._event_run()
        if run is None:
            return
        # LiveKit reports a canceled capture as a subclass, perhaps while the next reply waits.
        if type(event) is not PlaybackFinishedEvent and not self._counted(run):
            return
        run.finished = event
        position = Fraction(round(max(0, event.playback_position) * run.sample_clock), run.sample_clock)
        if position > run.committed and run.started is not None and not run.paused:
            # Endpoint fallback is justified only for established contiguous
            # playback. Explicit progress always wins for pause/resume.
            run.progresses.append((run.committed, position, run.started + round(run.committed * NS)))
        self._settle(run)

    def _commit(self, run):
        while run.progresses:
            begin, end, wall = run.progresses[0]
            begin = max(begin, run.committed)
            if begin >= end:
                run.progresses.popleft()
                continue
            progressed = False
            for frame in run.frames:
                frame_end = frame.offset + frame.duration
                if frame_end <= begin or frame.offset >= end:
                    continue
                if not frame.accepted:
                    return  # Progress can race the awaiting capture call.
                first, last = max(begin, frame.offset), min(end, frame_end)
                # Keep both boundaries on the frame's sample clock.
                left = round((first - frame.offset) * frame.rate)
                right = round((last - frame.offset) * frame.rate)
                if right <= left:
                    continue
                start_ns = wall + (frame.offset + Fraction(left, frame.rate) - run.progresses[0][0]) * NS
                duration_ns = Fraction((right - left) * NS, frame.rate)
                if frame.data is not None and self.owner.capture_output():
                    stride = frame.channels * 2
                    self.owner.audio.record(
                        "agent-output",
                        frame.data[left * stride : right * stride],
                        sample_rate_hz=frame.rate,
                        channels=frame.channels,
                        offset_ns=start_ns,
                    )
                self.owner.played(run, start_ns, start_ns + duration_ns)
                run.played_end = round(start_ns + duration_ns)
                run.committed = last
                begin = last
                progressed = True
            if begin < end:
                # A future capture may fill the rest of this progress event.
                if not progressed:
                    return
                return
            run.progresses.popleft()
            # Release committed PCM once callbacks no longer need it.
            run.frames = [frame for frame in run.frames if frame.offset + frame.duration > run.committed]

    def _finalize(self, run):
        if run.capturing or run.finalized:
            return
        if run.finished is None and (run is self.current or self._counted(run)):
            return
        # The run finished, or it ended without the output counting it and nothing will play.
        run.finalized = True
        self.runs.remove(run)
        if self.current is run:
            self.current = None
        with self.owner.contained():
            self._unavailable(run)
        self.owner.end_playback(run)
        run.frames.clear()
        run.progresses.clear()

    def _unavailable(self, run):
        if "AGENT" not in self.owner.directions:
            return
        for begin, end, wall in run.progresses:
            first = max(begin, run.committed)
            if first < end:
                self.owner.audio.unavailable(
                    wall + (first - begin) * NS, wall + (end - begin) * NS, "playback_capture_unavailable"
                )
        position = Fraction(round(getattr(run.finished, "playback_position", 0) * run.sample_clock), run.sample_clock)
        if not run.progresses and position > run.committed and (run.started is None or run.paused):
            self.owner.audio.unavailable(
                run.played_end or run.queued_ns, self.owner.audio.elapsed_ns(), "playback_timing_unavailable"
            )

    def watermark(self):
        holds = [run.played_end if run.played_end is not None else run.queued_ns for run in self.runs]
        return min(holds) if holds else self.owner.audio.elapsed_ns()

    def discard_private(self):
        for run in self.runs:
            for frame in run.frames:
                frame.data = None

    def close(self):
        for run in tuple(self.runs):
            # Teardown already settled native playback. No fabricated endpoint.
            with self.owner.contained():
                self._unavailable(run)
                if run.finished is None and run.committed < run.duration and "AGENT" in self.owner.directions:
                    self.owner.audio.unavailable(
                        run.played_end or run.queued_ns, self.owner.audio.elapsed_ns(), "playback_unsettled"
                    )
            with self.owner.contained():
                self.owner.end_playback(run)
            run.frames.clear()
        self.runs.clear()
        self.current = None
        detach_output(self)
        if self.next_in_chain is not self.original_output:
            # AudioOutput adds a native leaf proxy in its constructor. Detach
            # the proxy we created as well as our own observation listeners.
            detach_output(self.next_in_chain)
        self.off("playback_started", self._started)
        self.off("playback_progressed", self._progressed)
        self.off("playback_finished", self._finished)
        # LiveKit can still ask this tap about the application's output.
        self.owner = None
