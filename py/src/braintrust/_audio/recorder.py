import asyncio
import logging
import math
import sys
import time
from array import array
from bisect import bisect_left, bisect_right, insort_right
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property

from braintrust._audio.config import AudioRecordingOptions

from .middleware import AudioMiddleware, run_middleware
from .types import AudioChannel, AudioResult, RecordingResult, SegmentMeta
from .worker import run_native


SAMPLE_RATE = 48000
NS = 1_000_000_000
# Seconds to render between pauses. Before Python 3.11, Windows can round a short
# sleep up to 15.6 ms, so it pauses less often there.
_RENDER_TURN = 0.004 if sys.platform == "win32" and sys.version_info < (3, 11) else 0.001


@dataclass(frozen=True)
class Packet:
    source: str
    data: bytes
    rate: int
    channels: int
    start: Fraction  # Recording samples; retaining the fraction preserves run phase.

    @property
    def count(self):
        return len(self.data) // (2 * self.channels)

    @cached_property
    def end(self):
        return self.start + Fraction(self.count * SAMPLE_RATE, self.rate)


def _samples(data):
    result = array("h")
    result.frombytes(data)
    if sys.byteorder != "little":
        result.byteswap()
    return result


def _continues(packet: Packet, following: Packet | None):
    return following is not None and (
        following.start == packet.end and following.rate == packet.rate and following.channels == packet.channels
    )


def _phase(packet: Packet, position: int):
    """Return the packet's sample at a recording position, and the step to the next, over one denominator."""
    phase = (Fraction(position) - packet.start) * packet.rate / SAMPLE_RATE
    step = Fraction(packet.rate, SAMPLE_RATE)
    denominator = math.lcm(phase.denominator, step.denominator)
    numerator = phase.numerator * (denominator // phase.denominator)
    increment = step.numerator * (denominator // step.denominator)
    return numerator, increment, denominator


def _give_way(resumed: float):
    """Let the event loop in once this turn is over. Returns when the current turn began."""
    # Rendering holds the interpreter lock. Sleeping for zero seconds would take
    # the lock back first, and starve the event loop for longer than not pausing.
    if time.perf_counter() - resumed > _RENDER_TURN:
        time.sleep(0.00005)
        resumed = time.perf_counter()
    return resumed


def _join(stream: list[Packet]):
    """Yield packets joined into about a second each, with the frame to interpolate towards at the end.

    Only packets of the same run are joined, so phase is unchanged. NumPy pays off
    on more samples than the 10 or 20 ms that a packet usually holds.
    """
    parts: list[Packet] = []
    count = 0
    for index, packet in enumerate(stream):
        parts.append(packet)
        count += packet.count
        following = stream[index + 1] if index + 1 < len(stream) else None
        frame = packet.channels * 2
        if not _continues(packet, following):
            ahead = packet.data[-frame:]
        elif count >= packet.rate:
            ahead = following.data[:frame]
        else:
            continue
        yield replace(parts[0], data=b"".join(part.data for part in parts)), ahead
        parts, count = [], 0


def _mix_with_numpy(stream: list[Packet], output: array, channel: int, channels: int, start: int, end: int):
    """Mix one source as the loop in ``render`` does, with the same integers but much faster.

    Only for apps that have already loaded NumPy, as LiveKit Agents and Pipecat
    do: loading it takes a while, and the SDK does not depend on it. Returns
    whether the source has audio here, or None to leave the source to the loop,
    which overwrites anything written before a failure.
    """
    if "numpy" not in sys.modules:
        return None
    try:
        import numpy

        target = numpy.frombuffer(output, dtype=numpy.int16)[channel::channels]
        present = False
        resumed = time.perf_counter()
        for packet, ahead in _join(stream):
            first = max(start, math.ceil(packet.start))
            last = min(end, math.ceil(packet.end))
            if first >= last:
                continue
            present = True
            numerator, increment, denominator = _phase(packet, first)
            # Offsets can be any fraction. These are the largest products below.
            if denominator * max(packet.count + 1, 1 << 16) >= 1 << 63:
                return None
            samples = numpy.frombuffer(packet.data + ahead, dtype="<i2").reshape(-1, packet.channels)
            mono = samples.sum(axis=1, dtype=numpy.int64) // packet.channels
            position = numpy.arange(last - first, dtype=numpy.int64) * increment + numerator
            sample = position // denominator
            value = mono[sample]
            target[first - start : last - start] = (
                value + (mono[sample + 1] - value) * (position - sample * denominator) // denominator
            )
            resumed = _give_way(resumed)
        return present
    except Exception:
        logging.getLogger("braintrust").debug("NumPy could not mix audio, so a slower method will")
        return None


def render(packets: tuple[Packet, ...], sources: tuple[str, ...], start: int, end: int):
    """Sparse placement and phase-continuous linear resampling, in a worker.

    Phase is derived from absolute rational positions, never rounded per packet.
    A following packet supplies the interpolation sample at a packet boundary.
    Silence is materialized for only the segment being processed.
    """
    output = array("h", [0]) * ((end - start) * len(sources))
    represented = []
    resumed = time.perf_counter()
    for channel, source in enumerate(sources):
        stream = [packet for packet in packets if packet.source == source]
        present = _mix_with_numpy(stream, output, channel, len(sources), start, end)
        if present is not None:
            represented.append(AudioChannel((source,) if present else ()))
            continue
        present = False
        for index, packet in enumerate(stream):
            first = max(start, math.ceil(packet.start))
            last = min(end, math.ceil(packet.end))
            if first >= last:
                continue
            present = True
            samples = _samples(packet.data)
            # Downmix before interpolation. The next packet belongs to the same
            # run only when its position, rate and channel count agree exactly.
            mono = [
                sum(samples[i : i + packet.channels]) // packet.channels
                for i in range(0, len(samples), packet.channels)
            ]
            following = mono[-1]
            if index + 1 < len(stream):
                other = stream[index + 1]
                if _continues(packet, other):
                    frame = _samples(other.data[: other.channels * 2])
                    following = sum(frame) // other.channels
            numerator, increment, denominator = _phase(packet, first)
            for position in range(first, last):
                sample, remainder = divmod(numerator, denominator)
                value = mono[sample]
                next_value = mono[sample + 1] if sample + 1 < len(mono) else following
                output[(position - start) * len(sources) + channel] = (
                    value + (next_value - value) * remainder // denominator
                )
                numerator += increment
            resumed = _give_way(resumed)
        represented.append(AudioChannel((source,) if present else ()))
    if sys.byteorder != "little":
        output.byteswap()
    return output.tobytes(), tuple(represented)


class AudioRecorder:
    """Accept positioned PCM without waiting for normalization, encoding or IO.

    ``advance`` is a promise by the adapter: no source will add audio before its
    watermark. Thresholds request flushing; they never reject admitted samples.
    """

    def __init__(
        self,
        *,
        sources: tuple[str, ...],
        options: AudioRecordingOptions,
        middleware: tuple[AudioMiddleware, ...],
        on_segment: Callable[[AudioResult], Awaitable[None]],
        on_omitted: Callable[[SegmentMeta, str], None],
    ):
        if not sources or len(set(sources)) != len(sources):
            raise ValueError("Recording sources must be nonempty and unique")
        self.sources = tuple(sources)
        self.options = options
        self.middleware = middleware
        self._limit = (
            round(options.max_duration_seconds * SAMPLE_RATE) if options.max_duration_seconds is not None else None
        )
        self.on_segment = on_segment
        self.on_omitted = on_omitted
        self._packets: list[Packet] = []
        self._buffered_bytes = 0
        self._longest = 0  # Longest packet so far, in recording samples rounded up.
        self._watermark = 0
        self._sealed = 0
        self._end = 0
        self._index = 0
        self._task: asyncio.Task | None = None
        self._finishing = False
        self._discarded = False
        self.reason: str | None = None
        self._warned_backlog = False
        self._processing: SegmentMeta | None = None
        self._gaps: list[tuple[int, int, str]] = []

    @property
    def buffered_bytes(self):
        return self._buffered_bytes

    def _keep(self, packets: list[Packet]):
        """Replace the buffered packets, and their byte count with them."""
        self._packets = packets
        self._buffered_bytes = sum(len(packet.data) for packet in packets)

    def record(
        self, source_id: str, pcm: bytes, *, sample_rate_hz: int, channels: int, offset_ns: int | Fraction
    ) -> bool:
        if self._finishing or self.reason:
            return False
        if source_id not in self.sources or sample_rate_hz <= 0 or channels <= 0 or len(pcm) % (channels * 2):
            raise ValueError("Invalid positioned PCM")
        if not pcm:
            return True
        start = Fraction(offset_ns) * SAMPLE_RATE / NS
        if start < self._sealed or start < 0:
            raise ValueError("Audio arrived before the sealed recording watermark")
        if self._limit is not None and start >= self._limit:
            return False
        packet = Packet(source_id, bytes(pcm), sample_rate_hz, channels, start)
        # Rendering and flush eligibility both need each source's lookahead in
        # timeline order, even when packets arrive out of order.
        insort_right(self._packets, packet, key=lambda packet: packet.start)
        self._buffered_bytes += len(packet.data)
        self._longest = max(self._longest, math.ceil(packet.end - packet.start))
        self._end = max(self._end, math.ceil(packet.end))
        if self._limit is not None:
            self._end = min(self._end, self._limit)
        if self.buffered_bytes > self.options.flush_threshold_bytes * 4 and not self._warned_backlog:
            self._warned_backlog = True
            logging.getLogger("braintrust").warning(
                "Audio recording backlog exceeds its flush target; capture continues"
            )
        self._pump()
        return True

    def advance(self, through_ns: int | Fraction):
        self._watermark = max(self._watermark, math.floor(Fraction(through_ns) * SAMPLE_RATE / NS))
        # Only the adapter's watermark establishes that every source has had a
        # chance to deliver its in-window audio.
        if self._limit is not None and self._watermark >= self._limit:
            self.stop("duration_limit")
        self._pump()

    def unavailable(self, start_ns, end_ns, reason):
        """Known bounds of unavailable audio; never encode it as real silence."""
        start = max(0, math.floor(Fraction(start_ns) * SAMPLE_RATE / NS))
        end = math.ceil(Fraction(end_ns) * SAMPLE_RATE / NS)
        if self._limit is not None:
            end = min(end, self._limit)
        if end <= start or self._discarded:
            return
        if start < self._sealed:
            raise ValueError("Unavailable audio arrived before the sealed watermark")
        self._gaps.append((start, end, reason))
        self._end = max(self._end, end)
        self._pump()

    def stop(self, reason: str):
        self.reason = self.reason or reason

    def discard(self, reason: str):
        """Stop and erase queued PCM; in-flight workers retain their own copies."""
        if self._discarded:
            return
        self.stop(reason)
        self._discarded = True
        if self._processing is not None:
            self.on_omitted(self._processing, reason)
        if self._end > self._sealed:
            self.on_omitted(
                SegmentMeta(
                    self._index,
                    self._sealed,
                    self._end - self._sealed,
                    SAMPLE_RATE,
                    tuple(AudioChannel(()) for _ in self.sources),
                ),
                reason,
            )
            self._index += 1
        self._keep([])

    def _cut(self):
        eligible = min(self._end, self._watermark)
        target = self._sealed + max(1, round(self.options.segment_duration_seconds * SAMPLE_RATE))
        flush = self._finishing or self.buffered_bytes >= self.options.flush_threshold_bytes
        # This runs for every frame. The lookahead below only lowers the eligible
        # position, so it matters only once there is enough audio to cut.
        if eligible < target and not flush:
            return None
        if not self._finishing and self.reason != "duration_limit":
            following: dict[str, Packet] = {}
            # Only a packet that spans the watermark can lower the position, and
            # its continuation starts where it ends. Both start within one
            # packet length of here, so the rest of the buffer cannot matter.
            first = bisect_left(self._packets, self._watermark - self._longest, key=lambda packet: packet.start)
            last = bisect_right(self._packets, eligible + self._longest, key=lambda packet: packet.start)
            for packet in reversed(self._packets[first:last]):
                if self._watermark <= packet.end and not _continues(packet, following.get(packet.source)):
                    # A packet starting exactly at the watermark may still
                    # arrive. Keep its predecessor's interpolation tail until
                    # that lookahead arrives, the watermark passes the boundary,
                    # or capture is finalized. Partial flushes retain the packet
                    # because its end remains beyond the sealed position.
                    last_sample = packet.start + Fraction((packet.count - 1) * SAMPLE_RATE, packet.rate)
                    eligible = min(eligible, math.floor(last_sample) + 1)
                following[packet.source] = packet
        if eligible <= self._sealed:
            return None
        if eligible >= target:
            return target
        return eligible if flush else None

    def _pump(self):
        if self._task is None or self._task.done():
            if self._cut() is not None:
                self._task = asyncio.create_task(self._drain())

    async def _drain(self):
        while not self._discarded and (end := self._cut()) is not None:
            start = self._sealed
            meta = SegmentMeta(
                self._index, start, end - start, SAMPLE_RATE, tuple(AudioChannel(()) for _ in self.sources)
            )
            self._index += 1
            self._processing = meta
            # Snapshot references before detaching accepted buffers. Native work
            # owns them even if the awaiting coroutine is cancelled.
            packets = tuple(self._packets)
            self._sealed = end
            gap = next((gap for gap in self._gaps if gap[0] < end and gap[1] > start), None)
            if gap is not None:
                self.on_omitted(meta, gap[2])
                self._keep([packet for packet in self._packets if packet.end > end])
                self._gaps = [gap for gap in self._gaps if gap[1] > end]
                self._processing = None
                continue
            try:
                data, channels = await run_native(render, packets, self.sources, start, end, starts_segment=True)
                meta = SegmentMeta(meta.index, start, end - start, SAMPLE_RATE, channels)
                result = await run_middleware(self.middleware, data, meta)
                if not self._discarded:
                    await self.on_segment(result)
                else:
                    self.on_omitted(meta, self.reason or "recording_stopped")
            except asyncio.CancelledError:
                self.on_omitted(meta, "shutdown_timeout")
                raise
            except Exception:
                self.stop("encoding_or_upload_failed")
                self.on_omitted(meta, self.reason)
                # Already accepted audio is unavailable; retain honest placement
                # rather than claim the remainder of the call was recorded.
                if self._end > end:
                    self.on_omitted(
                        SegmentMeta(self._index, end, self._end - end, SAMPLE_RATE, meta.channels), self.reason
                    )
                    self._index += 1
                self._keep([])
                self._sealed = self._end
                self._processing = None
                self._discarded = True
                return
            self._keep([packet for packet in self._packets if packet.end > end])
            self._processing = None

    async def abort(self, reason: str) -> None:
        """Discard queued audio and wait for the background task to cancel."""
        self.discard(reason)
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def finish(self) -> RecordingResult:
        self._finishing = True
        # The adapter settles pending playback before calling finish.
        self._watermark = max(self._watermark, self._end)
        if self._limit is not None and self._end >= self._limit:
            self.stop("duration_limit")
        self._pump()
        if self._task is not None:
            await asyncio.shield(self._task)
        return RecordingResult(self._index, self.reason)
