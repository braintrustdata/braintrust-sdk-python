"""User turns, speech intervals and speech recognition."""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from braintrust._audio.clock import SessionClock
from braintrust._audio.schema import PARTICIPANT_IDS, SELECTIONS, SOURCE_ID, TURN_INCOMPLETE, set_links
from braintrust._audio.session import AudioSessionRecorder
from braintrust._audio.types import Selection, selection
from braintrust.logger import Span

from ._common import MAX_PENDING, SpanFactory, metadata_from_processor
from ._context import ContextLinker
from ._model import ModelOperation


if TYPE_CHECKING:
    from pipecat.frames.frames import Frame, TranscriptionFrame
    from pipecat.processors.frame_processor import FrameProcessor


@dataclass
class _UserTurn:
    span: Span
    start_ms: float
    selections: list[Selection] = field(default_factory=list)


@dataclass
class _UserSpeech:
    start_ms: float
    # Created lazily: VAD detects speech before the aggregator starts its turn.
    span: Span | None = None
    participants: set[str] = field(default_factory=set)
    server: bool = False
    late_copy: bool = False  # Reopened by STT's late copy of a VAD start: not new speech.


class _RecognitionPhase(Enum):
    AWAITING_TURN = "awaiting_turn"
    ACTIVE = "active"
    TRANSCRIBED = "transcribed"


@dataclass
class _Recognition:
    processor: "FrameProcessor"
    start_ms: float
    speech: _UserSpeech | None
    turn_index: int
    phase: _RecognitionPhase = _RecognitionPhase.AWAITING_TURN
    span: Span | None = None
    transcript: "tuple[TranscriptionFrame, float] | None" = None
    model: ModelOperation | None = None
    turn: Span | None = None


class UserTracker:
    """At most one user turn and one speech interval; neither owns agent work.

    VAD usually detects speech before the user aggregator starts its turn, so
    speech and recognition spans are created once their turn is known: when
    it starts, or when they end without one. Provider execution may open a
    recognition earlier so its spans have an active parent.

    A recognition is per STT processor. It starts when the processor consumes
    audio during VAD speech (or, in a pipeline without VAD, during a user turn)
    and ends with its transcript. Its span waits for a native user turn, the
    aggregator may only start that turn from the transcript itself:

        AWAITING_TURN --turn starts--> ACTIVE --transcript--> emitted
        AWAITING_TURN --transcript--> TRANSCRIBED --turn or model request--> emitted
        AWAITING_TURN | ACTIVE --speech without a transcript, then new speech--> retired

    Pauses within one turn keep a recognition; speech that produced no
    transcript (e.g. a cough) does not leak into the next utterance.
    """

    def __init__(
        self, spans: SpanFactory, clock: SessionClock, recorder: AudioSessionRecorder, linker: ContextLinker
    ) -> None:
        self._spans, self._clock, self._recorder, self._linker = spans, clock, recorder, linker
        self._turn: _UserTurn | None = None
        self._speech: _UserSpeech | None = None
        self._last_speech_participants: list[str] = []
        self._turn_index = 0
        self._vad_seen = False
        self._recognitions: dict[int, _Recognition] = {}
        self._transcribed: deque[_Recognition] = deque()
        # Per STT processor: the speech its last transcript covered, and when.
        self._recognized_until: dict[int, tuple[_UserSpeech | None, float]] = {}

    @property
    def _turn_span(self) -> Span | None:
        return self._turn.span if self._turn is not None else None

    @property
    def turn_span(self) -> Span | None:
        return self._turn_span

    @property
    def speech_participants(self) -> list[str]:
        return sorted(self._speech.participants) if self._speech is not None else self._last_speech_participants

    def start_turn(self, start_ms: float | None = None) -> None:
        if self._turn is None:
            start_ms = self._clock.now_ms() if start_ms is None else start_ms
            speech = self._speech
            if speech is not None and speech.span is None and not speech.late_copy:
                # VAD confirms speech after it starts, and only then does the turn start.
                # The turn owns this speech, so it starts no later than the speech does.
                # Speech that already has a span belongs to an earlier turn or the session.
                start_ms = min(speech.start_ms, start_ms)
            self._turn = _UserTurn(self._spans.turn("user_turn", start_ms=start_ms), start_ms)
            if self._speech is not None:
                self._speech_span(self._speech)
            self._resolve_recognitions()

    def stop_turn(self, end_ms: float | None = None) -> None:
        self._resolve_recognitions()
        # Recognition without a final transcript must not keep timing through
        # the agent's reply or into the next user turn. A later transcript can
        # still be represented as transcript_received.
        for recognition in list(self._recognitions.values()):
            self._retire(recognition, end_ms)
        self._finish_turn(incomplete=False, end_ms=end_ms)

    def log_input(self, message: dict[str, Any]) -> None:
        turn = self._turn_span
        if turn is not None:
            turn.log(input=[message])

    def start_speech(self, start_ms: float, *, server: bool = False, late_copy: bool = False) -> None:
        self._vad_seen |= not server
        if self._speech is None:
            self._last_speech_participants = []
            self._speech = _UserSpeech(start_ms, server=server, late_copy=late_copy)
            turn = self._turn
            if turn is not None:
                if start_ms < turn.start_ms and not late_copy:
                    # A transcript can open the turn before VAD confirms the speech.
                    turn.start_ms = start_ms
                    turn.span.log(metrics={"start": self._clock.wall(start_ms)})
                self._speech_span(self._speech)

    def stop_speech(self, end_ms: float | None = None, *, incomplete: bool = False) -> Span | None:
        speech = self._speech
        if speech is None:
            return
        end_ms = max(speech.start_ms, self._clock.now_ms() if end_ms is None else end_ms)
        interval = selection(speech.start_ms, end_ms)
        span = self._speech_span(speech)
        if incomplete:
            span.log(metadata={"contrib.pipecat.incomplete": True})
        if not speech.server:
            span.log(metadata={SELECTIONS: {"selection-0": interval}})
        span.end(end_time=self._clock.wall(end_ms))
        if self._turn is not None and not speech.server:
            self._turn.selections.append(interval)
        self._last_speech_participants = sorted(speech.participants)
        self._speech = None
        return span

    def identify(self, frame: "Frame", span: Span | None = None) -> None:
        user_id = getattr(frame, "user_id", None)
        if not user_id:
            return
        participant = self._recorder.participant(user_id, {"type": "user", "label": user_id})
        if participant is None:
            return
        if span is not None:
            span.log(metadata={PARTICIPANT_IDS: [participant]})
        speech = self._speech
        if speech is not None and participant not in speech.participants:
            speech.participants.add(participant)
            if speech.span is not None:
                speech.span.log(metadata={PARTICIPANT_IDS: sorted(speech.participants)})

    def consume_audio(self, processor: "FrameProcessor") -> None:
        # Streaming STT also consumes silence: speech gates recognition.
        if self._speech is None and (self._vad_seen or self._turn is None):
            return
        speech = self._speech
        existing = self._recognitions.get(id(processor))
        if existing is not None:
            if existing.turn_index == self._turn_index and (existing.span is not None or existing.speech is speech):
                return
            self._retire(existing)
        start_ms = speech.start_ms if speech is not None else self._clock.now_ms()
        previous = self._recognized_until.get(id(processor))
        if previous is not None and previous[0] is speech:
            # A later final within the same speech covers only subsequent audio.
            start_ms = max(start_ms, previous[1])
        recognition = _Recognition(processor, start_ms, speech, self._turn_index)
        self._recognitions[id(processor)] = recognition
        if self._turn is not None:
            self._open(recognition)

    def transcribe(self, frame: "TranscriptionFrame", processor: "FrameProcessor | None") -> None:
        end_ms = self._clock.now_ms()
        recognition = self._recognitions.pop(id(processor), None)
        speech = recognition.speech if recognition is not None else self._speech
        self._recognized_until[id(processor)] = (speech, end_ms)
        if recognition is not None and recognition.phase is _RecognitionPhase.AWAITING_TURN and self._turn is None:
            recognition.phase, recognition.transcript = _RecognitionPhase.TRANSCRIBED, (frame, end_ms)
            self._transcribed.append(recognition)
            if len(self._transcribed) >= MAX_PENDING:
                # A pipeline may never establish native turns.
                self.flush_transcribed()
            return
        self._emit(frame, recognition, end_ms)

    def model_operation(self, processor: "FrameProcessor") -> ModelOperation:
        recognition = self._recognitions.get(id(processor))
        if recognition is None and self._speech is None and self._vad_seen:
            # Streaming STT also executes on silence. Like consume_audio, observed
            # VAD silence starts no recognition, span, or audio buffer.
            return ModelOperation(None, processor)
        if recognition is None:
            recognition = _Recognition(processor, self._clock.now_ms(), None, self._turn_index)
            self._recognitions[id(processor)] = recognition
        span = self._open(recognition)
        if recognition.model is None:
            recognition.model = ModelOperation.start(
                self._spans, span, processor, "stt", input={"operation": "transcribe"}
            )
        return recognition.model

    def recognition_span(self, processor: "FrameProcessor") -> Span | None:
        """The observed recognition whose provider work is about to execute."""
        recognition = self._recognitions.get(id(processor))
        return self._open(recognition) if recognition is not None else None

    def flush_transcribed(self) -> None:
        while self._transcribed:
            recognition = self._transcribed.popleft()
            if recognition.transcript is not None:
                frame, end_ms = recognition.transcript
                self._emit(frame, recognition, end_ms)

    def fail(self, processor: "FrameProcessor | None", error: object) -> None:
        recognition = self._recognitions.pop(id(processor), None)
        if recognition is not None:
            span = self._open(recognition)
            span.log(error=error)
            if recognition.model is not None:
                recognition.model.finish(end_time=self._clock.wall(), error=error)
            span.end(end_time=self._clock.wall())

    def close(self, end_ms: float) -> None:
        self.flush_transcribed()
        self.stop_speech(end_ms)
        for recognition in self._recognitions.values():
            span = self._open(recognition)
            span.log(metadata={"contrib.pipecat.incomplete": True})
            if recognition.model is not None:
                recognition.model.finish(end_time=self._clock.wall(end_ms), error=recognition.model.error)
            span.end(end_time=self._clock.wall(end_ms))
        self._recognitions.clear()
        self._recognized_until.clear()
        self._finish_turn(incomplete=True, end_ms=end_ms)
        self._last_speech_participants.clear()

    def _finish_turn(self, *, incomplete: bool, end_ms: float | None = None) -> None:
        turn = self._turn
        if turn is None:
            return
        metadata: dict[str, Any] = {TURN_INCOMPLETE: incomplete}
        if turn.selections:
            metadata[SELECTIONS] = {
                "selection-0": selection(turn.selections[0]["start_offset_ms"], turn.selections[-1]["end_offset_ms"])
            }
        turn.span.log(metadata=metadata)
        turn.span.end(end_time=self._clock.wall(end_ms))
        self._last_speech_participants = []
        self._turn = None
        self._turn_index += 1

    def _resolve_recognitions(self) -> None:
        self.flush_transcribed()
        for recognition in self._recognitions.values():
            self._open(recognition)

    def _speech_span(self, speech: _UserSpeech) -> Span:
        if speech.span is None:
            metadata: dict[str, Any] = {SOURCE_ID: "session-input"}
            if speech.participants:
                metadata[PARTICIPANT_IDS] = sorted(speech.participants)
            speech.span = self._spans.start(
                "user_speech", turn=self._turn_span, start_ms=speech.start_ms, metadata=metadata
            )
        return speech.span

    def _open(self, recognition: _Recognition) -> Span:
        if recognition.span is None:
            recognition.turn = (
                self._turn_span
                if (
                    recognition.turn_index == self._turn_index
                    and recognition.phase is not _RecognitionPhase.TRANSCRIBED
                )
                else None
            )
            recognition.span = self._spans.start(
                "stt",
                turn=recognition.turn,
                start_ms=recognition.start_ms,
                metadata={SOURCE_ID: "session-input", **metadata_from_processor(recognition.processor)},
                can_set_current=True,
            )
            recognition.phase = _RecognitionPhase.ACTIVE
        return recognition.span

    def _retire(self, recognition: _Recognition, end_ms: float | None = None) -> None:
        self._recognitions.pop(id(recognition.processor), None)
        if recognition.span is not None:
            recognition.span.log(metadata={"contrib.pipecat.incomplete": True})
            if recognition.model is not None:
                recognition.model.finish(end_time=self._clock.wall(end_ms), error=recognition.model.error)
            recognition.span.end(end_time=self._clock.wall(end_ms))

    def _emit(self, frame: "TranscriptionFrame", recognition: _Recognition | None, end_ms: float) -> None:
        speech: Span | None
        if recognition is not None:
            span = self._open(recognition)
            speech = self._speech_span(recognition.speech) if recognition.speech is not None else None
        else:
            span = self._spans.start("transcript_received", metadata={SOURCE_ID: "session-input"})
            speech = None
        metadata = {
            f"contrib.pipecat.{key}": getattr(frame, key, None)
            for key in ("user_id", "timestamp", "language", "finalized")
        }
        self.identify(frame, span)
        span.log(
            output=[{"role": "user", "content": frame.text}],
            metadata={key: value for key, value in metadata.items() if value is not None},
        )
        if speech is not None:
            set_links(span, [("transcribes", speech)])
        if recognition is not None and recognition.model is not None:
            recognition.model.finish(
                end_time=self._clock.wall(end_ms), output={"content": [{"type": "text", "text": frame.text}]}
            )
        span.end(end_time=self._clock.wall(end_ms))
        self._linker.add_transcript(frame.id, span, recognition.turn if recognition is not None else None)
