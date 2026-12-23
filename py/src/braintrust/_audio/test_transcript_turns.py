"""Fragments here are made up, because pauses at an exact length and late delivery can't be recorded on demand."""

from types import SimpleNamespace

import pytest
from braintrust import logger
from braintrust._audio import transcript_turns as module
from braintrust._audio.connection import RECEIVED, SENT
from braintrust._audio.transcript_turns import TranscriptTurns
from braintrust.test_helpers import init_test_logger


PREFIX = "contrib.example."


@pytest.fixture
def memory(monkeypatch):
    # init_test_logger replaces this global; restore it after each test.
    monkeypatch.setattr(logger, "_compute_logger_metadata", logger._compute_logger_metadata)
    init_test_logger("transcript-turns-tests")
    with logger._internal_with_memory_background_logger() as bgl:
        yield bgl


class Conversation:
    """Feeds fragments at chosen receipt times and reads back the turns, oldest first."""

    def __init__(self, memory, monkeypatch, sources=()):
        self.now = 1000.0
        monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: self.now))
        self.memory = memory
        self.parent = logger.start_span(name="connection")
        self.turns = TranscriptTurns(self.parent, prefix=PREFIX, instrumentation="example-auto")
        self.turns.sources = sources
        self.logged = {}

    def say(self, role, text, start_ms=None, end_ms=None, *, at=None):
        self.now = self.now + 1 if at is None else at
        self.turns.add(role, text, start_ms=start_ms, end_ms=end_ms)

    def spans(self):
        for row in self.memory.pop():
            known = self.logged.setdefault(row["span_id"], {})
            for key, value in row.items():
                known[key] = {**known.get(key, {}), **value} if isinstance(value, dict) else value
        return list(self.logged.values())

    def ended(self):
        """``(role, text)`` of every turn that has ended."""
        rows = [row for row in self.spans() if "output" in row and "end" in row["metrics"]]
        return [(message["role"], message["content"]) for row in rows for message in row["output"]]

    def finish(self):
        self.turns.end()
        return self.ended()


@pytest.fixture
def conversation(memory, monkeypatch):
    return Conversation(memory, monkeypatch)


@pytest.mark.parametrize(("pause", "turns"), [(799, 1), (800, 1), (801, 2)])
def test_only_a_pause_longer_than_the_limit_starts_a_turn(conversation, pause, turns):
    # Received together, so only the reported times can tell them apart.
    conversation.say("user", " One", 0, 1000, at=5)
    conversation.say("user", " two", 1000 + pause, 2000 + pause, at=5)
    expected = [("user", " One two")] if turns == 1 else [("user", " One"), ("user", " two")]
    assert conversation.finish() == expected


def test_a_slow_delivery_is_not_a_pause(conversation):
    conversation.say("assistant", " One", 0, 200, at=5)
    conversation.say("assistant", " two", 200, 400, at=60)
    assert conversation.finish() == [("assistant", " One two")]


def test_overlapping_speakers_are_grouped_independently(conversation):
    conversation.say("assistant", " Seven,", 0, 400)
    conversation.say("user", " Stop", 200, 600)
    conversation.say("assistant", " eight,", 600, 1000)
    conversation.say("user", " please.", 800, 1200)
    conversation.say("assistant", " nine.", 1200, 1600)
    assert sorted(conversation.finish()) == [("assistant", " Seven, eight, nine."), ("user", " Stop please.")]


def test_a_change_of_speaker_needs_no_pause(conversation):
    conversation.say("user", " Why?", 0, 1000)
    conversation.say("assistant", " Because.", 1000, 1400)
    conversation.say("user", " Oh.", 1400, 1700)
    # The first speaker paused for less than the limit, so that is still one turn.
    assert sorted(conversation.finish()) == [("assistant", " Because."), ("user", " Why? Oh.")]


def test_what_a_turn_holds(conversation):
    conversation.say("user", " Where", 1200, 1400, at=10)
    conversation.say("user", " is it?", 1400, 1900, at=11.5)
    conversation.say("assistant", " Here.", 2000, 2300, at=12)
    conversation.finish()
    parent, user, heard, agent, spoken = conversation.spans()

    assert [row["span_attributes"]["name"] for row in (user, agent)] == ["user_turn", "agent_turn"]
    for turn, transcript in ((user, heard), (agent, spoken)):
        assert transcript["span_attributes"]["name"] == "transcript_received"
        assert turn["span_attributes"]["type"] == transcript["span_attributes"]["type"] == "task"
        assert turn["span_parents"] == [parent["span_id"]] and transcript["span_parents"] == [turn["span_id"]]
        assert turn["metadata"] == {
            "turn.id": turn["span_id"],
            PREFIX + "turn_grouping": "transcript_pause",
            PREFIX + "turn_pause_ms": 800,
        }
        assert "input" not in turn and "output" not in turn
        assert transcript["metadata"]["turn.id"] == turn["span_id"]
        (link,) = transcript["metadata"]["links"]
        assert link["context"]["spanId"] == parent["span_id"]
        assert link["attributes"] == {"braintrust.relationship.type": "generated_by"}
        # No source was declared, so none is named.
        assert transcript["metadata"].keys() == {"turn.id", "links", PREFIX + "start_ms", PREFIX + "end_ms"}
        assert turn["context"]["span_origin"]["instrumentation"]["name"] == "example-auto"

    # When it was received, and separately when it was said.
    for row in (user, heard):
        assert (row["metrics"]["start"], row["metrics"]["end"]) == (10, 11.5)
    assert (heard["metadata"][PREFIX + "start_ms"], heard["metadata"][PREFIX + "end_ms"]) == (1200, 1900)
    assert heard["output"] == [{"role": "user", "content": " Where is it?"}]
    assert spoken["output"] == [{"role": "assistant", "content": " Here."}]


@pytest.mark.parametrize("sources", [(SENT,), (RECEIVED,), (SENT, RECEIVED)])
def test_only_declared_sources_are_named(memory, monkeypatch, sources):
    conversation = Conversation(memory, monkeypatch, sources)
    conversation.say("user", " Hi.", 0, 200)
    conversation.say("assistant", " Hello.", 200, 400)
    conversation.finish()
    named = [row["metadata"].get("audio.source_id") for row in conversation.spans() if "output" in row]
    assert named == [source if source in sources else None for source in (SENT, RECEIVED)]


def test_a_turn_ends_once_the_timeline_has_moved_on(conversation):
    conversation.say("user", " Bye.", 0, 1000, at=10)
    conversation.turns.advance(1800)
    conversation.turns.advance(None)
    assert conversation.ended() == []
    conversation.now = 99
    conversation.turns.advance(1801)
    assert conversation.ended() == [("user", " Bye.")]
    # It ended when its last fragment came, not when we noticed.
    assert {row["metrics"]["end"] for row in conversation.spans() if "end" in row["metrics"]} == {10}


def test_the_other_speaker_moves_the_timeline_on(conversation):
    conversation.say("user", " Why?", 0, 1000)
    conversation.say("assistant", " Because", 1500, 1700)
    assert conversation.ended() == []
    conversation.say("assistant", " so.", 1900, 2100)
    assert conversation.ended() == [("user", " Why?")]


def test_a_late_fragment_still_joins_its_turn(conversation):
    conversation.say("user", " Order", 0, 1000, at=10)
    conversation.say("assistant", " Sure.", 2000, 2200, at=11)
    assert conversation.ended() == [("user", " Order")]
    # Said right after the first one, but delivered after the reply.
    conversation.say("user", " forty two", 1000, 1500, at=12)
    assert conversation.finish() == [("user", " Order forty two"), ("assistant", " Sure.")]
    (row,) = [row for row in conversation.spans() if row.get("output", [{}])[0].get("role") == "user"]
    assert row["metrics"]["end"] == 12 and row["metadata"][PREFIX + "end_ms"] == 1500


def test_late_text_joins_the_turn_its_time_belongs_to(conversation):
    conversation.say("user", " Order", 0, 1000, at=10)
    conversation.say("user", " Actually cancel", 3000, 3500, at=11)
    conversation.say("user", " forty two", 1000, 1500, at=12)
    # The newer turn is still open, and goes on.
    conversation.say("user", " it.", 3600, 3800, at=13)
    # The older one was open again too, and nothing else would end it before the connection does.
    conversation.turns.advance(9000)
    assert conversation.ended() == [("user", " Order forty two"), ("user", " Actually cancel it.")]
    first, second = [row for row in conversation.spans() if "output" in row]
    assert (first["metrics"]["end"], first["metadata"][PREFIX + "end_ms"]) == (12, 1500)
    assert (second["metrics"]["end"], second["metadata"][PREFIX + "start_ms"]) == (13, 3000)


@pytest.mark.parametrize(("start_ms", "end_ms", "joins"), [(1300, 1500, 0), (1600, 1900, 1), (1450, 1550, 1)])
def test_late_text_near_two_turns_joins_the_nearest(conversation, start_ms, end_ms, joins):
    texts = [" One.", " Two."]
    conversation.say("user", texts[0], 0, 1000)
    conversation.say("user", texts[1], 2000, 2500)
    conversation.say("user", " late", start_ms, end_ms)
    texts[joins] += " late"
    assert conversation.finish() == [("user", text) for text in texts]


@pytest.mark.parametrize("late_ms", [2000, 7000], ids=["before both", "between them"])
def test_late_text_that_fits_neither_turn_gets_its_own(conversation, late_ms):
    conversation.say("user", " One", 5000, 5500)
    conversation.say("user", " two", 10_000, 10_500)
    conversation.say("user", " late", late_ms, late_ms + 200)
    conversation.say("user", " three", 10_600, 10_800)
    assert conversation.finish() == [("user", " One"), ("user", " two three"), ("user", " late")]


def test_late_text_before_the_only_turn_gets_its_own(conversation):
    conversation.say("user", " Two", 3000, 3500)
    conversation.say("user", " One", 0, 1000)
    conversation.say("user", " more.", 3600, 3800)
    assert conversation.finish() == [("user", " Two more."), ("user", " One")]


def test_only_the_last_two_turns_can_get_late_text(conversation):
    for text, start_ms in ((" One", 0), (" Two", 3000), (" Three", 6000)):
        conversation.say("user", text, start_ms, start_ms + 1000)
    conversation.say("user", " late", 4000, 4500)
    conversation.say("user", " later", 1000, 1500)
    # The last two by when they were said, not by when their text came.
    conversation.say("user", " still.", 4600, 4700)
    expected = [" One", " Two late still.", " Three", " later"]
    assert conversation.finish() == [("user", text) for text in expected]


def test_text_without_a_time_does_not_reopen_an_ended_turn(conversation):
    conversation.say("user", " Bye.", 0, 1000)
    conversation.turns.advance(5000)
    conversation.say("user", " Wait")
    conversation.say("user", " a moment,")
    conversation.say("user", " please.", 6000, 6500)
    assert conversation.finish() == [("user", " Bye."), ("user", " Wait a moment, please.")]


def test_fragments_out_of_order_keep_their_delivery_order(conversation):
    conversation.say("user", " two", 1000, 2000)
    conversation.say("user", " one", 0, 900)
    # 700 ms after the latest end, although the fragment before this one ended much earlier.
    conversation.say("user", " three", 2700, 2900)
    assert conversation.finish() == [("user", " two one three")]
    metadata = conversation.spans()[-1]["metadata"]
    assert (metadata[PREFIX + "start_ms"], metadata[PREFIX + "end_ms"]) == (0, 2900)


@pytest.mark.parametrize("missing", [{}, {"start_ms": None}, {"start_ms": "1", "end_ms": []}, {"end_ms": 9000}])
def test_fragments_without_usable_times_keep_their_text(conversation, missing):
    conversation.say("user", " One", **missing)
    conversation.say("user", " two", 0, 1000)
    conversation.say("user", " three", **missing)
    words = "".join(text for _, text in conversation.finish()).split()
    assert sorted(words) == ["One", "three", "two"]


def test_times_nobody_reported_are_not_made_up(conversation):
    conversation.say("user", " One")
    conversation.say("assistant", " Two", 500)
    conversation.finish()
    user, agent = [row["metadata"] for row in conversation.spans() if "output" in row]
    assert not any(key.startswith(PREFIX) for key in user)
    assert agent[PREFIX + "start_ms"] == 500 and PREFIX + "end_ms" not in agent


def test_empty_fragments_and_repeated_ends_log_nothing(conversation):
    conversation.say("user", "", 0, 200)
    conversation.say("assistant", None, 0, 200)
    conversation.turns.end()
    assert [row["span_attributes"]["name"] for row in conversation.spans()] == ["connection"]
    conversation.say("user", " Hi.", 0, 200)
    assert conversation.finish() == [("user", " Hi.")]
    conversation.turns.end()
    assert not conversation.memory.pop()
