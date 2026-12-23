import asyncio
import json

import pytest
from braintrust import logger
from braintrust.integrations.livekit_agents import setup_livekit_agents
from braintrust.integrations.openai import OpenAIIntegration


def named(rows, name):
    return [row for row in rows if row.get("span_attributes", {}).get("name") == name]


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["provider_first", "livekit_first"])
@pytest.mark.parametrize("restricted", [True, False])
async def test_provider_ownership_and_privacy_are_session_local(memory_logger, vcr, order, restricted):
    import openai as vendor
    from livekit.agents import Agent, AgentSession, telemetry
    from livekit.agents.telemetry import traces
    from livekit.plugins import openai
    from opentelemetry.sdk.trace import TracerProvider

    original = traces.tracer._tracer_provider
    provider = TracerProvider()
    try:
        if order == "provider_first":
            OpenAIIntegration.setup()
            telemetry.set_tracer_provider(provider, allow_pii=not restricted)
            setup_livekit_agents()
        else:
            setup_livekit_agents()
            OpenAIIntegration.setup()
            telemetry.set_tracer_provider(provider, allow_pii=not restricted)

        async def standalone():
            async with vendor.AsyncOpenAI() as client:
                stream = await client.chat.completions.create(
                    model="gpt-4.1-mini",
                    stream=True,
                    max_completion_tokens=8,
                    messages=[
                        {"role": "system", "content": "Reply with exactly: hi there"},
                        {"role": "user", "content": "say hi"},
                    ],
                    stream_options={"include_usage": True},
                )
                async for _ in stream:
                    pass

        with vcr.use_cassette("test_livekit_agents_agent_speaking_e2e.yaml", allow_playback_repeats=True):
            llm = openai.LLM(model="gpt-4.1-mini", max_completion_tokens=8)
            async with llm, AgentSession() as session:
                await session.start(Agent(instructions="Reply with exactly: hi there", llm=llm))
                await asyncio.gather(session.run(user_input="say hi"), standalone())
        rows = memory_logger.pop()
        canonical = named(rows, "llm_response")
        independent = named(rows, "Chat Completion")
        assert len(canonical) == 1
        assert canonical[0]["span_attributes"]["type"] == "task"
        assert "tokens" not in canonical[0]["metrics"]
        assert len(independent) == (1 if restricted else 2)
        if not restricted:
            nested = next(row for row in independent if row.get("span_parents") == [canonical[0]["span_id"]])
            assert nested["metrics"]["tokens"] > 0
        assert "output" in independent[0]
        if restricted:
            assert "input" not in canonical[0]
            assert "output" not in canonical[0]
            assert "say hi" not in json.dumps([row for row in rows if row not in independent])
        else:
            assert canonical[0]["output"][0]["content"] == "hi there"
    finally:
        traces.tracer.set_provider(original)
        provider.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("restricted", [False, True])
async def test_late_session_redaction_filters_queued_content(memory_logger, vcr, restricted):
    from livekit.agents import Agent, AgentSession
    from livekit.plugins import openai

    from .compat import STATE_ATTR

    identity = "synthetic-participant@example.test"

    setup_livekit_agents()
    with vcr.use_cassette("test_livekit_agents_agent_speaking_e2e.yaml"):
        llm = openai.LLM(model="gpt-4.1-mini", max_completion_tokens=8)
        async with llm, AgentSession() as session:
            await session.start(Agent(instructions="Reply with exactly: hi there", llm=llm))
            await session.run(user_input="say hi")
            owner = getattr(session, STATE_ATTR)
            # Each registry queues a metadata-only update. Removing its only
            # key must not leave the original incremental payload behind.
            participant = owner.audio.participant("caller", {"identity": identity})
            speaker = owner.audio.speaker("session-input", "caller", {"label": identity})
            assert participant is not None and speaker is not None
            session._redaction_enabled = restricted
    rows = memory_logger.pop()
    assert (identity in json.dumps(rows)) == (not restricted)
    root = named(rows, "session")[0]
    if restricted:
        assert "say hi" not in json.dumps(rows)
        assert "hi there" not in json.dumps(rows)
        assert not {"audio.participants", "audio.speakers"} & root["metadata"].keys()
    else:
        assert root["metadata"]["audio.participants"][participant] == {"identity": identity}
        assert root["metadata"]["audio.speakers"][speaker] == {"label": identity}
    assert "tokens" not in named(rows, "llm_response")[0]["metrics"]


@pytest.mark.asyncio
@pytest.mark.parametrize("restricted", [False, True])
async def test_late_redaction_filters_supplemental_provider_content_only(memory_logger, vcr, restricted):
    import openai as vendor
    from livekit.agents import Agent, AgentSession, function_tool
    from livekit.plugins import openai

    identity = "synthetic-tool-owner@example.test"
    description = f"Get the weather. Contact {identity}."

    OpenAIIntegration.setup()
    setup_livekit_agents()

    async def provider_call():
        with vcr.use_cassette("test_livekit_agents_agent_speaking_e2e.yaml", allow_playback_repeats=True):
            async with vendor.AsyncOpenAI() as client:
                stream = await client.chat.completions.create(
                    model="gpt-4.1-mini",
                    stream=True,
                    max_completion_tokens=8,
                    messages=[
                        {"role": "system", "content": "Reply with exactly: hi there"},
                        {"role": "user", "content": "say hi"},
                    ],
                    stream_options={"include_usage": True},
                )
                async for _ in stream:
                    pass

    @function_tool(description=description)
    async def lookup_weather(city: str) -> str:
        with logger.start_span(name="customer_detail") as detail:
            detail.log(input="customer-owned detail", metadata={"customer_context": "customer-owned metadata"})
            await provider_call()
        return f"sunny in {city}"

    with logger.start_span(name="unrelated"):
        await provider_call()
    with vcr.use_cassette("test_livekit_agents_function_tool_e2e.yaml"):
        llm = openai.LLM(model="gpt-4.1-mini", max_completion_tokens=32)
        async with llm, AgentSession() as session:
            await session.start(
                Agent(
                    instructions="Use lookup_weather for weather questions, then answer briefly.",
                    llm=llm,
                    tools=[lookup_weather],
                )
            )
            await session.run(user_input="What is the weather in Paris?")
            session._redaction_enabled = restricted

    rows = memory_logger.pop()
    detail = named(rows, "customer_detail")[0]
    unrelated = named(rows, "unrelated")[0]
    providers = named(rows, "Chat Completion")
    assert len(providers) == 4
    supplemental = next(row for row in providers if row["span_parents"] == [detail["span_id"]])
    independent = next(row for row in providers if row["span_parents"] == [unrelated["span_id"]])
    scoped_providers = [row for row in providers if row is not independent]
    assert len(scoped_providers) == 3
    if restricted:
        assert identity not in json.dumps(scoped_providers)
        for row in scoped_providers:
            assert not {"input", "output", "error"} & row.keys()
            assert row["metadata"] == {"provider": "openai", "model": "gpt-4.1-mini"}
    else:
        assert sum(description in json.dumps(row.get("metadata", {}).get("tools")) for row in scoped_providers) == 2
        assert supplemental["input"] and supplemental["output"]
    assert supplemental["metrics"]["tokens"] > 0
    assert independent["input"] == [
        {"role": "system", "content": "Reply with exactly: hi there"},
        {"role": "user", "content": "say hi"},
    ]
    assert independent["output"][0]["message"]["content"] == "hi there"
    assert detail["input"] == "customer-owned detail"
    assert detail["metadata"] == {"customer_context": "customer-owned metadata"}


async def speak(session, heard):
    """Play recorded speech to the session and wait for its transcript."""
    from livekit import rtc
    from livekit.plugins import openai

    async with openai.TTS(model="gpt-4o-mini-tts", voice="ash") as tts:
        speech = [chunk.frame async for chunk in tts.synthesize("hello there")]
    silence = rtc.AudioFrame(data=bytes(48000), sample_rate=24000, num_channels=1, samples_per_channel=24000)
    for frame in [silence, *speech, silence, silence]:
        session._activity.push_audio(frame)
    assert await asyncio.wait_for(heard, 15) == "Hello there."


async def moderate(transcript):
    """Send a transcript to OpenAI, as an application's own event handler might."""
    import openai as vendor

    async with vendor.AsyncOpenAI() as client:
        stream = await client.chat.completions.create(
            model="gpt-4.1-mini", stream=True, messages=[{"role": "user", "content": transcript}]
        )
        async for _ in stream:
            pass
    return transcript


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "restart", ["update_agent", "custom_node", "tool", "update_options", "clear_user_turn", "function_node"]
)
@pytest.mark.parametrize("restricted", [True, False])
async def test_restarted_stt_keeps_session_privacy_and_parent(memory_logger, vcr, restart, restricted):
    from livekit.agents import Agent, AgentSession, function_tool
    from livekit.plugins import openai, silero

    class CustomNodeAgent(Agent):
        async def stt_node(self, audio, model_settings):
            async for event in Agent.default.stt_node(self, audio, model_settings):
                yield event

    OpenAIIntegration.setup()
    setup_livekit_agents()

    first_stt, second_stt = (openai.STT(model="gpt-4o-mini-transcribe") for _ in range(2))
    llm = openai.LLM(model="gpt-4.1-mini", max_completion_tokens=32)
    # LiveKit keeps the running STT when both agents share it, unless one overrides stt_node.
    replacement = (
        CustomNodeAgent(instructions="Listen to the caller.", stt=first_stt)
        if restart == "custom_node"
        else Agent(instructions="Listen to the caller.", stt=second_stt)
    )

    @function_tool(description="Get the weather for a city.")
    async def lookup_weather(city: str) -> Agent:
        return replacement

    heard = asyncio.get_running_loop().create_future()
    moderations = []

    def transcribed(event):
        if event.is_final and not heard.done():
            heard.set_result(event.transcript)
            moderations.append(asyncio.create_task(moderate(event.transcript)))

    first = Agent(
        instructions="Use lookup_weather for weather questions.", llm=llm, stt=first_stt, tools=[lookup_weather]
    )
    if restart == "function_node":
        first.stt_node = lambda audio, model_settings: Agent.default.stt_node(first, audio, model_settings)
    async with first_stt, second_stt, llm, AgentSession(vad=silero.VAD.load(), turn_detection="manual") as session:
        session.on("user_input_transcribed", transcribed)
        await session.start(first, record={"redaction": True} if restricted else False)
        original = session._activity._audio_recognition._stt_pipeline
        if restart == "update_options":
            first.update_options(stt=second_stt)
        elif restart in ("clear_user_turn", "function_node"):
            session.clear_user_turn()
        elif restart == "tool":
            with vcr.use_cassette("test_livekit_agents_function_tool_e2e.yaml"):
                await session.run(user_input="What is the weather in Paris?")
        else:
            session.update_agent(replacement)
            await asyncio.wait_for(asyncio.shield(session._update_activity_atask), 5)
        assert session._activity._audio_recognition._stt_pipeline is not original

        with vcr.use_cassette("test_livekit_agents_e2e_parenting_under_custom_span.yaml"):
            await speak(session, heard)
            assert await asyncio.wait_for(asyncio.gather(*moderations), 15) == ["Hello there."]

    rows = memory_logger.pop()
    transcriptions = named(rows, "Transcription")
    moderated = [row for row in named(rows, "Chat Completion") if "Hello there." in json.dumps(row["input"])]
    if restricted:
        assert not transcriptions
        assert "Hello there." not in json.dumps(rows)
    else:
        assert [row["output"] for row in transcriptions] == ["Hello there."]
        assert len(moderated) == 1
    (recognition,) = named(rows, "stt")
    assert recognition["root_span_id"] == named(rows, "session")[0]["root_span_id"]
    assert all(row["span_parents"] == [recognition["span_id"]] for row in transcriptions)


@pytest.mark.asyncio
async def test_stt_node_borrowed_from_another_session_keeps_privacy(memory_logger, vcr):
    from livekit.agents import Agent, AgentSession
    from livekit.plugins import openai, silero

    OpenAIIntegration.setup()
    setup_livekit_agents()

    vad = silero.VAD.load()
    heard = asyncio.get_running_loop().create_future()
    async with (
        openai.STT(model="gpt-4o-mini-transcribe") as stt,
        AgentSession(vad=vad, turn_detection="manual") as unrestricted,
        AgentSession(vad=vad, turn_detection="manual") as restricted,
    ):
        lender, borrower = (Agent(instructions="Listen to the caller.", stt=stt) for _ in range(2))
        borrower.stt_node = lender.stt_node
        restricted.on("user_input_transcribed", lambda event: event.is_final and heard.set_result(event.transcript))
        await unrestricted.start(lender, record=False)
        await restricted.start(borrower, record={"redaction": True})
        with vcr.use_cassette("test_livekit_agents_e2e_parenting_under_custom_span.yaml"):
            await speak(restricted, heard)

    assert "Hello there." not in json.dumps(memory_logger.pop())


@pytest.mark.asyncio
@pytest.mark.parametrize("restricted", [True, False])
async def test_replaced_vad_keeps_privacy(memory_logger, vcr, restricted):
    from livekit.agents import Agent, AgentSession
    from livekit.plugins import openai, silero

    OpenAIIntegration.setup()
    setup_livekit_agents()

    heard = asyncio.get_running_loop().create_future()
    moderations = []

    def user_state(event):
        if event.new_state == "speaking":
            moderations.append(asyncio.create_task(moderate("Hello there.")))

    async with (
        openai.STT(model="gpt-4o-mini-transcribe") as stt,
        AgentSession(vad=silero.VAD.load(), turn_detection="manual") as session,
    ):
        agent = Agent(instructions="Listen to the caller.", stt=stt)
        session.on("user_state_changed", user_state)
        session.on("user_input_transcribed", lambda event: event.is_final and heard.set_result(event.transcript))
        await session.start(agent, record={"redaction": True} if restricted else False)
        agent.update_options(vad=silero.VAD.load())
        with vcr.use_cassette("test_livekit_agents_e2e_parenting_under_custom_span.yaml"):
            await speak(session, heard)
            assert await asyncio.wait_for(asyncio.gather(*moderations), 15) == ["Hello there."]

    rows = memory_logger.pop()
    assert ("Hello there." in json.dumps(rows)) == (not restricted)
    assert [row["input"][0]["content"] for row in named(rows, "Chat Completion")] == (
        [] if restricted else ["Hello there."]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("restricted", [True, False])
async def test_committed_partial_transcript_keeps_privacy(memory_logger, vcr, vcr_cassette_dir, restricted):
    import wave
    from pathlib import Path

    from livekit import rtc
    from livekit.agents import Agent, AgentSession
    from livekit.agents.utils import http_context
    from livekit.plugins import openai

    from .test_realtime_helpers import RealtimeCassette

    OpenAIIntegration.setup()
    setup_livekit_agents()

    partial = asyncio.Event()
    moderations = []

    def transcribed(event):
        if event.is_final:
            moderations.append(asyncio.create_task(moderate(event.transcript)))
        else:
            partial.set()

    # The recording's final transcript is held back, so only committing the turn can produce one.
    async with (
        http_context.open(),
        RealtimeCassette(Path(vcr_cassette_dir) / "native-stt.json", late_transcript=True) as tape,
    ):
        async with (
            openai.STT(model="gpt-4o-mini-transcribe", use_realtime=True, base_url=tape.base_url) as stt,
            AgentSession(stt=stt, turn_detection="manual") as session,
        ):
            session.on("user_input_transcribed", transcribed)
            await session.start(
                Agent(instructions="Listen to the caller."), record={"redaction": True} if restricted else False
            )
            with wave.open(str(Path(__file__).parents[2] / "fixtures/test_speech.wav"), "rb") as speech:
                rate, channels = speech.getframerate(), speech.getnchannels()
                pcm = bytes(rate * channels) + speech.readframes(speech.getnframes()) + bytes(rate * channels * 4)
            step = rate // 50 * channels * 2
            for data in (pcm[offset : offset + step] for offset in range(0, len(pcm), step)):
                session._activity.push_audio(rtc.AudioFrame(data, rate, channels, len(data) // (channels * 2)))
                await asyncio.sleep(0)
            await asyncio.wait_for(partial.wait(), 15)
            with vcr.use_cassette("test_livekit_agents_agent_speaking_e2e.yaml", allow_playback_repeats=True):
                await session.commit_user_turn(transcript_timeout=0, stt_flush_duration=0, skip_reply=True)
                (transcript,) = await asyncio.wait_for(asyncio.gather(*moderations), 15)

    assert transcript
    assert [row["input"][0]["content"] for row in named(memory_logger.pop(), "Chat Completion")] == (
        [] if restricted else [transcript]
    )


@pytest.mark.asyncio
async def test_two_livekit_sessions_keep_explicit_parents(memory_logger, vcr):
    from livekit.agents import Agent, AgentSession
    from livekit.plugins import openai

    setup_livekit_agents()

    async def conversation(label):
        with logger.start_span(name=label):
            llm = openai.LLM(model="gpt-4.1-mini", max_completion_tokens=8)
            async with llm, AgentSession() as session:
                await session.start(Agent(instructions="Reply with exactly: hi there", llm=llm))
                await session.run(user_input="say hi")

    with vcr.use_cassette("test_livekit_agents_agent_speaking_e2e.yaml", allow_playback_repeats=True):
        await asyncio.gather(conversation("call-A"), conversation("call-B"))
    rows = memory_logger.pop()
    sessions = named(rows, "session")
    assert len(sessions) == 2
    outer = {row["span_id"] for row in named(rows, "call-A") + named(rows, "call-B")}
    assert {row["span_parents"][0] for row in sessions} == outer
    assert len({row["root_span_id"] for row in sessions}) == 2
    models = named(rows, "llm_response")
    assert len(models) == 2
    assert {row["root_span_id"] for row in models} == {row["root_span_id"] for row in sessions}
