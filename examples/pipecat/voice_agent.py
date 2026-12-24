"""Talk to an OpenAI Realtime agent through Pipecat's local microphone and speakers."""

import argparse
import asyncio
import os

import braintrust
from braintrust.integrations.openai import setup_openai
from braintrust.integrations.pipecat import setup_pipecat
from pipecat.frames.frames import LLMContextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.workers.runner import WorkerRunner


async def main(mode):
    from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams

    key = os.environ["OPENAI_API_KEY"]
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True, audio_out_enabled=True, audio_in_sample_rate=24000, audio_out_sample_rate=24000
        )
    )
    context = LLMContext(messages=[{"role": "user", "content": "Greet me and ask how you can help."}])
    pair = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(user_turn_strategies=ExternalUserTurnStrategies())
    )
    properties = events.SessionProperties(
        instructions="Be a friendly assistant. Keep each answer to one short sentence.",
        output_modalities=["text" if mode == "half-cascade" else "audio"],
        audio=events.AudioConfiguration(
            input=events.AudioInput(
                transcription=events.InputAudioTranscription(model="whisper-1"),
                turn_detection=events.TurnDetection(),
            )
        ),
    )
    llm = OpenAIRealtimeLLMService(
        api_key=key,
        settings=OpenAIRealtimeLLMService.Settings(model="gpt-realtime", session_properties=properties),
    )
    processors = [transport.input(), pair.user(), llm]
    if mode == "half-cascade":
        processors.append(
            OpenAITTSService(api_key=key, settings=OpenAITTSService.Settings(model="tts-1", voice="alloy"))
        )
    worker = PipelineWorker(
        Pipeline([*processors, transport.output(), pair.assistant()]),
        params=PipelineParams(
            audio_in_sample_rate=24000, audio_out_sample_rate=24000, enable_metrics=True, enable_usage_metrics=True
        ),
    )

    @worker.event_handler("on_pipeline_started")
    async def greet(_worker, _frame):
        await worker.queue_frame(LLMContextFrame(context))

    runner = WorkerRunner()
    await runner.add_workers(worker)
    try:
        await runner.run()
    finally:
        await asyncio.to_thread(braintrust.flush)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("realtime", "half-cascade"))
    parser.add_argument("--trace-openai", action="store_true", help="Trace calls through the OpenAI SDK")
    args = parser.parse_args()
    # Set up tracing first: loading the audio codec can take seconds and would stall a call.
    setup_pipecat(project_name="pipecat-voice")
    if args.trace_openai:
        setup_openai(project_name="pipecat-voice")
    asyncio.run(main(args.mode))
