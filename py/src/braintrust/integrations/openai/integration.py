"""OpenAI integration orchestration."""

from typing import Any

from braintrust.integrations.base import BaseIntegration

from .patchers import (
    AgentsSessionsPatcher,
    AudioSpeechPatcher,
    AudioTranscriptionsPatcher,
    AudioTranslationsPatcher,
    ChatCompletionsPatcher,
    DecisionsPatcher,
    EmbeddingsPatcher,
    ImagesPatcher,
    LivePatcher,
    ModerationsPatcher,
    ResponsesPatcher,
    prepare_audio,
)


class OpenAIIntegration(BaseIntegration):
    """Braintrust instrumentation for the OpenAI Python SDK."""

    name = "openai"
    import_names = ("openai",)
    patchers = (
        AgentsSessionsPatcher,
        ChatCompletionsPatcher,
        EmbeddingsPatcher,
        ModerationsPatcher,
        AudioSpeechPatcher,
        AudioTranscriptionsPatcher,
        AudioTranslationsPatcher,
        ImagesPatcher,
        ResponsesPatcher,
        DecisionsPatcher,
        LivePatcher,
    )

    @classmethod
    def setup(cls, *, target: Any | None = None) -> bool:
        enabled = super().setup(target=target)
        if enabled:
            prepare_audio()
        return enabled
