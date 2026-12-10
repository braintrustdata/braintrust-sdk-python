"""Mistral integration orchestration."""

from braintrust.integrations.base import BaseIntegration

from .patchers import (
    AgentsPatcher,
    ChatPatcher,
    ConversationsPatcher,
    EmbeddingsPatcher,
    OcrPatcher,
    SpeechPatcher,
    TranscriptionsPatcher,
)


class MistralIntegration(BaseIntegration):
    """Braintrust instrumentation for the Mistral Python SDK."""

    name = "mistral"
    import_names = ("mistralai", "mistralai.client")
    min_version = "1.12.4"
    patchers = (
        ChatPatcher,
        EmbeddingsPatcher,
        AgentsPatcher,
        ConversationsPatcher,
        OcrPatcher,
        TranscriptionsPatcher,
        SpeechPatcher,
    )
