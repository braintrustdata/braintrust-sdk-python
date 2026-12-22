"""Pipecat integration."""

from typing import Any

from braintrust.integrations.base import BaseIntegration

from .patchers import (
    ContextAddMessagePatcher,
    EOUWaitPatcher,
    LLMServicePushFramePatcher,
    OpenAILivePatcher,
    OpenAIRealtimePatcher,
    PipelineWorkerPatcher,
    STTServiceProcessGeneratorPatcher,
    prepare_recording,
)


class PipecatIntegration(BaseIntegration):
    """Braintrust instrumentation for Pipecat AI pipelines."""

    name = "pipecat"
    import_names = ("pipecat",)
    distribution_names = ("pipecat-ai",)
    min_version = "1.3.0"
    patchers = (
        EOUWaitPatcher,
        PipelineWorkerPatcher,
        ContextAddMessagePatcher,
        LLMServicePushFramePatcher,
        STTServiceProcessGeneratorPatcher,
        OpenAILivePatcher,
        OpenAIRealtimePatcher,
    )

    @classmethod
    def setup(cls, *, target: Any | None = None) -> bool:
        enabled = super().setup(target=target)
        if enabled:
            prepare_recording()
        return enabled
