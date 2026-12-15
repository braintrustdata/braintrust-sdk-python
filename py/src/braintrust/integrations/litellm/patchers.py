"""LiteLLM patchers — FunctionWrapperPatcher subclasses for each patch target."""

from typing import Any

from braintrust.integrations.base import FunctionWrapperPatcher
from braintrust.integrations.versioning import detect_module_version

from .tracing import (
    _acompletion_wrapper_async,
    _adecisions_wrapper_async,
    _aembedding_wrapper_async,
    _agenerate_content_wrapper_async,
    _aimage_generation_wrapper_async,
    _amoderation_wrapper_async,
    _arerank_wrapper_async,
    _aresponses_wrapper_async,
    _aspeech_wrapper_async,
    _atext_completion_wrapper_async,
    _atranscription_wrapper_async,
    _audio_transcription_conversion_wrapper,
    _completion_wrapper,
    _decisions_wrapper,
    _embedding_wrapper,
    _generate_content_wrapper,
    _image_generation_wrapper,
    _moderation_wrapper,
    _rerank_wrapper,
    _responses_wrapper,
    _speech_wrapper,
    _text_completion_wrapper,
    _transcription_wrapper,
)


# ---------------------------------------------------------------------------
# Individual patchers
# ---------------------------------------------------------------------------


class LiteLLMCompletionPatcher(FunctionWrapperPatcher):
    name = "litellm.completion"
    target_path = "completion"
    wrapper = _completion_wrapper


class LiteLLMAcompletionPatcher(FunctionWrapperPatcher):
    name = "litellm.acompletion"
    target_path = "acompletion"
    wrapper = _acompletion_wrapper_async


class LiteLLMTextCompletionPatcher(FunctionWrapperPatcher):
    name = "litellm.text_completion"
    target_path = "text_completion"
    wrapper = _text_completion_wrapper


class LiteLLMATextCompletionPatcher(FunctionWrapperPatcher):
    name = "litellm.atext_completion"
    target_path = "atext_completion"
    wrapper = _atext_completion_wrapper_async


class LiteLLMResponsesPatcher(FunctionWrapperPatcher):
    name = "litellm.responses"
    target_path = "responses"
    wrapper = _responses_wrapper


class LiteLLMAresponsesPatcher(FunctionWrapperPatcher):
    name = "litellm.aresponses"
    target_path = "aresponses"
    wrapper = _aresponses_wrapper_async


class _LiteLLMGenerateContentPatcher(FunctionWrapperPatcher):
    @classmethod
    def patch(cls, module: Any | None, version: str | None, *, target: Any | None = None) -> bool:
        root = cls.resolve_root(module, version, target=target)
        if root is None or not cls.applies(module, version, target=target):
            return False
        # Setup and wrap_litellm must use the same marker on the module.
        cls.wrap_target(root)
        return True


class LiteLLMGenerateContentPatcher(_LiteLLMGenerateContentPatcher):
    name = "litellm.generate_content"
    target_path = "generate_content"
    wrapper = _generate_content_wrapper


class LiteLLMAgenerateContentPatcher(_LiteLLMGenerateContentPatcher):
    name = "litellm.agenerate_content"
    target_path = "agenerate_content"
    wrapper = _agenerate_content_wrapper_async


class LiteLLMDecisionsPatcher(FunctionWrapperPatcher):
    name = "litellm.decisions"
    target_path = "decisions"
    wrapper = _decisions_wrapper


class LiteLLMAdecisionsPatcher(FunctionWrapperPatcher):
    name = "litellm.adecisions"
    target_path = "adecisions"
    wrapper = _adecisions_wrapper_async


class LiteLLMSystemOnePatcher(FunctionWrapperPatcher):
    name = "litellm.systemone"
    target_path = "systemone"
    wrapper = _decisions_wrapper


class LiteLLMASystemOnePatcher(FunctionWrapperPatcher):
    name = "litellm.asystemone"
    target_path = "asystemone"
    wrapper = _adecisions_wrapper_async


# litellm.Router does not read ``decisions``/``systemone`` from the top-level
# ``litellm`` module: it reads them from their submodules (``litellm.decisions``,
# ``litellm.systemone``), when the Router is built in older releases and at call
# time in newer ones. The patchers above leave those submodule attributes
# untouched, so these wrap them too. Each attribute is wrapped once, so a call
# still produces a single span.


class _LiteLLMSubmodulePatcher(FunctionWrapperPatcher):
    """Wraps an attribute of the ``litellm`` submodule named by ``target_module``.

    The submodule stays the root when ``setup(target=litellm)`` or
    ``wrap_litellm(litellm)`` passes the top-level module: resolving from that
    target would wrap the top-level names a second time and emit two spans per
    call. Any other target has no such submodule, so the patcher does not apply.
    """

    @classmethod
    def resolve_root(cls, module: Any | None, version: str | None, *, target: Any | None = None) -> Any | None:
        if target is not None and getattr(target, "__name__", None) != "litellm":
            return None
        return super().resolve_root(module, version)


class LiteLLMDecisionsModuleDecisionsPatcher(_LiteLLMSubmodulePatcher):
    name = "litellm.decisions.decisions"
    target_module = "litellm.decisions"
    target_path = "decisions"
    wrapper = _decisions_wrapper


class LiteLLMDecisionsModuleAdecisionsPatcher(_LiteLLMSubmodulePatcher):
    name = "litellm.decisions.adecisions"
    target_module = "litellm.decisions"
    target_path = "adecisions"
    wrapper = _adecisions_wrapper_async


class LiteLLMSystemOneModuleSystemOnePatcher(_LiteLLMSubmodulePatcher):
    name = "litellm.systemone.systemone"
    target_module = "litellm.systemone"
    target_path = "systemone"
    wrapper = _decisions_wrapper


class LiteLLMSystemOneModuleASystemOnePatcher(_LiteLLMSubmodulePatcher):
    name = "litellm.systemone.asystemone"
    target_module = "litellm.systemone"
    target_path = "asystemone"
    wrapper = _adecisions_wrapper_async


class LiteLLMImageGenerationPatcher(FunctionWrapperPatcher):
    name = "litellm.image_generation"
    target_path = "image_generation"
    wrapper = _image_generation_wrapper


class LiteLLMAimageGenerationPatcher(FunctionWrapperPatcher):
    name = "litellm.aimage_generation"
    target_path = "aimage_generation"
    wrapper = _aimage_generation_wrapper_async


class LiteLLMEmbeddingPatcher(FunctionWrapperPatcher):
    name = "litellm.embedding"
    target_path = "embedding"
    wrapper = _embedding_wrapper


class LiteLLMAembeddingPatcher(FunctionWrapperPatcher):
    name = "litellm.aembedding"
    target_path = "aembedding"
    wrapper = _aembedding_wrapper_async


class LiteLLMModerationPatcher(FunctionWrapperPatcher):
    name = "litellm.moderation"
    target_path = "moderation"
    wrapper = _moderation_wrapper


class LiteLLMAModerationPatcher(FunctionWrapperPatcher):
    name = "litellm.amoderation"
    target_path = "amoderation"
    wrapper = _amoderation_wrapper_async


class LiteLLMSpeechPatcher(FunctionWrapperPatcher):
    name = "litellm.speech"
    target_path = "speech"
    wrapper = _speech_wrapper


class LiteLLMAspeechPatcher(FunctionWrapperPatcher):
    name = "litellm.aspeech"
    target_path = "aspeech"
    wrapper = _aspeech_wrapper_async


class LiteLLMTranscriptionPatcher(FunctionWrapperPatcher):
    name = "litellm.transcription"
    target_path = "transcription"
    wrapper = _transcription_wrapper


class LiteLLMATranscriptionPatcher(FunctionWrapperPatcher):
    name = "litellm.atranscription"
    target_path = "atranscription"
    wrapper = _atranscription_wrapper_async


class LiteLLMLegacyOpenAITranscriptionPatcher(_LiteLLMSubmodulePatcher):
    name = "litellm.openai.transcription_usage"
    target_module = "litellm.llms.openai.transcriptions.handler"
    target_path = "convert_to_model_response_object"
    version_spec = "==1.74.0"
    wrapper = _audio_transcription_conversion_wrapper


class LiteLLMRerankPatcher(FunctionWrapperPatcher):
    name = "litellm.rerank"
    target_path = "rerank"
    wrapper = _rerank_wrapper


class LiteLLMArerankPatcher(FunctionWrapperPatcher):
    name = "litellm.arerank"
    target_path = "arerank"
    wrapper = _arerank_wrapper_async


# ---------------------------------------------------------------------------
# All patchers, in declaration order
# ---------------------------------------------------------------------------

_LITELLM_MODULE_PATCHERS = (
    LiteLLMCompletionPatcher,
    LiteLLMAcompletionPatcher,
    LiteLLMTextCompletionPatcher,
    LiteLLMATextCompletionPatcher,
    LiteLLMResponsesPatcher,
    LiteLLMAresponsesPatcher,
    LiteLLMGenerateContentPatcher,
    LiteLLMAgenerateContentPatcher,
    LiteLLMDecisionsPatcher,
    LiteLLMAdecisionsPatcher,
    LiteLLMSystemOnePatcher,
    LiteLLMASystemOnePatcher,
    LiteLLMImageGenerationPatcher,
    LiteLLMAimageGenerationPatcher,
    LiteLLMEmbeddingPatcher,
    LiteLLMAembeddingPatcher,
    LiteLLMModerationPatcher,
    LiteLLMAModerationPatcher,
    LiteLLMSpeechPatcher,
    LiteLLMAspeechPatcher,
    LiteLLMTranscriptionPatcher,
    LiteLLMATranscriptionPatcher,
    LiteLLMRerankPatcher,
    LiteLLMArerankPatcher,
)

# Patchers whose target lives in a ``litellm`` submodule (see above).
_LITELLM_SUBMODULE_PATCHERS = (
    LiteLLMDecisionsModuleDecisionsPatcher,
    LiteLLMDecisionsModuleAdecisionsPatcher,
    LiteLLMSystemOneModuleSystemOnePatcher,
    LiteLLMSystemOneModuleASystemOnePatcher,
    LiteLLMLegacyOpenAITranscriptionPatcher,
)

_ALL_LITELLM_PATCHERS = _LITELLM_MODULE_PATCHERS + _LITELLM_SUBMODULE_PATCHERS


# ---------------------------------------------------------------------------
# Manual wrapping helper
# ---------------------------------------------------------------------------


def wrap_litellm(litellm: Any) -> Any:
    """Wrap a LiteLLM module-like object in-place with Braintrust tracing.

    Idempotent; safe to call twice on the same object.
    """
    for patcher in _LITELLM_MODULE_PATCHERS:
        patcher.wrap_target(litellm)
    version = detect_module_version(litellm, ("litellm",))
    for patcher in _LITELLM_SUBMODULE_PATCHERS:
        if patcher.applies(None, version, target=litellm) and not patcher.is_patched(None, version, target=litellm):
            patcher.patch(None, version, target=litellm)
    return litellm
