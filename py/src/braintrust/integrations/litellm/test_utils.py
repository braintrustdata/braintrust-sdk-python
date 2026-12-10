import litellm


def register_replay_models() -> None:
    """Add the OpenAI models used by the recordings that older catalogs lack."""
    models = {
        # LiteLLM 1.74.0 uses this capability to choose how to read Responses streams.
        "gpt-6-luna": {"mode": "chat", "supports_native_streaming": True},
        "gpt-image-2.6-flare": {"mode": "image_generation"},
        "gpt-transcribe": {"mode": "audio_transcription"},
    }
    litellm.register_model(
        {
            name: {"litellm_provider": "openai", **details}
            for name, details in models.items()
            if name not in litellm.model_cost
        }
    )
