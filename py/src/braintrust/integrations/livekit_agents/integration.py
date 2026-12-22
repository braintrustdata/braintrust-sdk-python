from braintrust.integrations.base import BaseIntegration

from .patchers import AgentSessionPatcher, EOUWaitPatcher, GPTLiveToolContextPatcher, GPTLiveTranscriptPatcher


class LiveKitAgentsIntegration(BaseIntegration):
    name = "livekit_agents"
    import_names = ("livekit.agents",)
    distribution_names = ("livekit-agents",)
    min_version = "1.8.9"
    patchers = (AgentSessionPatcher, EOUWaitPatcher, GPTLiveTranscriptPatcher, GPTLiveToolContextPatcher)
