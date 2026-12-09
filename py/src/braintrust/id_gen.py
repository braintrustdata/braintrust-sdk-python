import secrets
import time
import uuid
from abc import ABC, abstractmethod

from .env import BraintrustEnv


def get_id_generator():
    """Factory function that creates a new ID generator instance each time.

    This eliminates global state and makes tests parallelizable.
    Each caller gets their own generator instance.

    Defaults to OpenTelemetry-compatible hex IDs. Set BRAINTRUST_LEGACY_IDS
    to opt back into legacy UUID-based IDs.
    """
    return UUIDGenerator() if BraintrustEnv.LEGACY_IDS else OTELIDGenerator()


class IDGenerator(ABC):
    """Abstract base class for ID generators."""

    @abstractmethod
    def get_span_id(self):
        pass

    @abstractmethod
    def get_trace_id(self):
        pass

    @abstractmethod
    def share_root_span_id(self):
        """Return True if the generator should use span_id as root_span_id for backwards compatibility."""
        pass


class UUIDGenerator(IDGenerator):
    """ID generator that uses UUID4 for both span and trace IDs."""

    def get_span_id(self):
        return str(uuid.uuid4())

    def get_trace_id(self):
        return str(uuid.uuid4())

    def share_root_span_id(self):
        return True


def time_ordered_trace_id():
    """Return a 32-hex-char trace ID that sorts by creation time.

    The high 64 bits follow the UUIDv7 layout: a 48-bit Unix millisecond timestamp,
    the version nibble 7, the marker bits 10 and 10 random bits, so the hex form
    matches ^[0-9a-f]{12}7[89ab]. The low 64 bits are fully random and
    deliberately omit the UUID variant bits, because OpenTelemetry's
    TraceIdRatioBased sampler and W3C Trace Context read them as uniformly random.
    """
    unix_ms = time.time_ns() // 1_000_000
    value = (unix_ms & 0xFFFFFFFFFFFF) << 80 | 0x7 << 76 | 0b10 << 74 | secrets.randbits(74)
    return f"{value:032x}"


class OTELIDGenerator(IDGenerator):
    """ID generator that generates OpenTelemetry-compatible IDs. We use this to have ids that can
    seamlessly flow between Braintrust and OpenTelemetry.
    """

    def get_span_id(self):
        # Generate 8 random bytes and convert to hex
        return secrets.token_hex(8)

    def get_trace_id(self):
        return time_ordered_trace_id()

    def share_root_span_id(self):
        return False
