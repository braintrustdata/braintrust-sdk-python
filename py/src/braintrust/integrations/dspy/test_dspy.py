"""
Tests for DSPy integration with Braintrust.
"""

import asyncio
import base64
import inspect
import os
from types import SimpleNamespace

import dspy
import pytest
from braintrust import Attachment, logger
from braintrust.bt_json import bt_dumps
from braintrust.integrations.dspy import BraintrustDSpyCallback
from braintrust.integrations.dspy.tracing import _process_images
from braintrust.integrations.litellm import patch_litellm
from braintrust.integrations.test_utils import run_in_subprocess, verify_autoinstrument_script
from braintrust.test_helpers import init_test_logger
from pydantic import BaseModel, Field, RootModel, field_serializer, model_serializer


PROJECT_NAME = "test-dspy-app"
MODEL = "openai/gpt-6-luna"
# DSPy >= 3.4 defaults to engine="auto", which routes OpenAI calls through the
# vendored lm15 raw-socket transport that VCR cannot intercept. Pin LiteLLM so
# the request is recorded.
LM_KWARGS = {"engine": "litellm"} if "engine" in inspect.signature(dspy.LM.__init__).parameters else {}
if LM_KWARGS:
    LM_KWARGS["model_type"] = "chat"
LM_KWARGS.update({"reasoning_effort": "none"})

try:
    from dspy import lm15
    from dspy.adapters.base import Prompt, prompt_to_openai_messages

    HAS_LM15 = True
except ImportError:
    HAS_LM15 = False


def test_dspy_image_conversion_preserves_other_model_serializers():
    class Page(BaseModel):
        image: dspy.Image
        redacted_image: dspy.Image
        number: int
        secret: str = Field(exclude=True)

        @field_serializer("number")
        def serialize_number(self, number):
            return f"page-{number}"

        @field_serializer("redacted_image")
        def redact_image(self, image):
            return "[redacted]"

    image = dspy.Image(url="data:image/png;base64,aW1hZ2U=")
    page = Page(image=image, redacted_image=image, number=2, secret="private")
    converted = _process_images(page)
    logged_image = converted["image"].get("image_url", converted["image"])
    assert isinstance(logged_image["url"], Attachment)
    assert converted["number"] == "page-2"
    assert converted["redacted_image"] == "[redacted]"
    assert "secret" not in converted
    assert page.image is image


@pytest.mark.parametrize("url", ["https://example.com/page.png", "data:image/png;base64,not base64!"])
def test_dspy_image_conversion_preserves_unmaterialized_images(url):
    image = dspy.Image(url=url)
    if HAS_LM15:
        # Invalid base64 cannot use DSPy's prompt serializer in 3.5.
        expected_image = (
            {"type": "image_url", "image_url": {"url": url}}
            if url.startswith("https:")
            else {"image_url": {"url": url}}
        )
        expected_root = [expected_image] if url.startswith("https:") else [{"url": url}]
    else:
        expected_image = image.model_dump(exclude_none=True)
        expected_root = [expected_image]
    assert _process_images({"image": image, "url": url}) == {
        "image": expected_image,
        "url": url,
    }
    model = RootModel[list[dspy.Image]]([image])
    assert _process_images(model) == expected_root


@pytest.mark.vcr(
    cassette_name="test_dspy_images_materialize_attachments",
    match_on=["method", "scheme", "host", "port", "path", "query", "body"],
)
@pytest.mark.parametrize("model_kind", ["model", "root", "list", "scalar", "dict", "redacted"])
def test_dspy_images_materialize_attachments(memory_logger, model_kind):
    """Images stay out of inline logs throughout a real DSPy/LiteLLM call."""
    image_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="
    image_url = f"data:image/png;base64,{image_base64}"

    class Page(BaseModel):
        number: int
        image: dspy.Image

    class SerializedPage(BaseModel):
        page: Page
        secret: str = Field(default="private", exclude=True)
        private_notes: str = "serializer-hidden-value"

        @model_serializer(mode="plain")
        def serialize(self):
            if model_kind == "list":
                return [self.page]
            if model_kind == "dict":
                return {"visible": self.page}
            if model_kind == "redacted":
                return "[redacted]"
            return self.page.image.url

    # DSPy 2.6 supports direct image fields, but does not expand images nested
    # in Pydantic fields into message content parts.
    nested_images = os.environ.get("BRAINTRUST_TEST_PACKAGE_VERSION") != "2.6.0"
    describe = dspy.Signature(
        {
            "image": (dspy.Image, dspy.InputField()),
            "page": (Page if nested_images else dspy.Image, dspy.InputField()),
            "answer": (str, dspy.OutputField()),
        },
        instructions="Describe the colors in these two page images.",
    )

    class DescribePages(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predict = dspy.Predict(describe)

        def forward(self, image, page, details):
            # The outer module accepts several model shapes, while every case
            # sends the same request to the provider and reuses its recording.
            if isinstance(page, RootModel):
                predictor_page = page.root[0]
            elif isinstance(page, SerializedPage):
                predictor_page = page.page
            else:
                predictor_page = page
            result = self.predict(image=image, page=predictor_page if nested_images else predictor_page.image)
            return dspy.Prediction(answer=result.answer, image=image, page=page, details=details)

    patch_litellm()
    lm = dspy.LM(MODEL, cache=False, **LM_KWARGS)
    # Older DSPy forwards its default max_tokens without translating the name.
    lm.kwargs["max_completion_tokens"] = lm.kwargs.pop("max_tokens", 1000)
    image = dspy.Image(url=image_url)
    page = Page(number=2, image=dspy.Image(url=image_url))
    if model_kind == "root":
        page = RootModel[list[Page]]([page])
    elif model_kind in ("list", "scalar", "dict", "redacted"):
        page = SerializedPage(page=page)
    details = [
        {"type": "image", "url": url, "caption": "Required context", "id": "image-123"}
        for url in ("https://example.com/photo.png", image_url)
    ]
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter(), callbacks=[BraintrustDSpyCallback()]):
        result = DescribePages()(image=image, page=page, details=details)

    assert result.answer
    assert result.image is image
    assert result.page is page
    assert result.details is details
    assert image.url == image_url
    spans = {span["span_attributes"]["name"]: span for span in memory_logger.pop()}

    for name in ("dspy.module.DescribePages", "dspy.module.Predict"):
        span = spans[name]
        assert span["span_attributes"]["type"] == "task"
        assert span["metadata"]["module_class"].endswith(name.removeprefix("dspy.module."))

    lm_span = spans["dspy.lm"]
    assert lm_span["context"]["span_origin"]["instrumentation"]["name"] == "dspy-auto"
    assert lm_span["span_attributes"].get("type") != "llm"
    assert lm_span["metadata"]["model"] == MODEL
    assert lm_span["metadata"]["provider"] == "openai"
    assert lm_span["output"]
    metrics = lm_span["metrics"]
    assert metrics["prompt_tokens"] > 0
    assert metrics["completion_tokens"] > 0
    assert metrics["tokens"] == metrics["prompt_tokens"] + metrics["completion_tokens"]

    for name in ("dspy.adapter.format", "dspy.adapter.parse"):
        span = spans[name]
        assert span["span_attributes"]["type"] == "task"
        assert span["metadata"]["adapter_class"].endswith("ChatAdapter")
        assert "signature" in span["input"]
    assert "demos" in spans["dspy.adapter.format"]["input"]
    assert "completion" in spans["dspy.adapter.parse"]["input"]
    assert isinstance(spans["dspy.adapter.parse"]["output"], dict)
    span_ids = {span["span_id"] for span in spans.values()}
    for name in ("dspy.lm", "dspy.adapter.format", "dspy.adapter.parse"):
        assert spans[name]["span_parents"][0] in span_ids

    def assert_image(value):
        attachment = value.get("image_url", value)["url"]
        assert isinstance(attachment, Attachment)
        assert attachment.data == base64.b64decode(image_base64)
        assert attachment.reference["content_type"] == "image/png"

    def assert_details(value):
        assert len(value) == 2
        assert value[0] == details[0]
        assert {**value[1], "url": image_url} == details[1]
        assert_image(value[1])

    def assert_page(value):
        if model_kind in ("root", "list"):
            assert len(value) == 1
            value = value[0]
        elif model_kind == "dict":
            assert set(value) == {"visible"}
            value = value["visible"]
        elif model_kind == "scalar":
            assert isinstance(value, Attachment)
            assert value.data == base64.b64decode(image_base64)
            return
        elif model_kind == "redacted":
            assert value == "[redacted]"
            return
        assert value["number"] == 2
        assert_image(value["image"])

    for name in ("dspy.module.DescribePages", "dspy.module.Predict"):
        inputs = spans[name]["input"]
        inputs = inputs.get("kwargs", inputs)
        assert_image(inputs["image"])
        if name == "dspy.module.DescribePages":
            assert_page(inputs["page"])
            assert_details(inputs["details"])
        elif nested_images:
            assert_image(inputs["page"]["image"])
            assert inputs["page"]["number"] == 2
        else:
            assert_image(inputs["page"])
    assert_image(spans["dspy.module.DescribePages"]["output"]["image"])
    assert_page(spans["dspy.module.DescribePages"]["output"]["page"])
    assert_details(spans["dspy.module.DescribePages"]["output"]["details"])
    assert_image(spans["dspy.adapter.format"]["input"]["inputs"]["image"])
    logged_page = spans["dspy.adapter.format"]["input"]["inputs"]["page"]
    assert_image(logged_page["image"] if nested_images else logged_page)
    for messages in (
        spans["dspy.adapter.format"]["output"],
        spans["dspy.lm"]["input"]["messages"],
        spans["Completion"]["input"],
    ):
        image_parts = [
            part
            for message in messages
            if isinstance(message["content"], list)
            for part in message["content"]
            if part["type"] == "image_url"
        ]
        assert len(image_parts) == 2
        for part in image_parts:
            assert_image(part)
    serialized = bt_dumps(spans)
    assert image_base64 not in serialized
    assert "CUSTOM-TYPE" not in serialized
    assert "serializer-hidden-value" not in serialized


# One cassette per case: the cases send different bodies, and a shared
# body-matched cassette cannot be filled in `once` record mode.
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "query", "body"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("prompt_kind", ["string", "request"])
@pytest.mark.parametrize("model_type", ["chat", "responses"])
def test_dspy_lm_usage(memory_logger, prompt_kind, asynchronous, model_type):
    """Read real usage for both LM call contracts, including async callbacks."""
    if prompt_kind == "request" and not HAS_LM15:
        pytest.skip("Typed requests require DSPy lm15")
    if model_type == "responses" and not HAS_LM15:
        pytest.skip("Responses routing requires DSPy lm15")
    if asynchronous and not hasattr(dspy.LM, "acall"):
        pytest.skip("This DSPy version has no async LM API")
    lm = dspy.LM(MODEL, cache=False, **{**LM_KWARGS, "model_type": model_type})
    lm.kwargs["max_completion_tokens"] = lm.kwargs.pop("max_tokens", 1000)
    prompt = "Say hello."
    options = {"temperature": 0.5}
    if prompt_kind == "request":
        # A typed request owns its generation config; LM defaults do not apply.
        lm.kwargs.update(temperature=1.0, top_p=0.2)
        prompt = lm15.Request(
            model=MODEL,
            messages=(lm15.Message.user("Call get_weather for Toronto."),),
            system="Be concise.",
            tools=(
                lm15.FunctionTool(
                    name="get_weather",
                    description="Get the weather for a city.",
                    parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                ),
            ),
            config=lm15.Config(temperature=0.5, max_tokens=100, reasoning=lm15.Reasoning(effort="off")),
        )
        options = {}
    with dspy.context(callbacks=[BraintrustDSpyCallback()]):
        result = asyncio.run(lm.acall(prompt, **options)) if asynchronous else lm(prompt, **options)
    assert result
    span = next(span for span in memory_logger.pop() if span["span_attributes"]["name"] == "dspy.lm")
    assert span["metadata"]["temperature"] == 0.5
    assert span["metadata"]["model"] == MODEL
    assert span["metadata"]["provider"] == "openai"
    metrics = span["metrics"]
    assert metrics["prompt_tokens"] > 0
    assert metrics["completion_tokens"] > 0
    assert metrics["tokens"] == metrics["prompt_tokens"] + metrics["completion_tokens"]
    for name in ("prompt_cached_tokens", "prompt_cache_creation_tokens", "completion_reasoning_tokens"):
        assert name in metrics
    if prompt_kind == "request":
        assert span["input"]["messages"] == prompt_to_openai_messages(
            Prompt(messages=prompt.messages, system=prompt.system)
        )
        assert "prompt" not in span["input"]
        assert "tools" not in span["input"]
        assert span["metadata"]["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather for a city.",
                    "parameters": prompt.tools[0].parameters,
                },
            }
        ]
        assert span["metadata"]["max_tokens"] == 100
        assert "top_p" not in span["metadata"]
        assert result.tool_calls
        assert span["output"] == [
            {
                "index": 0,
                "message": prompt_to_openai_messages(Prompt(messages=(result.message,)))[0],
                "finish_reason": result.finish_reason,
            }
        ]
        for source, target in (
            ("cache_read_tokens", "prompt_cached_tokens"),
            ("cache_write_tokens", "prompt_cache_creation_tokens"),
            ("reasoning_tokens", "completion_reasoning_tokens"),
        ):
            value = getattr(result.usage, source)
            if value is not None:
                assert metrics[target] == value


@pytest.fixture
def memory_logger():
    init_test_logger(PROJECT_NAME)
    with logger._internal_with_memory_background_logger() as bgl:
        yield bgl


def test_dspy_callback_ignores_usage_from_previous_lm_call(memory_logger):
    """A failed call must not inherit usage from an older history entry."""
    instance = SimpleNamespace(
        model=MODEL,
        history=[
            {
                "prompt": "previous request",
                "outputs": ["previous response"],
                "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24},
            }
        ],
    )
    callback = BraintrustDSpyCallback()
    callback.on_lm_start("failed-call", instance, {"prompt": "new request"})
    callback.on_lm_end("failed-call", None, RuntimeError("provider failed"))

    span = next(span for span in memory_logger.pop() if span["span_attributes"]["name"] == "dspy.lm")
    assert not {"prompt_tokens", "completion_tokens", "tokens"} & span.get("metrics", {}).keys()


def test_dspy_callback_correlates_concurrent_lm_usage(memory_logger):
    """Concurrent calls on one LM must read their own new history entries."""
    instance = SimpleNamespace(model=MODEL, history=[])
    callback = BraintrustDSpyCallback()
    callback.on_lm_start("call-a", instance, {"prompt": "same request"})
    callback.on_lm_start("call-b", instance, {"prompt": "same request"})

    outputs_a = ["same response"]
    outputs_b = ["same response"]
    entry_a = {
        "prompt": "same request",
        "outputs": outputs_a,
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }
    entry_b = {
        "prompt": "same request",
        "outputs": outputs_b,
        "usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35},
    }
    # Both provider calls can append history before either end callback runs.
    instance.history.extend([entry_a, entry_b])
    callback.on_lm_end("call-a", outputs_a)
    callback.on_lm_end("call-b", outputs_b)

    spans = [span for span in memory_logger.pop() if span["span_attributes"]["name"] == "dspy.lm"]
    assert [span["metrics"]["tokens"] for span in spans] == [12, 35]


def test_dspy_callback_logs_usage_token_details(memory_logger):
    """LiteLLM history usage keeps its token details as objects, not dicts."""
    instance = SimpleNamespace(model=MODEL, history=[])
    callback = BraintrustDSpyCallback()
    callback.on_lm_start("call", instance, {"prompt": "request"})

    outputs = ["response"]
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "prompt_tokens_details": SimpleNamespace(cached_tokens=64, cache_write_tokens=32, audio_tokens=None),
        "completion_tokens_details": {"reasoning_tokens": 8},
    }
    instance.history.append({"prompt": "request", "outputs": outputs, "usage": usage})
    callback.on_lm_end("call", outputs)

    metrics = next(span for span in memory_logger.pop() if span["span_attributes"]["name"] == "dspy.lm")["metrics"]
    assert metrics["prompt_cached_tokens"] == 64
    assert metrics["prompt_cache_creation_tokens"] == 32
    assert metrics["completion_reasoning_tokens"] == 8
    assert metrics["tokens"] == 120
    assert "prompt_audio_tokens" not in metrics


def test_dspy_adapter_callbacks(memory_logger):
    """Adapter format/parse callbacks should log spans without an LM call."""
    assert not memory_logger.pop()

    dspy.configure(callbacks=[BraintrustDSpyCallback()])

    signature = dspy.make_signature("question -> answer")
    adapter = dspy.ChatAdapter()
    formatted = adapter.format(
        signature,
        demos=[{"question": "1+1", "answer": "2"}],
        inputs={"question": "2+2"},
    )
    parsed = adapter.parse(signature, "[[ ## answer ## ]]\n4")

    assert formatted
    assert parsed == {"answer": "4"}

    spans = memory_logger.pop()
    assert len(spans) == 2

    spans_by_name = {span["span_attributes"]["name"]: span for span in spans}
    format_span = spans_by_name["dspy.adapter.format"]
    parse_span = spans_by_name["dspy.adapter.parse"]

    assert format_span["metadata"]["adapter_class"].endswith("ChatAdapter")
    assert format_span["input"]["inputs"] == {"question": "2+2"}
    assert format_span["output"] == (prompt_to_openai_messages(formatted) if HAS_LM15 else formatted)

    assert parse_span["metadata"]["adapter_class"].endswith("ChatAdapter")
    assert parse_span["input"]["completion"] == "[[ ## answer ## ]]\n4"
    assert parse_span["output"] == parsed


class TestPatchDSPy:
    """Tests for patch_dspy()."""

    def test_patch_dspy_adds_exactly_one_callback(self):
        """After patch_dspy(), dspy.configure() should add exactly one BraintrustDSpyCallback."""
        result = run_in_subprocess("""
            from braintrust.integrations.dspy import patch_dspy, BraintrustDSpyCallback
            assert patch_dspy(), "patch_dspy() should return True"
            assert patch_dspy(), "second patch_dspy() should be a no-op that still returns True"

            import dspy
            from dspy.dsp.utils.settings import settings
            from dspy.utils.callback import BaseCallback

            def bt_callbacks():
                return [cb for cb in settings.callbacks if isinstance(cb, BraintrustDSpyCallback)]

            # Configure without explicitly adding callback (no double-wrap)
            dspy.configure(lm=None)
            assert len(bt_callbacks()) == 1, f"Expected one BraintrustDSpyCallback in {settings.callbacks}"

            # User-provided callbacks are preserved
            class MyCallback(BaseCallback):
                pass

            my_callback = MyCallback()
            dspy.configure(lm=None, callbacks=[my_callback])
            assert any(cb is my_callback for cb in settings.callbacks), "User callback should be preserved"
            assert len(bt_callbacks()) == 1, f"Expected one BraintrustDSpyCallback in {settings.callbacks}"

            # An explicit BraintrustDSpyCallback is not duplicated
            bt_callback = BraintrustDSpyCallback()
            dspy.configure(lm=None, callbacks=[bt_callback])
            assert bt_callbacks() == [bt_callback], f"Expected only the user's callback in {settings.callbacks}"
            print("SUCCESS")
        """)
        assert result.returncode == 0, f"Failed: {result.stderr}"
        assert "SUCCESS" in result.stdout

    def test_legacy_wrapper_import_still_works(self):
        """The old braintrust.wrappers.dspy import path should still work."""
        from braintrust.wrappers.dspy import BraintrustDSpyCallback as LegacyBraintrustDSpyCallback
        from braintrust.wrappers.dspy import patch_dspy

        assert LegacyBraintrustDSpyCallback is BraintrustDSpyCallback
        assert callable(patch_dspy)


class TestAutoInstrumentDSPy:
    """Tests for auto_instrument() with DSPy."""

    def test_auto_instrument_dspy(self):
        """Test auto_instrument patches DSPy, creates spans, and uninstrument works."""
        verify_autoinstrument_script("test_auto_dspy.py")
