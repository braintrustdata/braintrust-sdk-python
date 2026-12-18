# pyright: reportTypedDictNotRequiredAccess=none
import asyncio
import base64
import contextlib
import importlib.metadata
import time
import uuid
from pathlib import Path
from typing import cast

import pytest
from braintrust import logger
from braintrust.integrations.langchain import BraintrustCallbackHandler, setup_langchain
from braintrust.integrations.test_utils import assert_service_tiers
from braintrust.logger import NOOP_SPAN, current_span, flush
from braintrust.test_helpers import init_test_logger
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig, RunnableLambda, RunnableSerializable
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from packaging.version import Version
from pydantic import BaseModel, Field

from .helpers import ANY, assert_matches_object, expected_prompt_chain_spans, find_spans_by_attributes


PROJECT_NAME = "langchain-py"

LANGCHAIN_OPENAI_VERSION = Version(importlib.metadata.version("langchain-openai"))


def _served(tier: str) -> str | None:
    # langchain-openai < 0.3.16 never surfaces the served tier, so it must be omitted.
    return tier if LANGCHAIN_OPENAI_VERSION >= Version("0.3.16") else None


@pytest.fixture
def logger_memory_logger():
    test_logger = init_test_logger(PROJECT_NAME)
    with logger._internal_with_memory_background_logger() as bgl:
        yield (test_logger, bgl)


@pytest.fixture(autouse=True)
def clear_handler():
    from braintrust.integrations.langchain.context import clear_global_handler

    clear_global_handler()
    yield
    clear_global_handler()


@pytest.mark.vcr
def test_llm_calls(logger_memory_logger):
    test_logger, memory_logger = logger_memory_logger
    assert not memory_logger.pop()

    handler = BraintrustCallbackHandler(logger=test_logger)
    prompt = ChatPromptTemplate.from_template("What is 1 + {number}?")
    model = ChatOpenAI(
        model="gpt-6-luna",
        reasoning_effort="none",
        temperature=1,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0,
        n=1,
    )
    chain: RunnableSerializable[dict[str, str], BaseMessage] = prompt.pipe(
        model.bind(extra_headers={"X-Application-State": "internal"})
    )
    chain.invoke(
        {"number": "2"},
        config={
            "callbacks": [cast(BaseCallbackHandler, handler)],
            "tags": ["test"],
            "metadata": {"application_state": "internal"},
        },
    )

    spans = memory_logger.pop()
    assert len(spans) == 3
    for span in spans:
        assert span["context"]["span_origin"]["instrumentation"]["name"] == "langchain-auto"

    # ``root_span_id`` is the root span's own span_id (the parent reference for
    # its children); ``trace_root_id`` is the trace shared by every span.
    root_span_id = spans[0]["span_id"]
    trace_root_id = spans[0]["root_span_id"]

    assert_matches_object(
        spans,
        expected_prompt_chain_spans(
            root_span_id,
            trace_root_id,
            tags=["test"],
        ),
    )

    # No tier requested; OpenAI reports the tier that served the call.
    llm_span = next(span for span in spans if span["span_attributes"]["type"] == "llm")
    assert_service_tiers(llm_span["metadata"], served=_served("default"))
    assert llm_span["metadata"]["invocation_params"]["temperature"] == 1
    assert "extra_headers" not in llm_span["metadata"]["invocation_params"]
    assert all("application_state" not in span["metadata"].get("metadata", {}) for span in spans)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_consecutive_async_invocations_are_separate_traces(logger_memory_logger):
    test_logger, memory_logger = logger_memory_logger
    assert not memory_logger.pop()

    handler = BraintrustCallbackHandler(logger=test_logger)
    prompt = ChatPromptTemplate.from_template("What is 1 + {number}?")
    model = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")
    chain: RunnableSerializable[dict[str, str], BaseMessage] = prompt.pipe(model)

    for i in range(2):
        result = await chain.ainvoke(
            {"number": str(i)},
            config={"callbacks": [cast(BaseCallbackHandler, handler)], "run_name": f"run{i}"},
        )
        assert result.content
        assert current_span() == NOOP_SPAN

    with test_logger.start_span(name="parent") as parent_span:
        result = await chain.ainvoke(
            {"number": "2"},
            config={"callbacks": [cast(BaseCallbackHandler, handler)], "run_name": "run2"},
        )
        assert result.content
        assert current_span() == parent_span

    spans = memory_logger.pop()
    assert len(spans) == 10

    langchain_spans = [span for span in spans if span["span_attributes"]["name"] != "parent"]
    assert all(
        span["context"]["span_origin"]["instrumentation"]["name"] == "langchain-auto" for span in langchain_spans
    )

    roots = [span for span in spans if span.get("span_parents") is None]
    assert [span["span_attributes"]["name"] for span in roots] == ["run0", "run1", "parent"]
    assert len({span["root_span_id"] for span in roots}) == 3

    nested_run = next(span for span in spans if span["span_attributes"]["name"] == "run2")
    assert nested_run["span_parents"] == [parent_span.span_id]


@pytest.mark.vcr(cassette_name="test_tool_usage")
@pytest.mark.parametrize("tool_logging", [None, "names", "none"])
def test_tool_usage(request, tool_logging):
    options = {} if tool_logging is None else {"tool_logging": tool_logging}
    assert setup_langchain(project_name=PROJECT_NAME, **options)
    _, memory_logger = request.getfixturevalue("logger_memory_logger")

    class CalculatorInput(BaseModel):
        operation: str = Field(
            description="The type of operation to execute.",
            json_schema_extra={"enum": ["add", "subtract", "multiply", "divide"]},
        )
        number1: float = Field(description="The first number to operate on.")
        number2: float = Field(description="The second number to operate on.")

    @tool
    def calculator(input: CalculatorInput) -> str:
        """Can perform mathematical operations."""
        if input.operation == "add":
            return str(input.number1 + input.number2)
        elif input.operation == "subtract":
            return str(input.number1 - input.number2)
        elif input.operation == "multiply":
            return str(input.number1 * input.number2)
        elif input.operation == "divide":
            return str(input.number1 / input.number2)
        else:
            raise ValueError("Invalid operation.")

    model = ChatOpenAI(
        model="gpt-6-luna",
        reasoning_effort="none",
        temperature=1,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0,
        n=1,
    )
    model_with_tools = model.bind_tools([calculator])
    result = model_with_tools.invoke("What is 3 * 12")
    assert result.content == "36"

    spans = memory_logger.pop()
    root_span_id = spans[0]["span_id"]
    trace_root_id = spans[0]["root_span_id"]

    tool_metadata = {}
    if tool_logging is None:
        tool_metadata["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": "calculator",
                    "description": "Can perform mathematical operations.",
                    "parameters": ANY,
                },
            }
        ]
    elif tool_logging == "names":
        assert spans[0]["metadata"]["tools"] == ["calculator"]
    else:
        assert "tools" not in spans[0]["metadata"]

    assert_matches_object(
        spans,
        [
            {
                "span_id": root_span_id,
                "root_span_id": trace_root_id,
                "span_attributes": {
                    "name": "ChatOpenAI",
                    "type": "llm",
                },
                "input": [
                    [
                        {
                            "content": ANY,  # User query
                            "additional_kwargs": {},
                            "response_metadata": {},
                            "type": "human",
                        }
                    ]
                ],
                "metadata": {
                    "tags": [],
                    "model": ("gpt-6-luna"),
                    "provider": "openai",
                    **tool_metadata,
                },
                "output": {
                    "generations": [
                        [
                            {
                                "generation_info": ANY,
                                "type": "ChatGeneration",
                                "message": {
                                    "content": ANY,  # May be empty for tool calls
                                    "type": "ai",
                                    "additional_kwargs": ANY,
                                    "response_metadata": ANY,
                                },
                            }
                        ]
                    ],
                    "llm_output": {
                        "model_name": ("gpt-6-luna"),
                    },
                    "type": "LLMResult",
                },
                "metrics": {
                    "start": ANY,
                    "total_tokens": ANY,
                    "prompt_tokens": ANY,
                    "completion_tokens": ANY,
                    "end": ANY,
                },
            }
        ],
    )


@pytest.mark.vcr
def test_langgraph_state_management(logger_memory_logger):
    test_logger, memory_logger = logger_memory_logger
    assert not memory_logger.pop()

    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        pytest.skip("langgraph not installed")

    handler = BraintrustCallbackHandler(logger=test_logger)
    model = ChatOpenAI(
        model="gpt-6-luna",
        reasoning_effort="none",
        temperature=1,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0,
        n=1,
    )

    def say_hello(state: dict[str, str]):
        response = model.invoke("Say hello")
        return cast(str | list[str] | dict[str, str], response.content)

    def say_bye(state: dict[str, str]):
        print("From the 'sayBye' node: Bye world!")
        return "Bye"

    workflow = (
        StateGraph(state_schema=dict[str, str])
        .add_node("sayHello", say_hello)
        .add_node("sayBye", say_bye)
        .add_edge(START, "sayHello")
        .add_edge("sayHello", "sayBye")
        .add_edge("sayBye", END)
    )

    graph = workflow.compile()
    graph.invoke({}, config={"callbacks": [handler]})

    spans = memory_logger.pop()

    # Find spans by name - langgraph doesn't guarantee ordering
    langgraph_spans = find_spans_by_attributes(spans, name="LangGraph")
    say_hello_spans = find_spans_by_attributes(spans, name="sayHello")
    say_bye_spans = find_spans_by_attributes(spans, name="sayBye")
    llm_spans = find_spans_by_attributes(spans, name="ChatOpenAI")

    # Verify we have the expected spans
    assert len(langgraph_spans) == 1
    assert len(say_hello_spans) == 1
    assert len(say_bye_spans) == 1
    assert len(llm_spans) == 1

    # Verify LangGraph root span
    assert_matches_object(
        langgraph_spans[0],
        {
            "span_attributes": {
                "name": "LangGraph",
                "type": "task",
            },
            "input": {},
            "metadata": {
                "tags": [],
            },
            "output": "Bye",
        },
    )

    # Verify sayHello span
    assert_matches_object(
        say_hello_spans[0],
        {
            "span_attributes": {
                "name": "sayHello",
            },
            "input": {},
            "metadata": {
                "tags": ["graph:step:1"],
            },
            "output": ANY,  # String greeting from LLM
        },
    )

    # Verify ChatOpenAI span
    assert_matches_object(
        llm_spans[0],
        {
            "span_attributes": {
                "name": "ChatOpenAI",
                "type": "llm",
            },
            "input": [
                [
                    {
                        "content": ANY,  # "Say hello" prompt
                        "additional_kwargs": {},
                        "response_metadata": {},
                        "type": "human",
                    }
                ]
            ],
            "metadata": {
                "model": ("gpt-6-luna"),
                "provider": "openai",
                "tags": [],
            },
            "output": {
                "generations": [
                    [
                        {
                            "text": ANY,  # Greeting text
                            "generation_info": ANY,
                            "type": "ChatGeneration",
                            "message": {
                                "content": ANY,
                                "additional_kwargs": ANY,
                                "response_metadata": ANY,
                                "type": "ai",
                            },
                        }
                    ]
                ],
                "llm_output": {
                    "model_name": ("gpt-6-luna"),
                },
                "type": "LLMResult",
            },
            "metrics": {
                "start": ANY,
                "total_tokens": ANY,
                "prompt_tokens": ANY,
                "completion_tokens": ANY,
                "end": ANY,
            },
        },
    )

    # Verify sayBye span
    assert_matches_object(
        say_bye_spans[0],
        {
            "span_attributes": {
                "name": "sayBye",
            },
            "input": ANY,  # String from previous step
            "metadata": {
                "tags": ["graph:step:2"],
            },
            "output": "Bye",
        },
    )


def test_chain_null_values(logger_memory_logger):
    test_logger, memory_logger = logger_memory_logger
    assert not memory_logger.pop()

    handler = BraintrustCallbackHandler(logger=test_logger)

    run_id = uuid.UUID("f81d4fae-7dec-11d0-a765-00a0c91e6bf6")

    handler.on_chain_start(
        {"id": ["TestChain"], "lc": 1, "type": "not_implemented"},
        {"input1": "value1", "input2": None, "input3": None},
        run_id=run_id,
        parent_run_id=None,
        tags=["test"],
    )

    handler.on_chain_end(
        {"output1": "value1", "output2": None, "output3": None},
        run_id=run_id,
        parent_run_id=None,
        tags=["test"],
    )

    flush()

    spans = memory_logger.pop()
    trace_root_id = spans[0]["root_span_id"]

    assert_matches_object(
        spans,
        [
            {
                "root_span_id": trace_root_id,
                "span_attributes": {
                    "name": "TestChain",
                    "type": "task",
                },
                "input": {
                    "input1": "value1",
                    "input2": None,
                    "input3": None,
                },
                "metadata": {
                    "tags": ["test"],
                },
                "output": {
                    "output1": "value1",
                    "output2": None,
                    "output3": None,
                },
            },
        ],
    )


def test_consecutive_eval_calls(logger_memory_logger):
    from braintrust import Eval

    test_logger, memory_logger = logger_memory_logger
    assert not memory_logger.pop()

    def task_fn(input, hooks):
        # Create handler that will log LangChain spans
        handler = BraintrustCallbackHandler(logger=test_logger)

        # Simulate LangChain chain execution by manually triggering callbacks
        run_id = uuid.uuid4()

        handler.on_chain_start(
            {"id": ["RunnableSequence"], "lc": 1, "type": "not_implemented"},
            {"number": str(input)},
            run_id=run_id,
            parent_run_id=None,
        )

        # Simulate output
        output = f"Result for {input}"

        handler.on_chain_end(
            {"content": output},
            run_id=run_id,
            parent_run_id=None,
        )

        return output

    # Create a parent span to hold the eval
    with test_logger.start_span(name="test-consecutive-eval", span_attributes={"type": "eval"}) as parent_span:
        # Run Eval with consecutive calls using parent parameter
        Eval(
            "test-consecutive-eval",
            data=[{"input": 1, "expected": "Result for 1"}, {"input": 2, "expected": "Result for 2"}],
            task=task_fn,
            scores=[],
            parent=parent_span.id,
        )

    flush()

    spans = memory_logger.pop()

    # Verify we have the expected number of spans:
    # 1 root eval span + 2 eval dataset record spans + 2 task spans = 5 total
    assert len(spans) == 5, f"Expected 5 spans, got {len(spans)}"

    # Find the root eval span
    root_eval_span = [s for s in spans if s.get("span_attributes", {}).get("name") == "test-consecutive-eval"][0]
    # ``root_eval_span_id`` is the eval root's own span_id (the parent reference
    # for its children); ``trace_root_id`` is the trace shared by every span.
    root_eval_span_id = root_eval_span["span_id"]
    trace_root_id = root_eval_span["root_span_id"]

    # Find the eval dataset record spans (direct children of root eval span)
    eval_record_spans = [
        s
        for s in spans
        if s.get("span_attributes", {}).get("name") == "eval" and root_eval_span_id in (s.get("span_parents") or [])
    ]
    assert len(eval_record_spans) == 2, f"Expected 2 eval record spans, got {len(eval_record_spans)}"

    # Sort by input
    eval_record_spans_sorted = sorted(eval_record_spans, key=lambda s: s.get("input", 0))
    eval_record_1 = eval_record_spans_sorted[0]
    eval_record_2 = eval_record_spans_sorted[1]

    # Find the task spans (children of eval record spans)
    task_spans = [s for s in spans if s.get("span_attributes", {}).get("name") == "task"]
    assert len(task_spans) == 2, f"Expected 2 task spans, got {len(task_spans)}"

    # Sort by input
    task_spans_sorted = sorted(task_spans, key=lambda s: s.get("input", 0))
    task_1_span = task_spans_sorted[0]
    task_2_span = task_spans_sorted[1]

    # Verify root eval span structure
    assert_matches_object(
        [root_eval_span],
        [
            {
                "span_id": root_eval_span_id,
                "root_span_id": trace_root_id,
                "span_attributes": {
                    "name": "test-consecutive-eval",
                    "type": "eval",
                },
            }
        ],
    )

    # Verify eval record 1 structure
    assert_matches_object(
        [eval_record_1],
        [
            {
                "root_span_id": trace_root_id,
                "span_parents": [root_eval_span_id],
                "span_attributes": {
                    "name": "eval",
                },
                "input": 1,
                "output": "Result for 1",
            }
        ],
    )

    # Verify eval record 2 structure
    assert_matches_object(
        [eval_record_2],
        [
            {
                "root_span_id": trace_root_id,
                "span_parents": [root_eval_span_id],
                "span_attributes": {
                    "name": "eval",
                },
                "input": 2,
                "output": "Result for 2",
            }
        ],
    )

    # Verify task 1 is child of eval record 1
    assert_matches_object(
        [task_1_span],
        [
            {
                "root_span_id": trace_root_id,
                "span_parents": [eval_record_1["span_id"]],
                "span_attributes": {
                    "name": "task",
                },
                "input": 1,
                "output": "Result for 1",
            }
        ],
    )

    # Verify task 2 is child of eval record 2
    assert_matches_object(
        [task_2_span],
        [
            {
                "root_span_id": trace_root_id,
                "span_parents": [eval_record_2["span_id"]],
                "span_attributes": {
                    "name": "task",
                },
                "input": 2,
                "output": "Result for 2",
            }
        ],
    )


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("is_async", "count_to", "max_completion_tokens"),
    [(False, 5, 50), (True, 3, 20)],
    ids=["sync", "async"],
)
async def test_streaming_ttft(logger_memory_logger, is_async, count_to, max_completion_tokens):
    test_logger, memory_logger = logger_memory_logger
    assert not memory_logger.pop()

    handler = BraintrustCallbackHandler(logger=test_logger)
    prompt = ChatPromptTemplate.from_template(
        f"Count from 1 to {count_to}. Separate the numbers with comma-space and end with a period."
    )
    model = ChatOpenAI(
        model="gpt-6-luna",
        reasoning_effort="none",
        max_completion_tokens=max_completion_tokens,
        streaming=True,
    )
    chain: RunnableSerializable[dict[str, str], BaseMessage] = prompt.pipe(model)
    config: RunnableConfig = {"callbacks": [cast(BaseCallbackHandler, handler)]}

    # Collect chunks to verify streaming works
    chunks: list[str] = []
    if is_async:
        async for chunk in chain.astream({}, config=config):
            if chunk.content:
                chunks.append(str(chunk.content))
    else:
        for chunk in chain.stream({}, config=config):
            if chunk.content:
                chunks.append(str(chunk.content))

    # Verify we got streaming chunks
    assert len(chunks) > 0, "Expected to receive streaming chunks"
    expected_text = ", ".join(str(i) for i in range(1, count_to + 1)) + "."

    spans = memory_logger.pop()
    assert len(spans) == 3  # RunnableSequence + ChatPromptTemplate + ChatOpenAI

    # Find the LLM span
    llm_spans = find_spans_by_attributes(spans, name="ChatOpenAI", type="llm")
    assert len(llm_spans) == 1
    llm_span = llm_spans[0]

    # Verify the span structure matches expectations
    assert_matches_object(
        [llm_span],
        [
            {
                "id": ANY,
                "input": [
                    [
                        {
                            "additional_kwargs": {},
                            "content": f"Count from 1 to {count_to}. Separate the numbers with comma-space and end with a period.",
                            "response_metadata": {},
                            "type": "human",
                        }
                    ]
                ],
                "metadata": {
                    "braintrust": {
                        "integration_name": "langchain-py",
                    }
                },
                "metrics": {
                    "start": ANY,
                    "end": ANY,
                    "time_to_first_token": ANY,
                },
                "output": {
                    "generations": [
                        [
                            {
                                "generation_info": {
                                    "finish_reason": "stop",
                                    "model_name": ANY,
                                },
                                "message": {
                                    "content": expected_text,
                                    "type": "AIMessageChunk",
                                },
                                "text": expected_text,
                                "type": "ChatGenerationChunk",
                            }
                        ]
                    ],
                    "type": "LLMResult",
                },
                "project_id": "langchain-py",
                "span_attributes": {"name": "ChatOpenAI", "type": "llm"},
            }
        ],
    )
    # The 0.3.28 sync recording was made without stream usage, so only the
    # async recordings are guaranteed to carry token counts.
    if is_async:
        assert llm_span["metrics"]["total_tokens"] > 0
    # Only the finish-reason chunk carries the served tier.
    assert_service_tiers(llm_span["metadata"], served=_served("default"))


SERVICE_TIER_MODEL = "gpt-6-luna"


@pytest.mark.vcr
def test_service_tier_requested_and_served(logger_memory_logger):
    test_logger, memory_logger = logger_memory_logger
    assert not memory_logger.pop()

    handler = BraintrustCallbackHandler(logger=test_logger)
    model = ChatOpenAI(model=SERVICE_TIER_MODEL, service_tier="flex", reasoning_effort="none")
    config: RunnableConfig = {"callbacks": [cast(BaseCallbackHandler, handler)]}

    # The model default applies to the first call; the second overrides it per call.
    model.invoke("Reply with the word ok.", config=config)
    model.invoke("Reply with the word ok.", config=config, service_tier="auto")

    first, second = [span for span in memory_logger.pop() if span["span_attributes"]["type"] == "llm"]
    assert_service_tiers(first["metadata"], requested="flex", served=_served("flex"))
    assert_service_tiers(second["metadata"], requested="auto", served=_served("default"))


# gpt-6-luna reports priority requests as served "fast"; gpt-5-mini still reports "priority".
CACHED_SERVICE_TIER_MODEL = "gpt-5-mini"


@pytest.mark.skipif(
    LANGCHAIN_OPENAI_VERSION < Version("1.0.0"), reason="langchain-openai < 1.0 never renames cache_read by tier"
)
@pytest.mark.vcr
@pytest.mark.parametrize("use_responses_api", [False, True], ids=["chat_completions", "responses"])
@pytest.mark.parametrize("service_tier", ["flex", "priority"])
def test_service_tier_prompt_cached_tokens(logger_memory_logger, service_tier, use_responses_api):
    # When OpenAI serves a call on the flex or priority tier, langchain-openai
    # reports cache hits as ``{tier}_cache_read`` instead of ``cache_read``.
    test_logger, memory_logger = logger_memory_logger
    assert not memory_logger.pop()

    handler = BraintrustCallbackHandler(logger=test_logger)
    config: RunnableConfig = {"callbacks": [cast(BaseCallbackHandler, handler)]}
    cache_salt = uuid.uuid4().hex
    model = ChatOpenAI(
        model=CACHED_SERVICE_TIER_MODEL,
        service_tier=service_tier,
        reasoning_effort="minimal",
        use_responses_api=use_responses_api,
    )
    messages: list[BaseMessage] = [
        SystemMessage(content=f"{LONG_TEXT_FOR_CACHING * 2}\n\nCache salt: {cache_salt}\n"),
        HumanMessage(content="What is the first type of testing mentioned in section 1.2?"),
    ]

    cached_read = 0
    for _ in range(4):
        res = model.invoke(messages, config=config, prompt_cache_key=f"bt-langchain-{cache_salt}")
        assert res.response_metadata.get("service_tier") == service_tier
        assert res.usage_metadata is not None
        cached_read = res.usage_metadata.get("input_token_details", {}).get(f"{service_tier}_cache_read", 0)
        if cached_read > 0:
            break

    assert cached_read > 0, "OpenAI never reported a cache hit; re-record the cassette"
    llm_span = [span for span in memory_logger.pop() if span["span_attributes"]["type"] == "llm"][-1]
    assert_service_tiers(llm_span["metadata"], requested=service_tier, served=service_tier)
    metrics = llm_span["metrics"]
    assert metrics["prompt_cached_tokens"] == cached_read
    assert metrics["prompt_tokens"] == res.usage_metadata["input_tokens"]
    assert metrics["tokens"] == res.usage_metadata["total_tokens"]


# ~1500 tokens of static text, enough to clear provider prompt-caching minimums.
LONG_TEXT_FOR_CACHING = """
# Comprehensive Guide to Software Testing Methods!

## Chapter 1: Introduction to Testing

Software testing is a critical component of the software development lifecycle. It ensures that applications
function correctly, meet requirements, and provide a positive user experience. This guide covers various
testing methodologies, best practices, and tools used in modern software development.

### 1.1 The Importance of Testing

Testing helps identify defects early in the development process, reducing the cost of fixing issues later.
Studies have shown that the cost of fixing a bug increases exponentially as it progresses through the
development lifecycle. A bug found during requirements gathering might cost $1 to fix, while the same bug
found in production could cost $100 or more.

### 1.2 Types of Testing

There are many types of testing, including:
- Unit Testing: Testing individual components or functions in isolation
- Integration Testing: Testing how components work together
- End-to-End Testing: Testing the entire application flow
- Performance Testing: Testing application speed and scalability
- Security Testing: Testing for vulnerabilities and security issues
- Usability Testing: Testing user experience and interface design

## Chapter 2: Unit Testing Best Practices

Unit testing focuses on testing the smallest testable parts of an application. Here are some best practices:

### 2.1 Write Tests First (TDD)

Test-Driven Development (TDD) is a methodology where tests are written before the actual code. The process
follows a simple cycle: Red (write a failing test), Green (write code to pass the test), Refactor (improve
the code while keeping tests passing).

### 2.2 Keep Tests Independent

Each test should be independent of others. Tests should not rely on the state created by previous tests.
This ensures that tests can be run in any order and that failures are isolated and easy to debug.

### 2.3 Use Meaningful Names

Test names should clearly describe what is being tested and what the expected outcome is. A good test name
might be "test_user_registration_with_valid_email_succeeds" rather than just "test_registration".

### 2.4 Test Edge Cases

Don't just test the happy path. Consider edge cases like:
- Empty inputs
- Null or undefined values
- Very large inputs
- Invalid formats
- Boundary conditions

## Chapter 3: Integration Testing

Integration testing verifies that different modules or services work together correctly.

### 3.1 Database Integration

When testing database interactions, consider using:
- Test databases separate from production
- Database transactions that roll back after each test
- Mock data that represents realistic scenarios

### 3.2 API Integration

API integration tests should verify:
- Correct HTTP status codes
- Response format and schema
- Error handling
- Authentication and authorization

## Chapter 4: Performance Testing

Performance testing ensures your application can handle expected load and scale appropriately.

### 4.1 Load Testing

Load testing simulates multiple users accessing the application simultaneously. Key metrics include:
- Response time under load
- Throughput (requests per second)
- Error rates
- Resource utilization (CPU, memory, network)

### 4.2 Stress Testing

Stress testing pushes the application beyond normal operational capacity to find breaking points and
understand how the system fails gracefully.

## Chapter 5: Continuous Integration and Testing

Modern development practices integrate testing into the CI/CD pipeline.

### 5.1 Automated Test Runs

Tests should run automatically on every code change. This includes:
- Running unit tests on every commit
- Running integration tests on pull requests
- Running end-to-end tests before deployment

### 5.2 Test Coverage

Test coverage metrics help identify untested code. While 100% coverage isn't always practical or necessary,
maintaining good coverage helps ensure code quality. Focus on critical paths and business logic.

## Chapter 6: Testing Tools and Frameworks

Many tools exist to support testing efforts:

### 6.1 Python Testing
- pytest: Feature-rich testing framework
- unittest: Built-in Python testing module
- mock: Library for mocking objects

### 6.2 JavaScript Testing
- Jest: Popular testing framework
- Mocha: Flexible testing framework
- Cypress: End-to-end testing tool

### 6.3 Other Tools
- Selenium: Browser automation
- JMeter: Performance testing
- Postman: API testing

## Conclusion

Effective testing is essential for delivering high-quality software. By following best practices and using
appropriate tools, teams can catch bugs early, improve code quality, and deliver better products to users.

Remember: Testing is not just about finding bugs, it's about building confidence in your code.
"""


@pytest.mark.vcr
def test_prompt_caching_tokens(logger_memory_logger):
    from langchain_anthropic import ChatAnthropic

    test_logger, memory_logger = logger_memory_logger
    assert not memory_logger.pop()

    handler = BraintrustCallbackHandler(logger=test_logger)

    model = ChatAnthropic(model="claude-haiku-5-5")

    # Anthropic prompt caching has a minimum prompt length.
    # See: https://platform.claude.com/docs/en/build-with-claude/prompt-caching
    # The unique salt makes the first request create a fresh cache entry instead of
    # reading a stale one from a previous test run.
    long_text_for_caching = f"{LONG_TEXT_FOR_CACHING * 4}\n\nCache salt: {uuid.uuid4().hex}\n"

    messages: list[BaseMessage] = [
        SystemMessage(
            content=[
                {
                    "type": "text",
                    "text": long_text_for_caching,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        ),
        HumanMessage(content="What is the first type of testing mentioned in section 1.2?"),
    ]

    res = model.invoke(messages, config={"callbacks": [cast(BaseCallbackHandler, handler)]})

    spans = memory_logger.pop()
    assert len(spans) > 0

    llm_spans = find_spans_by_attributes(spans, name="ChatAnthropic", type="llm")
    assert len(llm_spans) == 1
    first_span = llm_spans[0]

    assert "metrics" in first_span
    first_metrics = first_span["metrics"]
    assert "prompt_tokens" in first_metrics
    assert first_metrics["prompt_tokens"] > 0

    first_has_cache_creation_split = (
        "prompt_cache_creation_5m_tokens" in first_metrics or "prompt_cache_creation_1h_tokens" in first_metrics
    )
    first_cache_creation_split = first_metrics.get("prompt_cache_creation_5m_tokens", 0) + first_metrics.get(
        "prompt_cache_creation_1h_tokens", 0
    )
    first_cache_creation_tokens = first_cache_creation_split or first_metrics.get("prompt_cache_creation_tokens", 0)
    assert first_cache_creation_tokens > 0
    if first_has_cache_creation_split:
        assert "prompt_cache_creation_tokens" not in first_metrics
    assert first_metrics["prompt_cached_tokens"] == 0
    assert first_metrics["prompt_tokens"] >= first_cache_creation_tokens
    assert first_metrics["tokens"] == first_metrics["prompt_tokens"] + first_metrics["completion_tokens"]

    # langchain-anthropic already folds cache read/creation tokens into
    # usage_metadata input_tokens; the callback must not add them again.
    assert res.usage_metadata is not None
    assert first_metrics["prompt_tokens"] == res.usage_metadata["input_tokens"]
    assert first_metrics["total_tokens"] == res.usage_metadata["total_tokens"]

    second_metrics = None
    for attempt in range(3):
        res = model.invoke(
            messages + [res, HumanMessage(content="What testing framework is mentioned for Python?")],
            config={"callbacks": [cast(BaseCallbackHandler, handler)]},
        )

        spans = memory_logger.pop()
        assert len(spans) > 0

        llm_spans = find_spans_by_attributes(spans, name="ChatAnthropic", type="llm")
        assert len(llm_spans) == 1
        second_span = llm_spans[0]

        assert "metrics" in second_span
        second_metrics = second_span["metrics"]

        assert "prompt_cached_tokens" in second_metrics
        assert "prompt_tokens" in second_metrics
        assert second_metrics["prompt_tokens"] > 0

        if second_metrics["prompt_cached_tokens"] > 0:
            break
        if attempt < 2:
            time.sleep(1)

    assert second_metrics is not None
    second_has_cache_creation_split = (
        "prompt_cache_creation_5m_tokens" in second_metrics or "prompt_cache_creation_1h_tokens" in second_metrics
    )
    if second_has_cache_creation_split:
        assert "prompt_cache_creation_tokens" not in second_metrics
    assert second_metrics["prompt_cached_tokens"] > 0
    assert second_metrics["prompt_tokens"] >= second_metrics["prompt_cached_tokens"]
    assert second_metrics["tokens"] == second_metrics["prompt_tokens"] + second_metrics["completion_tokens"]

    assert res.usage_metadata is not None
    assert second_metrics["prompt_tokens"] == res.usage_metadata["input_tokens"]
    assert second_metrics["total_tokens"] == res.usage_metadata["total_tokens"]


@pytest.mark.vcr
def test_image_input(logger_memory_logger):
    test_logger, memory_logger = logger_memory_logger
    assert not memory_logger.pop()

    handler = BraintrustCallbackHandler(logger=test_logger)

    fixtures_dir = Path(__file__).parent.parent.parent / "fixtures"
    with open(fixtures_dir / "test-image.png", "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode()

    messages = [
        HumanMessage(
            content=[
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                {"type": "text", "text": "What color is this image?"},
            ]
        )
    ]

    model = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")
    model.invoke(messages, config={"callbacks": [cast(BaseCallbackHandler, handler)]})

    spans = memory_logger.pop()
    assert len(spans) == 1

    llm_spans = find_spans_by_attributes(spans, name="ChatOpenAI", type="llm")
    assert len(llm_spans) == 1
    llm_span = llm_spans[0]

    # Verify the span captures multimodal input correctly
    input_messages = llm_span["input"][0][0]
    assert input_messages["type"] == "human"
    content = input_messages["content"]
    assert isinstance(content, list)
    assert any(c.get("type") == "image_url" for c in content)

    assert_matches_object(
        [llm_span],
        [
            {
                "span_attributes": {"name": "ChatOpenAI", "type": "llm"},
                "metrics": {
                    "start": ANY,
                    "end": ANY,
                    "total_tokens": ANY,
                    "prompt_tokens": ANY,
                    "completion_tokens": ANY,
                },
            }
        ],
    )


@pytest.mark.vcr
def test_audio_input_tokens(logger_memory_logger):
    test_logger, memory_logger = logger_memory_logger
    assert not memory_logger.pop()

    handler = BraintrustCallbackHandler(logger=test_logger)

    fixtures_dir = Path(__file__).parent.parent.parent / "fixtures"
    audio_b64 = base64.b64encode((fixtures_dir / "test_speech.wav").read_bytes()).decode()
    messages = [
        HumanMessage(
            content=[
                {"type": "text", "text": "Transcribe this audio."},
                {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
            ]
        )
    ]

    model = ChatOpenAI(model="gpt-audio-mini")
    result = model.invoke(messages, config={"callbacks": [cast(BaseCallbackHandler, handler)]})

    spans = memory_logger.pop()
    llm_spans = find_spans_by_attributes(spans, name="ChatOpenAI", type="llm")
    assert len(llm_spans) == 1
    metrics = llm_spans[0]["metrics"]

    assert result.usage_metadata is not None
    input_details = result.usage_metadata["input_token_details"]
    output_details = result.usage_metadata["output_token_details"]
    assert input_details["audio"] > 0
    assert metrics["prompt_audio_tokens"] == input_details["audio"]
    assert metrics["prompt_audio_tokens"] <= metrics["prompt_tokens"]
    assert metrics["completion_audio_tokens"] == output_details["audio"] == 0
    assert metrics["completion_reasoning_tokens"] == output_details["reasoning"] == 0


@pytest.mark.vcr
def test_tool_use_with_result(logger_memory_logger):
    test_logger, memory_logger = logger_memory_logger
    assert not memory_logger.pop()

    handler = BraintrustCallbackHandler(logger=test_logger)

    @tool
    def calculate(operation: str, a: float, b: float) -> float:
        """Perform a mathematical calculation.

        Args:
            operation: The mathematical operation (add, subtract, multiply, divide)
            a: First number
            b: Second number
        """
        if operation == "add":
            return a + b
        elif operation == "subtract":
            return a - b
        elif operation == "multiply":
            return a * b
        elif operation == "divide":
            return a / b if b != 0 else 0
        return 0

    model = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")
    model_with_tools = model.bind_tools([calculate])

    # First call (untraced): get a real tool call to send back. Tracing of a
    # tool-call response is covered by test_tool_usage.
    query = "What is 127 multiplied by 49?"
    first_result = model_with_tools.invoke(query)
    assert first_result.tool_calls
    tool_call = first_result.tool_calls[0]

    # Second call: the only test that feeds an AIMessage with tool_calls and a
    # ToolMessage through the handler, so check how that history is logged.
    messages = [
        HumanMessage(content=query),
        AIMessage(content="", tool_calls=[tool_call]),
        ToolMessage(content=str(127 * 49), tool_call_id=tool_call["id"]),
    ]
    model_with_tools.invoke(
        messages,
        config={"callbacks": [cast(BaseCallbackHandler, handler)]},
    )

    spans = memory_logger.pop()
    llm_spans = find_spans_by_attributes(spans, name="ChatOpenAI", type="llm")
    assert len(llm_spans) == 1

    assert_matches_object(
        llm_spans[0]["input"],
        [
            [
                {"content": query, "type": "human"},
                {
                    "content": "",
                    "type": "ai",
                    "tool_calls": [
                        {
                            "name": "calculate",
                            "args": {"operation": "multiply", "a": 127, "b": 49},
                            "id": tool_call["id"],
                            "type": "tool_call",
                        }
                    ],
                },
                {"content": "6223", "type": "tool", "tool_call_id": tool_call["id"]},
            ]
        ],
    )


@pytest.mark.asyncio
async def test_langgraph_astream_early_exit_is_not_an_error(logger_memory_logger):
    """Leaving an ``astream()`` loop early closes the stream with ``GeneratorExit``.

    LangGraph reports that via ``on_chain_error``; it is intentional cleanup, not a
    failure, so the spans must not be marked as errored.
    """
    test_logger, memory_logger = logger_memory_logger
    assert not memory_logger.pop()

    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        pytest.skip("langgraph not installed")

    handler = BraintrustCallbackHandler(logger=test_logger)

    def step_one(state: dict[str, str]):
        return {"step": "one"}

    def step_two(state: dict[str, str]):
        return {"step": "two"}

    graph = (
        StateGraph(state_schema=dict[str, str])
        .add_node("stepOne", step_one)
        .add_node("stepTwo", step_two)
        .add_edge(START, "stepOne")
        .add_edge("stepOne", "stepTwo")
        .add_edge("stepTwo", END)
        .compile()
    )

    # ``aclosing`` closes the stream as soon as we stop iterating, rather than whenever
    # the event loop finalizes the abandoned async generator.
    async with contextlib.aclosing(
        graph.astream({}, config={"callbacks": [handler]}, stream_mode="updates")
    ) as stream:
        async for chunk in stream:
            assert "stepOne" in chunk
            break
    flush()

    spans = memory_logger.pop()
    langgraph_spans = find_spans_by_attributes(spans, name="LangGraph")
    assert len(langgraph_spans) == 1
    assert langgraph_spans[0].get("metrics", {}).get("end") is not None
    assert [span.get("error") for span in spans] == [None] * len(spans)


def test_langgraph_interrupt_is_not_an_error(logger_memory_logger):
    """``interrupt()`` pauses the graph for human input, which is not a failure."""
    test_logger, memory_logger = logger_memory_logger

    try:
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, StateGraph
        from langgraph.types import interrupt
    except ImportError:
        pytest.skip("langgraph not installed")

    handler = BraintrustCallbackHandler(logger=test_logger)

    def ask(state: dict[str, str]):
        return {"answer": interrupt("approve?")}

    graph = (
        StateGraph(state_schema=dict[str, str])
        .add_node("ask", ask)
        .add_edge(START, "ask")
        .add_edge("ask", END)
        .compile(checkpointer=InMemorySaver())
    )

    result = graph.invoke({}, config={"callbacks": [handler], "configurable": {"thread_id": "1"}})
    assert "__interrupt__" in result
    flush()

    spans = memory_logger.pop()
    assert [span.get("error") for span in spans] == [None] * len(spans)
    ask_spans = find_spans_by_attributes(spans, name="ask")
    assert len(ask_spans) == 1
    assert ask_spans[0]["metadata"]["interrupted"] is True
    assert ask_spans[0].get("metrics", {}).get("end") is not None


def _expected_cancellation(msg: str) -> BaseException:
    try:
        from langchain_core.exceptions import ExpectedCancellation
    except ImportError:
        pytest.skip("ExpectedCancellation requires langchain-core >= 1.9.2")
    return ExpectedCancellation(msg)


def test_raised_expected_cancellation_is_not_an_error(logger_memory_logger):
    test_logger, memory_logger = logger_memory_logger
    handler = BraintrustCallbackHandler(logger=test_logger)
    error = _expected_cancellation("superseded")

    def stop(_: str) -> str:
        raise error

    with pytest.raises(type(error)):
        RunnableLambda(stop).invoke("hi", config={"callbacks": [handler]})
    flush()

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert spans[0].get("error") is None
    assert spans[0]["metadata"]["cancelled"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("make_msg", "error", "cancelled"),
    [
        # A bare cancel stays an error; ``str(CancelledError())`` is empty, so the type is logged.
        pytest.param(lambda: None, "CancelledError", None, id="bare_cancel"),
        pytest.param(lambda: _expected_cancellation("user stop"), None, True, id="expected_cancellation"),
    ],
)
async def test_cancelled_run(logger_memory_logger, make_msg, error, cancelled):
    test_logger, memory_logger = logger_memory_logger
    handler = BraintrustCallbackHandler(logger=test_logger)
    msg = make_msg()
    started = asyncio.Event()

    async def slow(_: str) -> str:
        started.set()
        await asyncio.sleep(10)
        return "done"

    task = asyncio.create_task(RunnableLambda(slow).ainvoke("hi", config={"callbacks": [handler]}))
    await started.wait()
    task.cancel(msg=msg)
    with pytest.raises(asyncio.CancelledError):
        await task
    flush()

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert spans[0].get("error") == error
    assert spans[0].get("metadata", {}).get("cancelled") == cancelled
