"""Type-check tests for the Eval framework generic parameters.

These tests verify that pyright/mypy accept valid usage patterns
and that the runtime behavior is correct.

Run as type checks:
    nox -s test_types

Run as pytest:
    pytest src/braintrust/type_tests/test_eval_generics.py
"""

import threading
from typing import TypedDict

import pytest
from braintrust.framework import EvalAsync, EvalCase, EvalHooks, EvalResultWithSummary
from braintrust.generated_types import ObjectReference
from braintrust.score import Score
from braintrust.types._eval import EvalCaseDict, EvalCaseDictNoOutput


# --- Domain types for testing ---
class ModelOutput(TypedDict):
    answer: str
    confidence: float


class AssertionSpec:
    """Assertion specification — not the same type as the model output."""

    def __init__(self, field: str, expected_value: str):
        self.field = field
        self.expected_value = expected_value


# ============================================================
# Case 1: Same-type Output and Expected (should always work)
# ============================================================


def same_type_data():
    return iter([EvalCase(input="query", expected="golden answer")])


async def same_type_task(input: str) -> str:
    return "model answer"


async def same_type_scorer(input: str, output: str, expected: str | None = None) -> Score:
    return Score(name="match", score=1.0 if output == expected else 0.0)


# ============================================================
# Case 2: Divergent Output and Expected (the bug from #240)
# ============================================================


def divergent_data():
    return iter(
        [
            EvalCase(
                input="What is 2+2?",
                expected=frozenset({AssertionSpec("answer", "4")}),
            ),
        ]
    )


async def divergent_task(input: str) -> ModelOutput:
    return ModelOutput(answer="4", confidence=0.99)


async def divergent_scorer(
    input: str,
    output: ModelOutput,
    expected: frozenset[AssertionSpec] | None = None,
) -> Score:
    if expected is None:
        return Score(name="match", score=0)
    for spec in expected:
        if output.get(spec.field) != spec.expected_value:
            return Score(name="match", score=0)
    return Score(name="match", score=1)


# ============================================================
# Runtime tests — confirm the eval framework works correctly
# with divergent types at runtime.
# ============================================================


@pytest.mark.asyncio
async def test_eval_same_type_output_and_expected():
    """Output and Expected are the same type — classic pattern."""
    result = await EvalAsync(
        "test-same-type",
        data=same_type_data,
        task=same_type_task,
        scores=[same_type_scorer],
        no_send_logs=True,
    )
    assert isinstance(result, EvalResultWithSummary)
    assert len(result.results) == 1
    assert result.results[0].output == "model answer"
    assert result.results[0].expected == "golden answer"


@pytest.mark.asyncio
async def test_eval_cancel_event_types():
    cancel_event = threading.Event()

    async def task(input: str, hooks: EvalHooks[str]) -> str:
        assert hooks.cancel_event is cancel_event
        return input

    result = await EvalAsync(
        "test-cancel-event-types",
        data=[EvalCase(input="hello", expected="hello")],
        task=task,
        scores=[],
        cancel_event=cancel_event,
        no_send_logs=True,
    )
    assert result.results[0].output == "hello"
    assert not cancel_event.is_set()


@pytest.mark.asyncio
async def test_eval_divergent_output_and_expected():
    """Output and Expected differ — the pattern reported in #240."""
    result = await EvalAsync(
        "test-divergent",
        data=divergent_data,
        task=divergent_task,
        scores=[divergent_scorer],
        no_send_logs=True,
    )
    assert isinstance(result, EvalResultWithSummary)
    assert len(result.results) == 1
    assert result.results[0].output == ModelOutput(answer="4", confidence=0.99)
    assert isinstance(result.results[0].expected, frozenset)
    assert result.results[0].scores.get("match") == 1.0


@pytest.mark.asyncio
async def test_eval_origin_types():
    """EvalCase, dictionary inputs, and EvalResult expose row origins."""
    origin: ObjectReference = {
        "object_type": "project_logs",
        "object_id": "3f6c2a8e-5b1d-4c7a-9e2f-8d4b6a1c0e57",
        "id": "source-row",
    }

    eval_case = EvalCase(input="case", origin=origin)
    assert eval_case.origin == origin

    result = await EvalAsync(
        "test-origin-types",
        data=[{"input": "dictionary", "origin": origin}],
        task=lambda input_value: input_value,
        scores=[],
        no_send_logs=True,
    )
    assert result.results[0].origin == origin


def test_eval_upsert_id_types() -> None:
    eval_case: EvalCase[str, str] = EvalCase(input="case", upsert_id="case-root")
    assert eval_case.upsert_id == "case-root"
    dict_case: EvalCaseDictNoOutput[str] = {"input": "dictionary", "upsert_id": "dict-root"}
    expected_case: EvalCaseDict[str, str] = {
        "input": "expected",
        "expected": "expected",
        "upsert_id": "expected-root",
    }

    assert EvalCase.from_dict(dict(dict_case)).upsert_id == "dict-root"
    assert EvalCase.from_dict(dict(expected_case)).upsert_id == "expected-root"
