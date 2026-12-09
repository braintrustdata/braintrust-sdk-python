import pytest
from braintrust.generated_types import DatasetEvent
from braintrust.object import ensure_dataset_record


@pytest.mark.parametrize("legacy", [False, True])
def test_dataset_record_without_expected_or_output(legacy: bool) -> None:
    record: DatasetEvent = {
        "id": "row-1",
        "_xact_id": "1",
        "created": "2026-11-01T00:00:00Z",
        "dataset_id": "dataset-1",
        "project_id": "project-1",
        "root_span_id": "root-1",
        "span_id": "span-1",
        "input": {"question": "What is the answer?"},
    }

    assert ensure_dataset_record(record, legacy) is record
    assert "expected" not in record
    assert "output" not in record
