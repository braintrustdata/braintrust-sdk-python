"""
Comprehensive tests for SpanComponents versions V3 and V4.
Tests serialization, deserialization, OTEL compatibility, and backward compatibility.
"""

import base64
import json
import os
from uuid import uuid4

import pytest
from braintrust.id_gen import OTELIDGenerator
from braintrust.span_identifier_v3 import SpanComponentsV3, SpanObjectTypeV3
from braintrust.span_identifier_v4 import SpanComponentsV4
from braintrust.test_helpers import with_memory_logger  # noqa: F401 # type: ignore[reportUnusedImport]


class TestSpanComponentsV3:
    """Test SpanComponentsV3 functionality."""

    def test_basic_serialization(self):
        """Test basic V3 serialization/deserialization with UUIDs."""
        components = SpanComponentsV3(
            object_type=SpanObjectTypeV3.PROJECT_LOGS,
            object_id=str(uuid4()),
            row_id=str(uuid4()),
            span_id=str(uuid4()),
            root_span_id=str(uuid4()),
        )

        exported = components.to_str()
        imported = SpanComponentsV3.from_str(exported)

        assert imported.object_type == components.object_type
        assert imported.object_id == components.object_id
        assert imported.row_id == components.row_id
        assert imported.span_id == components.span_id
        assert imported.root_span_id == components.root_span_id

    def test_with_metadata(self):
        """Test V3 with additional metadata."""
        components = SpanComponentsV3(
            object_type=SpanObjectTypeV3.EXPERIMENT,
            object_id=str(uuid4()),
            propagated_event={"key": "value", "nested": {"a": 1}},
        )

        exported = components.to_str()
        imported = SpanComponentsV3.from_str(exported)

        assert imported.object_type == components.object_type
        assert imported.object_id == components.object_id
        assert imported.propagated_event == components.propagated_event

    def test_otel_ids_roundtrip_unchanged(self):
        """V3 must preserve non-canonical IDs such as OTEL hex strings exactly.

        Python's ``UUID()`` also parses 32-char hex, so V3 used to compress these
        and decode them back in dashed form, silently changing the ID.
        """
        otel_gen = OTELIDGenerator()
        trace_id = otel_gen.get_trace_id()  # 32-char hex (16 bytes)
        span_id = otel_gen.get_span_id()  # 16-char hex (8 bytes)

        components = SpanComponentsV3(
            object_type=SpanObjectTypeV3.PROJECT_LOGS,
            object_id=trace_id,
            row_id="test-row-id",
            span_id=span_id,
            root_span_id=trace_id,
        )

        imported = SpanComponentsV3.from_str(components.to_str())

        assert imported.object_id == trace_id
        assert imported.span_id == span_id
        assert imported.root_span_id == trace_id

    @pytest.mark.parametrize(
        "value_fn",
        [
            lambda u: u.upper(),
            lambda u: "{" + u + "}",
            lambda u: "urn:uuid:" + u,
            lambda u: u.replace("-", ""),
        ],
        ids=["uppercase", "braced", "urn", "undashed"],
    )
    def test_non_canonical_uuid_strings_roundtrip_unchanged(self, value_fn):
        """Alternate spellings of a UUID must round-trip verbatim, not be canonicalized."""
        value = value_fn(str(uuid4()))
        components = SpanComponentsV3(
            object_type=SpanObjectTypeV3.PROJECT_LOGS,
            object_id=str(uuid4()),
            row_id=value,
            span_id=value,
            root_span_id=value,
        )

        imported = SpanComponentsV3.from_str(components.to_str())

        assert imported.row_id == value
        assert imported.span_id == value
        assert imported.root_span_id == value


class TestSpanComponentsV4:
    """Test SpanComponentsV4 functionality and OTEL compatibility."""

    def test_otel_hex_strings_preserved(self):
        """Test that V4 preserves OTEL hex strings exactly."""
        otel_gen = OTELIDGenerator()
        trace_id = otel_gen.get_trace_id()  # 32-char hex
        span_id = otel_gen.get_span_id()  # 16-char hex

        components = SpanComponentsV4(
            object_type=SpanObjectTypeV3.PROJECT_LOGS,
            object_id="test-project-id",
            row_id="test-row-id",
            span_id=span_id,
            root_span_id=trace_id,
        )

        exported = components.to_str()
        imported = SpanComponentsV4.from_str(exported)

        # V4 should preserve hex strings exactly
        assert imported.span_id == span_id
        assert imported.root_span_id == trace_id
        assert imported.object_type == components.object_type
        assert imported.object_id == components.object_id
        assert imported.row_id == components.row_id

    def test_uuid_strings_stored_in_json(self):
        """Test that V4 stores UUID strings in JSON (not converted to binary)."""
        uuid_object_id = str(uuid4())
        uuid_span_id = str(uuid4())
        uuid_root_span_id = str(uuid4())

        components = SpanComponentsV4(
            object_type=SpanObjectTypeV3.PROJECT_LOGS,
            object_id=uuid_object_id,
            row_id="test-row-id",
            span_id=uuid_span_id,
            root_span_id=uuid_root_span_id,
        )

        exported = components.to_str()
        imported = SpanComponentsV4.from_str(exported)

        # V4 should preserve UUID strings exactly (stored in JSON, not converted)
        assert imported.object_type == components.object_type
        assert imported.object_id == uuid_object_id
        assert imported.row_id == components.row_id
        assert imported.span_id == uuid_span_id
        assert imported.root_span_id == uuid_root_span_id

    def test_mixed_formats(self):
        """Test V4 with mixed UUID and hex string formats."""
        uuid_object_id = str(uuid4())  # UUID format
        otel_gen = OTELIDGenerator()
        hex_span_id = otel_gen.get_span_id()  # Hex format
        hex_trace_id = otel_gen.get_trace_id()  # Hex format

        components = SpanComponentsV4(
            object_type=SpanObjectTypeV3.EXPERIMENT,
            object_id=uuid_object_id,
            row_id="test-row-id",
            span_id=hex_span_id,
            root_span_id=hex_trace_id,
        )

        exported = components.to_str()
        imported = SpanComponentsV4.from_str(exported)

        # V4 preserves all strings exactly as provided (no conversion)
        assert imported.object_id == uuid_object_id
        assert imported.span_id == hex_span_id
        assert imported.root_span_id == hex_trace_id

    def test_parse_interop_with_js_slug(self):
        """Test that Python can parse slug generated by JavaScript."""
        # generated by this code in JS:
        # const components = new SpanComponentsV4({
        #   object_type: SpanObjectTypeV3.EXPERIMENT,
        #   object_id: 'js-test-experiment-id',
        #   row_id: 'js-test-row-id',
        #   span_id: 'abcdef1234567890',
        #   root_span_id: 'fedcba0987654321fedcba0987654321'
        # });
        # console.log(components.toStr());
        js_slug = "BAECA6vN7xI0VniQBP7cugmHZUMh/ty6CYdlQyF7Im9iamVjdF9pZCI6ImpzLXRlc3QtZXhwZXJpbWVudC1pZCIsInJvd19pZCI6ImpzLXRlc3Qtcm93LWlkIn0="

        # Create equivalent Python object
        py_components = SpanComponentsV4(
            object_type=SpanObjectTypeV3.EXPERIMENT,
            object_id="js-test-experiment-id",
            row_id="js-test-row-id",
            span_id="abcdef1234567890",
            root_span_id="fedcba0987654321fedcba0987654321",
        )

        # Python should generate the same slug
        py_serialized = py_components.to_str()
        assert py_serialized == js_slug

        # Python should be able to parse the JS-generated slug
        parsed_from_js = SpanComponentsV4.from_str(js_slug)
        assert parsed_from_js.object_type == py_components.object_type
        assert parsed_from_js.object_id == py_components.object_id
        assert parsed_from_js.row_id == py_components.row_id
        assert parsed_from_js.span_id == py_components.span_id
        assert parsed_from_js.root_span_id == py_components.root_span_id

    def test_with_metadata(self):
        """Test V4 with additional metadata."""
        components = SpanComponentsV4(
            object_type=SpanObjectTypeV3.PLAYGROUND_LOGS,
            object_id="test-session-id",
            propagated_event={"user": "test", "data": [1, 2, 3]},
        )

        exported = components.to_str()
        imported = SpanComponentsV4.from_str(exported)

        assert imported.object_type == components.object_type
        assert imported.object_id == components.object_id
        assert imported.propagated_event == components.propagated_event

    def test_non_serializable_ids_stored_in_json(self):
        """Test that non-UUID/hex strings are stored in JSON portion."""
        components = SpanComponentsV4(
            object_type=SpanObjectTypeV3.PROJECT_LOGS,
            object_id="not-a-uuid-or-hex",  # Will be stored in JSON
            # Don't test row_id alone - if present, span_id and root_span_id must also be present
        )

        exported = components.to_str()
        imported = SpanComponentsV4.from_str(exported)

        assert imported.object_id == "not-a-uuid-or-hex"


class TestBackwardCompatibility:
    """Test backward compatibility between V3 and V4."""

    def test_v4_can_read_v3_data(self):
        """Test that V4 can read data serialized by V3."""
        # Create V3 component
        v3_components = SpanComponentsV3(
            object_type=SpanObjectTypeV3.PROJECT_LOGS,
            object_id=str(uuid4()),
            row_id=str(uuid4()),
            span_id=str(uuid4()),
            root_span_id=str(uuid4()),
            propagated_event={"version": "v3"},
        )

        # Serialize with V3
        v3_exported = v3_components.to_str()

        # Deserialize with V4
        v4_imported = SpanComponentsV4.from_str(v3_exported)

        assert v4_imported.object_type == v3_components.object_type
        assert v4_imported.object_id == v3_components.object_id
        assert v4_imported.row_id == v3_components.row_id
        assert v4_imported.span_id == v3_components.span_id
        assert v4_imported.root_span_id == v3_components.root_span_id
        assert v4_imported.propagated_event == v3_components.propagated_event


class TestErrorHandling:
    """Test error handling and edge cases."""

    def test_invalid_object_type(self):
        """Test that invalid object types raise errors."""
        with pytest.raises(AssertionError):
            SpanComponentsV4(
                object_type="invalid_type",  # Should be SpanObjectTypeV3 enum
                object_id="test-id",
            )

    def test_unknown_json_fields_ignored(self):
        """Forward-compat: unknown JSON fields (e.g. added by a newer SDK) are ignored, not errored."""
        obj = {
            "object_type": SpanObjectTypeV3.PROJECT_LOGS.value,
            "object_id": "p",
            "future_field": "x",
        }
        comp = SpanComponentsV4._from_json_obj(obj)
        assert comp.object_id == "p"

    @pytest.mark.parametrize("components_class", [SpanComponentsV3, SpanComponentsV4])
    @pytest.mark.parametrize("object_type", [SpanObjectTypeV3.EXPERIMENT, SpanObjectTypeV3.PLAYGROUND_LOGS])
    @pytest.mark.parametrize("fields", [{}, {"compute_object_metadata_args": {}}])
    def test_only_project_logs_can_omit_the_object(self, components_class, object_type, fields):
        with pytest.raises(AssertionError):
            components_class(object_type=object_type, **fields)

        version = 3 if components_class is SpanComponentsV3 else 4
        slug = base64.b64encode(bytes([version, object_type.value, 0]) + json.dumps(fields).encode()).decode()
        with pytest.raises(Exception, match="not properly encoded"):
            components_class.from_str(slug)

    @pytest.mark.parametrize(
        "components_class,version", [(SpanComponentsV3, 3), (SpanComponentsV4, 4), (SpanComponentsV4, 3)]
    )
    @pytest.mark.parametrize(
        "fields",
        [
            {"compute_object_metadata_args": {"project_name": None, "project_id": None}},
            {"compute_object_metadata_args": {}},
            {"compute_object_metadata_args": None},
            {},
        ],
    )
    @pytest.mark.parametrize("ids", [{}, {"row_id": "row", "span_id": "span", "root_span_id": "root"}])
    def test_project_logs_without_a_project(self, components_class, version, fields, ids):
        slug = base64.b64encode(
            bytes([version, SpanObjectTypeV3.PROJECT_LOGS.value, 0]) + json.dumps({**fields, **ids}).encode()
        ).decode()
        components = components_class.from_str(slug)
        assert components == components_class(
            object_type=SpanObjectTypeV3.PROJECT_LOGS,
            compute_object_metadata_args={"project_name": None, "project_id": None},
            **ids,
        )
        # Exports always use the standard form.
        assert b'"compute_object_metadata_args":{"project_name":null,"project_id":null}' in base64.b64decode(
            components.to_str()
        )

    def test_partial_span_ids(self):
        """Test that partial span ID fields raise errors."""
        with pytest.raises(AssertionError):
            SpanComponentsV4(
                object_type=SpanObjectTypeV3.PROJECT_LOGS,
                object_id="test-id",
                row_id="test-row",
                # Missing span_id and root_span_id
            )

    def test_invalid_base64(self):
        """Test that invalid base64 strings raise errors."""
        with pytest.raises(Exception) as exc_info:
            SpanComponentsV4.from_str("invalid-base64!")

        assert "not properly encoded" in str(exc_info.value)

    def test_corrupted_data(self):
        """Test that corrupted serialized data raises errors."""
        import base64

        # Create valid data then corrupt it
        components = SpanComponentsV4(object_type=SpanObjectTypeV3.PROJECT_LOGS, object_id="test-id")
        valid_exported = components.to_str()

        # Decode, corrupt, re-encode
        decoded = base64.b64decode(valid_exported)
        corrupted = decoded[:-5] + b"XXXXX"  # Corrupt the end
        corrupted_encoded = base64.b64encode(corrupted).decode()

        with pytest.raises(Exception) as exc_info:
            SpanComponentsV4.from_str(corrupted_encoded)

        assert "not properly encoded" in str(exc_info.value)


class TestObjectIdFields:
    """Test object_id_fields method."""

    def test_experiment_object_id_fields(self):
        """Test object_id_fields for experiment type."""
        components = SpanComponentsV4(object_type=SpanObjectTypeV3.EXPERIMENT, object_id="test-experiment-id")

        fields = components.object_id_fields()
        assert fields == {"experiment_id": "test-experiment-id"}

    def test_project_logs_object_id_fields(self):
        """Test object_id_fields for project_logs type."""
        components = SpanComponentsV4(object_type=SpanObjectTypeV3.PROJECT_LOGS, object_id="test-project-id")

        fields = components.object_id_fields()
        assert fields == {"project_id": "test-project-id", "log_id": "g"}

    def test_playground_logs_object_id_fields(self):
        """Test object_id_fields for playground_logs type."""
        components = SpanComponentsV4(object_type=SpanObjectTypeV3.PLAYGROUND_LOGS, object_id="test-session-id")

        fields = components.object_id_fields()
        assert fields == {"prompt_session_id": "test-session-id", "log_id": "x"}

    def test_object_id_fields_without_object_id(self):
        """Test that object_id_fields raises error without object_id."""
        components = SpanComponentsV4(
            object_type=SpanObjectTypeV3.PROJECT_LOGS, compute_object_metadata_args={"key": "value"}
        )

        with pytest.raises(Exception) as exc_info:
            components.object_id_fields()

        assert "cannot invoke `object_id_fields`" in str(exc_info.value)


class TestExportFormatSelection:
    """Test that span export format is coupled to the active ID format.

    Hex IDs (the default) serialize as V4; legacy UUID IDs (opted into via
    BRAINTRUST_LEGACY_IDS) serialize as V3.
    """

    def test_export_format_based_on_env_variable(self, with_memory_logger):
        """Test that export format follows the legacy-UUID opt-out flag."""
        from braintrust.test_helpers import init_test_logger, preserve_env_vars

        with preserve_env_vars("BRAINTRUST_OTEL_COMPAT", "BRAINTRUST_LEGACY_IDS"):
            # Legacy UUID mode should use V3.
            os.environ.pop("BRAINTRUST_OTEL_COMPAT", None)
            os.environ["BRAINTRUST_LEGACY_IDS"] = "true"

            l = init_test_logger("test_export_v3")
            with l.start_span(name="test_span") as span:
                export_v3_mode = span.export()

            assert SpanComponentsV4.get_version(export_v3_mode) == 3

            # Default (hex) mode should use V4.
            os.environ.pop("BRAINTRUST_LEGACY_IDS", None)

            l = init_test_logger("test_export_v4")
            with l.start_span(name="test_span") as span:
                export_v4_mode = span.export()

            assert SpanComponentsV4.get_version(export_v4_mode) == 4

            # Both should be parseable by V4 (backward compatibility).
            assert SpanComponentsV4.from_str(export_v3_mode) is not None
            assert SpanComponentsV4.from_str(export_v4_mode) is not None

    def test_export_uses_v4_by_default(self, with_memory_logger):
        """Test that export uses V4 format by default (no env vars set)."""
        from braintrust.test_helpers import init_test_logger, preserve_env_vars

        with preserve_env_vars("BRAINTRUST_OTEL_COMPAT", "BRAINTRUST_LEGACY_IDS"):
            os.environ.pop("BRAINTRUST_OTEL_COMPAT", None)
            os.environ.pop("BRAINTRUST_LEGACY_IDS", None)

            l = init_test_logger("test_default_v4")
            with l.start_span(name="test_span") as span:
                export_default = span.export()

            assert SpanComponentsV4.get_version(export_default) == 4
            parsed = SpanComponentsV4.from_str(export_default)
            assert parsed is not None
            assert parsed.object_type is not None
