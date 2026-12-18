import unittest
from dataclasses import dataclass

from .serializable_data_class import SerializableDataClass


@dataclass
class PromptData(SerializableDataClass):
    prompt: str | None = None
    options: dict | None = None


@dataclass
class PromptSchema(SerializableDataClass):
    id: str
    project_id: str
    _xact_id: str
    name: str
    slug: str
    description: str | None
    prompt_data: PromptData
    tags: list[str] | None


class TestSerializableDataClass(unittest.TestCase):
    def test_from_dict_deep_with_none_values(self):
        """Test that from_dict_deep correctly handles None values in nested objects."""
        test_dict = {
            "id": "456",
            "project_id": "123",
            "_xact_id": "789",
            "name": "test-prompt",
            "slug": "test-prompt",
            "description": None,
            "prompt_data": {"prompt": None, "options": None},
            "tags": None,
        }

        prompt = PromptSchema.from_dict_deep(test_dict)

        # Verify all fields were set correctly.
        self.assertEqual(prompt.id, "456")
        self.assertEqual(prompt.project_id, "123")
        self.assertEqual(prompt._xact_id, "789")
        self.assertEqual(prompt.name, "test-prompt")
        self.assertEqual(prompt.slug, "test-prompt")
        self.assertIsNone(prompt.description)
        self.assertIsNone(prompt.tags)

        # Verify nested object was created and its fields are None.
        self.assertIsInstance(prompt.prompt_data, PromptData)
        self.assertIsNone(prompt.prompt_data.prompt)
        self.assertIsNone(prompt.prompt_data.options)

        # Verify round-trip serialization works.
        round_trip = PromptSchema.from_dict_deep(prompt.as_dict())
        self.assertEqual(round_trip.as_dict(), test_dict)

    def test_from_dict_deep_with_mixed_union_non_dict_value(self):
        """Test that from_dict_deep handles non-dict values in unions containing SerializableDataClass."""
        from .prompt import FunctionCall, PromptMessage

        msg_with_str = PromptMessage.from_dict_deep(
            {
                "role": "assistant",
                "content": "calling tool",
                "function_call": "auto",
            }
        )
        self.assertEqual(msg_with_str.function_call, "auto")

        msg_with_obj = PromptMessage.from_dict_deep(
            {
                "role": "assistant",
                "content": "calling tool",
                "function_call": {"name": "search", "arguments": "{}"},
            }
        )
        self.assertIsInstance(msg_with_obj.function_call, FunctionCall)
        self.assertEqual(msg_with_obj.function_call.name, "search")

    def test_from_dict_deep_with_optional_list_and_union_list_elements(self):
        """Test that from_dict_deep deserializes Optional[list[T]] and list[A | B] inside unions."""
        from .prompt import FunctionCall, ImagePart, ImageURL, PromptMessage, TextPart, ToolCall

        msg = PromptMessage.from_dict_deep(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/img.png", "detail": "high"}},
                ],
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"q": "x"}'},
                    }
                ],
            }
        )

        self.assertIsInstance(msg.content, list)
        self.assertIsInstance(msg.content[0], TextPart)
        self.assertEqual(msg.content[0].text, "describe this")
        self.assertIsInstance(msg.content[1], ImagePart)
        self.assertIsInstance(msg.content[1].image_url, ImageURL)
        self.assertEqual(msg.content[1].image_url.url, "https://example.com/img.png")

        self.assertIsInstance(msg.tool_calls, list)
        self.assertIsInstance(msg.tool_calls[0], ToolCall)
        self.assertIsInstance(msg.tool_calls[0].function, FunctionCall)
        self.assertEqual(msg.tool_calls[0].function.name, "lookup")


if __name__ == "__main__":
    unittest.main()
