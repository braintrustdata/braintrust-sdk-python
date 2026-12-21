"""Tests for framework2 module, specifically metadata and tags support."""

import importlib.util
from unittest.mock import MagicMock, call, patch

import pytest

from .api._transport import Transport
from .framework import _set_lazy_load
from .framework2 import ProjectIdCache, global_, projects
from .logger import TEST_API_KEY, login_to_state


# Check if pydantic is available
HAS_PYDANTIC = importlib.util.find_spec("pydantic") is not None


def test_project_id_cache_uses_generated_project_registration():
    mock_state = login_to_state(api_key=TEST_API_KEY)
    mock_state.api_client = MagicMock()
    mock_state.api_client.return_value.transport = Transport()
    mock_state.app_conn = MagicMock()
    mock_state.org_name = "test-org"
    mock_state.api_client.return_value.projects.post_project.return_value = {
        "id": "generated-project-id",
        "name": "test-project",
    }
    with patch("braintrust.logger._state", mock_state):
        project_id = ProjectIdCache().get_by_name("test-project")

    assert project_id == "generated-project-id"
    mock_state.api_client.return_value.projects.post_project.assert_called_once_with(
        body={"name": "test-project", "org_name": "test-org"}
    )
    mock_state.app_conn.assert_not_called()


def test_project_id_cache_creates_the_project_in_its_project_group():
    mock_state = login_to_state(api_key=TEST_API_KEY)
    mock_state.api_client = MagicMock()
    mock_state.api_client.return_value.transport = Transport()
    mock_state.org_name = "test-org"
    mock_state.api_client.return_value.projects.post_project.return_value = {
        "id": "generated-project-id",
        "name": "test-project",
    }
    project = projects.create("test-project", project_group_name="my-group")
    project_ids = ProjectIdCache()
    with patch("braintrust.logger._state", mock_state):
        project_ids.get_by_name("test-project")
        project_id = project_ids.get(project)

    assert project_id == "generated-project-id"
    assert mock_state.api_client.return_value.projects.post_project.call_args_list == [
        call(body={"name": "test-project", "org_name": "test-org"}),
        call(body={"name": "test-project", "org_name": "test-org", "project_group_name": "my-group"}),
    ]


def test_project_id_cache_omits_project_group_name_when_unspecified():
    mock_state = login_to_state(api_key=TEST_API_KEY)
    mock_state.api_client = MagicMock()
    mock_state.api_client.return_value.transport = Transport()
    mock_state.org_name = "test-org"
    mock_state.api_client.return_value.projects.post_project.return_value = {
        "id": "generated-project-id",
        "name": "test-project",
    }
    with patch("braintrust.logger._state", mock_state):
        ProjectIdCache().get(projects.create("test-project"))

    mock_state.api_client.return_value.projects.post_project.assert_called_once_with(
        body={"name": "test-project", "org_name": "test-org"}
    )


class TestCodeFunctionMetadata:
    """Tests for CodeFunction metadata support."""

    def test_code_function_with_metadata(self):
        project = projects.create("test-project")
        metadata = {"version": "1.0", "author": "test"}

        tool = project.tools.create(
            handler=lambda x: x,
            name="test-tool",
            parameters=None,
            metadata=metadata,
        )

        assert tool.metadata == metadata
        assert tool.name == "test-tool"
        assert tool.slug == "test-tool"

    def test_code_function_without_metadata(self):
        project = projects.create("test-project")

        tool = project.tools.create(
            handler=lambda x: x,
            name="test-tool",
            parameters=None,
        )

        assert tool.metadata is None


class TestCodePromptMetadata:
    """Tests for CodePrompt metadata support."""

    def test_code_prompt_with_metadata(self):
        project = projects.create("test-project")
        metadata = {"category": "greeting", "priority": "high"}

        prompt = project.prompts.create(
            name="test-prompt",
            prompt="Hello {{name}}",
            model="gpt-4",
            metadata=metadata,
        )

        assert prompt.metadata == metadata
        assert prompt.name == "test-prompt"

    def test_code_prompt_without_metadata(self):
        project = projects.create("test-project")

        prompt = project.prompts.create(
            name="test-prompt",
            prompt="Hello {{name}}",
            model="gpt-4",
        )

        assert prompt.metadata is None

    def test_code_prompt_to_function_definition_includes_metadata(self, mock_project_ids):
        project = projects.create("test-project")
        metadata = {"version": "2.0", "tag": "production"}

        prompt = project.prompts.create(
            name="test-prompt",
            prompt="Hello {{name}}",
            model="gpt-4",
            metadata=metadata,
        )

        func_def = prompt.to_function_definition(None, mock_project_ids)

        assert func_def["metadata"] == metadata
        assert func_def["name"] == "test-prompt"
        assert func_def["project_id"] == "project-123"

    def test_code_prompt_to_function_definition_excludes_metadata_when_none(self, mock_project_ids):
        project = projects.create("test-project")

        prompt = project.prompts.create(
            name="test-prompt",
            prompt="Hello {{name}}",
            model="gpt-4",
        )

        func_def = prompt.to_function_definition(None, mock_project_ids)

        assert "metadata" not in func_def


class TestScorerMetadata:
    """Tests for Scorer metadata support."""

    @pytest.mark.skipif(not HAS_PYDANTIC, reason="pydantic not installed")
    def test_code_scorer_with_metadata(self):
        from pydantic import BaseModel

        class ScorerInput(BaseModel):
            output: str
            expected: str

        project = projects.create("test-project")
        metadata = {"type": "accuracy", "version": "1.0"}

        def my_scorer(output: str, expected: str) -> float:
            return 1.0 if output == expected else 0.0

        scorer = project.scorers.create(
            handler=my_scorer,
            name="test-scorer",
            parameters=ScorerInput,
            metadata=metadata,
        )

        assert scorer.metadata == metadata
        assert scorer.name == "test-scorer"

    def test_llm_scorer_with_metadata(self):
        project = projects.create("test-project")
        metadata = {"type": "llm_classifier", "version": "2.0"}

        scorer = project.scorers.create(
            name="llm-scorer",
            prompt="Is this correct?",
            model="gpt-4",
            use_cot=True,
            choice_scores={"yes": 1.0, "no": 0.0},
            metadata=metadata,
        )

        assert scorer.metadata == metadata
        assert scorer.name == "llm-scorer"


class TestClassifierFunctionPush:
    """Tests for classifier function push registration."""

    def test_code_classifier_registers_as_code_function(self):
        project = projects.create("test-project")

        def classify(output: str):
            return {"name": "category", "id": output}

        classifier = project.classifiers.create(
            handler=classify,
            name="test-classifier",
        )

        assert classifier.type_ == "classifier"
        assert classifier.name == "test-classifier"
        assert classifier.slug == "test-classifier"
        assert project._publishable_code_functions == [classifier]

    def test_lazy_code_classifier_registration_uses_functions_registry(self):
        global_.functions.clear()
        global_.prompts.clear()
        global_.parameters.clear()

        try:
            with _set_lazy_load(True):
                project = projects.create("test-project")

                def classify(output: str):
                    return {"name": "category", "id": output}

                classifier = project.classifiers.create(
                    handler=classify,
                    name="test-classifier",
                )

                assert global_.functions == [classifier]
                assert global_.functions[0].type_ == "classifier"
        finally:
            global_.functions.clear()
            global_.prompts.clear()
            global_.parameters.clear()


class TestCodeFunctionTags:
    """Tests for CodeFunction tags support."""

    def test_code_function_with_tags(self):
        project = projects.create("test-project")
        tags = ["production", "v1"]

        tool = project.tools.create(
            handler=lambda x: x,
            name="test-tool",
            parameters=None,
            tags=tags,
        )

        assert tool.tags == tags

    def test_code_function_without_tags(self):
        project = projects.create("test-project")

        tool = project.tools.create(
            handler=lambda x: x,
            name="test-tool",
            parameters=None,
        )

        assert tool.tags is None


class TestCodePromptTags:
    """Tests for CodePrompt tags support."""

    def test_code_prompt_with_tags(self):
        project = projects.create("test-project")
        tags = ["greeting", "v2"]

        prompt = project.prompts.create(
            name="test-prompt",
            prompt="Hello {{name}}",
            model="gpt-4",
            tags=tags,
        )

        assert prompt.tags == tags

    def test_code_prompt_without_tags(self):
        project = projects.create("test-project")

        prompt = project.prompts.create(
            name="test-prompt",
            prompt="Hello {{name}}",
            model="gpt-4",
        )

        assert prompt.tags is None

    def test_code_prompt_to_function_definition_includes_tags(self, mock_project_ids):
        project = projects.create("test-project")
        tags = ["production", "scorer"]

        prompt = project.prompts.create(
            name="test-prompt",
            prompt="Hello {{name}}",
            model="gpt-4",
            tags=tags,
        )

        func_def = prompt.to_function_definition(None, mock_project_ids)

        assert func_def["tags"] == ["production", "scorer"]

    def test_code_prompt_to_function_definition_excludes_tags_when_none(self, mock_project_ids):
        project = projects.create("test-project")

        prompt = project.prompts.create(
            name="test-prompt",
            prompt="Hello {{name}}",
            model="gpt-4",
        )

        func_def = prompt.to_function_definition(None, mock_project_ids)

        assert "tags" not in func_def


class TestScorerTags:
    """Tests for Scorer tags support."""

    @pytest.mark.skipif(not HAS_PYDANTIC, reason="pydantic not installed")
    def test_code_scorer_with_tags(self):
        from pydantic import BaseModel

        class ScorerInput(BaseModel):
            output: str
            expected: str

        project = projects.create("test-project")
        tags = ["accuracy", "v1"]

        def my_scorer(output: str, expected: str) -> float:
            return 1.0 if output == expected else 0.0

        scorer = project.scorers.create(
            handler=my_scorer,
            name="test-scorer",
            parameters=ScorerInput,
            tags=tags,
        )

        assert scorer.tags == tags

    def test_llm_scorer_with_tags(self):
        project = projects.create("test-project")
        tags = ["classifier", "v2"]

        scorer = project.scorers.create(
            name="llm-scorer",
            prompt="Is this correct?",
            model="gpt-4",
            use_cot=True,
            choice_scores={"yes": 1.0, "no": 0.0},
            tags=tags,
        )

        assert scorer.tags == tags


@pytest.mark.skipif(not HAS_PYDANTIC, reason="pydantic not installed")
def test_project_parameters_create_serializes_defaults():
    from pydantic import BaseModel

    class PrefixParam(BaseModel):
        value: str = "hello"

    class RequiredParam(BaseModel):
        value: str

    project = projects.create("test-project")
    project.parameters.create(
        name="test-parameters",
        schema={
            "prefix": PrefixParam,
            "model": {
                "type": "model",
                "default": "gpt-5-mini",
            },
            "main": {
                "type": "prompt",
                "default": {
                    "prompt": {
                        "type": "chat",
                        "messages": [{"role": "user", "content": "{{input}}"}],
                    },
                    "options": {
                        "model": "gpt-5-mini",
                    },
                },
            },
            "required_text": RequiredParam,
        },
    )

    mock_project_ids = MagicMock(spec=ProjectIdCache)
    mock_project_ids.get.return_value = "project-123"

    parameters = project._publishable_parameters
    assert len(parameters) == 1

    func_def = parameters[0].to_function_definition(None, mock_project_ids)

    assert func_def["function_type"] == "parameters"
    assert func_def["function_data"]["type"] == "parameters"
    assert func_def["function_data"]["data"] == {
        "prefix": "hello",
        "model": "gpt-5-mini",
        "main": {
            "prompt": {
                "type": "chat",
                "messages": [{"role": "user", "content": "{{input}}"}],
            },
            "options": {
                "model": "gpt-5-mini",
            },
        },
    }
    assert func_def["function_data"]["__schema"]["properties"]["model"]["x-bt-type"] == "model"
    assert "required_text" not in func_def["function_data"]["data"]
