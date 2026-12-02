from typing import TYPE_CHECKING

import braintrust
from braintrust import logger
from typing_extensions import assert_type


if TYPE_CHECKING:

    def check_root_resources(
        experiment: braintrust.Experiment,
        dataset: braintrust.Dataset,
        project: braintrust.Project,
        prompt: braintrust.Prompt,
    ) -> None:
        assert_type(experiment, logger.Experiment)
        assert_type(dataset, logger.Dataset)
        assert_type(project, logger.Project)
        assert_type(prompt, logger.Prompt)
        experiment.fetch()
        dataset.fetch()


def test_root_resource_classes() -> None:
    assert braintrust.Experiment is logger.Experiment
    assert braintrust.Dataset is logger.Dataset
    assert braintrust.Project is logger.Project
    assert braintrust.Prompt is logger.Prompt
