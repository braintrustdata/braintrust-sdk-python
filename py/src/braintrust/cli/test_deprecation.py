import shutil
import subprocess
import sysconfig

import pytest
from braintrust.logger import TEST_API_KEY


INSTALL_URL = "https://github.com/braintrustdata/bt#installation"
COMMANDS = [("eval", "bt eval"), ("push", "bt functions push")]


@pytest.fixture
def cli():
    executable = shutil.which("braintrust", path=sysconfig.get_path("scripts"))
    assert executable is not None
    return executable


@pytest.mark.parametrize(("command", "replacement"), COMMANDS)
def test_deprecated_command_help(cli, command, replacement):
    root_help = subprocess.run([cli, "--help"], capture_output=True, text=True, check=True)
    assert "(deprecated)" in next(line for line in root_help.stdout.splitlines() if line.split()[:1] == [command])

    result = subprocess.run([cli, command, "--help"], capture_output=True, text=True, check=True)
    assert result.stderr == ""
    assert f"braintrust {command} is deprecated" in result.stdout
    assert replacement in result.stdout
    assert INSTALL_URL in result.stdout


@pytest.mark.parametrize(("command", "replacement"), COMMANDS)
@pytest.mark.parametrize("file_exists", [True, False])
def test_deprecated_command_warns_on_stderr(cli, command, replacement, file_exists, tmp_path):
    path = tmp_path / "eval_empty.py"
    if file_exists:
        path.touch()
    args = (
        ["--no-send-logs", "--terminate-on-failure", path.name]
        if command == "eval"
        else ["--api-key", TEST_API_KEY, path.name]
    )
    result = subprocess.run([cli, command, *args], cwd=tmp_path, capture_output=True, text=True, check=False)

    assert result.returncode == (0 if file_exists else 1), result.stderr
    warning = result.stderr.splitlines()[0]
    assert warning.startswith(f"Warning: braintrust {command} is deprecated.")
    assert replacement in warning
    assert INSTALL_URL in warning
    assert warning == f"Warning: braintrust {command} is deprecated. Use {replacement}. Install bt: {INSTALL_URL}"
    assert result.stderr.count("Warning:") == 1
    assert INSTALL_URL not in result.stdout
