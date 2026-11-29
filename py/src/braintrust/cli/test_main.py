import sys

import pytest

from .__main__ import main


def test_install_is_not_a_cli_subcommand(monkeypatch, capsys):
    monkeypatch.setattr(sys, "path", sys.path.copy())

    with pytest.raises(SystemExit) as exc:
        main(["install"])

    assert exc.value.code == 2
    assert "invalid choice: 'install'" in capsys.readouterr().err
