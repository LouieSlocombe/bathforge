"""Tests for the package version and command-line interface."""

from importlib.metadata import version

import pytest

from bathforge import __version__
from bathforge.__main__ import main


def test_version_matches_distribution_metadata() -> None:
    assert __version__ == version("bathforge")


def test_cli_displays_help_by_default(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # CI sets FORCE_COLOR, which puts color codes inside the help text.
    monkeypatch.setenv("NO_COLOR", "1")
    assert main([]) == 0
    assert "usage: bathforge" in capsys.readouterr().out


def test_cli_reports_its_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out == f"{__version__}\n"


def test_cli_suggests_the_closest_stage(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["analyze"])

    assert exit_info.value.code == 2
    assert "maybe you meant 'analyse'" in capsys.readouterr().err
