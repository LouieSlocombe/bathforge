"""Tests for the package version and command-line interface."""

import sys
from importlib.metadata import version
from pathlib import Path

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


def test_dynamics_explains_the_optional_dependency(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "bath.toml"
    path.write_text(
        '[dynamics]\nsystem = "system.xml"\nstructure = "system.cif"\noutput = "md"\n'
        "temperature = 300\nduration = 100\nsave_every = 10\ncheckpoint_every = 50\n"
    )
    monkeypatch.delitem(sys.modules, "bathforge.dynamics", raising=False)
    monkeypatch.setitem(sys.modules, "openmm", None)
    assert main(["dynamics", str(path)]) == 1
    assert "dynamics needs OpenMM" in capsys.readouterr().err
