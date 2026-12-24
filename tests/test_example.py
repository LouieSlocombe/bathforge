"""Run the commands of the example, except the excitation energies of most frames."""

import runpy
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from bathforge.__main__ import main
from bathforge.frames import read_frames

EXAMPLE = Path(__file__).parents[1] / "examples" / "two_pigments"


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], Any]:
    """Copy the example, go there, and return a function that runs a script."""
    directory = tmp_path / "pair"
    shutil.copytree(EXAMPLE, directory)
    monkeypatch.chdir(directory)
    return lambda name: runpy.run_path(name)["main"]()


# PySCF leaves temporary files for the garbage collector to close.
@pytest.mark.filterwarnings("ignore::ResourceWarning")
def test_the_first_frames_of_the_example_match_the_supplied_ones(
    run: Callable[[str], Any],
) -> None:
    settings = Path("example.toml")
    text = settings.read_text()
    for name in ("duration = 40000.0", "checkpoint_every = 4000.0"):
        assert name in text
        text = text.replace(name, f"{name.split()[0]} = 100.0")
    settings.write_text(text)
    run("prepare.py")
    assert main(["dynamics", "example.toml"]) == 0
    run("excite.py")
    [found], [expected] = read_frames(["frames.h5"]), read_frames(["reference.h5"])
    assert found.sites == expected.sites == ("A", "B")
    assert found.times.tolist() == [20.0, 40.0, 60.0, 80.0, 100.0]
    tolerances = {"energies": 0.5, "dipoles": 1e-3, "couplings": 0.05}
    for name, tolerance in tolerances.items():
        values, first = found.quantities[name], expected.quantities[name][:5]
        if name == "dipoles" and values[0, 0, 0] @ first[0, 0, 0] < 0.0:
            # All dipoles share one sign, which depends on the computer.
            values = -values
        assert values == pytest.approx(first, abs=tolerance)
    assert run("check.py") == 0


def test_the_supplied_frames_give_the_expected_results(
    run: Callable[[str], Any], capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.copy("reference.h5", "frames.h5")
    assert main(["analyse", "example.toml"]) == 0
    assert main(["spectra", "example.toml"]) == 0
    run("transfer.py")
    [warning] = [w for w in capsys.readouterr().err.splitlines() if "warning" in w]
    assert "B: using 50% of each trajectory changes J by 10%" in warning
    assert run("check.py") == 0
    table = capsys.readouterr().out
    assert "WRONG" not in table
    assert table.count("missing") == 1
    assert "population_1000" in table
    expected = Path("expected.toml")
    expected.write_text(expected.read_text().replace("value = 119.8", "value = 110.0"))
    assert run("check.py") == 1
    assert capsys.readouterr().out.count("WRONG") == 1
