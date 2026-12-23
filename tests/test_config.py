"""Tests for stage settings independent of the simulation and analysis."""

import math
from pathlib import Path

import pytest

from bathforge.config import (
    DynamicsConfig,
    dump_config,
    load_config,
    load_spectra_config,
)

ANALYSIS = """\
[analysis]
files = ["série 1.h5", "série 2.h5"]
temperature = 300
output = "results"
"""


def test_moving_a_saved_config_preserves_its_paths(tmp_path: Path) -> None:
    path = tmp_path / "bath.toml"
    path.write_text(
        ANALYSIS + '[spectra]\nbaths = "results"\noutput = "spectra"\n'
        'hamiltonian = "h.json"\nsamples = 10\ndisorder = [10, 2.5]\n'
    )
    analysis = load_config(path)
    spectra = load_spectra_config(path)
    assert analysis.files == (tmp_path / "série 1.h5", tmp_path / "série 2.h5")
    assert spectra.hamiltonian == tmp_path / "h.json"
    assert spectra.disorder == (10.0, 2.5)

    analysis.output.mkdir()
    saved = analysis.output / "config.toml"
    saved.write_text(dump_config(analysis) + dump_config(spectra))
    assert load_config(saved) == analysis
    assert load_spectra_config(saved) == spectra


@pytest.mark.parametrize("value", ["2", "[2, true]", "[[2]]"])
def test_arrays_require_a_list_of_the_declared_type(tmp_path: Path, value: str) -> None:
    path = tmp_path / "bath.toml"
    path.write_text(ANALYSIS + f"strides = {value}\n")
    with pytest.raises(ValueError, match="wrong type of value for strides"):
        load_config(path)


@pytest.mark.parametrize("value", ["nan", "+inf", "-inf", "1e500"])
def test_nonfinite_settings_are_rejected_in_other_tables(
    tmp_path: Path, value: str
) -> None:
    path = tmp_path / "bath.toml"
    path.write_text(
        ANALYSIS + '[spectra]\nbaths = "results"\noutput = "spectra"\n'
        f"broadening = {value}\n"
    )
    with pytest.raises(ValueError, match="broadening must be finite"):
        load_config(path)


def test_nonfinite_array_entries_are_rejected_from_python(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="restraints must be finite"):
        DynamicsConfig(
            system=tmp_path / "system.xml",
            structure=tmp_path / "system.cif",
            output=tmp_path,
            temperature=300,
            duration=100,
            save_every=10,
            checkpoint_every=50,
            restraints=(10, math.nan),
        )
