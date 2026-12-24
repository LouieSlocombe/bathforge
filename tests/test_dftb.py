"""Tests for forces from DFTB+ on atoms and on the point charges around them."""

import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from bathforge.dftb import DftbPlus, isolated_dftb
from bathforge.series import FloatArray
from bathforge.workers import EngineError

BOHR = 0.529177210903
"""Size of one bohr in angstrom."""
FORMALDEHYDE = np.array(
    [[0.0, 0.0, -0.61], [0.0, 0.0, 0.6], [0.94, 0.0, -1.19], [-0.94, 0.02, -1.21]]
)
CHARGES = np.array([0.417, 0.417, -0.834, 1.0])
PLACES = np.array([[0.0, 0.3, 2.6], [1.3, 0.0, 3.4], [0.4, 0.0, 3.3], [3.0, 2.0, -1.0]])
# AmberTools installs the 3OB parameters in the Conda environment.
INPUT = f"""
Geometry = GenFormat {{
4 C
C O H
1 1 0.0 0.0 -0.61
2 2 0.0 0.0 0.60
3 3 0.94 0.0 -1.19
4 3 -0.94 0.0 -1.21
}}
Hamiltonian = DFTB {{
  Scc = Yes
  SccTolerance = 1e-10
  ThirdOrderFull = Yes
  HubbardDerivs {{ C = -0.1492
    O = -0.1575
    H = -0.1857 }}
  HCorrection = Damping {{ Exponent = 4.0 }}
  MaxAngularMomentum {{ C = "p"
    O = "p"
    H = "s" }}
  SlaterKosterFiles = Type2FileNames {{
    Prefix = "{sys.prefix}/dat/slko/3ob-3-1/"
    Separator = "-"
    Suffix = ".skf" }}
}}
Options {{ WriteDetailedOut = No }}
ParserOptions {{ ParserVersion = 14 }}
"""


@pytest.fixture
def input_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Prepare a DFTB3 calculation of formaldehyde."""
    # DFTB+ writes files into the current directory.
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "input.hsd"
    path.write_text(INPUT)
    return path


@pytest.fixture
def engine(input_file: Path) -> Iterator[DftbPlus]:
    with DftbPlus(input_file, "output.txt") as calculation:
        yield calculation


def slope(energy: Callable[[FloatArray], float], places: FloatArray) -> FloatArray:
    """Return the derivative of an energy by central differences."""
    gradient, step = np.zeros_like(places), 1e-3
    for index in np.ndindex(*places.shape):
        shift = np.zeros_like(places)
        shift[index] = step
        change = energy(places + shift) - energy(places - shift)
        gradient[index] = change / (2.0 * step)
    return gradient


def test_forces_match_finite_differences(engine: DftbPlus) -> None:
    atoms, places = FORMALDEHYDE / BOHR, PLACES / BOHR
    result = engine.compute(atoms, CHARGES, places)
    by_atom = slope(lambda x: engine.compute(x, CHARGES, places).energy, atoms)
    by_charge = slope(lambda y: engine.compute(atoms, CHARGES, y).energy, places)
    assert np.abs(by_charge).max() > 5e-3
    assert result.gradient == pytest.approx(by_atom, abs=2e-6)
    assert result.charge_gradient == pytest.approx(by_charge, abs=2e-8)


def test_forces_and_charges_add_up_to_zero(engine: DftbPlus) -> None:
    result = engine.compute(FORMALDEHYDE / BOHR, CHARGES, PLACES / BOHR)
    total = result.gradient.sum(axis=0) + result.charge_gradient.sum(axis=0)
    assert total == pytest.approx(0.0, abs=1e-12)
    assert result.charges.sum() == pytest.approx(0.0, abs=1e-9)
    assert result.charges[1] < -0.2


def test_wrong_shapes_raise_and_close_the_calculation(input_file: Path) -> None:
    engine = DftbPlus(input_file, "output.txt")
    with pytest.raises(ValueError, match="4 atoms and 4 charges"), engine:
        engine.compute(FORMALDEHYDE[:3], CHARGES, PLACES)
    with pytest.raises(RuntimeError, match="closed"):
        engine.compute(FORMALDEHYDE / BOHR, CHARGES, PLACES / BOHR)


def test_the_number_of_charges_can_change(engine: DftbPlus) -> None:
    atoms, places = FORMALDEHYDE / BOHR, PLACES / BOHR
    few = engine.compute(atoms, CHARGES[:2], places[:2])
    engine.compute(atoms, CHARGES, places)
    again = engine.compute(atoms, CHARGES[:2], places[:2])
    assert again.energy == pytest.approx(few.energy, abs=1e-9)
    assert again.charge_gradient == pytest.approx(few.charge_gradient, abs=1e-8)


def test_closing_twice_keeps_the_next_calculation_open(input_file: Path) -> None:
    first = DftbPlus(input_file, "first.txt")
    first.close()
    with DftbPlus(input_file, "second.txt") as second:
        first.close()
        with pytest.raises(RuntimeError, match="closed"):
            first.compute(FORMALDEHYDE / BOHR, CHARGES, PLACES / BOHR)
        second.compute(FORMALDEHYDE / BOHR, CHARGES, PLACES / BOHR)


def test_a_failed_initialisation_does_not_block_the_next_run(input_file: Path) -> None:
    with patch("bathforge.dftb._load_library") as load:
        library = load.return_value
        library.dftbp_init.side_effect = OSError("initialisation failed")
        with pytest.raises(OSError, match="initialisation failed"):
            DftbPlus(input_file, "first.txt")
        library.dftbp_final.assert_not_called()

    with DftbPlus(input_file, "second.txt") as engine:
        assert engine.atoms == len(FORMALDEHYDE)


@pytest.mark.usefixtures("engine")
def test_a_second_calculation_needs_the_first_to_be_closed(input_file: Path) -> None:
    # Without this check, DFTB+ would stop the whole process.
    with pytest.raises(RuntimeError, match="close the other"):
        DftbPlus(input_file, "other.txt")


def test_isolated_calculations_work_side_by_side_and_outlive_a_failure(
    input_file: Path, tmp_path: Path
) -> None:
    atoms, places = FORMALDEHYDE / BOHR, PLACES / BOHR
    with DftbPlus(input_file, "output.txt") as engine:
        expected = engine.compute(atoms, CHARGES, places)
    with (
        isolated_dftb(input_file, tmp_path / "one") as one,
        isolated_dftb(input_file, tmp_path / "two") as two,
    ):
        assert two(atoms, CHARGES, places).energy == expected.energy
        with pytest.raises(EngineError, match="Atoms 2 and 1 too close together"):
            one(np.zeros_like(atoms), CHARGES, places)
        for compute in (one, two):
            result = compute(atoms, CHARGES, places)
            assert result.energy == pytest.approx(expected.energy, abs=1e-9)
            assert result.gradient == pytest.approx(expected.gradient, abs=1e-8)
    assert (tmp_path / "one" / "output.txt").exists()
