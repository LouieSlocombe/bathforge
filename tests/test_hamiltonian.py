"""Tests for the exciton Hamiltonian and its use in spectra and HEOM."""

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from qutip.solver.heom import HEOMSolver

from bathforge.export import Bath, qutip_system, read_bath, write_bath
from bathforge.frames import FrameData
from bathforge.hamiltonian import (
    DipoleWarning,
    ExcitonHamiltonian,
    OutdatedWarning,
    build_hamiltonian,
    hamiltonian_from_frames,
    read_hamiltonian,
    write_hamiltonian,
)
from bathforge.models import DrudeLorentz, Fit, evaluate
from bathforge.spectra import exciton_spectrum
from bathforge.units import BOLTZMANN

GRID = np.arange(0.0, 4000.0, 2.0)
DIPOLES = {"A": [5.0, 0.0, 0.0], "B": [0.0, 4.0, 0.0]}


def drude_bath(lam: float, energy: float = 12500.0) -> Bath:
    """Return a site with an overdamped bath, as the analysis would save it."""
    term = DrudeLorentz(lam, 53.0)
    return Bath(
        evaluate([term], GRID),
        300.0,
        fit=Fit((term,), (), lam, 0.0),
        metadata={"mean_gap": energy, "mean_gap_error": 8.0, "inputs": {"a.csv": "0"}},
    )


@pytest.fixture
def baths() -> dict[str, Bath]:
    """Return two sites with equal energies and different baths."""
    return {"A": drude_bath(100.0), "B": drude_bath(20.0)}


def test_saved_results_give_a_spectrum_and_a_heom_run(
    baths: dict[str, Bath], tmp_path: Path
) -> None:
    for name, bath in baths.items():
        write_bath(bath, tmp_path / name)
    saved = {name: read_bath(tmp_path / name) for name in "AB"}
    built = build_hamiltonian(
        saved, {("B", "A"): 20.0}, DIPOLES, {"source": "test"}, {("A", "B"): 1.5}
    )
    write_hamiltonian(built, tmp_path / "hamiltonian.json")
    hamiltonian = read_hamiltonian(tmp_path / "hamiltonian.json")
    assert hamiltonian.sites == ("A", "B")
    assert hamiltonian.matrix.tolist() == [[12500.0, 20.0], [20.0, 12500.0]]
    assert hamiltonian.energy_errors is not None
    assert hamiltonian.energy_errors.tolist() == [8.0, 8.0]
    assert hamiltonian.coupling_errors is not None
    assert hamiltonian.coupling_errors.tolist() == [[0.0, 1.5], [1.5, 0.0]]
    assert hamiltonian.metadata["source"] == "test"
    assert hamiltonian.metadata["sites"]["A"]["inputs"] == {"a.csv": "0"}

    densities = [bath.density for bath in saved.values()]
    result = exciton_spectrum(densities, 300.0, hamiltonian.matrix, hamiltonian.dipoles)
    area = np.trapezoid(result.absorption, result.energy)
    assert area == pytest.approx(5.0**2 + 4.0**2, rel=1e-6)

    system, environments = qutip_system(hamiltonian, saved)
    expanded = [(e.approximate("matsubara", Nk=1), q) for e, q in environments]
    state, _ = HEOMSolver(system, expanded, max_depth=5).steady_state()
    populations = state.diag()
    # HEOM relaxes the bath of each site, so vertical energies are the right input:
    # equal ones give populations that follow the reorganisation energies. The weak
    # coupling and the short expansion change the ratio by less than 1%.
    expected = math.exp((100.0 - 20.0) / (BOLTZMANN * 300.0))
    assert populations[0] / populations[1] == pytest.approx(expected, rel=0.03)


def test_relaxed_energies_leave_out_the_reorganisation_energy(
    baths: dict[str, Bath],
) -> None:
    hamiltonian = build_hamiltonian(baths, {("A", "B"): 20.0}, DIPOLES)
    lams = [bath.density.reorganisation_energy for bath in baths.values()]
    relaxed = hamiltonian.relaxed(baths)
    assert np.diag(relaxed) == pytest.approx(12500.0 - np.array(lams))
    assert relaxed[0, 1] == 20.0
    with pytest.raises(ValueError, match="sites A, B, but the other data have B, A"):
        hamiltonian.relaxed(dict(reversed(baths.items())))


@pytest.mark.parametrize(
    ("inputs", "cause"),
    [({"b.csv": "1"}, "files have changed"), ({"moved.csv": "0"}, "are the same")],
)
def test_energies_that_no_longer_match_give_a_warning(
    baths: dict[str, Bath], inputs: dict[str, str], cause: str
) -> None:
    hamiltonian = build_hamiltonian(baths, {("A", "B"): 20.0}, DIPOLES)
    changed = {**baths["B"].metadata, "mean_gap": 14500.0, "inputs": inputs}
    later = {**baths, "B": replace(baths["B"], metadata=changed)}
    message = f"energies for B up to 2000 .* {cause}.* build_hamiltonian"
    with pytest.warns(OutdatedWarning, match=message):
        hamiltonian.relaxed(later)
    with pytest.warns(OutdatedWarning, match=message):
        qutip_system(hamiltonian, later)
    build_hamiltonian(later, {("A", "B"): 20.0}, DIPOLES).relaxed(later)
    # Energies from elsewhere have nothing to be compared with.
    replace(hamiltonian, metadata={}).relaxed(later)


def test_energies_can_be_set_on_purpose(baths: dict[str, Bath], tmp_path: Path) -> None:
    hamiltonian = build_hamiltonian(baths, {("A", "B"): 20.0}, DIPOLES)
    chosen = hamiltonian.with_energies({"B": 13000.0}, "fit to a spectrum")
    write_hamiltonian(chosen, tmp_path / "chosen.json")
    saved = read_hamiltonian(tmp_path / "chosen.json")
    saved.check_baths(baths)
    assert saved.energies.tolist() == [12500.0, 13000.0]
    assert saved.energy_errors is None
    assert saved.metadata["energies_from"] == {"B": "fit to a spectrum"}
    # The other site still follows its bath.
    moved = replace(baths["A"], metadata={**baths["A"].metadata, "mean_gap": 12000.0})
    with pytest.warns(OutdatedWarning, match="energies for A up to 500"):
        saved.check_baths({**baths, "A": moved})
    both = saved.with_energies({"A": 12100.0}, "published value")
    both.check_baths({**baths, "A": moved})
    assert set(both.metadata["energies_from"]) == {"A", "B"}
    with pytest.raises(ValueError, match="no site called C"):
        hamiltonian.with_energies({"C": 1.0}, "guess")


def test_heom_needs_fits_in_the_same_order(baths: dict[str, Bath]) -> None:
    hamiltonian = build_hamiltonian(baths, {("A", "B"): 20.0}, DIPOLES)
    with pytest.raises(ValueError, match="names and order"):
        qutip_system(hamiltonian, dict(reversed(baths.items())))
    bare = Bath(baths["B"].density, 300.0, metadata=baths["B"].metadata)
    with pytest.raises(ValueError, match="bath of B has no fit"):
        qutip_system(hamiltonian, {**baths, "B": bare})


@pytest.mark.parametrize(
    ("couplings", "dipoles", "message"),
    [
        ({}, DIPOLES, "coupling of A and B is missing"),
        ({("A", "C"): 1.0}, DIPOLES, "no pair of sites A and C"),
        ({("A", "A"): 1.0}, DIPOLES, "no pair of sites A and A"),
        ({("A", "B"): 1.0, ("B", "A"): 2.0}, DIPOLES, "given twice"),
        ({("A", "B"): 1.0}, {"A": [1.0, 0.0, 0.0]}, "dipoles are for A, but"),
        ({("A", "B"): 1.0}, {"A": [1.0, 0.0], "B": [1.0, 0.0]}, "dipoles of shape"),
    ],
)
def test_incomplete_data_are_rejected(
    baths: dict[str, Bath],
    couplings: dict[tuple[str, str], float],
    dipoles: dict[str, list[float]],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        build_hamiltonian(baths, couplings, dipoles)


def test_inconsistent_arrays_are_rejected(tmp_path: Path) -> None:
    energies, dipoles = np.zeros(2), np.zeros((2, 3))
    with pytest.raises(ValueError, match="symmetric"):
        ExcitonHamiltonian(("A", "B"), energies, np.eye(2), dipoles)
    with pytest.raises(ValueError, match="own name"):
        ExcitonHamiltonian(("A", "A"), energies, np.zeros((2, 2)), dipoles)
    path = tmp_path / "other.json"
    path.write_text(json.dumps({"sites": ["A"]}))
    with pytest.raises(ValueError, match="not a Hamiltonian"):
        read_hamiltonian(path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"energies": None}, "missing or invalid data"),
        ({"couplings": [[0.0, 1.0], [1.0]]}, "missing or invalid data"),
        ({"sites": 2}, "missing or invalid data"),
        ({"energies": [math.nan, 1.0]}, "finite energies"),
        ({"metadata": None}, "missing or invalid data"),
    ],
)
def test_damaged_files_are_explained(
    baths: dict[str, Bath], tmp_path: Path, change: dict[str, object], message: str
) -> None:
    path = tmp_path / "hamiltonian.json"
    write_hamiltonian(build_hamiltonian(baths, {("A", "B"): 20.0}, DIPOLES), path)
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(ValueError, match=rf"hamiltonian\.json.*{message}"):
        read_hamiltonian(path)


def make_frames(
    trajectory: str, frames: int, rng: np.random.Generator, wobble: float = 0.02
) -> FrameData:
    """Return frames of two coupled sites, with signs as in a calculation per frame."""
    energies = rng.normal((12500.0, 12400.0), 100.0, (frames, 2))
    dipoles = np.array(list(DIPOLES.values())) + rng.normal(0.0, wobble, (frames, 2, 3))
    couplings = np.zeros((frames, 2, 2))
    couplings[:, 0, 1] = couplings[:, 1, 0] = rng.normal(-60.0, 4.0, frames)
    signs = rng.choice([-1.0, 1.0], (frames, 2))
    signs[0] = 1.0
    return FrameData(
        trajectory,
        ("A", "B"),
        5.0 * np.arange(frames),
        energies[:, :, np.newaxis],
        (dipoles * signs[:, :, np.newaxis])[:, :, np.newaxis],
        couplings * signs[:, :, np.newaxis] * signs[:, np.newaxis, :],
    )


def test_frames_with_any_signs_give_mean_couplings_and_dipoles(
    baths: dict[str, Bath],
) -> None:
    rng = np.random.default_rng(3)
    data = [make_frames("one", 3000, rng), make_frames("two", 2000, rng)]
    built = hamiltonian_from_frames(baths, data, {"source": "test"})
    assert built.energies.tolist() == [12500.0, 12500.0]
    assert built.couplings[0, 1] == pytest.approx(-60.0, abs=0.3)
    assert built.dipoles == pytest.approx(np.array(list(DIPOLES.values())), abs=2e-3)
    # Independent frames have a known error of the mean.
    assert built.coupling_errors is not None
    assert built.coupling_errors[0, 1] == pytest.approx(4.0 / 5000**0.5, rel=0.4)
    assert built.dipole_errors is not None
    assert built.dipole_errors == pytest.approx(0.02 / 5000**0.5, rel=0.6)
    deviations = np.array(built.metadata["coupling_deviations"])
    assert deviations == pytest.approx(4.0 * (1.0 - np.eye(2)), abs=0.2)
    assert built.metadata["trajectories"] == ["one", "two"]
    assert (built.metadata["frames"], built.metadata["source"]) == (5000, "test")
    # Another choice of signs changes the signs of the result, but no spectrum.
    other = [replace(d, dipoles=-d.quantities["dipoles"]) for d in data]
    flipped = hamiltonian_from_frames(baths, other)
    assert flipped.couplings == pytest.approx(built.couplings)
    assert flipped.dipoles == pytest.approx(-built.dipoles)


def test_a_missing_dipole_also_hides_the_sign_of_its_couplings(
    baths: dict[str, Bath],
) -> None:
    data = make_frames("one", 1000, np.random.default_rng(4))
    dipoles, couplings = (data.quantities[n].copy() for n in ("dipoles", "couplings"))
    dipoles[:40, 0] = np.nan
    couplings[30:60] = np.nan
    lost = replace(data, dipoles=dipoles, couplings=couplings)
    with pytest.raises(ValueError, match="60 of 1000 frames have no coupling for A an"):
        hamiltonian_from_frames(baths, [lost])
    first, second = (
        hamiltonian_from_frames(baths, [part], max_missing=0.06).couplings
        for part in (lost, data.without_start(300.0))
    )
    assert np.abs(first) == pytest.approx(np.abs(second))
    dipoles[:] = np.nan
    with pytest.raises(ValueError, match="1000 of 1000 frames have no dipole for A,"):
        hamiltonian_from_frames(baths, [replace(data, dipoles=dipoles)])


def test_dipoles_that_change_direction_are_reported(baths: dict[str, Bath]) -> None:
    data = make_frames("one", 1000, np.random.default_rng(5))
    dipoles = data.quantities["dipoles"].copy()
    # A turn by 100 degrees keeps (sin(50 deg) / radians(50))^2 = 77% of the strength.
    angles = np.radians(np.linspace(0.0, 100.0, 1000))
    dipoles[:, 0, 0] = 5.0 * np.stack([np.cos(angles), np.sin(angles), 0 * angles], 1)
    with pytest.warns(DipoleWarning, match="dipole of A has only 77% of the mean"):
        built = hamiltonian_from_frames(baths, [replace(data, dipoles=dipoles)])
    assert np.linalg.norm(built.dipoles[0]) == pytest.approx(5.0 * 0.77**0.5, rel=0.01)


def test_frames_that_do_not_fit_the_baths_are_rejected(baths: dict[str, Bath]) -> None:
    data = make_frames("one", 100, np.random.default_rng(6))
    lopsided = data.quantities["couplings"].copy()
    lopsided[:, 1, 0] = 0.0
    for changed, message in (
        ([], "at least one trajectory"),
        ([replace(data, sites=("B", "A"))], "one has sites B, A, but the baths have"),
        ([replace(data, couplings=None)], "one needs couplings, and the dipole"),
        ([replace(data, dipoles=None)], "one needs couplings, and the dipole"),
        ([replace(data, couplings=lopsided)], "not symmetric"),
    ):
        with pytest.raises(ValueError, match=message):
            hamiltonian_from_frames(baths, changed)
