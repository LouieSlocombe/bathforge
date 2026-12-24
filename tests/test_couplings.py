"""Tests for couplings from transition charges."""

import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from openmm import app, unit
from pyscf import gto, scf, tdscf
from pyscf.scf import jk
from scipy.spatial.transform import Rotation

from bathforge.couplings import (
    SOLVENT,
    Screening,
    TransitionCharges,
    pigment_couplings,
    pigment_dipoles,
)
from bathforge.pigments import BACTERIOCHLOROPHYLL_A, fit_transition_charges
from bathforge.series import FloatArray

DEBYE = 1e-18
"""One debye in statcoulomb centimetre."""
CHARGE = 4.80320471e-10
"""Elementary charge in statcoulomb."""
ERG = 1.0 / (6.62607015e-27 * 2.99792458e10)
"""One erg in cm^-1."""
VACUUM = Screening(1.0)
FMO = """
-10.78   0.47  -0.57   0.60  -1.67  -0.68  -0.01
  3.19   0.75   0.16   0.97   0.54   0.07
 -7.36  -0.02  -0.85   0.16   0.22
 -7.44  -1.70  -6.28  -0.16
  7.87   0.20   0.52
  3.64  -0.48
 -0.75
"""
"""Couplings in meV of pigments 1 to 8 in the crystal structure 3ENI of the FMO complex.

They are the upper triangle of Table 3 in Olbrich et al., doi:10.1021/jp202619a, who
scaled their transition charges to 6.3 D and used the same screening as `SOLVENT`.
"""


def pigment(rng: np.random.Generator) -> tuple[TransitionCharges, FloatArray]:
    """Return charges and positions in angstrom of a made-up flat molecule."""
    positions = rng.uniform(-4.0, 4.0, (12, 3)) * [1.0, 1.0, 0.1]
    charges = 0.05 * positions[:, 0] + rng.normal(0.0, 0.03, 12)
    charges -= charges.mean()
    length = CHARGE * 1e-8 / DEBYE * float(np.linalg.norm(charges @ positions))
    names = tuple(f"C{index}" for index in range(12))
    return TransitionCharges(names, charges, length), positions


def tumbling(
    rng: np.random.Generator, positions: Sequence[FloatArray], frames: int
) -> list[FloatArray]:
    """Turn and move a rigid complex at random in each frame."""
    turns = Rotation.random(frames, rng).as_matrix()
    shifts = rng.uniform(-50.0, 50.0, (frames, 1, 3))
    return [x @ turns + shifts for x in positions]


def test_couplings_match_the_point_dipole_formula_at_long_range() -> None:
    rng = np.random.default_rng(8)
    charges, places = zip(*(pigment(rng) for _ in range(3)), strict=True)
    centres = 1000.0 * np.array([[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [-0.3, 0.8, 1.0]])
    positions = [
        (x + centre)[np.newaxis] for x, centre in zip(places, centres, strict=True)
    ]
    [couplings] = pigment_couplings(charges, positions, "angstrom", VACUUM)
    # The formula is written in centimetres here, to share no constants with the code.
    dipoles = [
        CHARGE * 1e-8 * c.charges @ x for c, x in zip(charges, places, strict=True)
    ]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        apart = 1e-8 * (centres[b] - centres[a])
        distance = np.linalg.norm(apart)
        along = apart / distance
        energy = (
            dipoles[a] @ dipoles[b] - 3.0 * (dipoles[a] @ along) * (dipoles[b] @ along)
        ) / distance**3
        size = np.linalg.norm(dipoles[a]) * np.linalg.norm(dipoles[b]) / distance**3
        assert couplings[a, b] == pytest.approx(ERG * energy, abs=0.01 * ERG * size)
        assert couplings[b, a] == couplings[a, b]
    assert not couplings.diagonal().any()


def test_the_unit_of_the_positions_matters() -> None:
    rng = np.random.default_rng(3)
    (first, x), (second, y) = pigment(rng), pigment(rng)
    positions = [x[np.newaxis], y[np.newaxis] + [0.0, 12.0, 5.0]]
    results = [
        pigment_couplings([first, second], [x / size for x in positions], unit, VACUUM)
        for unit, size in (("angstrom", 1.0), ("nm", 10.0), ("bohr", 0.529177210544))
    ]
    assert results[0][0, 0, 1] != 0.0
    assert results[1] == pytest.approx(results[0])
    assert results[2] == pytest.approx(results[0])
    with pytest.raises(ValueError, match="unknown unit of length 'pm'"):
        pigment_couplings([first, second], positions, "pm", VACUUM)
    # A published study left out the factor from angstrom to bohr.
    for wrong in ("nm", "bohr"):
        with pytest.raises(ValueError, match="Check the unit"):
            pigment_couplings([first, second], positions, wrong, VACUUM)


def test_unsuitable_molecules_are_rejected() -> None:
    rng = np.random.default_rng(4)
    charges, x = pigment(rng)
    positions = tumbling(rng, [x, x + np.array([0.0, 0.0, 9.0])], 5)
    # Half of the molecule leaves the box and comes back on the other side.
    positions[1][3, :6] += [60.0, 0.0, 0.0]
    with pytest.raises(ValueError, match=r"pigment 1 .* in frame 3.*is whole"):
        pigment_dipoles([charges] * 2, positions, "angstrom")
    with pytest.raises(ValueError, match="12 charges, but positions of shape"):
        pigment_dipoles([charges], [positions[0][:, :5]], "angstrom")
    with pytest.raises(ValueError, match="in the same frames"):
        pigment_dipoles([charges] * 2, [positions[0], positions[1][:2]], "angstrom")
    with pytest.raises(ValueError, match="no frame has a position"):
        pigment_dipoles([charges], [np.full((3, 12, 3), math.nan)], "angstrom")
    with pytest.raises(ValueError, match="its own name"):
        replace(charges, atoms=("C1",) * 12)
    with pytest.raises(ValueError, match="must add up to 0"):
        replace(charges, charges=charges.charges + 0.01)
    with pytest.raises(ValueError, match=r"must be at least 0\.01 D, not 0 D"):
        replace(charges, dipole=0.0)


def test_screening_depends_on_the_distance() -> None:
    near = 0.54 + 2.68 * math.exp(-2.7)
    assert SOLVENT.factor(np.array([10.0, 100.0])) == pytest.approx([near, 0.54])
    rng = np.random.default_rng(3)
    charges, x = pigment(rng)
    positions = [x[np.newaxis], x[np.newaxis] + [0.0, 0.0, 10.0]]
    free, screened = (
        pigment_couplings([charges] * 2, positions, "angstrom", screening)
        for screening in (VACUUM, SOLVENT)
    )
    assert screened == pytest.approx(near * free)
    # The coupling follows the square of the dipole.
    strong = charges.with_dipole(2.0 * charges.dipole)
    larger = pigment_couplings([strong] * 2, positions, "angstrom", VACUUM)
    assert larger == pytest.approx(4.0 * free)


def test_the_dipoles_turn_with_the_complex() -> None:
    rng = np.random.default_rng(6)
    charges, places = zip(*(pigment(rng) for _ in range(2)), strict=True)
    places = (places[0], places[1] + [3.0, 0.0, 11.0])
    positions = tumbling(rng, places, 40)
    positions[1][0] = math.nan
    couplings = pigment_couplings(charges, positions, "angstrom", VACUUM)[1:]
    assert couplings == pytest.approx(np.tile(couplings[0], (39, 1, 1)))

    dipoles = pigment_dipoles(charges, positions, "angstrom", places)
    assert dipoles.shape == (40, 2, 1, 3)
    assert np.isnan(dipoles[0]).all()
    expected = [
        CHARGE * 1e-8 / DEBYE * c.charges @ x
        for c, x in zip(charges, places, strict=True)
    ]
    assert dipoles[1:, :, 0] == pytest.approx(np.tile(expected, (39, 1, 1)))
    # By default, the first complete frame sets the directions.
    dipoles = pigment_dipoles(charges, positions, "angstrom")
    reference = [x[1] for x in positions]
    assert dipoles[1:] == pytest.approx(
        pigment_dipoles(charges, positions, "angstrom", reference)[1:]
    )
    unturned = [
        CHARGE * 1e-8 / DEBYE * c.charges @ x
        for c, x in zip(charges, reference, strict=True)
    ]
    assert dipoles[1, :, 0] == pytest.approx(np.array(unturned))


ETHYLENE = np.array(
    [
        [0.0, 0.0, 0.6695],
        [0.0, 0.0, -0.6695],
        [0.0, 0.9289, 1.2321],
        [0.0, -0.9289, 1.2321],
        [0.0, 0.9289, -1.2321],
        [0.0, -0.9289, -1.2321],
    ]
)


def ethylene(shift: Sequence[float]) -> gto.Mole:
    """Build a molecule of ethylene at another place."""
    atoms = list(zip("CCHHHH", (ETHYLENE + shift).tolist(), strict=True))
    return gto.M(atom=atoms, basis="6-31g", verbose=0)


# PySCF leaves a temporary file for the garbage collector to close.
@pytest.mark.filterwarnings("ignore::ResourceWarning")
def test_fitted_charges_give_the_coulomb_coupling_of_transition_densities() -> None:
    mol = ethylene([0.0, 0.0, 0.0])
    td = tdscf.TDHF(scf.RHF(mol).run())
    td.nstates = 3
    td.kernel()
    names = ("C1", "C2", "H1", "H2", "H3", "H4")
    charges = fit_transition_charges(td, 0, names)
    assert charges.atoms == ("C1", "C2")
    assert charges.charges.sum() == pytest.approx(0.0, abs=1e-12)
    dipole = td.transition_dipole()[0]
    assert charges.dipole == pytest.approx(2.541746 * np.linalg.norm(dipole))
    carbon = ETHYLENE[np.newaxis, :2]
    [[turned]] = pigment_dipoles([charges], [carbon], "angstrom")
    assert np.abs(turned[0]) == pytest.approx(2.541746 * np.abs(dipole), abs=1e-6)

    # PySCF normalises the excitation of each spin to 1/2.
    up, down = td.xy[0]
    orbitals, occupied = td._scf.mo_coeff, td._scf.mo_occ > 0  # noqa: SLF001
    density = 2.0 * orbitals[:, occupied] @ (up + down) @ orbitals[:, ~occupied].T
    unnamed = fit_transition_charges(td, 0, ("C1", "C2", "", "", "", ""))
    assert unnamed.atoms == names[:2]
    for shift in ([12.0, 0.0, 0.0], [0.0, 0.0, 15.0], [9.0, 0.0, 10.0]):
        other = ethylene(shift)
        potential = jk.get_jk((mol, mol, other, other), density, "ijkl,ji->kl")
        exact = 219474.63 * np.einsum("kl,kl->", potential, density)
        [couplings] = pigment_couplings(
            [charges] * 2, [carbon, carbon + shift], "angstrom", VACUUM
        )
        assert couplings[0, 1] == pytest.approx(exact, rel=0.06)
    with pytest.raises(ValueError, match="6 atoms need as many names, got 2"):
        fit_transition_charges(td, 0, names[:2])
    with pytest.raises(ValueError, match=r"must be at least 0\.01 D"):
        fit_transition_charges(td, 1, names)
    with pytest.raises(ValueError, match="state 2, because it points out of the plane"):
        fit_transition_charges(td, 2, names)
    with pytest.raises(ValueError, match="cannot give the transition dipole"):
        fit_transition_charges(td, 0, ("C1", "", "H1", "H2", "H3", "H4"))


def test_couplings_in_the_fmo_complex_match_a_published_set() -> None:
    structure = app.PDBFile(str(Path(__file__).with_name("fmo_3eni.pdb")))
    places = structure.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    charges = BACTERIOCHLOROPHYLL_A.with_dipole(6.3)
    positions = []
    for residue in structure.topology.residues():
        atoms = {atom.name: atom.index for atom in residue.atoms()}
        positions.append(places[np.newaxis, [atoms[name] for name in charges.atoms]])
    [couplings] = pigment_couplings([charges] * 8, positions, "angstrom", SOLVENT)
    difference = couplings[np.triu_indices(8, 1)] - 8.065544 * np.array(
        FMO.split(), dtype=float
    )
    # The published charges come from another calculation, so 10 cm^-1 is the tolerance.
    assert np.abs(difference).max() < 10.0
    assert np.sqrt(np.mean(difference**2)) < 3.0
