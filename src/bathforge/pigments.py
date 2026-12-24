"""Transition charges of pigments, fitted to excited states from TDDFT.

`BACTERIOCHLOROPHYLL_A` holds charges that are ready to use. Give them the transition
dipole that you want, because TDDFT makes it too large::

    charges = BACTERIOCHLOROPHYLL_A.with_dipole(6.3)

`fit_transition_charges` follows the usual steps for charges from an electrostatic
potential. It places points on four shells around the molecule, from 1.4 to 2.0 times
the van der Waals radii of the atoms, computes the potential of the transition density
there, and finds the charges that reproduce it best. The charges add up to zero and give
the exact transition dipole, so couplings are right at long distances.

Atoms lie in the plane of most pigments, so their charges cannot describe how far the
density reaches out of it. This matters for small molecules that lie on top of each
other: for two ethylene molecules 6 angstrom apart the coupling is 15% too small.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist

from .couplings import TransitionCharges
from .series import FloatArray
from .units import DEBYE

_SHELLS = (1.4, 1.6, 1.8, 2.0)
_DENSITY = 0.28
"""Points per square bohr on each shell, which is one per square angstrom."""
_POINTS = 200
"""Points to work on at once, which limits the memory for integrals."""


def _read_charges(table: str, dipole: float) -> TransitionCharges:
    """Return the charges in a table of names and values, for a dipole in debye."""
    words = table.split()
    charges = np.array(words[1::2], dtype=np.float64)
    charges.setflags(write=False)
    return TransitionCharges(tuple(words[::2]), charges, dipole)


BACTERIOCHLOROPHYLL_A = _read_charges(
    """
MG  -0.0131   CHA  0.0820   CHB -0.0452   CHC -0.0533   CHD  0.0370
NA   0.0110   C1A -0.0895   C2A  0.0062   C3A -0.0076   C4A  0.0797
CMA  0.0062   CAA -0.0040   CBA  0.0070   CGA -0.0113   O1A -0.0021
O2A  0.0072   NB  -0.0416   C1B  0.0784   C2B  0.0051   C3B  0.0200
C4B  0.0682   CMB  0.0323   CAB -0.0128   OBB  0.0276   CBB  0.0201
NC  -0.0102   C1C  0.0784   C2C -0.0005   C3C  0.0043   C4C -0.0561
CMC  0.0016   CAC -0.0166   CBC  0.0034   ND   0.0774   C1D -0.1039
C2D  0.0097   C3D -0.0015   C4D -0.1056   CMD -0.0379   CAD -0.0031
OBD -0.0224   CBD -0.0176   CGD  0.0073   O1D -0.0074   O2D  0.0011
CED -0.0080
    """,
    dipole=7.19,
)
"""Charges for the Qy state of bacteriochlorophyll a, by atom name in the PDB.

They come from TDDFT with B3LYP and the 6-31G* basis, for one molecule in a vacuum. Its
geometry was optimised with DFTB3, with a methyl group in place of the phytyl tail. The
tail has no charges. ``benchmarks/transition_charges.py`` repeats the calculation.

With a dipole of 6.3 D and the `bathforge.couplings.SOLVENT` screening, the couplings in
the crystal structure 3ENI of the FMO complex agree with those of `Olbrich et al.
<https://doi.org/10.1021/jp202619a>`_, who used charges from another calculation. The
largest difference is 8 cm^-1, for couplings of up to 93 cm^-1.
"""


def fit_transition_charges(
    td: Any, state: int, names: Sequence[str]
) -> TransitionCharges:
    """Fit transition charges to an excited state of PySCF.

    Hydrogen atoms get no charge, because force fields give them different names. Give
    an atom an empty name to leave it out as well, for example the end of a tail that is
    cut off in this molecule.

    Args:
        td: Finished ``TDDFT`` or ``TDA`` calculation of singlet states, from a
            restricted calculation of the ground state.
        state: Index of the excited state, counted from 0.
        names: Name of every atom, hydrogen included.

    Returns:
        The charges, with the transition dipole of this calculation.
    """
    mol = td.mol
    coords, elements = mol.atom_coords(), mol.atom_charges()
    if len(names) != len(coords):
        msg = f"{len(coords)} atoms need as many names, got {len(names)}"
        raise ValueError(msg)
    density = _transition_density(td, state)
    points = _shell_points(coords, elements)
    potential = np.concatenate(
        [
            np.einsum("gij,ij->g", mol.intor("int1e_grids", grids=part), density)
            for part in np.array_split(points, -(-len(points) // _POINTS))
        ]
    )
    dipole = np.einsum("xij,ij->x", mol.intor("int1e_r"), density)
    chosen = [i for i, name in enumerate(names) if name and elements[i] > 1]
    charges = potential_charges(coords[chosen], points, potential, dipole)
    if not np.allclose(charges @ coords[chosen], dipole, atol=1e-6):
        msg = (
            f"charges on the heavy atoms cannot give the transition dipole of state "
            f"{state}, because it points out of the plane of these atoms"
        )
        raise ValueError(msg)
    return TransitionCharges(
        tuple(names[i] for i in chosen),
        charges,
        DEBYE * float(np.linalg.norm(dipole)),
    )


def potential_charges(
    positions: FloatArray,
    points: FloatArray,
    potential: FloatArray,
    dipole: FloatArray,
) -> FloatArray:
    """Return the charges that best give a potential. Everything is in atomic units.

    Args:
        positions: Position of each charge.
        points: Where the potential is known.
        potential: Potential at each point.
        dipole: Dipole moment that the charges must have. Their sum is zero.
    """
    inverse = 1.0 / cdist(points, positions)
    fixed = np.vstack([np.ones(len(positions)), positions.T])
    # Lagrange multipliers hold the sum and the dipole at their values.
    system = np.block(
        [[inverse.T @ inverse, fixed.T], [fixed, np.zeros((len(fixed),) * 2)]]
    )
    target = np.concatenate([inverse.T @ potential, [0.0], dipole])
    solution = np.linalg.lstsq(system, target)[0]
    charges: FloatArray = solution[: len(positions)]
    return charges


def _transition_density(td: Any, state: int) -> FloatArray:
    """Return the symmetric transition density matrix of a singlet state."""
    orbitals, occupation = td._scf.mo_coeff, td._scf.mo_occ  # noqa: SLF001
    up, down = td.xy[state]
    # Both spins contribute the same. TDA has no second part and stores a 0 instead.
    pairs = orbitals[:, occupation > 0] @ (up + down) @ orbitals[:, occupation == 0].T
    density: FloatArray = pairs + pairs.T
    return density


def _shell_points(coords: FloatArray, elements: FloatArray) -> FloatArray:
    """Return points on shells around a molecule, outside every other atom's shell."""
    from pyscf.data.radii import VDW  # noqa: PLC0415

    radii = np.array([VDW[int(z)] for z in elements])
    points = []
    for scale in _SHELLS:
        for centre, radius in zip(coords, scale * radii, strict=True):
            sphere = centre + radius * _sphere(round(4 * np.pi * radius**2 * _DENSITY))
            outside = cdist(sphere, coords) >= scale * radii * (1.0 - 1e-9)
            points.append(sphere[outside.all(axis=1)])
    return np.concatenate(points)


def _sphere(count: int) -> FloatArray:
    """Spread points evenly over a sphere of radius 1, along a spiral."""
    index = np.arange(count) + 0.5
    height = 1.0 - 2.0 * index / count
    angle = np.pi * (1.0 + 5.0**0.5) * index
    width = np.sqrt(1.0 - height**2)
    return np.stack([width * np.cos(angle), width * np.sin(angle), height], axis=1)
