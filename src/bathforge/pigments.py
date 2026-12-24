"""Transition charges of pigments, fitted to excited states from TDDFT.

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


def fit_transition_charges(
    td: Any, state: int, names: Sequence[str]
) -> TransitionCharges:
    """Fit transition charges to an excited state of PySCF.

    Hydrogen atoms get no charge, because force fields give them different names.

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
    heavy = np.flatnonzero(elements > 1)
    charges = potential_charges(coords[heavy], points, potential, dipole)
    if not np.allclose(charges @ coords[heavy], dipole, atol=1e-6):
        msg = (
            f"charges on the heavy atoms cannot give the transition dipole of state "
            f"{state}, because it points out of the plane of these atoms"
        )
        raise ValueError(msg)
    return TransitionCharges(
        tuple(names[int(i)] for i in heavy),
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
