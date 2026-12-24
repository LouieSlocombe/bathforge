"""Couplings between pigments from their transition charges.

Transition charges sit on the atoms of a pigment and have the same electrostatic
potential as its transition density. The coupling of two pigments is the Coulomb energy
of their charges, reduced by a factor f for the polarisation of the surroundings::

    V = f(R) e^2/(4 pi eps0) sum_ij q_i q_j / r_ij

This is known as the TrEsp method. It leaves out exchange and overlap, so the pigments
must not touch. The charges are the same in every frame, and only the atoms move.

Positions need a unit. A wrong one scales every coupling, which has led to a
`correction <https://doi.org/10.1039/D3CP90110F>`_ of a published study. It also scales
the transition dipole, so the functions stop if the charges do not give the dipole that
belongs to them. They stop for molecules that are split across the periodic box as well.
Example::

    charges = [pigment.with_dipole(6.3)] * 2
    data = FrameData(
        "run1",
        ("A", "B"),
        times,
        dipoles=pigment_dipoles(charges, positions, "nm"),
        couplings=pigment_couplings(charges, positions, "nm", screening),
    )
    write_frames(data, "couplings.h5")

The analysis stage reads such a file and saves the mean of each coupling.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

from .series import FloatArray
from .units import BOHR, DEBYE, ENERGY_UNITS, length_factor

_COULOMB = ENERGY_UNITS["hartree"] * BOHR
"""Energy in cm^-1 of two charges of 1 e at a distance of 1 angstrom."""
_FRAMES = 500
"""Frames to work on at once, which limits the memory for distances."""
_NET_CHARGE = 1e-3
"""Largest net charge that rounding can explain, relative to the sum of all sizes."""
_SMALLEST_DIPOLE = 0.01
"""Smallest transition dipole in debye. Charges of a dark state only hold noise."""
_DIPOLE_CHANGE = 0.3
"""Largest relative change of a dipole that motion of the atoms can explain."""


@dataclass(frozen=True)
class Screening:
    """How the surroundings reduce the coupling of two pigments at a distance R.

    The factor is ``limit + amplitude * exp(-decay * R)``. R is the distance between
    the mean positions of the atoms with charges.

    Attributes:
        limit: Factor at long distances. ``Screening(1.0)`` stands for a vacuum.
        amplitude: Size of the part that decays with the distance.
        decay: Rate of that decay in 1/angstrom.
    """

    limit: float
    amplitude: float = 0.0
    decay: float = 0.0

    def factor(self, distance: FloatArray) -> FloatArray:
        """Return the factor for distances in angstrom."""
        return self.limit + self.amplitude * np.exp(-self.decay * distance)


SOLVENT = Screening(0.54, 2.68, 0.27)
"""Mean screening found for many pigment pairs in a polarisable continuum.

See Scholes et al., J. Phys. Chem. B 111, 6978 (2007), doi:10.1021/jp072540p.
"""


@dataclass(frozen=True, eq=False)
class TransitionCharges:
    """Charges that stand for the transition density of one pigment.

    Attributes:
        atoms: Name of each atom that carries a charge.
        charges: Charge of each atom in units of e.
        dipole: Length of the transition dipole in debye, for the geometry that the
            charges were computed for.
    """

    atoms: tuple[str, ...]
    charges: FloatArray
    dipole: float

    def __post_init__(self) -> None:
        """Reject charges that cannot belong to a transition density."""
        if len(set(self.atoms)) != len(self.atoms) or self.charges.shape != (
            len(self.atoms),
        ):
            msg = "every charge needs an atom with its own name"
            raise ValueError(msg)
        if abs(self.charges.sum()) > _NET_CHARGE * np.abs(self.charges).sum():
            msg = f"transition charges must add up to 0, not {self.charges.sum():.3g} e"
            raise ValueError(msg)
        if not self.dipole >= _SMALLEST_DIPOLE:
            msg = (
                f"the transition dipole must be at least {_SMALLEST_DIPOLE:g} D, "
                f"not {self.dipole:.2g} D"
            )
            raise ValueError(msg)

    def with_dipole(self, length: float) -> TransitionCharges:
        """Return charges for a transition dipole of another length in debye.

        Calculations overestimate many transition dipoles, so the charges are often
        scaled to a measured one.
        """
        return replace(self, charges=self.charges * length / self.dipole, dipole=length)


def pigment_couplings(
    charges: Sequence[TransitionCharges],
    positions: Sequence[FloatArray],
    unit: str,
    screening: Screening,
) -> FloatArray:
    """Return the coupling of every pair of pigments in every frame, in cm^-1.

    Args:
        charges: Transition charges of each pigment.
        positions: Positions of the atoms of each pigment that carry the charges, in
            the same order, as arrays of frames, atoms and directions. NaN marks a
            missing frame.
        unit: Unit of the positions: ``angstrom``, ``nm`` or ``bohr``.
        screening: How the surroundings reduce the couplings. Save its settings with
            the results.

    Returns:
        Couplings by frame and the two pigments, with zeros on the diagonal.
    """
    places = _in_angstrom(charges, positions, unit)
    frames, count = len(places[0]), len(places)
    couplings = np.zeros((frames, count, count))
    centres = [x.mean(axis=1) for x in places]
    for a, b in combinations(range(count), 2):
        products = np.outer(charges[a].charges, charges[b].charges)
        for start in range(0, frames, _FRAMES):
            part = slice(start, start + _FRAMES)
            apart = places[a][part, :, np.newaxis] - places[b][part, np.newaxis]
            inverse = 1.0 / np.linalg.norm(apart, axis=3)
            couplings[part, a, b] = np.einsum("ij,fij->f", products, inverse)
        distance = np.linalg.norm(centres[a] - centres[b], axis=1)
        couplings[:, a, b] *= _COULOMB * screening.factor(distance)
        couplings[:, b, a] = couplings[:, a, b]
    return couplings


def pigment_dipoles(
    charges: Sequence[TransitionCharges],
    positions: Sequence[FloatArray],
    unit: str,
    reference: Sequence[FloatArray] | None = None,
) -> FloatArray:
    """Return the transition dipole of every pigment in every frame, in debye.

    Every frame is first turned to lie on the reference as closely as possible. The
    average over the frames would otherwise vanish as the complex tumbles.

    Args:
        charges: Transition charges of each pigment.
        positions: Positions as for `pigment_couplings`.
        unit: Unit of the positions: ``angstrom``, ``nm`` or ``bohr``.
        reference: Positions of the atoms of each pigment in one frame. Use the same
            for every trajectory. By default, the first complete frame.

    Returns:
        Dipoles by frame, pigment, state and direction, with a single state, as in
        `bathforge.frames.FrameData`.
    """
    places = _in_angstrom(charges, positions, unit)
    joined = np.concatenate(places, axis=1)
    valid = np.isfinite(joined).all(axis=(1, 2))
    if reference is not None:
        frame = _in_angstrom(charges, [x[np.newaxis] for x in reference], unit)
        [fixed] = np.concatenate(frame, axis=1)
    elif valid.any():
        fixed = joined[valid.argmax()]
    else:
        msg = "no frame has a position for every atom"
        raise ValueError(msg)
    turns = np.full((len(joined), 3, 3), np.nan)
    turns[valid] = _rotations(joined[valid], fixed)
    dipoles = [_dipoles(c, x) for c, x in zip(charges, places, strict=True)]
    turned = np.einsum("sfi,fij->fsj", np.array(dipoles), turns)
    return turned[:, :, np.newaxis]


def _in_angstrom(
    charges: Sequence[TransitionCharges], positions: Sequence[FloatArray], unit: str
) -> list[FloatArray]:
    """Return positions in angstrom, after checking that they suit the charges."""
    factor = length_factor(unit)
    frames = {len(x) for x in positions}
    if len(charges) != len(positions) or len(frames) != 1:
        msg = "every pigment needs charges, and positions in the same frames"
        raise ValueError(msg)
    for index, (c, x) in enumerate(zip(charges, positions, strict=True)):
        if x.shape[1:] != (len(c.atoms), 3):
            msg = (
                f"pigment {index} has {len(c.atoms)} charges, but positions of shape "
                f"{x.shape}, not (frames, {len(c.atoms)}, 3)"
            )
            raise ValueError(msg)
    places: list[FloatArray] = [factor * np.asarray(x) for x in positions]
    for index, (c, x) in enumerate(zip(charges, places, strict=True)):
        lengths = np.linalg.norm(_dipoles(c, x), axis=1)
        wrong = np.abs(lengths - c.dipole) > _DIPOLE_CHANGE * c.dipole
        if wrong.any():
            frame = wrong.argmax()
            msg = (
                f"the charges of pigment {index} give a dipole of {lengths[frame]:.3g} "
                f"D in frame {frame}, not about {c.dipole:.3g} D. Check the unit, the "
                "order of the atoms and that the molecule is whole"
            )
            raise ValueError(msg)
    return places


def _dipoles(charges: TransitionCharges, positions: FloatArray) -> FloatArray:
    """Return the dipole of the charges in each frame, in debye."""
    # A rounding error in the sum of the charges only cancels near the origin.
    centred = positions - positions.mean(axis=1, keepdims=True)
    dipoles: FloatArray = np.einsum("i,fij->fj", charges.charges, centred)
    return DEBYE / BOHR * dipoles


def _rotations(positions: FloatArray, reference: FloatArray) -> FloatArray:
    """Return the matrix that turns each frame onto the reference, for row vectors."""
    moved = positions - positions.mean(axis=1, keepdims=True)
    left, _, right = np.linalg.svd(
        np.einsum("fai,aj->fij", moved, reference - reference.mean(axis=0))
    )
    # A reflection would give a better fit in some cases, but is not a rotation.
    left[:, :, 2] *= np.linalg.det(left @ right)[:, np.newaxis]
    return left @ right
