"""Populations and spectra of coupled sites from HEOM, for the other scripts here.

HEOM is exact if the hierarchy is deep enough and the expansion of C(t) long enough.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from qutip import Qobj, basis, liouvillian
from qutip.core.environment import system_terminator
from qutip.solver.heom import HEOMSolver

from bathforge.export import QUTIP_TIME_UNIT, qutip_environments
from bathforge.models import DrudeLorentz, UnderdampedBrownian
from bathforge.series import FloatArray
from bathforge.units import HBAR, thermal_energy

DIPOLES = np.array([[1.0, 0.0, 0.0], [0.5, 0.75**0.5, 0.0]])
"""Transition dipoles of two sites, of equal length and at an angle of 60 degrees."""

_DEPTHS = {1: 16, 2: 14, 3: 13, 4: 11, 5: 8, 6: 7, 9: 5}
"""Depth of the hierarchy by the number of exponentials in C(t).

For reorganisation energies of 35 cm^-1 and 9 exponentials, deeper hierarchies change
rates of energy transfer by up to 4%. For fewer exponentials it is 2%.
"""
_SOLVABLE_DEPTH = 14
"""Depth up to which QuTiP finds the thermal state by solving linear equations."""
_EQUILIBRATION = 10_000.0
"""Time in fs to reach the thermal state otherwise, from a Boltzmann distribution."""

type Term = DrudeLorentz | UnderdampedBrownian
type Part = tuple[Sequence[Term], Sequence[float]]
"""Terms of a bath, and how strongly and with which sign they move each site."""


@dataclass(frozen=True)
class Pair:
    """Two sites with a coupling, and the energy of the first above the second."""

    coupling: float
    difference: float

    @property
    def hamiltonian(self) -> FloatArray:
        """Return the Hamiltonian in cm^-1."""
        return np.array([[self.difference, self.coupling], [self.coupling, 0.0]])


@dataclass(frozen=True)
class Bath:
    """Independent parts of the bath of all sites, and how to treat them.

    Attributes:
        parts: Terms of each part, and how they move the sites.
        temperature: Temperature in K.
        extra: Extra exponentials for each term, for low temperatures. What they leave
            out decays fast enough to be treated as instantaneous.
        depth: Depth of the hierarchy. The default depends on the number of
            exponentials and suits reorganisation energies of up to 50 cm^-1.
    """

    parts: Sequence[Part]
    temperature: float = 300.0
    extra: int = 0
    depth: int | None = None


def make_solver(hamiltonian: FloatArray, bath: Bath) -> HEOMSolver:
    """Return a HEOM solver. States after the sites of the bath do not feel it."""
    generator, baths = liouvillian(Qobj(hamiltonian)), []
    for terms, strengths in bath.parts:
        diagonal = np.zeros(len(hamiltonian))
        diagonal[: len(strengths)] = strengths
        operator = Qobj(np.diag(diagonal))
        for term in terms:
            [environment] = qutip_environments([term], bath.temperature)
            expansion, rest = environment.approximate(
                "matsubara", Nk=bath.extra, compute_delta=True
            )
            generator = generator + system_terminator(operator, rest)
            baths.append((expansion, operator))
    depth = bath.depth
    if depth is None:
        depth = _DEPTHS[sum(len(expansion.exponents) for expansion, _ in baths)]
    options = {"nsteps": 100_000, "atol": 1e-9, "rtol": 1e-7, "progress_bar": ""}
    return HEOMSolver(generator, baths, max_depth=depth, options=options)


def populations(hamiltonian: FloatArray, bath: Bath, times: FloatArray) -> FloatArray:
    """Return the population of the first site, which is excited at the start."""
    first = basis(len(hamiltonian), 0).proj()
    solver = make_solver(hamiltonian, bath)
    result = solver.run(first, times / QUTIP_TIME_UNIT, e_ops=[first])
    return np.real(result.expect[0])


def absorption(
    hamiltonian: FloatArray,
    bath: Bath,
    energy: FloatArray,
    dipoles: FloatArray = DIPOLES,
) -> FloatArray:
    """Return the absorption.

    Args:
        hamiltonian: Hamiltonian of the sites in cm^-1.
        bath: Their bath.
        energy: Energies in cm^-1, on the same scale as the Hamiltonian. This should be
            close to zero, which is the frequency of the time steps.
        dipoles: Transition dipole of each site, with one row for each. For an array of
            such tables, the result has one line for each table.
    """
    ground = np.eye(len(hamiltonian))[np.newaxis]
    return _lines(hamiltonian, bath, ground, energy, dipoles)


def fluorescence(
    hamiltonian: FloatArray,
    bath: Bath,
    energy: FloatArray,
    dipoles: FloatArray = DIPOLES,
) -> FloatArray:
    """Return the fluorescence. The arguments are those of `absorption`."""
    solver = make_solver(hamiltonian, bath)
    if solver.ados.max_depth <= _SOLVABLE_DEPTH:
        _, state = solver.steady_state()
    else:
        solver.options = {"store_ados": True}
        levels, states = np.linalg.eigh(hamiltonian)
        weights = np.exp(-(levels - levels[0]) / thermal_energy(bath.temperature))
        start = Qobj(states * weights @ states.T / weights.sum())
        result = solver.run(start, [0.0, _EQUILIBRATION / QUTIP_TIME_UNIT])
        state = result.final_ado_state
    matrices = [state.extract(index).full() for index in range(len(state.labels))]
    return _lines(hamiltonian, bath, np.array(matrices), energy, dipoles)


def _lines(
    hamiltonian: FloatArray,
    bath: Bath,
    start: FloatArray,
    energy: FloatArray,
    dipoles: FloatArray,
) -> FloatArray:
    """Return the lines of transitions between the sites and their ground state.

    ``start`` is the state of the hierarchy before the transition, for the sites or for
    their ground state. Levels that are left out are zero.
    """
    times = np.arange(0.0, 1000.0, 2.0)
    sites = len(hamiltonian)
    padded = np.zeros((sites + 1, sites + 1))
    padded[:sites, :sites] = hamiltonian
    solver = make_solver(padded, bath)
    ground, responses = basis(sites + 1, sites), []
    returns = [ground * basis(sites + 1, site).dag() for site in range(sites)]
    for site in range(sites):
        hierarchy = np.zeros((len(solver.ados.labels), *padded.shape), dtype=complex)
        # QuTiP stores each matrix by columns.
        hierarchy[: len(start), sites, :sites] = start[:, :, site]
        result = solver.run(hierarchy, times / QUTIP_TIME_UNIT, e_ops=returns)
        responses.append(result.expect)
    signals = np.einsum("...mx,...nx,mnt->...t", dipoles, dipoles, np.array(responses))
    signals[..., 0] *= 0.5
    phases = np.exp(1j * np.outer(times, energy) / HBAR)
    return np.real(signals @ phases) * times[1] / (np.pi * HBAR)
