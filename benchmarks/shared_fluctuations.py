"""Measure what two sites with shared fluctuations lose if each gets its own bath.

bathforge gives every site its own bath, so its spectra and its exports to QuTiP take
the sites to fluctuate independently. Here a part of the bath moves both sites at once,
while the spectral density of each site stays the same. HEOM treats that exactly, so
the difference from a run with nothing shared is the error of separate baths::

    python benchmarks/shared_fluctuations.py

It takes about a minute. The first table shares a fraction of the whole bath, which is
the correlation coefficient that `bathforge.correlations.correlate_sites` measures. The
second shares some of the motions only. The conclusions are in the documentation of
`bathforge.correlations`.

To treat shared fluctuations of real sites, a calculation would need C(t) between each
pair of sites, and not only the coefficient. The same terms must then be fitted to all
sites and pairs. The reorganisation energies of each term form a matrix without negative
eigenvalues, and its eigenvectors tell how the term moves the sites, as `share` does
here for two equal sites.

Such a calculation should pass three checks. With nothing shared, it must agree with
separate baths. A bath that moves all sites alike must not relax the populations, and
must give each exciton the lineshape of a single site. In between, the calculation must
agree with this script, which passes the first two checks in `tests`.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from qutip import Qobj, basis, liouvillian
from qutip.core.environment import system_terminator
from qutip.solver.heom import HEOMSolver

from bathforge.export import QUTIP_TIME_UNIT, qutip_environments
from bathforge.models import DrudeLorentz, UnderdampedBrownian, evaluate
from bathforge.series import FloatArray
from bathforge.spectra import exciton_spectrum
from bathforge.units import HBAR

TEMPERATURE = 300.0
SLOW = DrudeLorentz(reorganisation_energy=35.0, width=HBAR / 100.0)
"""A bath like that of the FMO complex, with a relaxation time of 100 fs."""
VIBRATION = UnderdampedBrownian(reorganisation_energy=35.0, energy=180.0, width=20.0)
"""A vibration near the energy difference of the excitons, with the same strength."""
DIPOLES = np.array([[1.0, 0.0, 0.0], [0.5, 0.75**0.5, 0.0]])
"""Transition dipoles of equal length at an angle of 60 degrees."""

_DEPTHS = {1: 16, 2: 14, 3: 13, 4: 11, 5: 8, 6: 7, 9: 5}
"""Depth of the hierarchy by the number of exponentials in C(t).

Deeper hierarchies change the rates by up to 4% for 9 exponentials, and 2% for others.
"""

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


PAIRS = (Pair(-87.7, 120.0), Pair(20.0, 100.0))
"""A strongly and a weakly coupled pair, as in the FMO complex."""


def share(terms: Sequence[Term], fraction: float) -> list[Part]:
    """Split the bath of two sites into their own parts and a shared part.

    A negative fraction moves the two sites in opposite directions.
    """

    def part(weight: float) -> list[Term]:
        return [
            replace(term, reorganisation_energy=weight * term.reorganisation_energy)
            for term in terms
        ]

    own, sign = part(1.0 - abs(fraction)), float(np.sign(fraction))
    parts: list[Part] = [(part(abs(fraction)), (1.0, sign))]
    if abs(fraction) < 1.0:
        parts += [(own, (1.0, 0.0)), (own, (0.0, 1.0))]
    return parts if fraction else parts[1:]


def make_solver(hamiltonian: FloatArray, parts: Sequence[Part]) -> HEOMSolver:
    """Return a HEOM solver. States after the two sites do not feel the baths."""
    generator, baths = liouvillian(Qobj(hamiltonian)), []
    for terms, strengths in parts:
        diagonal = np.zeros(len(hamiltonian))
        diagonal[: len(strengths)] = strengths
        operator = Qobj(np.diag(diagonal))
        for term in terms:
            [environment] = qutip_environments([term], TEMPERATURE)
            # At room temperature, the terms left out decay fast enough to be treated
            # as instantaneous.
            expansion, rest = environment.approximate(
                "matsubara", Nk=0, compute_delta=True
            )
            generator = generator + system_terminator(operator, rest)
            baths.append((expansion, operator))
    depth = _DEPTHS[sum(len(expansion.exponents) for expansion, _ in baths)]
    options = {"nsteps": 100_000, "atol": 1e-9, "rtol": 1e-7, "progress_bar": ""}
    return HEOMSolver(generator, baths, max_depth=depth, options=options)


def populations(pair: Pair, parts: Sequence[Part], times: FloatArray) -> FloatArray:
    """Return the population of the first site, which is excited at the start."""
    first = basis(2, 0).proj()
    solver = make_solver(pair.hamiltonian, parts)
    result = solver.run(first, times / QUTIP_TIME_UNIT, e_ops=[first])
    return np.real(result.expect[0])


def transfer_time(population: FloatArray, times: FloatArray) -> float:
    """Return the mean time to reach the final population, in fs."""
    final = population[-1]
    return float(np.trapezoid(population - final, times) / (1.0 - final))


def absorption(pair: Pair, parts: Sequence[Part], energy: FloatArray) -> FloatArray:
    """Return the absorption at energies relative to the second site."""
    times = np.arange(0.0, 1000.0, 2.0)
    hamiltonian = np.zeros((3, 3))
    hamiltonian[:2, :2] = pair.hamiltonian
    solver = make_solver(hamiltonian, parts)
    ground, signal = basis(3, 2), np.zeros(times.size, dtype=complex)
    returns = [ground * basis(3, site).dag() for site in range(2)]
    for start in range(2):
        state = basis(3, start) * ground.dag()
        result = solver.run(state, times / QUTIP_TIME_UNIT, e_ops=returns)
        signal += DIPOLES[start] @ DIPOLES[:2].T @ np.array(result.expect)
    signal[0] *= 0.5
    phases = np.exp(1j * np.outer(energy, times) / HBAR)
    return np.real(phases @ signal) * times[1] / (np.pi * HBAR)


def bathforge_absorption(pair: Pair, energy: FloatArray) -> FloatArray:
    """Return the absorption from bathforge itself, which ignores relaxation."""
    density = evaluate([SLOW], np.arange(0.0, 6000.0, 2.0))
    centre = 12000.0
    result = exciton_spectrum(
        [density] * 2, TEMPERATURE, pair.hamiltonian + centre * np.eye(2), DIPOLES
    )
    return np.interp(energy + centre, result.energy, result.absorption)


def compare_fractions(pair: Pair, fractions: Sequence[float]) -> None:
    """Print what changes when a fraction of the whole bath is shared."""
    times, energy = np.arange(0.0, 8000.0, 4.0), np.arange(-1000.0, 1000.0, 2.0)
    separate = share([SLOW], 0.0)
    before = populations(pair, separate, times)
    line = absorption(pair, separate, energy)
    own = np.abs(bathforge_absorption(pair, energy) - line).max() / line.max()
    print(f"With nothing shared, the absorption from bathforge is off by {own:.0%}.")
    print(f"{'shared':>11} {'rate':>7} {'population':>12} {'absorption':>12}")
    for fraction in fractions:
        parts = share([SLOW], fraction)
        after = populations(pair, parts, times)
        rate = transfer_time(before, times) / transfer_time(after, times) - 1.0
        change = np.abs(absorption(pair, parts, energy) - line).max() / line.max()
        largest = np.abs(after - before).max()
        print(f"{fraction:+11.1f} {rate:+7.0%} {largest:12.3f} {change:12.0%}")


def compare_motions(pair: Pair) -> None:
    """Print what changes when the sites share some of their motions."""
    times = np.arange(0.0, 8000.0, 4.0)
    both, first, second = (1.0, 1.0), (1.0, 0.0), (0.0, 1.0)
    separate: list[Part] = [([SLOW, VIBRATION], first), ([SLOW, VIBRATION], second)]
    slow: list[Part] = [([SLOW], both), ([VIBRATION], first), ([VIBRATION], second)]
    fast: list[Part] = [([VIBRATION], both), ([SLOW], first), ([SLOW], second)]
    hidden: list[Part] = [([SLOW], both), ([VIBRATION], (1.0, -1.0))]
    time = transfer_time(populations(pair, separate, times), times)
    print(f"{'coefficient':>11} {'rate':>7}   shared motion")
    for name, coefficient, parts in (
        ("half of both", 0.5, share([SLOW, VIBRATION], 0.5)),
        ("the slow motion", 0.5, slow),
        ("the vibration", 0.5, fast),
        ("both, the vibration in opposite directions", 0.0, hidden),
    ):
        rate = time / transfer_time(populations(pair, parts, times), times) - 1.0
        print(f"{coefficient:11.1f} {rate:+7.0%}   {name}")


def main() -> None:
    """Print both tables for each pair."""
    for pair in PAIRS:
        print(f"\nCoupling {pair.coupling:g}, difference {pair.difference:g} cm^-1")
        compare_fractions(pair, (-0.3, -0.1, 0.1, 0.3, 0.5))
        compare_motions(pair)


if __name__ == "__main__":
    main()
