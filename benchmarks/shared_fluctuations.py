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
from dataclasses import replace

import numpy as np
from heom import Bath, Pair, Part, Term, absorption, populations

from bathforge.models import DrudeLorentz, UnderdampedBrownian
from bathforge.series import FloatArray
from bathforge.units import HBAR

SLOW = DrudeLorentz(reorganisation_energy=35.0, width=HBAR / 100.0)
"""A bath like that of the FMO complex, with a relaxation time of 100 fs."""
VIBRATION = UnderdampedBrownian(reorganisation_energy=35.0, energy=180.0, width=20.0)
"""A vibration near the energy difference of the excitons, with the same strength."""
PAIRS = (Pair(-87.7, 120.0), Pair(20.0, 100.0))
"""A strongly and a weakly coupled pair, as in the FMO complex."""


def share(terms: Sequence[Term], fraction: float) -> Bath:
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
    return Bath(parts if fraction else parts[1:])


def transfer_time(population: FloatArray, times: FloatArray) -> float:
    """Return the mean time to reach the final population, in fs."""
    final = population[-1]
    return float(np.trapezoid(population - final, times) / (1.0 - final))


def compare_fractions(pair: Pair, fractions: Sequence[float]) -> None:
    """Print what changes when a fraction of the whole bath is shared."""
    times, energy = np.arange(0.0, 8000.0, 4.0), np.arange(-1000.0, 1000.0, 2.0)
    separate = share([SLOW], 0.0)
    sites = pair.hamiltonian
    before = populations(sites, separate, times)
    line = absorption(sites, separate, energy)
    print(f"{'shared':>11} {'rate':>7} {'population':>12} {'absorption':>12}")
    for fraction in fractions:
        bath = share([SLOW], fraction)
        after = populations(sites, bath, times)
        rate = transfer_time(before, times) / transfer_time(after, times) - 1.0
        change = np.abs(absorption(sites, bath, energy) - line).max() / line.max()
        largest = np.abs(after - before).max()
        print(f"{fraction:+11.1f} {rate:+7.0%} {largest:12.3f} {change:12.0%}")


def compare_motions(pair: Pair) -> None:
    """Print what changes when the sites share some of their motions."""
    times = np.arange(0.0, 8000.0, 4.0)
    both, first, second = (1.0, 1.0), (1.0, 0.0), (0.0, 1.0)
    separate = share([SLOW, VIBRATION], 0.0)
    slow = Bath([([SLOW], both), ([VIBRATION], first), ([VIBRATION], second)])
    fast = Bath([([VIBRATION], both), ([SLOW], first), ([SLOW], second)])
    hidden = Bath([([SLOW], both), ([VIBRATION], (1.0, -1.0))])
    sites = pair.hamiltonian
    time = transfer_time(populations(sites, separate, times), times)
    print(f"{'coefficient':>11} {'rate':>7}   shared motion")
    for name, coefficient, bath in (
        ("half of both", 0.5, share([SLOW, VIBRATION], 0.5)),
        ("the slow motion", 0.5, slow),
        ("the vibration", 0.5, fast),
        ("both, the vibration in opposite directions", 0.0, hidden),
    ):
        rate = time / transfer_time(populations(sites, bath, times), times) - 1.0
        print(f"{coefficient:11.1f} {rate:+7.0%}   {name}")


def main() -> None:
    """Print both tables for each pair."""
    for pair in PAIRS:
        print(f"\nCoupling {pair.coupling:g}, difference {pair.difference:g} cm^-1")
        compare_fractions(pair, (-0.3, -0.1, 0.1, 0.3, 0.5))
        compare_motions(pair)


if __name__ == "__main__":
    main()
