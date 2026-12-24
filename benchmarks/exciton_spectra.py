"""Measure how far the exciton spectra of bathforge are from HEOM.

`bathforge.spectra` expands the response of coupled sites to second order in their
coupling to the bath, and HEOM does not. This script prints the largest difference
between the two, relative to the peak::

    python benchmarks/exciton_spectra.py

It takes about five minutes. The first tables are for pairs of sites whose dipoles are
at an angle of 0, 90 or 180 degrees. All couplings are positive, so the lowest exciton
is the darker one at 0 degrees and the brighter one at 180 degrees. The other tables are
for random complexes of three and four sites. The conclusions are in the documentation
of `bathforge.spectra`.
"""

import itertools
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from heom import Bath, Pair, Part, absorption, fluorescence

from bathforge.models import DrudeLorentz, evaluate
from bathforge.series import FloatArray
from bathforge.spectra import TimeGrid, exciton_spectrum
from bathforge.units import HBAR


class Case(NamedTuple):
    """A bath of a pair, how HEOM treats it, and the couplings that this suits.

    A deeper hierarchy or one more exponential changes the errors by up to 2% of the
    peak.
    """

    strength: float
    temperature: float
    extra: int
    depth: int
    couplings: tuple[float, ...] = (20.0, 100.0)


CASES = (
    Case(35.0, 300.0, 1, 7, (20.0, 100.0, 300.0)),
    Case(35.0, 77.0, 3, 4, (20.0, 100.0, 300.0)),
    Case(100.0, 300.0, 0, 14),
    Case(300.0, 300.0, 0, 22),
    Case(1000.0, 300.0, 0, 26),
)
DIFFERENCES = (0.0, 100.0, 300.0)
ANGLES = np.radians([0.0, 90.0, 180.0])


class Group(NamedTuple):
    """Random complexes of one size, and how HEOM treats their bath."""

    sites: int
    temperature: float
    extra: int
    depth: int


GROUPS = (Group(3, 300.0, 0, 8), Group(4, 300.0, 0, 6), Group(3, 77.0, 1, 5))


def errors(
    hamiltonian: FloatArray,
    terms: Sequence[DrudeLorentz],
    bath: Bath,
    dipoles: FloatArray,
) -> FloatArray:
    """Return the largest errors of the absorption (first row) and the fluorescence.

    Args:
        hamiltonian: Hamiltonian in cm^-1, with energies close to zero.
        terms: Spectral density of each site.
        bath: The same, for HEOM.
        dipoles: Tables with the transition dipole of each site. The result has one
            column for each table.
    """
    centre = 15000.0
    energy = np.arange(-5000.0, 2500.0, 4.0)
    grid = np.arange(0.0, 8000.0, 2.0)
    exact = [
        line(hamiltonian, bath, energy, dipoles) for line in (absorption, fluorescence)
    ]
    found = []
    for table in dipoles:
        result = exciton_spectrum(
            [evaluate([term], grid) for term in terms],
            bath.temperature,
            hamiltonian + centre * np.eye(len(terms)),
            table,
            TimeGrid(length=3000.0),
        )
        lines = (result.absorption, result.fluorescence)
        found.append(
            [np.interp(energy + centre, result.energy, line) for line in lines]
        )
    difference = np.abs(np.swapaxes(found, 0, 1) - np.array(exact))
    return np.asarray(difference.max(axis=-1) / np.max(exact, axis=-1))


def separate(terms: Sequence[DrudeLorentz]) -> list[Part]:
    """Return the parts of a bath in which every site has its own term."""
    rows = np.eye(len(terms)).tolist()
    return [([term], row) for term, row in zip(terms, rows, strict=True)]


def compare_pairs(case: Case) -> None:
    """Print the errors for pairs of equal sites with the bath of a case."""
    terms = [DrudeLorentz(case.strength, HBAR / 100.0)] * 2
    bath = Bath(separate(terms), case.temperature, case.extra, case.depth)
    dipoles = np.array([[[1, 0, 0], [np.cos(a), np.sin(a), 0]] for a in ANGLES])
    print(f"\nReorganisation energy {case.strength:g} cm^-1, {case.temperature:g} K")
    print(f"{'coupling':>8} {'difference':>11}   {'absorption':<20} fluorescence")
    for coupling, difference in itertools.product(case.couplings, DIFFERENCES):
        pair = Pair(coupling, difference)
        rows = errors(pair.hamiltonian, terms, bath, dipoles)
        text = "  ".join("".join(f"{value:7.1%}" for value in row) for row in rows)
        print(f"{coupling:8g} {difference:11g} {text}")


def complex_errors(group: Group, seed: int) -> FloatArray:
    """Return the errors for a random complex, similar to the sites of FMO."""
    generator, sites = np.random.default_rng(seed), group.sites
    terms = [
        DrudeLorentz(generator.uniform(15, 60), HBAR / generator.uniform(50, 150))
        for _ in range(sites)
    ]
    couplings = np.triu(generator.normal(0.0, 45.0, (sites, sites)), 1)
    energies = np.diag(generator.normal(0.0, 100.0, sites))
    bath = Bath(separate(terms), group.temperature, group.extra, group.depth)
    dipoles = generator.normal(size=(1, sites, 3))
    return errors(energies + couplings + couplings.T, terms, bath, dipoles)[:, 0]


def compare_complexes(group: Group, seeds: Sequence[int]) -> None:
    """Print the errors for random complexes."""
    print(f"\nComplexes of {group.sites} sites, {group.temperature:g} K")
    print(f"{'absorption':>10} {'fluorescence':>13}")
    for seed in seeds:
        absorbed, emitted = complex_errors(group, seed)
        print(f"{absorbed:10.1%} {emitted:13.1%}")


def main() -> None:
    """Print a table for each bath of the pairs and for each group of complexes."""
    for case in CASES:
        compare_pairs(case)
    for group in GROUPS:
        compare_complexes(group, range(8))


if __name__ == "__main__":
    main()
