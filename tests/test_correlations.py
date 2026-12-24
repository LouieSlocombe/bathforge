"""Tests for correlations between the fluctuations of different sites."""

import math
import runpy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bathforge.correlations import (
    CorrelationWarning,
    correlate_sites,
    cross_correlation,
)
from bathforge.models import evaluate
from bathforge.series import FloatArray, GapSeries
from bathforge.spectra import spectrum
from bathforge.units import HBAR

TIMESTEP = 5.0
NAMES = ("run1", "run2")


def noise(rng: np.random.Generator, count: int, frames: int = 4000) -> FloatArray:
    """Draw fluctuations of unit variance with a 25 fs relaxation time."""
    values = rng.normal(size=(count, frames + 200))
    kernel = np.exp(-np.arange(100) * TIMESTEP / 25.0)
    kernel /= math.sqrt(float(kernel @ kernel))
    return np.array([np.convolve(v, kernel, "valid")[:frames] for v in values])


def site(*replicas: FloatArray) -> GapSeries:
    """Return the gaps of a site in the named trajectories."""
    return GapSeries(replicas, TIMESTEP, NAMES[: len(replicas)])


def test_a_shared_fluctuation_gives_the_right_coefficient() -> None:
    rng = np.random.default_rng(31)
    a, b = [], []
    for _ in NAMES:
        shared, first, second = noise(rng, 3)
        a.append(12500.0 + 100.0 * (shared + first))
        # A share of 1 in 2 for one site and 9 in 10 for the other.
        b.append(12300.0 - 50.0 * (3.0 * shared + second))
    a[0][::50] = math.nan
    with pytest.warns(CorrelationWarning, match="of A and B are correlated"):
        result = correlate_sites({"A": site(*a), "B": site(*b)}, 500.0)
    expected = -math.sqrt(0.5 * 0.9)
    error = result.errors[0, 1]
    assert 0.0 < error < 0.03
    assert abs(result.coefficients[0, 1] - expected) < 3.0 * error
    assert np.diag(result.coefficients) == pytest.approx(1.0)
    assert result.coefficients == pytest.approx(result.coefficients.T)
    assert list(result.significant()) == [("A", "B")]

    lagged = cross_correlation(site(*a), site(*b), 500.0)
    middle = lagged.times.size // 2
    assert lagged.times[middle] == 0.0
    assert lagged.coefficients[middle] == pytest.approx(result.coefficients[0, 1])
    assert lagged.errors[middle] == pytest.approx(error)


# One set of sites in a hundred gives a warning by chance.
@pytest.mark.filterwarnings("ignore::bathforge.correlations.CorrelationWarning")
def test_independent_sites_are_uncorrelated() -> None:
    rng = np.random.default_rng(37)
    ratios, alarms = [], 0
    for _ in range(60):
        sites = {name: site(x) for name, x in zip("ABC", noise(rng, 3), strict=True)}
        result = correlate_sites(sites, 500.0)
        alarms += bool(result.significant())
        pairs = np.triu_indices(3, 1)
        ratios.append(result.coefficients[pairs] / result.errors[pairs])
    assert alarms <= 3
    assert np.std(ratios) == pytest.approx(1.0, abs=0.2)


def test_a_shifted_vibration_shows_at_other_times() -> None:
    phase = 200.0 / HBAR * TIMESTEP * np.arange(8000)
    rng = np.random.default_rng(41)
    a, b = np.cos(phase) + noise(rng, 1, 8000)[0], np.sin(phase)
    result = correlate_sites({"A": site(a), "B": site(b)}, 500.0)
    assert abs(result.coefficients[0, 1]) < 0.05
    lagged = cross_correlation(site(a), site(b), 500.0)
    peak = int(np.argmax(lagged.coefficients))
    # The second site follows a quarter period, or 41.7 fs, after the first.
    quarter = 0.5 * math.pi * HBAR / 200.0
    period = 4.0 * quarter
    # The vibration has a variance of 1/2, and the noise in A a variance of 1.
    assert lagged.coefficients[peak] == pytest.approx(math.sqrt(1.0 / 3.0), abs=0.05)
    offset = (lagged.times[peak] - quarter + 0.5 * period) % period - 0.5 * period
    assert abs(offset) <= TIMESTEP


def test_sites_from_different_trajectories_are_refused() -> None:
    x = np.random.default_rng(1).normal(size=200)
    known = site(x)
    for other in (
        GapSeries((x,), TIMESTEP, ("other",)),
        GapSeries((x,), 2.0 * TIMESTEP, NAMES[:1]),
        site(x[:-1]),
    ):
        with pytest.raises(ValueError, match="A and B come from different"):
            correlate_sites({"A": known, "B": other})
    with pytest.raises(ValueError, match="trajectories of the second are not known"):
        cross_correlation(known, GapSeries((x,), TIMESTEP))
    with pytest.raises(ValueError, match="needs one name"):
        GapSeries((x, x), TIMESTEP, NAMES[:1])


def test_a_site_that_does_not_move_is_uncorrelated() -> None:
    x = np.random.default_rng(1).normal(size=200)
    result = correlate_sites({"A": site(x), "B": site(np.ones(200))})
    assert result.coefficients[0, 1] == 0.0


def test_a_single_site_has_no_significant_pairs() -> None:
    result = correlate_sites({"A": site(np.arange(200.0))})
    assert result.significant() == {}


@pytest.fixture(scope="module")
def shared() -> dict[str, Any]:
    """Return the functions of the script that tests shared fluctuations."""
    root = Path(__file__).parents[1]
    return runpy.run_path(str(root / "benchmarks" / "shared_fluctuations.py"))


def single_line(shared: dict[str, Any], energy: FloatArray) -> FloatArray:
    """Return the exact absorption of one site with a dipole of 1 D at 0 cm^-1."""
    density = evaluate([shared["SLOW"]], np.arange(0.0, 6000.0, 2.0))
    result = spectrum(density, shared["TEMPERATURE"], 12000.0)
    return np.interp(energy + 12000.0, result.energy, result.absorption)


@pytest.mark.parametrize("fraction", [0.0, 0.5])
def test_shared_fluctuations_do_not_change_uncoupled_sites(
    shared: dict[str, Any], fraction: float
) -> None:
    energy = np.arange(-600.0, 700.0, 5.0)
    pair = shared["Pair"](0.0, 120.0)
    line = shared["absorption"](
        pair, shared["share"]([shared["SLOW"]], fraction), energy
    )
    expected = single_line(shared, energy) + single_line(shared, energy - 120.0)
    assert line == pytest.approx(expected, abs=0.01 * expected.max())


def test_a_bath_that_moves_both_sites_alike_does_not_relax_them(
    shared: dict[str, Any],
) -> None:
    pair, times = shared["PAIRS"][0], np.arange(0.0, 1000.0, 4.0)
    parts = shared["share"]([shared["SLOW"]], 1.0)
    split = math.hypot(pair.difference, 2.0 * pair.coupling)
    beat = np.sin(0.5 * split * times / HBAR) ** 2
    expected = 1.0 - (2.0 * pair.coupling / split) ** 2 * beat
    assert shared["populations"](pair, parts, times) == pytest.approx(
        expected, abs=1e-4
    )

    energy = np.arange(-700.0, 800.0, 5.0)
    levels, states = np.linalg.eigh(pair.hamiltonian)
    strengths = ((states.T @ shared["DIPOLES"]) ** 2).sum(axis=1)
    line = sum(
        strength * single_line(shared, energy - level)
        for strength, level in zip(strengths, levels, strict=True)
    )
    assert shared["absorption"](pair, parts, energy) == pytest.approx(
        line, abs=0.01 * np.max(line)
    )


def test_only_large_correlations_change_energy_transfer(shared: dict[str, Any]) -> None:
    # The documentation of bathforge.correlations states these limits.
    times = np.arange(0.0, 6000.0, 4.0)
    for pair, limit in zip(shared["PAIRS"], (-0.33, 0.08), strict=True):
        runs = [
            shared["populations"](pair, shared["share"]([shared["SLOW"]], c), times)
            for c in (0.0, 0.1, 0.5)
        ]
        time = [shared["transfer_time"](run, times) for run in runs]
        assert abs(time[0] / time[1] - 1.0) < 0.05
        assert np.abs(runs[1] - runs[0]).max() < 0.015
        assert time[0] / time[2] - 1.0 == pytest.approx(limit, abs=0.02)
