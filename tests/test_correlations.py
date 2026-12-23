"""Tests for correlations between the fluctuations of different sites."""

import math

import numpy as np
import pytest

from bathforge.correlations import (
    CorrelationWarning,
    correlate_sites,
    cross_correlation,
)
from bathforge.series import FloatArray, GapSeries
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
