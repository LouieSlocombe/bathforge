"""Tests for error estimates and convergence checks."""

import math

import numpy as np
import pytest

from bathforge.analysis import SamplingWarning, Settings, analyse, convergence, estimate
from bathforge.series import FloatArray, GapSeries
from bathforge.spectral import lagged_products
from bathforge.units import BOLTZMANN

THERMAL = BOLTZMANN * 300.0
LAMBDA = 35.0
RELAXATION = 100.0
TIMESTEP = 5.0


def drude_gaps(
    rng: np.random.Generator, frames: int, replicas: int = 1
) -> tuple[FloatArray, ...]:
    """Draw exact samples of an overdamped bath with a 100 fs relaxation time."""
    decay = math.exp(-TIMESTEP / RELAXATION)
    noise = rng.normal(size=(frames, replicas))
    noise[1:] *= math.sqrt(1.0 - decay**2)
    for t in range(1, frames):
        noise[t] += decay * noise[t - 1]
    return tuple(math.sqrt(2.0 * LAMBDA * THERMAL) * noise.T)


def test_errors_match_the_spread_of_independent_trajectories() -> None:
    settings = Settings(temperature=300.0, max_lag=1000.0)
    gaps = drude_gaps(np.random.default_rng(7), frames=6000, replicas=300)
    results = [estimate(GapSeries((gap,), TIMESTEP), settings) for gap in gaps]
    assert results[0].blocks == 15

    lams = np.array([r.density.reorganisation_energy for r in results])
    claimed = math.sqrt(np.mean([r.reorganisation_error**2 for r in results]))
    assert claimed == pytest.approx(lams.std(), rel=0.15)
    assert abs(lams.mean() - LAMBDA) < 0.02 * LAMBDA

    low = results[0].density.energy < 400.0
    spread = np.std([r.density.values for r in results], axis=0)[low][1:]
    error = np.sqrt(np.mean([r.error**2 for r in results], axis=0))[low][1:]
    assert error / spread == pytest.approx(1.0, abs=0.25)


def test_errors_shrink_with_more_trajectories() -> None:
    settings = Settings(temperature=300.0, max_lag=1000.0)
    gaps = drude_gaps(np.random.default_rng(11), frames=6000, replicas=16)
    one = estimate(GapSeries(gaps[:1], TIMESTEP), settings)
    many = estimate(GapSeries(gaps, TIMESTEP), settings)
    assert many.blocks == 16 * one.blocks
    ratio = many.reorganisation_error / one.reorganisation_error
    assert 0.15 < ratio < 0.4


def test_standard_correction_has_its_own_error() -> None:
    gaps = drude_gaps(np.random.default_rng(5), frames=4000)
    series = GapSeries(gaps, TIMESTEP)
    harmonic = estimate(series, Settings(300.0, 1000.0))
    standard = estimate(series, Settings(300.0, 1000.0, correction="standard"))
    assert 0.0 < standard.reorganisation_error < harmonic.reorganisation_error


def test_blocks_add_up_to_the_whole() -> None:
    x = np.random.default_rng(2).normal(size=100)
    parts = sum(lagged_products(x, a, a + 25, 30) for a in range(0, 100, 25))
    assert parts == pytest.approx(lagged_products(x, 0, 100, 30))


def test_too_few_blocks_are_rejected() -> None:
    series = GapSeries((np.random.default_rng(0).normal(size=100),), TIMESTEP)
    with pytest.raises(ValueError, match="blocks"):
        estimate(series, Settings(300.0, max_lag=200.0))


def test_convergence_improves_with_more_data() -> None:
    gaps = drude_gaps(np.random.default_rng(13), frames=20000, replicas=4)
    settings = Settings(300.0, max_lag=1000.0)
    points = convergence(GapSeries(gaps, TIMESTEP), settings)
    assert [(p.fraction, p.timestep) for p in points] == [
        (0.25, 5.0),
        (0.5, 5.0),
        (0.75, 5.0),
        (1.0, 10.0),
        (1.0, 20.0),
    ]
    assert points[0].difference > points[2].difference > 0.0
    assert points[4].difference > points[3].difference
    assert points[3].difference < 0.1


def test_coarse_frames_give_a_warning() -> None:
    series = GapSeries((np.random.default_rng(0).normal(size=100),), 10.0)
    with pytest.warns(SamplingWarning, match="resolve modes up to 1668"):
        analyse(series, Settings(300.0))
    analyse(series, Settings(300.0, highest_mode=1650.0))


def test_impossible_subsets_are_rejected() -> None:
    series = GapSeries((np.arange(10.0),), 1.0)
    with pytest.raises(ValueError, match="fraction"):
        series.truncated(0.0)
    with pytest.raises(ValueError, match="stride"):
        series.thinned(0)
