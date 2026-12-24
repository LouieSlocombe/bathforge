"""Tests for error estimates and convergence checks."""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from bathforge.analysis import (
    ConvergenceWarning,
    DriftWarning,
    SamplingWarning,
    Settings,
    analyse,
    compare_fits,
    convergence,
    drift,
    estimate,
    fit_errors,
    mean_error,
)
from bathforge.fluctuations import lagged_products
from bathforge.models import Fit, FitWarning, fit, fit_quietly
from bathforge.series import FloatArray, GapSeries
from bathforge.spectral import Correlation, autocorrelation
from bathforge.units import BOLTZMANN, HBAR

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


def vibration_gap(rng: np.random.Generator, frames: int) -> FloatArray:
    """Draw a 740 cm^-1 vibration with a reorganisation energy of 48 cm^-1."""
    phase = 740.0 / HBAR * TIMESTEP * np.arange(frames)
    # Phase noise gives the vibration a finite width.
    phase += np.cumsum(rng.normal(0.0, 0.12, frames)) + rng.uniform(0.0, 6.28)
    return 2.0 * math.sqrt(48.0 * THERMAL) * np.cos(phase)


# A few of the 300 trajectories give a drift warning by chance.
@pytest.mark.filterwarnings("ignore::bathforge.analysis.DriftWarning")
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


@pytest.mark.parametrize("offset", [0.0, 60.0])
def test_errors_of_the_mean_match_the_spread(offset: float) -> None:
    # An offset stands for motion slower than a trajectory, which blocks cannot see.
    rng = np.random.default_rng(59)
    gaps = drude_gaps(rng, frames=3000, replicas=8 * 60)
    results = []
    for first in range(0, len(gaps), 8):
        moved = [gap + rng.normal(0.0, offset) for gap in gaps[first : first + 8]]
        series = GapSeries(tuple(moved), TIMESTEP)
        results.append((series.mean, mean_error(series, 1000.0)))
    means, errors = np.transpose(results)
    claimed = math.sqrt(np.mean(errors**2))
    assert 0.8 < claimed / means.std() < 1.5
    with pytest.raises(ValueError, match="error of the mean"):
        mean_error(GapSeries(gaps[:1], TIMESTEP), 10000.0)


def test_parameter_errors_match_the_spread_of_independent_trajectories() -> None:
    settings = Settings(300.0, max_lag=500.0)
    rng = np.random.default_rng(23)
    values, errors = [], []
    for _ in range(40):
        series = GapSeries((vibration_gap(rng, 4000),), TIMESTEP)
        result = fit_quietly(autocorrelation(series, 500.0), 300.0, 0, 1)
        [error] = fit_errors(series, settings, result).errors or ()
        [term] = result.brownian
        names = ("reorganisation_energy", "energy", "width")
        values.append([getattr(term, name) for name in names])
        errors.append([error[name] for name in names])
    claimed = np.sqrt(np.mean(np.square(errors), axis=0))
    assert claimed / np.std(values, axis=0) == pytest.approx(1.0, abs=0.3)


def test_a_fit_with_the_wrong_terms_gives_a_warning() -> None:
    series = GapSeries((vibration_gap(np.random.default_rng(8), 6000),), TIMESTEP)
    correlation = autocorrelation(series, 1500.0)
    with pytest.warns(FitWarning, match=r"misses C\(t\) by \d\d% of C\(0\)"):
        fit(correlation, 300.0, drude=1)
    fit(correlation, 300.0, drude=0, brownian=1)


def test_comparing_fits_finds_the_number_of_terms() -> None:
    rng = np.random.default_rng(29)
    [gap] = drude_gaps(rng, frames=8000)
    series = GapSeries((gap + vibration_gap(rng, 8000),), TIMESTEP)
    settings = Settings(300.0, max_lag=500.0)
    candidates = compare_fits(series, settings, [(1, 0), (0, 1), (1, 1), (1, 2)])
    held_out = [candidate.held_out for candidate in candidates]
    assert held_out[2] < 0.7 * min(held_out[:2])
    assert held_out[3] > 0.95 * held_out[2]
    differences = [candidate.fit.difference for candidate in candidates]
    assert differences[3] <= differences[2]
    gap[1000:] = math.nan
    gap[-1000:] = 0.0
    with pytest.raises(ValueError, match="compare fits"):
        compare_fits(GapSeries((gap,), TIMESTEP), settings, [(1, 0)])


def pooled(trajectories: Sequence[Sequence[FloatArray]], lags: int) -> FloatArray:
    """Return C(t) from pairs within segments, about the mean of each trajectory."""
    products, pairs = np.zeros(lags + 1), np.zeros(lags + 1)
    for segments in trajectories:
        mean = np.nanmean(np.concatenate(segments))
        for x in segments:
            for lag in range(lags + 1):
                terms = (x[: x.size - lag] - mean) * (x[lag:] - mean)
                products[lag] += np.nansum(terms)
                pairs[lag] += np.count_nonzero(~np.isnan(terms))
    return products / pairs


@pytest.mark.parametrize("missing", ["none", "in a row", "scattered"])
def test_data_left_out_do_not_reach_the_fit(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=1000), rng.normal(size=600)
    if missing == "in a row":
        a[650:680] = math.nan
    elif missing == "scattered":
        a[rng.choice(1000, 30, replace=False)] = math.nan
    settings = Settings(300.0, max_lag=500.0)

    def fitted() -> list[FloatArray]:
        """Return every C(t) that is fitted: five folds, then all the data."""
        seen = []

        def capture(correlation: Correlation, *options: Any) -> Fit:
            seen.append(correlation.values)
            return fit_quietly(correlation, *options)

        monkeypatch.setattr("bathforge.analysis.fit_quietly", capture)
        compare_fits(GapSeries((a, b), TIMESTEP), settings, [(1, 0)])
        return seen

    before = fitted()
    if missing != "scattered":  # Those would be filled in.
        # The eight blocks have 200 frames each, and the second fold leaves out two.
        assert before[1] == pytest.approx(pooled([[a[:200], a[600:]], [b]], 100))
        assert before[5] == pytest.approx(pooled([[a], [b]], 100))
    # The fourth fold leaves out the end of one trajectory and the start of another.
    a[800:] += 100.0
    b[:200] = rng.normal(size=200)
    changed = [bool((x != y).any()) for x, y in zip(before, fitted(), strict=True)]
    assert changed == [True, True, True, False, True, True]


def test_unconverged_results_give_a_warning() -> None:
    [gap] = drude_gaps(np.random.default_rng(13), frames=2000)
    series, settings = GapSeries((gap,), TIMESTEP), Settings(300.0, max_lag=1000.0)
    with pytest.warns(ConvergenceWarning, match="using 60% of each trajectory"):
        convergence(series, settings, fractions=[0.6, 0.5], strides=[])
    # Frames 200 fs apart miss the 100 fs relaxation.
    with pytest.warns(ConvergenceWarning, match="using frames every 200 fs"):
        convergence(series, settings, fractions=[], strides=[50, 40])


@pytest.mark.parametrize("vibrations", [0, 1])
def test_missing_frames_change_results_by_less_than_their_errors(
    vibrations: int,
) -> None:
    settings = Settings(300.0, max_lag=1000.0)
    rng = np.random.default_rng(19)
    gaps = drude_gaps(rng, frames=12000, replicas=2)
    for _ in range(vibrations):
        gaps = tuple(gap + vibration_gap(rng, 12000) for gap in gaps)
    full = estimate(GapSeries(gaps, TIMESTEP), settings)
    damaged = [np.where(rng.random(12000) < 0.01, math.nan, gap) for gap in gaps]
    series = GapSeries(tuple(damaged), TIMESTEP)
    assert 150 < series.missing < 350
    result = estimate(series, settings)
    # This includes high frequencies, where J and its error are very small.
    change = np.abs(result.density.values - full.density.values)
    assert (change <= full.error).all()
    lams = [e.density.reorganisation_energy for e in (full, result)]
    assert abs(lams[0] - lams[1]) < 0.1 * full.reorganisation_error
    assert result.reorganisation_error == pytest.approx(
        full.reorganisation_error, rel=0.1
    )


def test_too_many_missing_frames_stop_the_analysis() -> None:
    gap = np.random.default_rng(1).normal(size=1000)
    gap[::10] = math.nan
    series = GapSeries((gap,), TIMESTEP)
    with pytest.raises(ValueError, match="100 of 1000 frames have no energy"):
        analyse(series, Settings(300.0))
    analyse(series, Settings(300.0, max_missing=0.1))
    # With every other frame missing, no pair is an odd number of frames apart.
    gap[1::2] = math.nan
    with pytest.raises(ValueError, match="no two frames are 5 fs apart"):
        analyse(GapSeries((gap,), TIMESTEP), Settings(300.0, max_missing=1.0))
    # The longest lags are covered by the first block alone.
    gap = np.random.default_rng(1).normal(size=800)
    gap[150:] = math.nan
    gap[790:] = 0.0
    with pytest.raises(ValueError, match="error estimate"):
        estimate(GapSeries((gap,), TIMESTEP), Settings(300.0, 500.0, max_missing=1.0))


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


def test_a_gap_that_never_changes_has_no_bath() -> None:
    # The mean of these numbers differs from them by rounding.
    gap = np.full(2000, 12500.1)
    assert gap.mean() != gap[0]
    gap[7] = math.nan
    series, settings = GapSeries((gap,), TIMESTEP), Settings(300.0, max_lag=500.0)
    result = estimate(series, settings)
    assert result.density.reorganisation_energy == 0.0
    assert result.reorganisation_error == 0.0
    points = convergence(series, settings, fractions=[0.5, 0.75], strides=[2, 4])
    assert [point.difference for point in points] == [0.0] * 4


def test_discarding_the_start_removes_a_drift() -> None:
    settings = Settings(300.0)
    [gap] = drude_gaps(np.random.default_rng(2), frames=6000)
    offset = 3000.0 * np.exp(-np.arange(6000) * TIMESTEP / 1500.0)
    clean = estimate(GapSeries((gap,), TIMESTEP), settings)
    drifting = GapSeries((gap + offset,), TIMESTEP)
    with pytest.warns(DriftWarning, match="Discard the start"):
        wrong = analyse(drifting, settings)
    assert wrong.reorganisation_energy > 300.0

    kept = drifting.without_start(12000.0)
    assert kept.shortest == 3600
    result = estimate(kept, settings)
    difference = abs(
        result.density.reorganisation_energy - clean.density.reorganisation_energy
    )
    assert difference < result.reorganisation_error


def test_drift_is_rare_without_an_offset() -> None:
    rng = np.random.default_rng(17)
    gaps = drude_gaps(rng, frames=4000, replicas=400)
    chances = np.array([drift(GapSeries((g,), TIMESTEP)).probability for g in gaps])
    assert np.mean(chances < 0.5) == pytest.approx(0.5, abs=0.1)
    assert np.mean(chances < 1e-3) < 0.01
    # Trajectories that drift in opposite directions must not cancel.
    offset = 600.0 * np.exp(-np.arange(4000) * TIMESTEP / 1500.0)
    both = drift(GapSeries((gaps[0] + offset, gaps[1] - offset), TIMESTEP))
    assert both.probability < 1e-3
    assert both.size > 3.0 * both.expected
    assert drift(GapSeries((np.ones(50),), TIMESTEP)).probability == 1.0
    late = np.where(np.arange(4000) < 400, math.nan, gaps[0])
    assert drift(GapSeries((late,), TIMESTEP)).probability == 1.0


@pytest.mark.parametrize("time", [-1.0, math.nan, 46.0])
def test_impossible_discards_are_rejected(time: float) -> None:
    series = GapSeries((np.arange(10.0), np.arange(20.0)), TIMESTEP)
    assert series.without_start(38.0).shortest == 2
    with pytest.raises(ValueError, match="discard"):
        series.without_start(time)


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
