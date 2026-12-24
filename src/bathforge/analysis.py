"""Spectral densities with error estimates and convergence checks."""

import dataclasses
import itertools
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import f as f_distribution

from .models import Fit, fit_quietly, misfit, with_errors
from .provenance import ResultWarning
from .series import FloatArray, GapSeries
from .spectral import (
    Correlation,
    SpectralDensity,
    autocorrelation,
    fluctuation,
    lag_count,
    lagged_products,
    spectral_density,
)
from .units import nyquist_energy, thermal_energy

_MIN_BLOCKS = 4
_MAX_BLOCKS_PER_TRAJECTORY = 20
_MAX_REFITS = 20
_FOLDS = 5
_DRIFT_PROBABILITY = 1e-3
LARGEST_DIFFERENCE = 0.1
"""Largest `ConvergencePoint.difference` that gives no warning."""


class SamplingWarning(ResultWarning):
    """The frames are too far apart to resolve the fastest vibration."""


class DriftWarning(ResultWarning):
    """The mean energy gap changes along the trajectories."""


class ConvergenceWarning(ResultWarning):
    """The result still changes with the amount of data."""


@dataclass(frozen=True)
class Settings:
    """How to turn an energy-gap series into a spectral density.

    Attributes:
        temperature: Temperature of the simulation in K.
        max_lag: Longest lag of C(t) in fs; ``None`` for a tenth of the shortest
            trajectory.
        window: Damping of C(t): ``none``, ``gaussian`` or ``hann``.
        correction: Quantum correction: ``harmonic`` or ``standard``.
        highest_mode: Highest vibration present in the simulation, in cm^-1. The
            default covers C-H and N-H stretches. Faster motion than the frames can
            resolve is not lost: it reappears at a wrong, lower frequency.
        max_missing: Largest fraction of frames that may lack an energy.
    """

    temperature: float
    max_lag: float | None = None
    window: str = "gaussian"
    correction: str = "harmonic"
    highest_mode: float = 3200.0
    max_missing: float = 0.05


@dataclass(frozen=True, eq=False)
class Estimate:
    """A spectral density with standard errors.

    Attributes:
        density: The spectral density from all the data.
        error: Standard error of J at each frequency, in cm^-1.
        reorganisation_error: Standard error of lambda, in cm^-1.
        blocks: Number of blocks behind the errors. Few blocks give rough errors.
    """

    density: SpectralDensity
    error: FloatArray
    reorganisation_error: float
    blocks: int


@dataclass(frozen=True, eq=False)
class ConvergencePoint:
    """The result from part of the data, compared with the result from all of it.

    Attributes:
        fraction: Fraction of each trajectory used.
        timestep: Frame spacing used, in fs.
        density: Spectral density from this part of the data.
        difference: Integral of abs(J - J_all)/(hbar*w) over the shared frequency
            range, relative to the full reorganisation energy. It is 0 for a gap that
            never changes, which has no reorganisation energy.
    """

    fraction: float
    timestep: float
    density: SpectralDensity
    difference: float


@dataclass(frozen=True)
class Drift:
    """How far the start of the trajectories lies from their end.

    Attributes:
        size: Difference between the mean gap of the first tenth and the last half
            of a trajectory, in cm^-1. It is the root mean square over trajectories.
        expected: Size in cm^-1 that chance alone would give.
        probability: Chance of a difference this large without any drift.
    """

    size: float
    expected: float
    probability: float


def analyse(series: GapSeries, settings: Settings) -> SpectralDensity:
    """Compute the spectral density of one site.

    Warns:
        SamplingWarning: If the frames are too far apart for ``highest_mode``.
        DriftWarning: If the mean gap changes along the trajectories by more than
            chance allows. About 1 in 200 sites without a drift also gives it.

    Raises:
        ValueError: If more than ``max_missing`` of the frames lack an energy.
    """
    check_missing(series, settings.max_missing)
    limit = nyquist_energy(series.timestep)
    if limit < settings.highest_mode:
        msg = (
            f"frames every {series.timestep:g} fs resolve modes up to {limit:.0f} "
            f"cm^-1, below the highest mode of {settings.highest_mode:.0f} cm^-1"
        )
        warnings.warn(msg, SamplingWarning, stacklevel=2)
    change = drift(series, settings.max_lag)
    if change.probability < _DRIFT_PROBABILITY:
        msg = (
            "the mean gap of the first tenth of the trajectories differs from that of "
            f"the last half by {change.size:.0f} cm^-1, where chance gives "
            f"{change.expected:.0f} cm^-1. Discard the start, or use longer "
            "trajectories if the gap has slow fluctuations"
        )
        warnings.warn(msg, DriftWarning, stacklevel=2)
    return _transform(autocorrelation(series, settings.max_lag), settings)


def check_missing(series: GapSeries, allowed: float, frames: str = "frames") -> None:
    """Raise an error if too many frames lack an energy.

    Args:
        series: Energy gaps of one site.
        allowed: Largest fraction of the frames without an energy.
        frames: What to call the frames in the message.
    """
    if series.missing > allowed * series.frames:
        msg = (
            f"{series.missing} of {series.frames} {frames} have no energy, more than "
            f"the allowed fraction of {allowed:g}"
        )
        raise ValueError(msg)


def drift(series: GapSeries, max_lag: float | None = None) -> Drift:
    """Compare the mean gap at the start and at the end of the trajectories.

    This is Geweke's test of the first tenth against the last half. The error of each
    mean comes from the autocorrelation function of the last half, so that the drift
    itself does not hide the difference.

    Args:
        series: Energy gaps of one site.
        max_lag: Longest lag of the autocorrelation function in fs; by default a
            tenth of the shortest trajectory.
    """
    lags = min(lag_count(series, max_lag), series.shortest // 2 - 1)
    # The weights keep the sum over lags from becoming negative.
    weights = 2.0 * (1.0 - np.arange(lags + 1) / (lags + 1))
    weights[0] = 1.0
    total, frames = 0.0, 0.0
    differences, shares = [], []
    for replica in series.replicas:
        first, last = replica[: -(-replica.size // 10)], replica[replica.size // 2 :]
        counts = [np.count_nonzero(~np.isnan(part)) for part in (first, last)]
        if not all(counts):
            continue
        x, _ = fluctuation(last)
        total += float(weights @ lagged_products(x, 0, x.size, lags))
        frames += counts[1]
        differences.append(np.nanmean(first) - np.nanmean(last))
        shares.append(1.0 / counts[0] + 1.0 / counts[1])
    # The variance of the mean of n frames is this noise divided by n.
    noise = total / frames if frames else 0.0
    if noise <= 0.0:
        return Drift(0.0, 0.0, 1.0)
    squares, count = np.square(differences), len(differences)
    ratio = float(np.mean(squares / shares)) / noise
    freedom = 1.5 * frames / max(lags, 1)
    return Drift(
        float(np.sqrt(squares.mean())),
        float(np.sqrt(noise * np.mean(shares))),
        float(f_distribution.sf(ratio, count, freedom)),
    )


def estimate(series: GapSeries, settings: Settings) -> Estimate:
    """Compute the spectral density of one site with standard errors.

    The errors come from a delete-one-block jackknife. Each trajectory is split into
    blocks at least twice as long as the longest lag. The errors are too small when
    the gap has fluctuations slower than a block, or when a few trajectories do not
    represent the ensemble.
    """
    density = analyse(series, settings)
    reduced = jackknife(series, settings.max_lag)
    samples = [_transform(correlation, settings) for correlation in reduced]
    scale = np.sqrt(len(samples) - 1)
    error = scale * np.std([sample.values for sample in samples], axis=0)
    total = scale * np.std([sample.reorganisation_energy for sample in samples])
    return Estimate(density, error, float(total), len(samples))


def jackknife(
    series: GapSeries, max_lag: float | None = None, groups: int | None = None
) -> list[Correlation]:
    """Return C(t) without each block of the data in turn.

    The standard error of any quantity is its standard deviation over these samples
    times sqrt(samples - 1).

    Args:
        series: Energy gaps of one site.
        max_lag: Longest lag in fs; by default a tenth of the shortest trajectory.
        groups: Largest number of samples. Neighbouring blocks are joined to reach it.
    """
    products, pairs = _grouped_blocks(series, max_lag, groups)
    return _leave_one_out(products, pairs, series.timestep)


def mean_error(series: GapSeries, max_lag: float | None = None) -> float:
    """Return the standard error of the mean energy gap in cm^-1.

    One estimate comes from blocks of the trajectories. With two or more trajectories,
    a second one comes from the differences between them, which also show motion slower
    than a trajectory. The larger is returned, which is cautious for few trajectories.

    Args:
        series: Energy gaps of one site.
        max_lag: Longest lag in fs used for J(w). It sets the length of the blocks.
    """
    return block_error(series.replicas, lag_count(series, max_lag))


def block_error(replicas: Sequence[FloatArray], lags: int) -> float:
    """Return the standard error of the mean of any quantity; see `mean_error`.

    Args:
        replicas: Values along each trajectory, with NaN for missing frames.
        lags: Half the shortest length of a block, in frames.
    """
    blocks = [
        replica[start:stop]
        for replica in replicas
        for start, stop in itertools.pairwise(block_edges(replica.size, lags))
    ]
    errors = []
    for parts in (blocks, replicas):
        sums = np.array([np.nansum(part) for part in parts])
        counts = np.array([np.count_nonzero(~np.isnan(part)) for part in parts])
        left = counts.sum() - counts
        if len(parts) > 1 and left.all():
            means = (sums.sum() - sums) / left
            errors.append(float(np.sqrt(len(parts) - 1) * np.std(means)))
    if not errors:
        msg = "the error of the mean needs longer trajectories or a shorter max_lag"
        raise ValueError(msg)
    return max(errors)


def fit_errors(series: GapSeries, settings: Settings, fitted: Fit) -> Fit:
    """Add standard errors to the parameters of a fit to the series.

    The errors come from refits to at most 20 samples from `jackknife`. They describe
    the scatter around this fit, and do not show whether its terms are the right ones.
    """
    samples = jackknife(series, settings.max_lag, _MAX_REFITS)
    return with_errors(fitted, samples, settings.temperature)


@dataclass(frozen=True, eq=False)
class Candidate:
    """A fit with one choice of terms, judged on data it has not seen.

    Attributes:
        fit: Fit to all the data.
        held_out: Root-mean-square error of C(t), relative to C(0), for parts of the
            data left out of the fit. It includes the noise of those parts, so only
            differences between candidates have a meaning.
    """

    fit: Fit
    held_out: float


def compare_fits(
    series: GapSeries, settings: Settings, counts: Sequence[tuple[int, int]]
) -> list[Candidate]:
    """Fit different numbers of terms and test each on data left out of the fit.

    Extra terms always lower the error of the fitted data, but not the error of data
    left out. Prefer the fewest terms whose ``held_out`` is close to the smallest.

    Each of five tests leaves out neighbouring blocks of the trajectories. The data are
    split before their mean is taken and before frames are paired, so nothing about the
    part left out reaches the fit.

    Args:
        series: Energy gaps of one site.
        settings: Temperature and longest lag to use.
        counts: Numbers of overdamped terms and of damped vibrations to try.
    """
    temperature = settings.temperature
    thermal = thermal_energy(temperature)
    full = autocorrelation(series, settings.max_lag)
    try:
        folds = _folds(series, lag_count(series, settings.max_lag))
    except ValueError as error:
        msg = f"cannot compare fits: {error}"
        raise ValueError(msg) from error
    candidates = []
    for drude, brownian in counts:
        errors = [
            misfit(fit_quietly(seen, temperature, drude, brownian), unseen, thermal)
            for seen, unseen in folds
        ]
        candidates.append(
            Candidate(
                fit_quietly(full, temperature, drude, brownian),
                float(np.sqrt(np.mean(np.square(errors)))),
            )
        )
    return candidates


def convergence(
    series: GapSeries,
    settings: Settings,
    fractions: Sequence[float] = (0.25, 0.5, 0.75),
    strides: Sequence[int] = (2, 4),
) -> list[ConvergencePoint]:
    """Repeat the analysis with shorter trajectories and with wider frame spacing.

    The longest lag stays the same throughout. A converged result has a small
    ``difference`` for the largest fraction and the smallest stride.

    Warns:
        ConvergenceWarning: If either of those is above `LARGEST_DIFFERENCE`. The
            check is cautious, because the full data are closer to convergence than
            any part of them.
    """
    lags = lag_count(series, settings.max_lag)
    fixed = dataclasses.replace(settings, max_lag=lags * series.timestep)
    full = analyse(series, fixed)
    parts = [(fraction, series.truncated(fraction)) for fraction in fractions]
    parts += [(1.0, series.thinned(stride)) for stride in strides]
    points = []
    for fraction, part in parts:
        density = _transform(autocorrelation(part, fixed.max_lag), fixed)
        shared = full.energy <= density.energy[-1]
        other = np.interp(full.energy[shared], density.energy, density.over_energy)
        gap = np.abs(other - full.over_energy[shared])
        difference = float(np.trapezoid(gap, full.energy[shared]))
        if difference:
            difference /= full.reorganisation_energy
        points.append(ConvergencePoint(fraction, part.timestep, density, difference))
    lengths, spacings = points[: len(fractions)], points[len(fractions) :]
    if lengths:
        longest = max(lengths, key=lambda point: point.fraction)
        _check(longest, f"using {longest.fraction:.0%} of each trajectory")
    if spacings:
        finest = min(spacings, key=lambda point: point.timestep)
        _check(finest, f"using frames every {finest.timestep:g} fs")
    return points


def _check(point: ConvergencePoint, change: str) -> None:
    """Warn if a small reduction of the data changes the result too much."""
    if point.difference > LARGEST_DIFFERENCE:
        msg = (
            f"{change} changes J by {point.difference:.0%} of the reorganisation "
            "energy, so the result may not be converged"
        )
        warnings.warn(msg, ConvergenceWarning, stacklevel=3)


def _transform(correlation: Correlation, settings: Settings) -> SpectralDensity:
    """Apply the window, transform and quantum correction."""
    damped = correlation.windowed(settings.window)
    return spectral_density(damped, settings.temperature, settings.correction)


def _folds(series: GapSeries, lags: int) -> list[tuple[Correlation, Correlation]]:
    """Return C(t) of the data to fit and C(t) of the data left out, for each test.

    A block is at least twice as long as the longest lag, so the frames before and
    after a part left out never form a pair.
    """
    blocks = [
        (index, start, stop)
        for index, replica in enumerate(series.replicas)
        for start, stop in itertools.pairwise(block_edges(replica.size, lags))
    ]
    _check_blocks(len(blocks))
    edges = np.linspace(0, len(blocks), min(_FOLDS, len(blocks)) + 1).astype(int)
    folds = []
    for first, last in itertools.pairwise(edges):
        # Frames left out count as missing, which keeps the others at their times.
        seen, unseen = [replica.copy() for replica in series.replicas], []
        parts = itertools.groupby(blocks[first:last], key=lambda block: block[0])
        for index, group in parts:
            joined = list(group)
            left_out = slice(joined[0][1], joined[-1][2])
            unseen.append(series.replicas[index][left_out])
            seen[index][left_out] = np.nan
        folds.append((_correlate(seen, series, lags), _correlate(unseen, series, lags)))
    return folds


def _correlate(
    parts: Sequence[FloatArray], series: GapSeries, lags: int
) -> Correlation:
    """Return C(t) of some parts of a series, each about its own mean."""
    present = [part for part in parts if np.count_nonzero(~np.isnan(part)) > 1]
    if not present:
        msg = "too many frames are missing"
        raise ValueError(msg)
    subset = GapSeries(tuple(present), series.timestep)
    return autocorrelation(subset, lags * series.timestep)


def _check_blocks(count: int) -> None:
    """Reject data with too few independent parts to compare with each other."""
    if count < _MIN_BLOCKS:
        msg = (
            f"only {count} blocks fit; error estimates need {_MIN_BLOCKS}. "
            "Use longer trajectories or a shorter max_lag"
        )
        raise ValueError(msg)


def _grouped_blocks(
    series: GapSeries, max_lag: float | None, groups: int | None
) -> tuple[FloatArray, FloatArray]:
    """Return lagged products and pair counts for at most ``groups`` parts.

    Join adjacent blocks when there are more than the requested number of groups.
    """
    products, pairs = _blocks(series, lag_count(series, max_lag))
    count = len(products)
    _check_blocks(count)
    if groups is not None and groups < count:
        starts = np.linspace(0, count, groups + 1).astype(int)[:-1]
        products = np.add.reduceat(products, starts)
        pairs = np.add.reduceat(pairs, starts)
    return products, pairs


def _leave_one_out(
    products: FloatArray, pairs: FloatArray, timestep: float
) -> list[Correlation]:
    """Compute C(t) from all but one group for each jackknife sample."""
    remaining = pairs.sum(axis=0) - pairs
    if not remaining.all():
        msg = "too many frames are missing for an error estimate"
        raise ValueError(msg)
    reduced = (products.sum(axis=0) - products) / remaining
    return [Correlation(values, timestep) for values in reduced]


def _blocks(series: GapSeries, lags: int) -> tuple[FloatArray, FloatArray]:
    """Return lagged products and pair counts for each block of each trajectory."""
    products, pairs = [], []
    for replica in series.replicas:
        x, valid = fluctuation(replica)
        for start, stop in itertools.pairwise(block_edges(x.size, lags)):
            products.append(lagged_products(x, start, stop, lags))
            pairs.append(lagged_products(valid, start, stop, lags).round())
    return np.array(products), np.array(pairs)


def block_edges(frames: int, lags: int) -> list[int]:
    """Split a trajectory into blocks at least twice as long as the longest lag."""
    count = min(max(frames // (2 * lags), 1), _MAX_BLOCKS_PER_TRAJECTORY)
    edges: list[int] = np.linspace(0, frames, count + 1).round().astype(int).tolist()
    return edges
