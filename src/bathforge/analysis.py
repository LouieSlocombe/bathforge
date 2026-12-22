"""Spectral densities with error estimates and convergence checks."""

import dataclasses
import itertools
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .provenance import ResultWarning
from .series import FloatArray, GapSeries
from .spectral import (
    Correlation,
    SpectralDensity,
    autocorrelation,
    lag_count,
    lagged_products,
    spectral_density,
)
from .units import nyquist_energy

_MIN_BLOCKS = 4
_MAX_BLOCKS_PER_TRAJECTORY = 20


class SamplingWarning(ResultWarning):
    """The frames are too far apart to resolve the fastest vibration."""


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
    """

    temperature: float
    max_lag: float | None = None
    window: str = "gaussian"
    correction: str = "harmonic"
    highest_mode: float = 3200.0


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
            range, relative to the full reorganisation energy.
    """

    fraction: float
    timestep: float
    density: SpectralDensity
    difference: float


def analyse(series: GapSeries, settings: Settings) -> SpectralDensity:
    """Compute the spectral density of one site.

    Warns:
        SamplingWarning: If the frames are too far apart for ``highest_mode``.
    """
    limit = nyquist_energy(series.timestep)
    if limit < settings.highest_mode:
        msg = (
            f"frames every {series.timestep:g} fs resolve modes up to {limit:.0f} "
            f"cm^-1, below the highest mode of {settings.highest_mode:.0f} cm^-1"
        )
        warnings.warn(msg, SamplingWarning, stacklevel=2)
    return _transform(autocorrelation(series, settings.max_lag), settings)


def estimate(series: GapSeries, settings: Settings) -> Estimate:
    """Compute the spectral density of one site with standard errors.

    The errors come from a delete-one-block jackknife. Each trajectory is split into
    blocks at least twice as long as the longest lag. The errors are too small when
    the gap has fluctuations slower than a block, or when a few trajectories do not
    represent the ensemble.
    """
    density = analyse(series, settings)
    lags = lag_count(series, settings.max_lag)
    products, pairs = _blocks(series, lags)
    count = len(products)
    if count < _MIN_BLOCKS:
        msg = (
            f"only {count} blocks fit; error estimates need {_MIN_BLOCKS}. "
            "Use longer trajectories or a shorter max_lag"
        )
        raise ValueError(msg)
    reduced = (products.sum(axis=0) - products) / (pairs.sum(axis=0) - pairs)
    samples = [_transform(Correlation(c, series.timestep), settings) for c in reduced]
    scale = np.sqrt(count - 1)
    error = scale * np.std([sample.values for sample in samples], axis=0)
    total = scale * np.std([sample.reorganisation_energy for sample in samples])
    return Estimate(density, error, float(total), count)


def convergence(
    series: GapSeries,
    settings: Settings,
    fractions: Sequence[float] = (0.25, 0.5, 0.75),
    strides: Sequence[int] = (2, 4),
) -> list[ConvergencePoint]:
    """Repeat the analysis with shorter trajectories and with wider frame spacing.

    The longest lag stays the same throughout. A converged result has a small
    ``difference`` for the largest fraction and the smallest stride.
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
        difference /= full.reorganisation_energy
        points.append(ConvergencePoint(fraction, part.timestep, density, difference))
    return points


def _transform(correlation: Correlation, settings: Settings) -> SpectralDensity:
    """Apply the window, transform and quantum correction."""
    damped = correlation.windowed(settings.window)
    return spectral_density(damped, settings.temperature, settings.correction)


def _blocks(series: GapSeries, lags: int) -> tuple[FloatArray, FloatArray]:
    """Return lagged products and pair counts for each block of each trajectory."""
    products, pairs = [], []
    for replica in series.replicas:
        fluctuation = replica - replica.mean()
        count = min(max(replica.size // (2 * lags), 1), _MAX_BLOCKS_PER_TRAJECTORY)
        edges = np.linspace(0, replica.size, count + 1).round().astype(int)
        for start, stop in itertools.pairwise(edges):
            products.append(lagged_products(fluctuation, start, stop, lags))
            last = np.minimum(stop, replica.size - np.arange(lags + 1))
            pairs.append(np.maximum(last - start, 0))
    return np.array(products), np.array(pairs, dtype=np.float64)
