"""Slow site-energy disorder, kept separate from the spectral density.

A spectral density from trajectories of length T describes the fluctuations about the
mean of each trajectory. Slower motion moves those means, and acts as static disorder.
The variance of the energy gap splits exactly into these two parts::

    total variance = mean variance within windows of length T
                   + variance of the means of the windows

The first part is C(0), which is already in J(w). Subtracting it from the variance of
frames far apart in time leaves the second part, so nothing is counted twice.
"""

import math
from dataclasses import dataclass

import numpy as np

from .analysis import Settings, check_missing, jackknife
from .series import FloatArray, GapSeries
from .spectral import autocorrelation

_MIN_GROUPS = 4
_MAX_GROUPS = 20


@dataclass(frozen=True)
class Disorder:
    """The distribution of one site energy over motion slower than the bath.

    Attributes:
        mean: Mean site energy over the snapshots in cm^-1.
        variance: Variance of the slow part in cm^-2. Noise can make it negative when
            the slow part is small.
        variance_error: Standard error of the variance in cm^-2.
        timescale: Time in fs that separates the two parts: motion slower than this is
            disorder, and faster motion is in J(w).
        fast_variance: Variance of the part that is in J(w), in cm^-2.
    """

    mean: float
    variance: float
    variance_error: float
    timescale: float
    fast_variance: float

    @property
    def width(self) -> float:
        """Standard deviation of the slow part in cm^-1, or 0 if it is not resolved."""
        return math.sqrt(max(self.variance, 0.0))


def slow_disorder(
    snapshots: GapSeries,
    bath: GapSeries,
    max_lag: float | None = None,
    max_missing: float = Settings.max_missing,
) -> Disorder:
    """Estimate the disorder that a spectral density leaves out.

    Both series must describe the same dynamics with the same method. Otherwise the
    difference between the methods is counted as disorder. For example, a force field
    and QM/MM give the vibrations of a pigment different variances.

    Args:
        snapshots: Energies of widely spaced frames of a long trajectory. They must
            cover many times ``timescale`` to sample the slow motion.
        bath: The densely spaced series behind the spectral density.
        max_lag: Longest lag in fs used for the spectral density.
        max_missing: Largest fraction of the snapshots that may lack an energy.
    """
    check_missing(snapshots, max_missing, "snapshots")
    fast = float(autocorrelation(bath, max_lag).values[0])
    samples = [float(c.values[0]) for c in jackknife(bath, max_lag)]
    fast_error = math.sqrt(len(samples) - 1) * float(np.std(samples))
    values = np.concatenate(snapshots.replicas)
    total, total_error = _variance(values[~np.isnan(values)])
    frames = [replica.size for replica in bath.replicas]
    # Longer trajectories contribute more to C(0), so they count more here too.
    timescale = float(np.average(frames, weights=frames)) * bath.timestep
    return Disorder(
        snapshots.mean,
        total - fast,
        math.hypot(total_error, fast_error),
        timescale,
        fast,
    )


def _variance(values: FloatArray) -> tuple[float, float]:
    """Return the variance and its standard error, from a delete-one-group jackknife.

    The values must be in order of time, without gaps for missing snapshots.
    """
    count = min(_MAX_GROUPS, values.size // 2)
    if count < _MIN_GROUPS:
        msg = (
            f"at least {2 * _MIN_GROUPS} snapshots with an energy are needed, got "
            f"{values.size}"
        )
        raise ValueError(msg)
    # Neighbouring snapshots stay together, because slow motion correlates them.
    groups = np.array_split(np.arange(values.size), count)
    samples = [np.var(np.delete(values, group), ddof=1) for group in groups]
    error = math.sqrt(count - 1) * float(np.std(samples))
    return float(np.var(values, ddof=1)), error
