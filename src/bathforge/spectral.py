"""Correlation functions and spectral densities from energy-gap series.

Convention. With C(t) the classical autocorrelation of the energy-gap
fluctuation, w an angular frequency and beta = 1/(k_B T)::

    J(w)   = (beta w / pi) * integral_0^inf C(t) cos(w t) dt
    lambda = integral_0^inf J(w)/w dw = beta C(0) / 2

J(w) and the reorganisation energy lambda are both energies. The quantum
correlation function that belongs to this J(w) is::

    C(t) = hbar * integral_0^inf J(w) [coth(beta hbar w/2) cos(w t) - i sin(w t)] dw

Much of the open-quantum-systems literature writes a factor 1/pi in front of that
integral instead, which makes its J(w) larger by a factor of pi.

The factor beta*w is the harmonic quantum correction. Valleau, Eisfeld and
Aspuru-Guzik (arXiv:1207.3087) favour it over the "standard" correction for the
FMO complex, because it makes J(w) nearly independent of temperature. They caution
that this could be accidental or reflect unconverged dynamics.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .series import FloatArray, GapSeries
from .units import HBAR, thermal_energy

_GAUSSIAN_WIDTHS = 3.0
_TIMES_PER_GROUP = 32


@dataclass(frozen=True, eq=False)
class Correlation:
    """A classical energy-gap autocorrelation function.

    Attributes:
        values: C(t) in cm^-2 at t = 0, dt, 2 dt, ...
        timestep: Spacing dt in fs.
    """

    values: FloatArray
    timestep: float

    @property
    def times(self) -> FloatArray:
        """Times in fs."""
        return np.arange(self.values.size) * self.timestep

    def windowed(self, window: str) -> Correlation:
        """Return a copy damped by a window that equals 1 at t = 0.

        A window reduces ringing from the finite length of C(t) and broadens every
        peak. Because it is 1 at t = 0, it leaves the reorganisation energy alone.

        Args:
            window: ``none``, ``gaussian`` or ``hann``.
        """
        position = np.arange(self.values.size) / self.values.size
        match window:
            case "none":
                weights = np.ones_like(position)
            case "gaussian":
                weights = np.exp(-0.5 * (_GAUSSIAN_WIDTHS * position) ** 2)
            case "hann":
                weights = 0.5 * (1.0 + np.cos(np.pi * position))
            case _:
                msg = f"unknown window {window!r}"
                raise ValueError(msg)
        return Correlation(self.values * weights, self.timestep)


@dataclass(frozen=True, eq=False)
class SpectralDensity:
    """A spectral density J on a grid of frequencies.

    Attributes:
        energy: hbar*w in cm^-1, increasing and starting at 0.
        values: J in cm^-1.
        slope: Limit of J/(hbar*w) at zero frequency. It is needed for the
            reorganisation energy and does not follow from ``values``.
    """

    energy: FloatArray
    values: FloatArray
    slope: float

    def __post_init__(self) -> None:
        """Check that the grid can be integrated from zero frequency."""
        if self.energy.ndim != 1 or self.energy.shape != self.values.shape:
            msg = "energy and values must be one-dimensional and equally long"
            raise ValueError(msg)
        if self.energy.size < 2 or self.energy[0] != 0.0:  # noqa: PLR2004
            msg = "the energy grid must start at 0 and have at least 2 points"
            raise ValueError(msg)
        if not np.isfinite(self.energy).all() or (np.diff(self.energy) <= 0.0).any():
            msg = "the energy grid must be finite and strictly increasing"
            raise ValueError(msg)
        if not (np.isfinite(self.values).all() and math.isfinite(self.slope)):
            msg = "the values and the slope of J must be finite"
            raise ValueError(msg)

    @property
    def over_energy(self) -> FloatArray:
        """J/(hbar*w), including its limit at zero frequency."""
        ratio = np.empty_like(self.values)
        ratio[0] = self.slope
        ratio[1:] = self.values[1:] / self.energy[1:]
        return ratio

    @property
    def reorganisation_energy(self) -> float:
        """The reorganisation energy lambda in cm^-1."""
        return float(np.trapezoid(self.over_energy, self.energy))


def autocorrelation(series: GapSeries, max_lag: float | None = None) -> Correlation:
    """Estimate the autocorrelation function of the energy-gap fluctuation.

    The estimator divides by the number of frame pairs at each lag, counting only
    pairs in which both frames have an energy. Fluctuations are
    taken about the mean of each trajectory, so differences between trajectories,
    which are static disorder, are left out. Trajectories are weighted by their
    number of pairs.

    Args:
        series: Energy gaps of one site.
        max_lag: Longest lag in fs. The default is a tenth of the shortest
            trajectory, because long lags average over few independent pairs.
    """
    lags = lag_count(series, max_lag)
    products = np.zeros(lags + 1)
    pairs = np.zeros(lags + 1)
    for replica in series.replicas:
        x, valid = fluctuation(replica)
        products += lagged_products(x, 0, x.size, lags)
        pairs += lagged_products(valid, 0, x.size, lags).round()
    if not pairs.all():
        lag = np.argmin(pairs) * series.timestep
        msg = f"too many frames are missing: no two frames are {lag:g} fs apart"
        raise ValueError(msg)
    return Correlation(products / pairs, series.timestep)


def fluctuation(replica: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the deviation from the mean, and 1 or 0 for present or missing frames.

    The deviation is 0 where the frame is missing, so that it adds nothing to a sum of
    products. The second array gives the number of terms in that sum.
    """
    valid = ~np.isnan(replica)
    # The mean of equal numbers can differ from them by rounding. Taking one of them
    # off first makes the deviation of a constant exactly zero.
    shifted = replica - replica[valid.argmax()]
    return np.where(valid, shifted - np.nanmean(shifted), 0.0), valid.astype(np.float64)


def lag_count(series: GapSeries, max_lag: float | None) -> int:
    """Convert the longest lag in fs to a number of frames, or choose a default."""
    if max_lag is None:
        lags = max(series.shortest // 10, 1)
    else:
        lags = round(max_lag / series.timestep)
    if not 1 <= lags < series.shortest:
        longest = (series.shortest - 1) * series.timestep
        msg = f"max_lag must be between {series.timestep} and {longest} fs"
        raise ValueError(msg)
    return lags


def lagged_products(
    x: FloatArray, start: int, stop: int, lags: int, y: FloatArray | None = None
) -> FloatArray:
    """Return the sum of x(t) y(t + lag) for each lag from 0 to ``lags``.

    The sum runs over ``start <= t < stop`` with ``t + lag`` inside ``y``, so the
    results for adjacent ranges add up to the result for the whole. By default, ``y``
    is ``x``.
    """
    head, tail = x[start:stop], (x if y is None else y)[start : stop + lags]
    size = 2 ** int(np.ceil(np.log2(head.size + tail.size)))
    # For a full autocorrelation (or the last block), both slices are identical.
    first = np.fft.rfft(head, size)
    same = y is None and head.size == tail.size
    second = first if same else np.fft.rfft(tail, size)
    products: FloatArray = np.fft.irfft(first.conj() * second, size)[: lags + 1]
    return products


def spectral_density(
    correlation: Correlation,
    temperature: float,
    correction: str = "harmonic",
    resolution: float | None = None,
) -> SpectralDensity:
    """Transform a classical correlation function into a spectral density.

    With the harmonic correction, the result satisfies lambda = beta C(0)/2 to
    rounding error on its own grid, which runs from 0 to the Nyquist frequency.

    Args:
        correlation: Classical C(t), windowed beforehand if wanted.
        temperature: Temperature of the simulation in K.
        correction: Quantum correction: ``harmonic`` (beta*hbar*w/2) or ``standard``
            (tanh(beta*hbar*w/2)). See the module documentation.
        resolution: Largest allowed grid spacing in cm^-1. A finer grid interpolates
            by zero padding and adds no information.
    """
    thermal = thermal_energy(temperature)
    size = 2 * correlation.values.size
    if resolution is not None:
        if resolution <= 0.0:
            msg = f"resolution must be positive, got {resolution}"
            raise ValueError(msg)
        spacing = 2.0 * np.pi * HBAR / correlation.timestep
        size = max(size, 2 * int(np.ceil(0.5 * spacing / resolution)))
    # Extending C(t) evenly to negative times gives t = 0 half the weight of the
    # other points in the one-sided integral, as the trapezoidal rule requires.
    even = np.zeros(size)
    even[: correlation.values.size] = correlation.values
    even[size - correlation.values.size + 1 :] = correlation.values[:0:-1]
    integral = 0.5 * correlation.timestep * np.fft.rfft(even).real
    energy = (
        np.arange(integral.size) * 2.0 * np.pi * HBAR / (size * correlation.timestep)
    )
    match correction:
        case "harmonic":
            factor = energy / (2.0 * thermal)
        case "standard":
            factor = np.tanh(energy / (2.0 * thermal))
        case _:
            msg = f"unknown quantum correction {correction!r}"
            raise ValueError(msg)
    prefactor = 2.0 / (np.pi * HBAR)
    slope = prefactor * float(integral[0]) / (2.0 * thermal)
    return SpectralDensity(energy, prefactor * factor * integral, slope)


def quantum_correlation(
    density: SpectralDensity, temperature: float, times: FloatArray
) -> NDArray[np.complexfloating]:
    """Return the quantum bath correlation function C(t) in cm^-2.

    This is the integral of J [coth(beta hbar w/2) cos(w t) - i sin(w t)] over
    hbar*w. Its value is reliable up to about 2 pi hbar divided by the grid spacing.

    Args:
        density: The spectral density.
        temperature: Temperature in K.
        times: Times in fs.
    """
    thermal = thermal_energy(temperature)
    even, odd = thermal_weight(density, thermal), density.values
    real, imaginary = fourier_integrals(density.energy, even, odd, times)
    return real - 1j * imaginary


def thermal_weight(density: SpectralDensity, thermal: float) -> FloatArray:
    """Return J coth(hbar*w / 2 k_B T), including its limit at zero frequency."""
    weight = np.empty_like(density.values)
    weight[0] = 2.0 * thermal * density.slope
    weight[1:] = density.values[1:] / np.tanh(density.energy[1:] / (2.0 * thermal))
    return weight


def fourier_integrals(
    energy: FloatArray, even: FloatArray, odd: FloatArray, times: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Integrate ``even`` cos(x t/hbar) and ``odd`` sin(x t/hbar) over x = energy.

    Times are handled in small groups to keep the memory use low.
    """
    steps = np.diff(energy)
    weights = 0.5 * (np.append(steps, 0.0) + np.append(0.0, steps))
    even, odd = weights * even, weights * odd
    frequencies = energy / HBAR
    cosines, sines = np.empty(times.size), np.empty(times.size)
    for start in range(0, times.size, _TIMES_PER_GROUP):
        group = slice(start, start + _TIMES_PER_GROUP)
        phase = np.outer(times[group], frequencies)
        cosines[group] = np.cos(phase) @ even
        sines[group] = np.sin(phase) @ odd
    return cosines, sines
