"""Analytic bath models, fits to them, and discrete modes."""

import dataclasses
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.optimize import least_squares

from .provenance import ResultWarning
from .series import FloatArray
from .spectral import Correlation, SpectralDensity, spectral_density
from .units import HBAR, nyquist_energy, thermal_energy

LARGEST_MISFIT = 0.1
"""Largest relative error of C(t), and of lambda, for which a fit gives no warning.

The same limit holds for the part of lambda that the modes of a fit leave out.
"""
_GRID_STEP = 0.02
"""Spacing of the grid for a peak, in units of its width near its centre."""


class FitWarning(ResultWarning):
    """A fit does not describe its data."""


class Term(Protocol):
    """One analytic contribution to a spectral density."""

    @property
    def reorganisation_energy(self) -> float:
        """Contribution to lambda in cm^-1."""
        ...

    def over_energy(self, energy: FloatArray) -> FloatArray:
        """Return J/(hbar*w), which is finite at zero frequency."""
        ...

    def decay(self, times: FloatArray) -> FloatArray:
        """Return the classical C(t)/(2 k_B T) in cm^-1, which starts at lambda."""
        ...


@dataclass(frozen=True)
class DrudeLorentz:
    """An overdamped bath, J = (2 lambda/pi) g x / (x^2 + g^2) with x = hbar*w.

    Attributes:
        reorganisation_energy: lambda in cm^-1.
        width: g in cm^-1; the relaxation time is hbar/g.
    """

    reorganisation_energy: float
    width: float

    def over_energy(self, energy: FloatArray) -> FloatArray:
        """Return J/(hbar*w), which is finite at zero frequency."""
        scale = 2.0 * self.reorganisation_energy * self.width / np.pi
        return scale / (energy**2 + self.width**2)

    def decay(self, times: FloatArray) -> FloatArray:
        """Return the classical C(t)/(2 k_B T) in cm^-1, which starts at lambda."""
        return self.reorganisation_energy * np.exp(-self.width * times / HBAR)


@dataclass(frozen=True)
class UnderdampedBrownian:
    """A damped vibration, J = (2 lambda/pi) g e^2 x / ((e^2 - x^2)^2 + g^2 x^2).

    Attributes:
        reorganisation_energy: lambda in cm^-1.
        energy: Undamped vibration e = hbar*w_0 in cm^-1.
        width: Damping g in cm^-1.
    """

    reorganisation_energy: float
    energy: float
    width: float

    def over_energy(self, energy: FloatArray) -> FloatArray:
        """Return J/(hbar*w), which is finite at zero frequency."""
        square = self.energy**2
        scale = 2.0 * self.reorganisation_energy * self.width * square / np.pi
        return scale / ((square - energy**2) ** 2 + (self.width * energy) ** 2)

    def decay(self, times: FloatArray) -> FloatArray:
        """Return the classical C(t)/(2 k_B T) in cm^-1, which starts at lambda."""
        # The frequency is imaginary when the damping exceeds twice the energy.
        frequency = np.sqrt(complex(self.energy**2 - 0.25 * self.width**2))
        frequency = frequency or 1e-6 * self.energy
        rate = -0.5 * self.width + 1j * frequency
        other = -0.5 * self.width - 1j * frequency
        waves = rate * np.exp(other * times / HBAR) - other * np.exp(
            rate * times / HBAR
        )
        return self.reorganisation_energy * (waves / (rate - other)).real


def evaluate(terms: Sequence[Term], energy: FloatArray) -> SpectralDensity:
    """Return the sum of analytic terms on a grid that starts at zero."""
    ratio = np.sum([term.over_energy(energy) for term in terms], axis=0)
    return SpectralDensity(energy, ratio * energy, float(ratio[0]))


def classical_correlation(
    terms: Sequence[Term], temperature: float, frames: int, timestep: float
) -> Correlation:
    """Return the classical C(t) of analytic terms at evenly spaced times."""
    times = np.arange(frames) * timestep
    total = np.sum([term.decay(times) for term in terms], axis=0)
    return Correlation(2.0 * thermal_energy(temperature) * total, timestep)


@dataclass(frozen=True, eq=False)
class Fit:
    """A fit of analytic terms to a classical correlation function.

    Attributes:
        drude: Overdamped terms.
        brownian: Damped vibrations, by increasing energy.
        target: Reorganisation energy of the fitted data, in cm^-1.
        difference: Root-mean-square error of the fitted C(t), relative to C(0).
        errors: Standard error of each parameter of each term, by name and in the
            order of ``terms``, if known.
    """

    drude: tuple[DrudeLorentz, ...]
    brownian: tuple[UnderdampedBrownian, ...]
    target: float
    difference: float
    errors: tuple[dict[str, float], ...] | None = None

    @property
    def terms(self) -> tuple[Term, ...]:
        """All terms together."""
        return (*self.drude, *self.brownian)

    @property
    def reorganisation_energy(self) -> float:
        """Reorganisation energy of the fit, in cm^-1."""
        return sum(term.reorganisation_energy for term in self.terms)


def fit(
    correlation: Correlation, temperature: float, drude: int = 1, brownian: int = 0
) -> Fit:
    """Fit overdamped and underdamped terms to a classical correlation function.

    The fit works on C(t) and not on J, because J is distorted by the finite length
    of C(t) and by any window. Give it C(t) without a window: a window would make
    vibrations decay too fast. In the frequency domain, the fit minimises the squared
    error of J/(hbar*w), so each feature counts by its share of lambda.

    Vibrations are added one at a time where the remaining error is largest, and all
    terms are refined after each addition.

    Args:
        correlation: Classical C(t) without a window.
        temperature: Temperature of the simulation in K.
        drude: Number of overdamped terms.
        brownian: Number of damped vibrations.

    Warns:
        FitWarning: If the error of C(t) or of lambda is above `LARGEST_MISFIT`.
    """
    result = fit_quietly(correlation, temperature, drude, brownian)
    shift = abs(result.reorganisation_energy / result.target - 1.0)
    if max(result.difference, shift) > LARGEST_MISFIT:
        msg = (
            f"the fit misses C(t) by {result.difference:.0%} of C(0) and the "
            f"reorganisation energy by {shift:.0%}; try other numbers of terms"
        )
        warnings.warn(msg, FitWarning, stacklevel=2)
    return result


def fit_quietly(
    correlation: Correlation, temperature: float, drude: int, brownian: int
) -> Fit:
    """Do the same as `fit` without a warning, for comparing numbers of terms."""
    if drude < 0 or brownian < 0 or drude + brownian == 0:
        msg = "at least one term is needed, and counts cannot be negative"
        raise ValueError(msg)
    thermal = thermal_energy(temperature)
    data = correlation.values / (2.0 * thermal)
    target = float(data[0])
    if target <= 0.0:
        msg = f"the reorganisation energy must be positive to fit, got {target}"
        raise ValueError(msg)
    times = correlation.times
    logs = np.array([[target / drude, 50.0 * 4.0**i] for i in range(drude)])
    logs = np.log(logs).ravel()
    if drude:
        logs = _refine(data, times, logs, drude)
    for _ in range(brownian):
        left = 2.0 * thermal * (data - _decay(_unpack(logs, drude), times))
        # The window hides ringing that could be mistaken for a vibration.
        smooth = Correlation(left, correlation.timestep).windowed("hann")
        guess = _guess_vibration(spectral_density(smooth, temperature))
        logs = _refine(data, times, np.append(logs, np.log(guess)), drude)
    first, second = _unpack(logs, drude)
    vibrations = sorted(second, key=lambda term: term.energy)
    result = Fit(tuple(first), tuple(vibrations), target, 0.0)
    return dataclasses.replace(result, difference=misfit(result, correlation, thermal))


def misfit(result: Fit, correlation: Correlation, thermal: float) -> float:
    """Return the root-mean-square error of a fit to C(t), relative to C(0).

    Args:
        result: The fit.
        correlation: Classical C(t), which need not be the one that was fitted.
        thermal: k_B T in cm^-1.
    """
    data = correlation.values / (2.0 * thermal)
    error = _decay((list(result.drude), list(result.brownian)), correlation.times)
    return float(np.sqrt(np.mean((error - data) ** 2)) / data[0])


def with_errors(result: Fit, samples: Sequence[Correlation], temperature: float) -> Fit:
    """Add standard errors by refitting delete-one-block samples of C(t).

    Args:
        result: Fit to all the data.
        samples: C(t) without each block in turn; see `bathforge.analysis.jackknife`.
        temperature: Temperature of the simulation in K.
    """
    thermal, drude = thermal_energy(temperature), len(result.drude)
    terms: list[DrudeLorentz | UnderdampedBrownian] = [*result.drude, *result.brownian]
    start = np.log([value for term in terms for value in dataclasses.astuple(term)])
    # Refits start from the full fit, so that each term keeps its place.
    refits = [
        np.exp(_refine(c.values / (2.0 * thermal), c.times, start, drude))
        for c in samples
    ]
    spread = iter(np.sqrt(len(refits) - 1) * np.std(refits, axis=0))
    errors = tuple(
        {item.name: float(next(spread)) for item in dataclasses.fields(term)}
        for term in terms
    )
    return dataclasses.replace(result, errors=errors)


_Terms = tuple[list[DrudeLorentz], list[UnderdampedBrownian]]


def _unpack(logs: FloatArray, drude: int) -> _Terms:
    """Turn logarithms of the parameters into terms."""
    values = np.exp(logs)
    first = values[: 2 * drude].reshape(-1, 2).tolist()
    second = values[2 * drude :].reshape(-1, 3).tolist()
    return [DrudeLorentz(*v) for v in first], [UnderdampedBrownian(*v) for v in second]


def _decay(terms: _Terms, times: FloatArray) -> FloatArray:
    """Return C(t)/(2 k_B T) summed over all terms."""
    every: list[Term] = [*terms[0], *terms[1]]
    total: FloatArray = sum(
        (term.decay(times) for term in every), start=np.zeros_like(times)
    )
    return total


def _refine(
    data: FloatArray, times: FloatArray, logs: FloatArray, drude: int
) -> FloatArray:
    """Improve all parameters together by least squares."""
    target = float(data[0])

    def residual(trial: FloatArray) -> FloatArray:
        return (_decay(_unpack(trial, drude), times) - data) / target

    # A vibration needs half a period within C(t), and at least two frames.
    top = nyquist_energy(float(times[1]))
    lowest = np.pi * HBAR / float(times[-1])
    lam, width = (1e-9 * target, 10.0 * target), (1e-3 * lowest, 10.0 * top)
    vibrations = (logs.size - 2 * drude) // 3
    limits = [lam, width] * drude + [lam, (lowest, top), width] * vibrations
    lower, upper = np.log(limits).T
    start = np.clip(logs, lower + 1e-6, upper - 1e-6)
    result: FloatArray = least_squares(residual, start, bounds=(lower, upper)).x
    return result


def _guess_vibration(left: SpectralDensity) -> list[float]:
    """Guess lambda, energy and width of the strongest vibration in the error."""
    energy, ratio = left.energy, left.over_energy
    # Scaling by sqrt(x) keeps errors in the overdamped part from hiding vibrations.
    index = max(int(np.argmax(ratio * np.sqrt(energy))), 1)
    height = max(float(ratio[index]), 1e-6 * float(np.abs(ratio).max()))
    below = np.flatnonzero(ratio < 0.5 * height)
    before = below[below < index].max(initial=0)
    after = below[below > index].min(initial=energy.size - 1)
    width = float(energy[after] - energy[before])
    return [0.5 * np.pi * width * height, float(energy[index]), width]


@dataclass(frozen=True, eq=False)
class Modes:
    """Discrete harmonic modes that stand in for a continuous bath.

    They correspond to J(x) = sum of g^2 delta(x - e), with x = hbar*w.

    Attributes:
        energy: Mode energies e in cm^-1.
        reorganisation: Reorganisation energy of each mode in cm^-1.
        cutoff: Highest energy of the bath that the modes stand for, in cm^-1. They
            leave out anything above it. ``None`` if it is not known.
    """

    energy: FloatArray
    reorganisation: FloatArray
    cutoff: float | None = None

    @property
    def huang_rhys(self) -> FloatArray:
        """Huang-Rhys factor of each mode, lambda/e."""
        return self.reorganisation / self.energy

    @property
    def coupling(self) -> FloatArray:
        """Coupling g in cm^-1, for an interaction g (b + b^dagger)."""
        return np.sqrt(self.reorganisation * self.energy)


def discretise(density: SpectralDensity, count: int) -> Modes:
    """Replace a spectral density by modes with equal reorganisation energies.

    Mode energies are chosen so that the modes keep both the reorganisation energy
    and the integral of J, which sets the shortest-time behaviour of the bath. Both are
    integrated on the grid of the density, which has to resolve its peaks. For a fit,
    `discretise_fit` takes care of that.

    Raises:
        ValueError: If J is negative anywhere, as can happen for noisy data. Fit the
            data first and discretise the fit.
    """
    if count < 1:
        msg = f"at least one mode is needed, got {count}"
        raise ValueError(msg)
    ratio = density.over_energy
    if (ratio < 0.0).any():
        msg = "J is negative in places; discretise a fit to the data instead"
        raise ValueError(msg)
    widths = np.diff(density.energy)
    area = np.append(0.0, np.cumsum(0.5 * widths * (ratio[1:] + ratio[:-1])))
    values = density.values
    moment = np.append(0.0, np.cumsum(0.5 * widths * (values[1:] + values[:-1])))
    edges = np.linspace(0.0, area[-1], count + 1)
    reorganisation = np.diff(edges)
    energy = np.diff(np.interp(edges, area, moment)) / reorganisation
    return Modes(energy, reorganisation, float(density.energy[-1]))


def discretise_fit(result: Fit, count: int, cutoff: float) -> Modes:
    """Replace a fit by modes with equal reorganisation energies; see `discretise`.

    A fitted vibration can be much narrower than the grid of the spectral density. The
    integrals here use a grid that follows the peaks of the fit instead.

    Args:
        result: The fit.
        count: Number of modes.
        cutoff: Highest energy to include in cm^-1. The fit extends to any energy, but
            the data behind it only reach `bathforge.units.nyquist_energy`.

    Warns:
        FitWarning: If more than `LARGEST_MISFIT` of the reorganisation energy of the
            fit lies above the cutoff, so that the modes leave it out.
    """
    modes = discretise(evaluate(result.terms, _peak_grid(result, cutoff)), count)
    lost = 1.0 - float(modes.reorganisation.sum()) / result.reorganisation_energy
    if lost > LARGEST_MISFIT:
        msg = (
            f"the modes leave out {lost:.0%} of the reorganisation energy of the fit, "
            f"which lies above their cutoff of {cutoff:.0f} cm^-1; use frames that are "
            "closer together"
        )
        warnings.warn(msg, FitWarning, stacklevel=2)
    return modes


def _peak_grid(result: Fit, cutoff: float) -> FloatArray:
    """Return energies from 0 to the cutoff that are dense around each fitted peak."""
    peaks = [(0.0, term.width) for term in result.drude]
    for term in result.brownian:
        # J/(hbar*w) peaks near its poles. Without oscillation, both lie at zero.
        root = np.emath.sqrt(term.energy**2 - 0.25 * term.width**2)
        poles = [0.5j * term.width + root, 0.5j * term.width - root]
        peaks += [(abs(pole.real), abs(pole.imag)) for pole in poles]
    parts = [np.array([0.0, cutoff])]
    for centre, width in peaks:
        # The spacing is even within the peak and grows in proportion outside it.
        first, last = np.arcsinh((parts[0] - centre) / width)
        steps = np.linspace(first, last, 2 + int((last - first) / _GRID_STEP))
        parts.append(centre + width * np.sinh(steps[1:-1]))
    grid = np.unique(np.concatenate(parts))
    return grid[(grid >= 0.0) & (grid <= cutoff)]
