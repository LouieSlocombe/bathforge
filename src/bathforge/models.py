"""Analytic bath models, fits to them, and discrete modes."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.optimize import least_squares

from .series import FloatArray
from .spectral import SpectralDensity


class Term(Protocol):
    """One analytic contribution to a spectral density."""

    @property
    def reorganisation_energy(self) -> float:
        """Contribution to lambda in cm^-1."""
        ...

    def over_energy(self, energy: FloatArray) -> FloatArray:
        """Return J/(hbar*w), which is finite at zero frequency."""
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


def evaluate(terms: Sequence[Term], energy: FloatArray) -> SpectralDensity:
    """Return the sum of analytic terms on a grid that starts at zero."""
    ratio = np.sum([term.over_energy(energy) for term in terms], axis=0)
    return SpectralDensity(energy, ratio * energy, float(ratio[0]))


@dataclass(frozen=True, eq=False)
class Fit:
    """A fit of analytic terms to a spectral density.

    Attributes:
        drude: Overdamped terms.
        brownian: Damped vibrations, by increasing energy.
        target: Reorganisation energy of the fitted data, in cm^-1.
        difference: Integral of abs(J_fit - J)/(hbar*w) relative to ``target``.
    """

    drude: tuple[DrudeLorentz, ...]
    brownian: tuple[UnderdampedBrownian, ...]
    target: float
    difference: float

    @property
    def terms(self) -> tuple[Term, ...]:
        """All terms together."""
        return (*self.drude, *self.brownian)

    @property
    def reorganisation_energy(self) -> float:
        """Reorganisation energy of the fit, in cm^-1.

        This includes the tail of the fit beyond the end of the fitted grid.
        """
        return sum(term.reorganisation_energy for term in self.terms)


def fit(density: SpectralDensity, drude: int = 1, brownian: int = 0) -> Fit:
    """Fit overdamped and underdamped terms to a spectral density.

    The fit minimises the squared error of J/(hbar*w), so each feature counts by its
    share of the reorganisation energy. Vibrations are added one at a time where the
    remaining error is largest, and all terms are refined after each addition.

    Args:
        density: The spectral density to fit.
        drude: Number of overdamped terms.
        brownian: Number of damped vibrations.
    """
    if drude < 0 or brownian < 0 or drude + brownian == 0:
        msg = "at least one term is needed, and counts cannot be negative"
        raise ValueError(msg)
    target = density.reorganisation_energy
    if target <= 0.0:
        msg = f"the reorganisation energy must be positive to fit, got {target}"
        raise ValueError(msg)
    energy, ratio = density.energy, density.over_energy
    logs = np.array([[target / drude, 50.0 * 4.0**i] for i in range(drude)])
    logs = np.log(logs).ravel()
    if drude:
        logs = _refine(density, logs, drude)
    for _ in range(brownian):
        left = ratio - _over_energy(_unpack(logs, drude), energy)
        logs = np.append(logs, np.log(_guess_vibration(energy, left)))
        logs = _refine(density, logs, drude)
    terms = _unpack(logs, drude)
    error = np.abs(_over_energy(terms, energy) - ratio)
    difference = float(np.trapezoid(error, energy)) / target
    vibrations = sorted(terms[1], key=lambda term: term.energy)
    return Fit(tuple(terms[0]), tuple(vibrations), target, difference)


_Terms = tuple[list[DrudeLorentz], list[UnderdampedBrownian]]


def _unpack(logs: FloatArray, drude: int) -> _Terms:
    """Turn logarithms of the parameters into terms."""
    values = np.exp(logs)
    first = values[: 2 * drude].reshape(-1, 2).tolist()
    second = values[2 * drude :].reshape(-1, 3).tolist()
    return [DrudeLorentz(*v) for v in first], [UnderdampedBrownian(*v) for v in second]


def _over_energy(terms: _Terms, energy: FloatArray) -> FloatArray:
    """Return J/(hbar*w) summed over all terms."""
    every: list[Term] = [*terms[0], *terms[1]]
    total: FloatArray = sum(
        (term.over_energy(energy) for term in every), start=np.zeros_like(energy)
    )
    return total


def _refine(density: SpectralDensity, logs: FloatArray, drude: int) -> FloatArray:
    """Improve all parameters together by least squares."""
    energy, ratio = density.energy, density.over_energy
    weights = np.sqrt(np.gradient(energy)) / np.abs(ratio).max()

    def residual(trial: FloatArray) -> FloatArray:
        error: FloatArray = weights * (
            _over_energy(_unpack(trial, drude), energy) - ratio
        )
        return error

    spacing, top = float(np.diff(energy).min()), float(energy[-1])
    target = density.reorganisation_energy
    lam, width = (1e-9 * target, 10.0 * target), (0.1 * spacing, 10.0 * top)
    vibrations = (logs.size - 2 * drude) // 3
    limits = [lam, width] * drude + [lam, (spacing, top), width] * vibrations
    lower, upper = np.log(limits).T
    start = np.clip(logs, lower + 1e-6, upper - 1e-6)
    result: FloatArray = least_squares(residual, start, bounds=(lower, upper)).x
    return result


def _guess_vibration(energy: FloatArray, left: FloatArray) -> list[float]:
    """Guess lambda, energy and width of the strongest vibration in the error."""
    # Scaling by sqrt(x) keeps errors in the overdamped part from hiding vibrations.
    index = max(int(np.argmax(left * np.sqrt(energy))), 1)
    height = max(float(left[index]), 1e-6 * float(np.abs(left).max()))
    below = np.flatnonzero(left < 0.5 * height)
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
    """

    energy: FloatArray
    reorganisation: FloatArray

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
    and the integral of J, which sets the shortest-time behaviour of the bath.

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
    return Modes(
        np.diff(np.interp(edges, area, moment)) / reorganisation, reorganisation
    )
