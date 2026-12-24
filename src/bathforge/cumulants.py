"""Response of coupled sites to light, to second order in the coupling to their baths.

**Absorption.** Light excites the sites while the bath is in equilibrium with their
ground state. The signal follows from the propagator of the sites, averaged over the
bath (`Ma and Cao <https://doi.org/10.1063/1.4908599>`_)::

    G(t) = exp(-i H t/hbar) exp(-K(t))

For a single site, K(t) is the lineshape function g(t), and this is exact. For coupled
sites, it is a matrix. Between the excitons m and l, it has a term for each exciton k
that the system can visit in between::

    K_ml(t) = sum_k sum_n c_nm c_nl c_nk^2 / hbar^2
              integral_0^t ds exp(i w_ml s) integral_0^s du exp(i w_lk u) C_n(u)

Here c_nm is the amplitude of exciton m on site n, hbar w_ml the energy of m above l,
and C_n(t) the correlation function of the bath of site n. The term with m = l = k comes
from fluctuations of the energy of an exciton, and terms with m = l and another k from
its relaxation to k. Terms with different m and l let the lines of two excitons
interfere. For sites without coupling, everything adds up to one exact line for each.

**Fluorescence.** The sites emit when they are in equilibrium with the bath in their
excited state. The signal follows from G at the complex time t - i hbar/k_B T. There,
each term of K also contains Boltzmann factors: it can be exp(x) times larger than those
of m and l allow, where x k_B T is the mean energy of m and l above the lowest of the
three excitons. This is correct, because m and l also emit from the population of an
exciton below them that they mix with. However, the exponential of such a term would be
far too large. Only a part of exp(-x^2/6) of each term therefore stays in the exponent.
A part of the term for the absorption joins it there, so that the two parts add up to
exp(-y^2/6), where y k_B T is the mean energy of m and l above the lower one of the two.
What this leaves out is added to the propagator directly.

All this is exact to second order for any choice of the parts that stay. Those above
agreed best with HEOM. They are almost 1 for excitons within k_B T of each other, where
the exponential matters most.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from .series import FloatArray
from .spectral import (
    SpectralDensity,
    fourier_integrals,
    quantum_correlation,
    thermal_weight,
)
from .units import HBAR, thermal_energy

_NODES = 64
"""Number of imaginary times for integrals over the thermal state of the bath."""
_EQUAL = 1e-6
"""Phase in rad between two excitons below which their energies count as equal."""
_LARGEST_DECAY = 15.0
"""Exponent of a decay after which nothing is left of a signal."""

type ComplexArray = NDArray[np.complexfloating]


def lineshape_function(
    density: SpectralDensity, temperature: float, times: FloatArray
) -> ComplexArray:
    """Return the dimensionless lineshape function g(t).

    g(t) is the integral over x = hbar*w of
    J/x^2 [coth(x/2 k_B T) (1 - cos(x t/hbar)) + i (sin(x t/hbar) - x t/hbar)].

    Args:
        density: Spectral density of the site.
        temperature: Temperature in K.
        times: Times in fs.
    """
    thermal = thermal_energy(temperature)
    x, steps = density.energy, np.diff(density.energy)
    weight = thermal_weight(density, thermal)
    even, odd = np.zeros_like(x), np.zeros_like(x)
    even[1:] = weight[1:] / x[1:] ** 2
    odd[1:] = density.over_energy[1:] / x[1:]
    cosines, sines = fourier_integrals(x, even, odd, times)
    real = np.trapezoid(even, x) - cosines
    # At x = 0 the real integrand is finite even though its two parts are not.
    real += 0.25 * steps[0] * weight[0] * (times / HBAR) ** 2
    drift = np.trapezoid(odd * x, x) * times / HBAR
    return np.asarray(real + 1j * (sines - drift))


def relaxation_rates(
    densities: Sequence[SpectralDensity], temperature: float, hamiltonian: FloatArray
) -> FloatArray:
    """Return the rate in 1/fs at which each exciton relaxes to every other one.

    These are Redfield rates. The rate between two excitons depends on J at their energy
    difference and on how much they overlap. Rates down and up differ by a factor of
    exp(difference/k_B T), so that relaxation ends in thermal equilibrium.

    The rates show how relaxation broadens a line. Its width at half the maximum is hbar
    times the sum of the rates from its exciton, if nothing else broadens it. For the
    speed of energy transfer, use HEOM. The rates can be wrong by a factor of 2 in
    either direction for strongly coupled sites, and by more for weakly coupled ones.

    Args:
        densities: Spectral density of each site.
        temperature: Temperature in K.
        hamiltonian: Vertical site energies on the diagonal and couplings off it, in
            cm^-1.

    Returns:
        One row for each initial exciton and one column for each final one, both in
        the order of their energies. The diagonal is zero.
    """
    thermal = thermal_energy(temperature)
    energies, states = np.linalg.eigh(hamiltonian)
    drop = energies[:, None] - energies
    size = np.abs(drop)
    climb = np.exp(-size / thermal)
    # J n and J (n + 1) are finite at zero frequency, where n itself is not.
    down = np.divide(size, 1.0 - climb, out=np.full_like(size, thermal), where=size > 0)
    weight = np.where(drop > 0.0, down, down * climb)
    rates = np.zeros_like(drop)
    for density, squares in zip(densities, states**2, strict=True):
        ratio = np.interp(size, density.energy, density.over_energy, right=0.0)
        rates += np.outer(squares, squares) * ratio
    rates *= 2.0 * np.pi / HBAR * weight
    np.fill_diagonal(rates, 0.0)
    return rates


@dataclass(frozen=True, eq=False)
class _Excitons:
    """Excitons of one Hamiltonian, in the order of their energies.

    Attributes:
        frequencies: Energies divided by hbar, in rad/fs.
        heights: Energies above the lowest exciton, in units of k_B T.
        states: Amplitude of each exciton (column) on each site (row).
        times: Times in fs until the signals have decayed.
    """

    frequencies: FloatArray
    heights: FloatArray
    states: FloatArray
    times: FloatArray

    @cached_property
    def waves(self) -> ComplexArray:
        """Return the phase exp(-i E t/hbar) of each exciton at each time."""
        return np.asarray(np.exp(-1j * np.outer(self.frequencies, self.times)))

    @cached_property
    def turns(self) -> ComplexArray:
        """Return exp(i w_ml t) by m, l and time."""
        return np.asarray(self.waves[:, np.newaxis].conj() * self.waves)

    @cached_property
    def gaps(self) -> FloatArray:
        """Return w_ml by m and l, or infinity for equal energies."""
        gaps = np.subtract.outer(self.frequencies, self.frequencies)
        gaps[np.abs(gaps) * self.times[-1] < _EQUAL] = np.inf
        return np.asarray(gaps)

    def integrate(
        self, once: ComplexArray, twice: ComplexArray, scale: FloatArray
    ) -> ComplexArray:
        """Return the outer integral of K_ml(t) by m, l and time, and sum over sites.

        For different energies, this integrates by parts. The result contains the inner
        integrals for l, and those for m.

        Args:
            once: Inner integrals by site, l and time, times c_nl c_nk^2.
            twice: The integrals of these over time, which suffice for equal energies.
            scale: Factor for each m and l.
        """
        result = scale[..., None] * np.tensordot(self.states, once, axes=(0, 0))
        result = self.turns * result - np.swapaxes(result, 0, 1)
        result *= -1j / self.gaps[..., None]
        rows, columns = np.nonzero(np.isinf(self.gaps))
        equal = np.einsum("np,npt->pt", self.states[:, rows], twice[:, columns])
        result[rows, columns] = equal
        return np.asarray(result)


class Response:
    """Response of sites with fixed baths, for any Hamiltonian."""

    def __init__(
        self,
        densities: Sequence[SpectralDensity],
        temperature: float,
        step: float,
        damping: FloatArray,
    ) -> None:
        """Integrate the correlation function of each bath.

        Args:
            densities: Spectral density of each site.
            temperature: Temperature in K.
            step: Time step in fs.
            damping: All signals are multiplied by exp(-damping), which has a value for
                each time.
        """
        self.step, self.damping = step, damping
        self.times = np.arange(damping.size) * step
        self.thermal = thermal_energy(temperature)
        # C(t)/hbar^2, its integral and the integral of that, for each site.
        self.functions: ComplexArray = np.array(
            [
                (
                    quantum_correlation(density, temperature, self.times) / HBAR**2,
                    _slope(density, self.thermal, self.times),
                    lineshape_function(density, temperature, self.times),
                )
                for density in densities
            ]
        )
        # The smallest decay of any site, now or later.
        smallest = self.functions[:, 2].real.min(axis=0)
        self.decay = np.minimum.accumulate(smallest[::-1])[::-1]
        nodes, weights = np.polynomial.legendre.leggauss(_NODES)
        self.nodes = 0.5 * (1.0 + nodes)
        thermalised = [_imaginary(d, self.thermal, self.nodes) for d in densities]
        self.imaginary = 0.5 * weights * np.array(thermalised)

    def signals(
        self, hamiltonian: FloatArray, strengths: FloatArray
    ) -> tuple[ComplexArray, ComplexArray]:
        """Return the signals of the absorption and of the fluorescence in time.

        Args:
            hamiltonian: Vertical site energies and couplings in cm^-1, relative to the
                energy that counts as zero frequency.
            strengths: Scalar product of the dipoles of each pair of sites.

        Returns:
            The two signals. They start at the sum of the squared dipoles of all
            excitons, and at the thermal average of these squares.
        """
        excitons = self._diagonalise(hamiltonian)
        heights, order = excitons.heights, np.arange(excitons.heights.size)
        means = 0.5 * np.add.outer(heights, heights)
        lower = np.minimum.outer(order, order)
        both_parts = np.exp(-((means - heights[lower]) ** 2) / 6.0)
        strengths = excitons.states.T @ strengths @ excitons.states
        waves = strengths[..., None] * excitons.waves[:, None]
        absorbed, emitted = np.zeros((2, *waves.shape), dtype=complex)
        added, trace = np.zeros_like(excitons.waves), np.zeros(order.size)
        for middle in range(order.size):
            absorbing, emitting = self._terms(excitons, middle)
            lowest = np.minimum(lower, middle)
            excess = means - heights[lowest]
            part = np.exp(-(excess**2) / 6.0)
            other_part = both_parts - part
            absorbed += absorbing
            # The factor exp(excess) alone could be too large for a number.
            emitted += np.exp(excess - excess**2 / 6.0)[..., None] * emitting
            emitted += other_part[..., None] * absorbing
            # This is what the exponent leaves out, with its Boltzmann factors.
            emitting *= ((1.0 - part) * np.exp(-heights[lowest]))[..., None]
            absorbing *= (other_part * np.exp(-means))[..., None]
            absorbing -= emitting
            np.add.at(trace, lowest[order, order], absorbing[order, order, 0].real)
            absorbing *= waves
            for exciton in range(middle + 1):
                added[exciton] += absorbing[lowest == exciton].sum(axis=0)

        # A common factor cancels in the end, but could be too large as well.
        emitted[order, order] -= emitted[order, order, 0].real.min()
        propagator = np.exp(-means)[..., None] * _exponential(emitted)
        # An added term decays like the line of the lowest of its three excitons.
        lines = np.exp(-emitted[order, order])
        trace = propagator[order, order, 0].real + trace * lines[:, 0].real
        fluorescence = (waves * propagator).sum(axis=(0, 1))
        fluorescence += (added * lines).sum(axis=0)
        absorption = (waves * _exponential(absorbed)).sum(axis=(0, 1))
        return self._damp(absorption), self._damp(fluorescence / trace.sum())

    def _diagonalise(self, hamiltonian: FloatArray) -> _Excitons:
        """Return the excitons of a Hamiltonian, for the times that they need."""
        energies, states = np.linalg.eigh(hamiltonian)
        # An exciton that averages over the fluctuations of sites decays more slowly.
        decay = (states**4).sum(axis=0).min() * self.decay + self.damping
        size = max(1, np.count_nonzero(decay < _LARGEST_DECAY))
        heights = (energies - energies[0]) / self.thermal
        return _Excitons(energies / HBAR, heights, states, self.times[:size])

    def _damp(self, signal: ComplexArray) -> ComplexArray:
        """Return a signal with the extra damping, for all times."""
        damped = np.zeros(self.times.size, dtype=complex)
        damped[: signal.size] = signal * np.exp(-self.damping[: signal.size])
        return damped

    def _terms(
        self, excitons: _Excitons, middle: int
    ) -> tuple[ComplexArray, ComplexArray]:
        """Return the terms of K(t) for one exciton k.

        Args:
            excitons: The excitons.
            middle: Index of exciton k.

        Returns:
            The terms for the absorption and those for the fluorescence, by m, l and
            time. The factor of exp(x) is left out of the second ones.
        """
        states, heights, times = excitons.states, excitons.heights, excitons.times
        weights = (states * states[:, [middle]] ** 2)[..., None]
        gaps = excitons.frequencies - excitons.frequencies[middle]
        once, twice = self._integrals(gaps, times)
        scale = np.ones_like(excitons.gaps)
        absorbing = excitons.integrate(weights * once, weights * twice, scale)

        # The path to t - i hbar/k_B T covers the imaginary time first. The Boltzmann
        # factor of the lower one of l and k is left out, so that nothing can overflow.
        lower = np.minimum(heights, heights[middle])
        growth = np.outer(self.nodes, heights - heights[middle]) - (heights - lower)
        start = (self.imaginary * (1.0 - self.nodes)) @ np.exp(growth)
        rate = 1j * self.thermal / HBAR * self.imaginary @ np.exp(growth)
        falls = np.exp(lower - heights[middle])[:, None]
        once, twice = self._integrals(-gaps, times)
        once = falls * once.conj() - rate[..., None]
        twice = falls * twice.conj() - rate[..., None] * times - start[..., None]
        scale = np.exp(np.minimum.outer(lower, lower) - lower)
        return absorbing, excitons.integrate(weights * once, weights * twice, scale)

    def _integrals(
        self, gaps: FloatArray, times: FloatArray
    ) -> tuple[ComplexArray, ComplexArray]:
        """Return the integral of exp(i w u) C_n(u)/hbar^2, and the integral of that.

        Both integrate by parts, because the integrals of C_n(u) alone are exact.

        Args:
            gaps: Frequencies w in rad/fs.
            times: Times in fs. The integrals start at 0 and end at each of them.

        Returns:
            Two arrays by site, frequency and time.
        """
        factor = 1j * gaps[:, None]
        phases = np.exp(factor * times)
        once, twice = np.empty((2, len(self.functions), *phases.shape), dtype=complex)
        # One site at a time is faster, because the arrays then fit into the cache.
        for site, functions in enumerate(self.functions):
            integrand, slope, lineshape = functions[:, : times.size]
            turned = slope * phases
            integral = self._integrate(turned, integrand * phases + factor * turned)
            integral[gaps == 0.0] = lineshape
            once[site] = turned - factor * integral
            twice[site] = integral - factor * self._integrate(integral, turned)
        return once, twice

    def _integrate(self, values: ComplexArray, slopes: ComplexArray) -> ComplexArray:
        """Return the integral over time from 0 to each time.

        This is the trapezoid rule, corrected for the slopes of the values at both ends.
        """
        part = self.step / 12.0
        total = np.cumsum(values, axis=-1)
        total -= 0.5 * values + part * slopes
        total -= 0.5 * values[..., :1] - part * slopes[..., :1]
        total *= self.step
        return np.asarray(total)


def _exponential(matrices: ComplexArray) -> ComplexArray:
    """Return exp(-K) for the matrix K at each time, which is the last axis."""
    return np.asarray(np.moveaxis(expm(-np.moveaxis(matrices, -1, 0)), 0, -1))


def _slope(density: SpectralDensity, thermal: float, times: FloatArray) -> ComplexArray:
    """Return the time derivative of `lineshape_function` in 1/fs."""
    x = density.energy
    weight = thermal_weight(density, thermal)
    odd = np.zeros_like(x)
    odd[1:] = weight[1:] / x[1:]
    cosines, sines = fourier_integrals(x, density.over_energy, odd, times)
    # The first point has half the weight of the others.
    sines += 0.5 * (x[1] - x[0]) * weight[0] * times / HBAR
    drift = np.trapezoid(density.over_energy, x)
    return np.asarray((sines + 1j * (cosines - drift)) / HBAR)


def _imaginary(
    density: SpectralDensity, thermal: float, nodes: FloatArray
) -> FloatArray:
    """Return C(t)/(k_B T)^2 at the imaginary times -i hbar/k_B T times ``nodes``."""
    x = density.energy / thermal
    weight = thermal_weight(density, thermal) / (1.0 + np.exp(-x)) / thermal**2
    decays = np.exp(-np.outer(nodes, x)) + np.exp(-np.outer(1.0 - nodes, x))
    return np.asarray(np.trapezoid(weight * decays, density.energy, axis=1))
