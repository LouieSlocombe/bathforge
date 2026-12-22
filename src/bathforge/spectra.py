"""Absorption and fluorescence spectra from spectral densities.

The spectra use the second-order cumulant expansion, which is exact for a single
site coupled linearly to harmonic modes. For coupled sites, each exciton gets a
lineshape averaged over its sites. That treatment ignores relaxation between
excitons, so it leaves out lifetime broadening.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .series import FloatArray
from .spectral import SpectralDensity, fourier_integrals, thermal_weight
from .units import HBAR, thermal_energy


@dataclass(frozen=True, eq=False)
class Spectrum:
    """Absorption and fluorescence lineshapes.

    Neither includes the factors of frequency that turn a lineshape into a measured
    cross-section or emission rate.

    Attributes:
        energy: Photon energy in cm^-1.
        absorption: Lineshape whose integral is the total squared transition dipole.
        fluorescence: Lineshape whose integral is the thermally averaged squared
            transition dipole.
    """

    energy: FloatArray
    absorption: FloatArray
    fluorescence: FloatArray


@dataclass(frozen=True)
class TimeGrid:
    """Times used to transform a lineshape function into a spectrum.

    Attributes:
        step: Time step in fs. Spectra cover pi*hbar/step on either side of the
            transition.
        length: Total time in fs. It must be long enough for the lineshape function
            to decay, or the spectrum shows ripples.
        broadening: Extra Gaussian broadening (standard deviation) in cm^-1, for
            static disorder. It also damps modes that never decay.
    """

    step: float = 1.0
    length: float = 2000.0
    broadening: float = 0.0


def lineshape_function(
    density: SpectralDensity, temperature: float, times: FloatArray
) -> NDArray[np.complexfloating]:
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


def spectrum(
    density: SpectralDensity,
    temperature: float,
    vertical: float,
    grid: TimeGrid | None = None,
) -> Spectrum:
    """Compute the spectra of one site with a transition dipole of 1.

    Args:
        density: Spectral density of the site.
        temperature: Temperature in K.
        vertical: Mean vertical excitation energy in cm^-1, such as the mean energy
            gap of a ground-state trajectory. Absorption is centred on this energy
            and fluorescence lies 2 lambda below it.
        grid: Times to use; see `TimeGrid`.
    """
    hamiltonian = np.array([[vertical]])
    dipoles = np.array([[1.0, 0.0, 0.0]])
    return exciton_spectrum([density], temperature, hamiltonian, dipoles, grid)


def exciton_spectrum(
    densities: Sequence[SpectralDensity],
    temperature: float,
    hamiltonian: FloatArray,
    dipoles: FloatArray,
    grid: TimeGrid | None = None,
) -> Spectrum:
    """Compute the spectra of coupled sites with independent baths.

    Args:
        densities: Spectral density of each site.
        temperature: Temperature in K.
        hamiltonian: Vertical site energies on the diagonal and couplings off it, in
            cm^-1.
        dipoles: Transition dipole vector of each site, one per row.
        grid: Times to use; see `TimeGrid`.
    """
    sites = len(densities)
    if hamiltonian.shape != (sites, sites) or dipoles.shape != (sites, 3):
        msg = f"{sites} sites need a {sites}x{sites} Hamiltonian and {sites}x3 dipoles"
        raise ValueError(msg)
    if not np.allclose(hamiltonian, hamiltonian.T):
        msg = "the Hamiltonian must be symmetric"
        raise ValueError(msg)
    grid = grid or TimeGrid()
    times = np.arange(round(grid.length / grid.step)) * grid.step
    energies, states = np.linalg.eigh(hamiltonian)
    overlap = states.T**4
    g = overlap @ [lineshape_function(d, temperature, times) for d in densities]
    lams = overlap @ [density.reorganisation_energy for density in densities]
    strengths = ((states.T @ dipoles) ** 2).sum(axis=1)
    relaxed = energies - lams
    weights = np.exp(-(relaxed - relaxed.min()) / thermal_energy(temperature))
    weights /= weights.sum()

    centre = float(energies.mean())
    damping = 0.5 * (grid.broadening * times / HBAR) ** 2
    turn = 1j * times / HBAR
    absorbed = np.exp(-turn * (energies - centre)[:, None] - g - damping)
    emitted = np.exp(
        -turn * (energies - 2.0 * lams - centre)[:, None] - g.conj() - damping
    )
    offset, absorption = _transform(strengths @ absorbed, grid.step)
    _, fluorescence = _transform((weights * strengths) @ emitted, grid.step)
    return Spectrum(centre + offset, absorption, fluorescence)


def _transform(
    signal: NDArray[np.complexfloating], step: float
) -> tuple[FloatArray, FloatArray]:
    """Return the real one-sided Fourier transform, normalised to signal(0)."""
    size = 4 * signal.size
    padded = np.zeros(size, dtype=complex)
    padded[: signal.size] = signal
    padded[0] *= 0.5
    values = np.fft.fftshift(np.fft.ifft(padded)).real * size * step / (np.pi * HBAR)
    offset = np.fft.fftshift(np.fft.fftfreq(size, step)) * 2.0 * np.pi * HBAR
    return offset, values
