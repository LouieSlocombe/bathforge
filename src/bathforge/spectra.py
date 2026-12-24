"""Absorption and fluorescence spectra from spectral densities.

The spectra use the second-order cumulant expansion, which is exact for a single site
coupled linearly to harmonic modes. For coupled sites, it includes the fluctuations of
the energy of each exciton, relaxation from one exciton to another, and interference
between their lines. `bathforge.cumulants` explains the method.

``benchmarks/exciton_spectra.py`` compares it with HEOM, for pairs of sites with
couplings of 20 to 300 cm^-1 and for random complexes of three and four sites. The
largest differences are, relative to the peak:

- 9% for the absorption.
- 12% for the fluorescence at 300 K, with reorganisation energies of up to 300 cm^-1.
- 34% for the fluorescence at 300 K, with a reorganisation energy of 1000 cm^-1 and a
  coupling of 100 cm^-1. The excitation then localises on one site before it emits,
  which an expansion in the coupling to the bath cannot describe. Use HEOM there.
- 19% for the fluorescence at 77 K, unless the lowest exciton is dark because the
  dipoles of its sites cancel. Its line is then very weak, and the error can be as large
  as the line itself.

The comparison does not cover temperatures below 77 K.
"""

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .cumulants import ComplexArray, Response
from .provenance import ResultWarning
from .series import FloatArray
from .spectral import SpectralDensity, thermal_weight
from .units import HBAR, nyquist_energy, thermal_energy

_LARGEST_REMAINDER = 1e-3
_LINE_WIDTHS = 5.0
"""Half the range that a line needs, in units of its standard deviation.

Less than 1% of a line then lies outside, even if it has a weak vibrational sideband
that is much further from its centre than the rest.
"""


class LineshapeWarning(ResultWarning):
    """The time grid ends before the lineshape has decayed."""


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
        absorption_error: Standard error of the absorption from sampling disorder, if
            it was sampled.
        fluorescence_error: The same for the fluorescence.
    """

    energy: FloatArray
    absorption: FloatArray
    fluorescence: FloatArray
    absorption_error: FloatArray | None = None
    fluorescence_error: FloatArray | None = None

    def __post_init__(self) -> None:
        """Reject lines without a peak, which only come from invalid input."""
        lines = (self.energy, self.absorption, self.fluorescence)
        errors = (self.absorption_error, self.fluorescence_error)
        if not all(v is None or np.isfinite(v).all() for v in (*lines, *errors)):
            msg = "the spectrum has values that are not finite"
            raise ValueError(msg)


@dataclass(frozen=True)
class TimeGrid:
    """Times used to transform a lineshape function into a spectrum.

    Attributes:
        step: Time step in fs. Spectra cover pi*hbar/step on either side of the mean
            site energy, and a grid that does not cover every line is rejected. Longer
            steps save time for many coupled sites. Steps of 4 fs cover 4170 cm^-1 on
            either side, and change such spectra by up to 0.2% of the peak.
        length: Total time in fs. It must be long enough for the lineshape function
            to decay, or the spectrum shows ripples.
        broadening: Extra Gaussian broadening (standard deviation) in cm^-1. It also
            damps modes that never decay. It describes static disorder correctly only
            for single or uncoupled sites, because every exciton gets the same width.
            An exciton shared by several sites averages over their disorder and is
            narrower; use `disordered_spectrum` for that.
    """

    step: float = 1.0
    length: float = 2000.0
    broadening: float = 0.0

    def __post_init__(self) -> None:
        """Reject times and widths that cannot give a spectrum."""
        # NaN fails every comparison, so it is rejected as well.
        ordered = 0.0 < self.step < self.length < math.inf
        if not (ordered and 0.0 <= self.broadening < math.inf):
            msg = (
                "step must lie between 0 and length, and broadening be 0 or more; "
                "none of them can be infinite"
            )
            raise ValueError(msg)


@dataclass(frozen=True)
class DisorderSampling:
    """Independent Gaussian disorder of each site energy, and how to sample it.

    Attributes:
        widths: Standard deviation of each site energy in cm^-1, such as
            `bathforge.disorder.Disorder.width`.
        samples: Number of samples.
        seed: Seed of the random numbers.
    """

    widths: tuple[float, ...]
    samples: int
    seed: int

    def __post_init__(self) -> None:
        """Reject widths and samples that cannot give an average with an error."""
        if self.samples < 2:  # noqa: PLR2004
            msg = f"at least 2 samples are needed, got {self.samples}"
            raise ValueError(msg)
        if not all(0.0 <= width < math.inf for width in self.widths):
            msg = f"widths of the disorder must be zero or more, got {self.widths}"
            raise ValueError(msg)

    def offsets(self) -> FloatArray:
        """Return an offset for each sample and site, in cm^-1."""
        noise = np.random.default_rng(self.seed)
        return noise.normal(size=(self.samples, len(self.widths))) * self.widths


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
    system = _System(densities, temperature, dipoles, grid or TimeGrid())
    system.check(hamiltonian)
    centre = float(np.trace(hamiltonian)) / len(hamiltonian)
    system.check_range(hamiltonian, centre)
    absorbed, emitted = system.signals(hamiltonian, centre)
    system.check_decay(absorbed, emitted)
    offset, absorption = _transform(absorbed, system.grid.step)
    _, fluorescence = _transform(emitted, system.grid.step)
    return Spectrum(centre + offset, absorption, fluorescence)


def disordered_spectrum(  # noqa: PLR0913
    densities: Sequence[SpectralDensity],
    temperature: float,
    hamiltonian: FloatArray,
    dipoles: FloatArray,
    disorder: DisorderSampling,
    *,
    grid: TimeGrid | None = None,
) -> Spectrum:
    """Average the spectra of coupled sites over static disorder.

    Each sample adds an offset to every site energy. Couplings stay fixed. With time
    steps of 4 fs, a sample takes about 0.02 s for 8 sites and 1 s for 24 sites.

    Args:
        densities: Spectral density of each site.
        temperature: Temperature in K.
        hamiltonian: Mean vertical site energies on the diagonal and couplings off it,
            in cm^-1.
        dipoles: Transition dipole vector of each site, one per row.
        disorder: Widths of the disorder and how to sample them.
        grid: Times to use; see `TimeGrid`.

    Returns:
        The mean over the samples, with its standard error.
    """
    if len(disorder.widths) != len(densities):
        msg = f"{len(densities)} sites need as many widths of the disorder"
        raise ValueError(msg)
    system = _System(densities, temperature, dipoles, grid or TimeGrid())
    system.check(hamiltonian)
    centre = float(np.trace(hamiltonian)) / len(hamiltonian)
    samples = disorder.samples
    disordered = hamiltonian + disorder.offsets()[:, None] * np.eye(len(hamiltonian))
    system.check_range(disordered, centre)
    signals = system.signals(hamiltonian, centre)
    system.check_decay(*signals)
    mean = np.zeros((2, 4 * signals[0].size))
    square = np.zeros_like(mean)
    energy: FloatArray = np.zeros(mean.shape[1])
    for sample in disordered:
        signals = system.signals(sample, centre)
        lines = [_transform(signal, system.grid.step) for signal in signals]
        energy = centre + lines[0][0]
        values = np.array([line for _, line in lines])
        mean += values / samples
        square += values**2 / samples
    error = np.sqrt(np.maximum(square - mean**2, 0.0) / (samples - 1))
    return Spectrum(energy, mean[0], mean[1], error[0], error[1])


class _System:
    """Sites with fixed baths and dipoles, for any Hamiltonian."""

    def __init__(
        self,
        densities: Sequence[SpectralDensity],
        temperature: float,
        dipoles: FloatArray,
        grid: TimeGrid,
    ) -> None:
        """Compute what does not depend on the Hamiltonian once."""
        self.grid = grid
        self.dipoles = dipoles
        self.lams = np.array([d.reorganisation_energy for d in densities])
        thermal = thermal_energy(temperature)
        self.variances = np.array(
            [np.trapezoid(thermal_weight(d, thermal), d.energy) for d in densities]
        )
        times = np.arange(round(grid.length / grid.step)) * grid.step
        damping = 0.5 * (grid.broadening * times / HBAR) ** 2
        self.response = Response(densities, temperature, grid.step, damping)

    def check(self, hamiltonian: FloatArray) -> None:
        """Reject a Hamiltonian that does not fit the sites."""
        sites = len(self.lams)
        if hamiltonian.shape != (sites, sites) or self.dipoles.shape != (sites, 3):
            shape = f"{sites}x{sites}"
            msg = f"{sites} sites need a {shape} Hamiltonian and {sites}x3 dipoles"
            raise ValueError(msg)
        if not (np.isfinite(hamiltonian).all() and np.isfinite(self.dipoles).all()):
            msg = "the Hamiltonian and the dipoles must be finite"
            raise ValueError(msg)
        if not np.allclose(hamiltonian, hamiltonian.T):
            msg = "the Hamiltonian must be symmetric"
            raise ValueError(msg)

    def check_range(self, hamiltonians: FloatArray, centre: float) -> None:
        """Reject a time step that is too long for the lines of any Hamiltonian.

        The transform of a sampled signal repeats itself every 2*pi*hbar/step. A line
        outside this range would appear at a wrong energy inside it.

        Args:
            hamiltonians: One or more Hamiltonians, along the first axes.
            centre: Energy in cm^-1 at the centre of the range.
        """
        energies, states = np.linalg.eigh(hamiltonians)
        squares = np.swapaxes(states, -1, -2) ** 2
        absorbed = energies - centre
        emitted = absorbed - 2.0 * (squares @ self.lams)
        variances = squares @ self.variances + self.grid.broadening**2
        # Noise in a spectral density can make a very small variance negative.
        margin = _LINE_WIDTHS * np.sqrt(np.maximum(variances, 0.0))
        reach = float(np.max(np.maximum(abs(absorbed), abs(emitted)) + margin))
        covered = nyquist_energy(self.grid.step)
        if reach > covered:
            # Rounding down makes sure that the suggested step passes this check.
            longest = math.floor(100.0 * math.pi * HBAR / reach) / 100.0
            msg = (
                f"the lines reach {reach:.0f} cm^-1 from the mean site energy, but "
                f"steps of {self.grid.step:g} fs only cover {covered:.0f} cm^-1; use "
                f"steps of at most {longest:g} fs"
            )
            raise ValueError(msg)

    def signals(
        self, hamiltonian: FloatArray, centre: float
    ) -> tuple[ComplexArray, ComplexArray]:
        """Return the signals of the absorption and of the fluorescence in time.

        Args:
            hamiltonian: Vertical site energies and couplings in cm^-1.
            centre: Energy in cm^-1 that counts as zero frequency.
        """
        relative = hamiltonian - centre * np.eye(len(hamiltonian))
        return self.response.signals(relative, self.dipoles @ self.dipoles.T)

    def check_decay(self, *signals: ComplexArray) -> None:
        """Warn of ripples if signals are left at the end of the time grid."""
        sizes = np.abs(signals)
        first = sizes[:, 0]
        # Several lines can cancel each other at a single time.
        last = sizes[:, -max(1, sizes.shape[1] // 20) :].max(axis=1)
        # Sites without a transition dipole have no lines at all.
        left = float(np.divide(last, first, out=np.zeros(2), where=first > 0.0).max())
        if left > _LARGEST_REMAINDER:
            msg = (
                f"{left:.1%} of the lineshape is left after {self.grid.length:g} fs, "
                "which causes ripples; use a longer time grid or more broadening"
            )
            warnings.warn(msg, LineshapeWarning, stacklevel=3)


def _transform(signal: ComplexArray, step: float) -> tuple[FloatArray, FloatArray]:
    """Return the real one-sided Fourier transform, normalised to signal(0)."""
    size = 4 * signal.size
    padded = np.zeros(size, dtype=complex)
    padded[: signal.size] = signal
    padded[0] *= 0.5
    values = np.fft.fftshift(np.fft.ifft(padded)).real * size * step / (np.pi * HBAR)
    offset = np.fft.fftshift(np.fft.fftfreq(size, step)) * 2.0 * np.pi * HBAR
    return offset, values
