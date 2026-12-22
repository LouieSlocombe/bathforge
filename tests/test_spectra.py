"""Tests for quantum correlation functions and optical spectra."""

import math

import numpy as np
import pytest

from bathforge.models import DrudeLorentz, UnderdampedBrownian, evaluate
from bathforge.series import FloatArray
from bathforge.spectra import (
    TimeGrid,
    exciton_spectrum,
    lineshape_function,
    spectrum,
)
from bathforge.spectral import quantum_correlation
from bathforge.units import BOLTZMANN, HBAR

GRID = np.arange(0.0, 6000.0, 2.0)
BATH = evaluate(
    [DrudeLorentz(60.0, 106.0), UnderdampedBrownian(40.0, 700.0, 30.0)], GRID
)
LAM = BATH.reorganisation_energy


def moments(energy: FloatArray, line: FloatArray) -> tuple[float, float]:
    """Return the area and the mean energy of a line."""
    area = float(np.trapezoid(line, energy))
    return area, float(np.trapezoid(line * energy, energy)) / area


def test_quantum_correlation_has_the_classical_limit() -> None:
    hot = 1e5
    start = quantum_correlation(BATH, hot, np.array([0.0]))[0]
    assert start.imag == 0.0
    assert start.real == pytest.approx(2.0 * LAM * BOLTZMANN * hot, rel=1e-3)


def test_lineshape_function_is_the_double_integral_of_the_correlation() -> None:
    times = np.arange(0.0, 60.0, 0.1)
    correlation = quantum_correlation(BATH, 300.0, times) / HBAR**2
    once = np.append(0.0, np.cumsum(0.5 * (correlation[1:] + correlation[:-1])) * 0.1)
    twice = np.append(0.0, np.cumsum(0.5 * (once[1:] + once[:-1])) * 0.1)
    g = lineshape_function(BATH, 300.0, times)
    assert g[::100] == pytest.approx(twice[::100], rel=1e-4, abs=1e-6)


def test_single_mode_gives_the_exact_vibronic_progression() -> None:
    # A narrow mode at low temperature has Poisson-distributed sidebands above the
    # zero-phonon line in absorption, mirrored below it in fluorescence.
    huang_rhys, mode, vertical = 0.6, 800.0, 15000.0
    lam = huang_rhys * mode
    fine = np.arange(0.0, 1600.0, 0.1)
    bath = evaluate([UnderdampedBrownian(lam, mode, 1.0)], fine)
    result = spectrum(bath, 10.0, vertical, TimeGrid(2.0, 1500.0, broadening=40.0))
    origin = vertical - bath.reorganisation_energy
    for n in range(4):
        weight = math.exp(-huang_rhys) * huang_rhys**n / math.factorial(n)
        for sign, line in ((1, result.absorption), (-1, result.fluorescence)):
            near = np.abs(result.energy - origin - sign * n * mode) < 300.0
            area, centre = moments(result.energy[near], line[near])
            assert area == pytest.approx(weight, abs=0.01)
            assert centre == pytest.approx(origin + sign * n * mode, abs=5.0)


def test_stokes_shift_is_twice_the_reorganisation_energy() -> None:
    result = spectrum(BATH, 300.0, 12500.0)
    absorbed, up = moments(result.energy, result.absorption)
    emitted, down = moments(result.energy, result.fluorescence)
    assert absorbed == pytest.approx(1.0, rel=1e-6)
    assert emitted == pytest.approx(1.0, rel=1e-6)
    assert up == pytest.approx(12500.0, abs=1.0)
    assert up - down == pytest.approx(2.0 * LAM, rel=0.01)


def test_uncoupled_sites_add_up() -> None:
    sites = np.diag([12400.0, 12600.0])
    dipoles = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    both = exciton_spectrum([BATH, BATH], 300.0, sites, dipoles)
    line = np.zeros_like(both.energy)
    for energy, strength in ((12400.0, 1.0), (12600.0, 4.0)):
        one = spectrum(BATH, 300.0, energy)
        line += strength * np.interp(both.energy, one.energy, one.absorption)
    assert both.absorption == pytest.approx(line, abs=2e-5)


def test_coupling_moves_strength_to_the_bright_exciton() -> None:
    coupled = np.array([[12500.0, -300.0], [-300.0, 12500.0]])
    parallel = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    result = exciton_spectrum([BATH, BATH], 300.0, coupled, parallel)
    area, centre = moments(result.energy, result.absorption)
    assert area == pytest.approx(2.0, rel=1e-6)
    assert centre == pytest.approx(12200.0, abs=1.0)
    # Two sites share the exciton, which halves its reorganisation energy.
    _, down = moments(result.energy, result.fluorescence)
    assert centre - down == pytest.approx(LAM, rel=0.02)


def test_inconsistent_sites_are_rejected() -> None:
    dipoles = np.ones((2, 3))
    with pytest.raises(ValueError, match="2 sites need"):
        exciton_spectrum([BATH, BATH], 300.0, np.eye(3), dipoles)
    with pytest.raises(ValueError, match="symmetric"):
        exciton_spectrum(
            [BATH, BATH], 300.0, np.array([[1.0, 2.0], [0.0, 1.0]]), dipoles
        )
