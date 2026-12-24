"""Tests for quantum correlation functions and optical spectra."""

import math
import re

import numpy as np
import pytest
from exciton_spectra import GROUPS, complex_errors, errors, separate
from heom import DIPOLES, Bath, Pair

from bathforge.cumulants import lineshape_function, relaxation_rates
from bathforge.models import DrudeLorentz, UnderdampedBrownian, evaluate
from bathforge.series import FloatArray
from bathforge.spectra import (
    DisorderSampling,
    LineshapeWarning,
    Spectrum,
    TimeGrid,
    disordered_spectrum,
    exciton_spectrum,
    spectrum,
)
from bathforge.spectral import SpectralDensity, quantum_correlation
from bathforge.units import BOLTZMANN, HBAR

GRID = np.arange(0.0, 6000.0, 2.0)
BATH = evaluate(
    [DrudeLorentz(60.0, 106.0), UnderdampedBrownian(40.0, 700.0, 30.0)], GRID
)
LAM = BATH.reorganisation_energy
WEAK = evaluate([DrudeLorentz(20.0, 50.0)], GRID)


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


@pytest.mark.parametrize("pair", [Pair(0.0, 100.0), Pair(0.01, 0.0)])
def test_uncoupled_sites_add_up(pair: Pair) -> None:
    # Even a tiny coupling mixes sites with equal energies, which must not matter. The
    # time step must not matter either, as long as it covers the lines.
    baths, energies = [BATH, WEAK], 12500.0 + np.diag(pair.hamiltonian)
    sites = 12500.0 * np.eye(2) + pair.hamiltonian
    both = exciton_spectrum(baths, 300.0, sites, DIPOLES, TimeGrid(8.0))

    # An excited site lowers its energy by its reorganisation energy before it emits.
    lams = [bath.reorganisation_energy for bath in baths]
    weights = np.exp((12500.0 - energies + lams) / (BOLTZMANN * 300.0))
    weights /= weights.sum()
    absorption, fluorescence = np.zeros((2, both.energy.size))
    for bath, energy, weight in zip(baths, energies, weights, strict=True):
        one = spectrum(bath, 300.0, float(energy))
        absorption += np.interp(both.energy, one.energy, one.absorption)
        fluorescence += weight * np.interp(both.energy, one.energy, one.fluorescence)
    error = 1e-3 * float(fluorescence.max())
    assert both.absorption == pytest.approx(absorption, abs=error)
    assert both.fluorescence == pytest.approx(fluorescence, abs=error)


def test_coupling_moves_strength_to_the_bright_exciton() -> None:
    coupled = np.array([[12500.0, -300.0], [-300.0, 12500.0]])
    parallel = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    result = exciton_spectrum([BATH, BATH], 300.0, coupled, parallel)
    area, centre = moments(result.energy, result.absorption)
    assert area == pytest.approx(2.0, rel=1e-6)
    assert centre == pytest.approx(12200.0, abs=1.0)
    # HEOM gives this shift. It lies between 2 LAM for one site and LAM, which would
    # result if the two sites shared the exciton at all times.
    _, down = moments(result.energy, result.fluorescence)
    assert centre - down == pytest.approx(134.8, abs=2.0)


def test_relaxation_rates_obey_detailed_balance() -> None:
    sites = np.array([[12000.0, 80.0, 0.0], [80.0, 12100.0, 0.0], [0.0, 0.0, 12250.0]])
    rates = relaxation_rates([BATH, WEAK, BATH], 300.0, sites)
    low, high = np.linalg.eigvalsh(sites)[:2]
    ratio = math.exp((high - low) / (BOLTZMANN * 300.0))
    assert rates[1, 0] > 0.0
    assert rates[1, 0] / rates[0, 1] == pytest.approx(ratio, rel=1e-9)
    # The third site is not coupled to the others, and nothing relaxes to itself.
    assert (rates[[0, 1, 2, 2, 2], [0, 1, 2, 0, 1]] == 0.0).all()
    assert (rates[:2, 2] == 0.0).all()

    # Rates between excitons with equal energies are finite.
    equal = relaxation_rates([BATH, BATH], 300.0, 12000.0 * np.eye(2) + 1e-9)
    assert equal[0, 1] == pytest.approx(equal[1, 0])
    slow = np.pi * BATH.slope * BOLTZMANN * 300.0 / HBAR
    assert equal[0, 1] == pytest.approx(slow)


def test_relaxation_broadens_lines_by_its_rate() -> None:
    # This bath only acts near the energy difference of 200 cm^-1, and is weak enough
    # for lines with a Lorentzian shape. C(t) repeats itself after 133 ps.
    fine = np.arange(0.0, 500.0, 0.25)
    values = np.exp(-0.5 * ((fine - 200.0) / 40.0) ** 2)
    values[0] = 0.0
    bath = SpectralDensity(fine, values, 0.0)
    sites = np.array([[12500.0, 100.0], [100.0, 12500.0]])
    rates = relaxation_rates([bath, bath], 300.0, sites)
    result = exciton_spectrum(
        [bath, bath], 300.0, sites, np.eye(2, 3), TimeGrid(4.0, 5e4)
    )
    for line in (result.absorption, result.fluorescence):
        for index, energy in enumerate((12400.0, 12600.0)):
            near = np.abs(result.energy - energy) < 30.0
            x, y = result.energy[near], line[near]
            peak = int(np.argmax(y))
            half = 0.5 * y[peak]
            left = np.interp(half, y[: peak + 1], x[: peak + 1])
            right = np.interp(-half, -y[peak:], x[peak:])
            width = HBAR * rates[index].sum()
            assert right - left == pytest.approx(width, rel=0.03)


@pytest.mark.parametrize("pair", [Pair(-87.7, 120.0), Pair(100.0, 0.0)])
def test_spectra_of_pairs_agree_with_heom(pair: Pair) -> None:
    terms = [DrudeLorentz(35.0, HBAR / 100.0)] * 2
    bath = Bath(separate(terms))
    assert errors(pair.hamiltonian, terms, bath, DIPOLES[np.newaxis]).max() < 0.06


def test_spectra_of_a_complex_agree_with_heom() -> None:
    # Without interference between the lines, the largest error would be 19%.
    assert complex_errors(GROUPS[0], 4).max() < 0.05


@pytest.mark.parametrize("temperature", [2.0, 77.0])
def test_excitons_far_above_the_lowest_one_do_not_emit(temperature: float) -> None:
    # The stronger bath of the upper site lowers its energy by less than the difference.
    sites = np.array([[12000.0, 50.0], [50.0, 13500.0]])
    grid = TimeGrid(broadening=50.0)
    both = exciton_spectrum([WEAK, BATH], temperature, sites, np.eye(2, 3), grid)
    one = spectrum(WEAK, temperature, 12000.0, grid)
    line = np.interp(both.energy, one.energy, one.fluorescence)
    assert both.fluorescence == pytest.approx(line, abs=0.02 * line.max())


def test_shared_excitons_average_over_disorder() -> None:
    narrow = evaluate([DrudeLorentz(2.0, 200.0)], GRID)
    parallel = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    disorder = DisorderSampling((100.0, 100.0), 1500, 7)
    grid = TimeGrid(4.0, 3000.0, broadening=20.0)

    def added_width(coupling: float) -> float:
        """Return the width that disorder adds to the bright line."""
        matrix = 12500.0 * np.eye(2) + coupling * (1.0 - np.eye(2))
        variances = []
        for result in (
            exciton_spectrum([narrow, narrow], 300.0, matrix, parallel, grid),
            disordered_spectrum(
                [narrow, narrow], 300.0, matrix, parallel, disorder, grid=grid
            ),
        ):
            # The other exciton lies 600 cm^-1 above the bright one.
            near = np.abs(result.energy - 12500.0 - coupling) < 380.0
            x, line = result.energy[near], result.absorption[near]
            area, mean = moments(x, line)
            variances.append(moments(x, line * (x - mean) ** 2)[0] / area)
        return math.sqrt(variances[1] - variances[0])

    # Sampling the lower eigenvalue directly gives 72 cm^-1, slightly above
    # 100/sqrt(2), because disorder also changes the splitting.
    assert added_width(-300.0) == pytest.approx(72.0, abs=4.0)
    assert added_width(0.0) == pytest.approx(100.0, abs=5.0)


def test_disorder_of_uncoupled_sites_is_a_broadening() -> None:
    sites = np.diag([12300.0, 12700.0])
    dipoles = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    disorder = DisorderSampling((100.0, 100.0), 800, 3)
    grid = TimeGrid(2.0, 1500.0)
    sampled = disordered_spectrum(
        [BATH, BATH], 300.0, sites, dipoles, disorder, grid=grid
    )
    broad = TimeGrid(2.0, 1500.0, broadening=100.0)
    exact = exciton_spectrum([BATH, BATH], 300.0, sites, dipoles, broad)
    assert sampled.energy == pytest.approx(exact.energy)
    assert sampled.absorption_error is not None
    line = exact.absorption > 0.05 * exact.absorption.max()
    ratio = (sampled.absorption - exact.absorption)[line]
    ratio /= sampled.absorption_error[line]
    assert np.abs(ratio).max() < 4.0
    again = disordered_spectrum(
        [BATH, BATH], 300.0, sites, dipoles, disorder, grid=grid
    )
    assert (again.absorption == sampled.absorption).all()


def test_a_short_time_grid_gives_a_warning() -> None:
    short, sites = TimeGrid(1.0, 50.0), 12500.0 * np.eye(2)
    with pytest.warns(LineshapeWarning, match="is left after 50 fs"):
        spectrum(BATH, 300.0, 12500.0, short)
    disorder = DisorderSampling((1.0, 1.0), 2, 0)
    with pytest.warns(LineshapeWarning, match="is left after 50 fs"):
        disordered_spectrum([BATH] * 2, 300.0, sites, DIPOLES, disorder, grid=short)
    # Without a transition dipole, there is no line that could have ripples.
    dark = exciton_spectrum([BATH] * 2, 300.0, sites, np.zeros((2, 3)), short)
    assert not dark.absorption.any()


def test_steps_that_are_too_long_for_a_line_are_rejected() -> None:
    none = SpectralDensity(np.array([0.0, 1.0]), np.zeros(2), 0.0)
    energies, dipoles = np.array([12000.0, 16000.0]), np.eye(2, 3)

    def errors_of_peaks(step: float) -> FloatArray:
        result = exciton_spectrum(
            [none, none], 300.0, np.diag(energies), dipoles, TimeGrid(step, 2e3, 50.0)
        )
        lower = result.energy < 14000.0
        peaks = [np.where(half, result.absorption, 0.0) for half in (lower, ~lower)]
        return result.energy[np.argmax(peaks, axis=1)] - energies

    assert np.abs(errors_of_peaks(1.0)).max() < 3.0
    # Steps of 10 fs cover 1668 cm^-1, and would put both lines near 13000 cm^-1.
    with pytest.raises(ValueError, match=r"reach 2250 .* only cover 1668") as error:
        errors_of_peaks(10.0)
    [longest] = re.findall(r"at most ([\d.]+) fs", str(error.value))
    assert np.abs(errors_of_peaks(float(longest))).max() < 3.0


def test_the_range_includes_emission_and_disorder() -> None:
    # At 10 K the bath is slow, so absorption is narrow and emission far below it.
    heavy = evaluate([DrudeLorentz(1000.0, 1.0)], np.arange(0.0, 3000.0, 0.1))
    with pytest.raises(ValueError, match=r"reach 2\d\d\d cm\^-1 .* cover 1668"):
        spectrum(heavy, 10.0, 12500.0, TimeGrid(10.0, 2000.0))

    system = ([BATH], 300.0, np.array([[12500.0]]), np.eye(1, 3))
    grid = TimeGrid(8.0, 2000.0)
    assert exciton_spectrum(*system, grid).energy.min() < 12500.0 - 2000.0
    with pytest.raises(ValueError, match="only cover 2085"):
        disordered_spectrum(*system, DisorderSampling((400.0,), 100, 1), grid=grid)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, -1.0])
def test_unusable_time_grids_are_rejected(value: float) -> None:
    assert TimeGrid(broadening=0.0).broadening == 0.0
    for name in ("step", "length", "broadening"):
        with pytest.raises(ValueError, match="step must lie between 0 and length"):
            TimeGrid(**{name: value})
    with pytest.raises(ValueError, match="zero or more"):
        DisorderSampling((1.0, value), 5, 0)


def test_values_that_are_not_finite_are_rejected() -> None:
    with pytest.raises(ValueError, match="dipoles must be finite"):
        spectrum(BATH, 300.0, math.nan)
    with pytest.raises(ValueError, match="dipoles must be finite"):
        exciton_spectrum([BATH], 300.0, np.eye(1), np.array([[1.0, math.inf, 0.0]]))
    with pytest.raises(ValueError, match="spectrum has values that are not finite"):
        Spectrum(np.arange(2.0), np.array([1.0, math.nan]), np.ones(2))


def test_inconsistent_sites_are_rejected() -> None:
    dipoles = np.ones((2, 3))
    with pytest.raises(ValueError, match="at least 2 samples"):
        DisorderSampling((1.0,), 1, 0)
    with pytest.raises(ValueError, match="as many widths"):
        disordered_spectrum(
            [BATH, BATH], 300.0, np.eye(2), dipoles, DisorderSampling((1.0,), 5, 0)
        )
    with pytest.raises(ValueError, match="2 sites need"):
        exciton_spectrum([BATH, BATH], 300.0, np.eye(3), dipoles)
    with pytest.raises(ValueError, match="symmetric"):
        exciton_spectrum(
            [BATH, BATH], 300.0, np.array([[1.0, 2.0], [0.0, 1.0]]), dipoles
        )
