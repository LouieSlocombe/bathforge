"""Tests for energy-gap series, correlation functions and spectral densities."""

import math
from pathlib import Path

import numpy as np
import pytest

from bathforge.series import FloatArray, GapSeries, read_gaps
from bathforge.spectral import (
    Correlation,
    SpectralDensity,
    autocorrelation,
    spectral_density,
)
from bathforge.units import (
    BOLTZMANN,
    HBAR,
    energy_factor,
    nyquist_energy,
    time_factor,
)

TEMPERATURE = 300.0
THERMAL = BOLTZMANN * TEMPERATURE


def harmonic_bath(
    energies: list[float], reorganisation: list[float], frames: int, timestep: float
) -> GapSeries:
    """Sample the gap of a classical harmonic bath with fixed mode amplitudes.

    A mode with reorganisation energy L contributes 2 L k_B T cos(w t) to C(t).
    """
    time = np.arange(frames) * timestep
    gap = np.full(frames, 12500.0)
    for k, (energy, lam) in enumerate(zip(energies, reorganisation, strict=True)):
        amplitude = math.sqrt(4.0 * lam * THERMAL)
        gap += amplitude * np.cos(energy / HBAR * time + 1.7 * k)
    return GapSeries((gap,), timestep)


def drude_correlation(
    lam: float, gamma: float, timestep: float, length: float
) -> Correlation:
    """Return the classical C(t) of a Drude-Lorentz bath."""
    time = np.arange(round(length / timestep)) * timestep
    return Correlation(2.0 * lam * THERMAL * np.exp(-gamma * time / HBAR), timestep)


def test_hbar_matches_a_known_vibration() -> None:
    # A 1000 cm^-1 vibration has a period of 33.356 fs.
    assert 2.0 * math.pi * HBAR / 1000.0 == pytest.approx(33.3564, rel=1e-5)
    assert nyquist_energy(5.0) == pytest.approx(3335.64, rel=1e-5)


def test_reorganisation_energy_is_exact_for_any_correlation() -> None:
    values = np.random.default_rng(1).normal(size=301)
    values[0] = 40000.0
    for resolution in (None, 0.5):
        result = spectral_density(
            Correlation(values, 2.0), TEMPERATURE, resolution=resolution
        )
        expected = values[0] / (2.0 * THERMAL)
        assert result.reorganisation_energy == pytest.approx(expected, rel=1e-12)
        assert result.energy[-1] == pytest.approx(nyquist_energy(2.0))


def test_drude_lorentz_bath_is_recovered() -> None:
    lam, gamma = 35.0, 106.0
    correlation = drude_correlation(lam, gamma, timestep=0.5, length=1500.0)
    result = spectral_density(correlation, TEMPERATURE)
    low = result.energy < 1000.0
    x = result.energy[low]
    exact = 2.0 * lam / math.pi * gamma * x / (x**2 + gamma**2)
    assert result.values[low] == pytest.approx(exact, rel=0.01, abs=1e-3)
    assert result.slope == pytest.approx(2.0 * lam / (math.pi * gamma), rel=1e-3)
    assert result.reorganisation_energy == pytest.approx(lam, rel=1e-9)


def test_spectral_density_at_one_frequency_by_hand() -> None:
    # C(t) = 2 L kT exp(-g t/hbar) with L = 100, g = 53.08837 cm^-1 (100 fs), at
    # hbar*w = g gives J = L/pi = 31.831 cm^-1, whatever the temperature.
    correlation = drude_correlation(100.0, HBAR / 100.0, timestep=0.25, length=2000.0)
    result = spectral_density(correlation, TEMPERATURE, resolution=0.2)
    at_peak = np.interp(HBAR / 100.0, result.energy, result.values)
    assert at_peak == pytest.approx(31.831, rel=1e-3)


@pytest.mark.parametrize("window", ["none", "gaussian", "hann"])
def test_harmonic_modes_are_recovered(window: str) -> None:
    energies, lams = [180.0, 750.0, 1600.0], [20.0, 12.0, 30.0]
    series = harmonic_bath(energies, lams, frames=40000, timestep=2.0)
    correlation = autocorrelation(series, max_lag=4000.0).windowed(window)
    result = spectral_density(correlation, TEMPERATURE)
    assert result.reorganisation_energy == pytest.approx(sum(lams), rel=0.01)
    for energy, lam in zip(energies, lams, strict=True):
        near = np.abs(result.energy - energy) < 100.0
        peak = result.energy[near][np.argmax(result.values[near])]
        weight = np.trapezoid(result.over_energy[near], result.energy[near])
        assert peak == pytest.approx(energy, abs=5.0)
        assert weight == pytest.approx(lam, rel=0.05)


def test_standard_correction_only_lowers_high_frequencies() -> None:
    correlation = drude_correlation(35.0, 106.0, timestep=1.0, length=1500.0)
    harmonic = spectral_density(correlation, TEMPERATURE)
    standard = spectral_density(correlation, TEMPERATURE, "standard")
    x = harmonic.energy[1:] / (2.0 * THERMAL)
    ratio = standard.values[1:] / harmonic.values[1:]
    assert ratio == pytest.approx(np.tanh(x) / x)
    assert standard.slope == harmonic.slope
    assert standard.reorganisation_energy < harmonic.reorganisation_energy


def test_autocorrelation_matches_the_direct_sum() -> None:
    rng = np.random.default_rng(3)
    first, second = rng.normal(size=60), rng.normal(5.0, 2.0, size=45)
    result = autocorrelation(GapSeries((first, second), 2.0), max_lag=20.0)
    for lag in range(11):
        total = 0.0
        for x in (first - first.mean(), second - second.mean()):
            total += float(np.dot(x[: x.size - lag], x[lag:]))
        assert result.values[lag] == pytest.approx(total / (105 - 2 * lag))
    assert result.times[-1] == 20.0


def test_missing_frames_leave_pairs_out_of_the_direct_sum() -> None:
    rng = np.random.default_rng(3)
    gap = np.where(rng.random(80) < 0.2, math.nan, rng.normal(7.0, 1.0, 80))
    result = autocorrelation(GapSeries((gap,), 1.0), max_lag=12.0)
    x = gap - np.nanmean(gap)
    for lag in range(13):
        direct = np.nanmean(x[: x.size - lag] * x[lag:])
        assert result.values[lag] == pytest.approx(direct)


def test_offsets_between_trajectories_are_not_part_of_the_bath() -> None:
    gap = harmonic_bath([200.0], [10.0], frames=2000, timestep=5.0).replicas[0]
    together = autocorrelation(GapSeries((gap, gap + 300.0), 5.0))
    assert together.values == pytest.approx(
        autocorrelation(GapSeries((gap,), 5.0)).values
    )


def test_default_lag_is_a_tenth_of_the_shortest_trajectory() -> None:
    series = GapSeries((np.arange(500.0), np.arange(300.0)), 1.0)
    assert autocorrelation(series).values.size == 31


@pytest.mark.parametrize("max_lag", [0.0, 100.0])
def test_impossible_lags_are_rejected(max_lag: float) -> None:
    with pytest.raises(ValueError, match="max_lag"):
        autocorrelation(GapSeries((np.arange(100.0),), 1.0), max_lag)


def test_unknown_options_are_rejected() -> None:
    correlation = Correlation(np.ones(4), 1.0)
    with pytest.raises(ValueError, match="window"):
        correlation.windowed("boxcar")
    with pytest.raises(ValueError, match="correction"):
        spectral_density(correlation, TEMPERATURE, "none")
    with pytest.raises(ValueError, match="resolution"):
        spectral_density(correlation, TEMPERATURE, resolution=0.0)
    with pytest.raises(ValueError, match="temperature"):
        spectral_density(correlation, 0.0)
    with pytest.raises(ValueError, match="energy unit"):
        energy_factor("furlong")
    with pytest.raises(ValueError, match="time unit"):
        time_factor("fortnight")


@pytest.mark.parametrize(
    ("energy", "values"),
    [
        ([0.0, 1.0], [0.0]),
        ([1.0, 2.0], [1.0, 1.0]),
        ([0.0, 1.0, 1.0], [0.0] * 3),
        ([0.0, math.nan], [0.0, 1.0]),
        ([0.0, math.inf], [0.0, 1.0]),
    ],
)
def test_bad_grids_are_rejected(energy: list[float], values: list[float]) -> None:
    with pytest.raises(ValueError, match="energy"):
        SpectralDensity(np.array(energy), np.array(values), 1.0)


@pytest.mark.parametrize(
    ("value", "slope"), [(math.nan, 1.0), (math.inf, 1.0), (1.0, math.nan)]
)
def test_densities_that_are_not_finite_are_rejected(value: float, slope: float) -> None:
    with pytest.raises(ValueError, match="slope of J must be finite"):
        SpectralDensity(np.array([0.0, 1.0]), np.array([0.0, value]), slope)


@pytest.mark.parametrize(
    ("replicas", "timestep"),
    [
        ((), 1.0),
        ((np.arange(5.0),), 0.0),
        ((np.ones(1),), 1.0),
        ((np.ones((2, 2)),), 1.0),
        ((np.array([1.0, math.nan]),), 1.0),
        ((np.array([1.0, 2.0, math.inf]),), 1.0),
    ],
)
def test_bad_series_are_rejected(
    replicas: tuple[FloatArray, ...], timestep: float
) -> None:
    with pytest.raises(ValueError, match=r"trajectory|timestep"):
        GapSeries(replicas, timestep)


def test_gaps_are_read_from_text_and_binary_files(tmp_path: Path) -> None:
    text = tmp_path / "a.csv"
    text.write_text(
        "# frames of 5 fs\nA, B\n1.50, 1.60\n1.51, 1.61\n1.52, 1.59 # end\n"
    )
    other = tmp_path / "other.csv"
    other.write_text("A,B\n1.50,1.60\n1.52,1.59\n1.51,1.61\n")
    named = read_gaps([text, other], 5.0, "eV")
    assert list(named) == ["A", "B"]
    assert len(named["B"].replicas) == 2
    assert named["A"].mean == pytest.approx(1.51 * 8065.543937)

    text.write_text("A,B\n1,2\nnan,3\n4,NaN\n5,6\n")
    failed = read_gaps([text], 5.0)["A"]
    assert (failed.missing, failed.frames) == (1, 4)
    assert failed.mean == pytest.approx(10.0 / 3.0)

    np.save(tmp_path / "b.npy", np.array([1.0, 2.0, 3.0]))
    assert list(read_gaps([tmp_path / "b.npy"], 1.0)) == ["site1"]
    (tmp_path / "c.dat").write_text("1 2\n3 4\n")
    assert list(read_gaps([tmp_path / "c.dat"], 1.0)) == ["site1", "site2"]
    with pytest.raises(ValueError, match="has sites"):
        read_gaps([text, tmp_path / "c.dat"], 1.0)


def test_a_trajectory_given_twice_is_rejected(tmp_path: Path) -> None:
    text, link, copy = (tmp_path / name for name in ("a.csv", "link.csv", "copy.csv"))
    text.write_text("A,B\n1,2\nnan,3\n5,6\n")
    link.symlink_to(text)
    copy.write_text("# the same frames\nA B\n1.0 2.0\nnan 3.0\n5.0 6.0\n")
    for other in (text, tmp_path / "." / "a.csv", link, copy):
        with pytest.raises(ValueError, match=r"a\.csv and .* hold the same energies"):
            read_gaps([text, other], 5.0)
    # One site alone may repeat its energies.
    copy.write_text("A,B\n1,2\nnan,3\n5,7\n")
    assert len(read_gaps([text, copy], 5.0)["A"].replicas) == 2


def test_a_headerless_file_keeps_the_first_numeric_row(tmp_path: Path) -> None:
    path = tmp_path / "gaps.csv"
    path.write_text("\n # comment\n1, 2\n\n3 4 # two sites\n5,6\n")
    sites = read_gaps([path], 1.0)
    np.testing.assert_array_equal(sites["site1"].replicas[0], [1, 3, 5])
    np.testing.assert_array_equal(sites["site2"].replicas[0], [2, 4, 6])


@pytest.mark.parametrize(
    ("header", "unit", "options"),
    [
        ("Time A\n", "fs", {}),
        ("clock A\n", "ps", {"time_column": "clock", "time_unit": "ps"}),
        ("t A\n", "fs", {}),
        ("", "fs", {}),
        ("", "ps", {"time_unit": "ps"}),
    ],
)
def test_time_columns_are_checked_and_left_out(
    tmp_path: Path, header: str, unit: str, options: dict[str, str]
) -> None:
    gaps = np.random.default_rng(3).normal(12500.0, 100.0, 40)
    # The second part of a run may start at any time.
    times = (300.0 + 5.0 * np.arange(40)) / time_factor(unit)
    path = tmp_path / "gaps.dat"
    rows = "".join(f"{t:.6f} {g:.4f}\n" for t, g in zip(times, gaps, strict=True))
    path.write_text(header + rows)
    series = read_gaps([path], 5.0, **options)
    assert list(series) == ["A" if header else "site1"]
    [replica] = next(iter(series.values())).replicas
    assert replica == pytest.approx(gaps, abs=1e-3)
    with pytest.raises(ValueError, match="timestep"):
        read_gaps([path], 2.0, **options)


def test_impossible_times_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "gaps.npy"
    gaps = np.random.default_rng(3).normal(12500.0, 100.0, 40)

    def read(column: FloatArray, header: str = "time A") -> None:
        text = tmp_path / "gaps.dat"
        np.savetxt(text, np.column_stack([column, gaps]), header=header, comments="")
        read_gaps([text], 5.0)

    even = 5.0 * np.arange(40)
    with pytest.raises(ValueError, match="after frame 20"):
        read(np.append(even[:20], even[15:35]))
    with pytest.raises(ValueError, match="after frame 10"):
        read(np.where(even == 50.0, math.nan, even))
    with pytest.raises(ValueError, match="after frame 1"):
        read(np.full_like(even, math.inf))
    with pytest.raises(ValueError, match="after frame 1"):
        read(np.zeros(40))
    with pytest.raises(ValueError, match="column frame rises by 1 "):
        read(np.arange(40.0), "frame A")
    with pytest.raises(ValueError, match="no column called clock"):
        read_gaps([tmp_path / "gaps.dat"], 5.0, time_column="clock")
    np.save(path, even)
    with pytest.raises(ValueError, match="no column of energies"):
        read_gaps([path], 5.0)
    (tmp_path / "short.dat").write_text("time A\n0 1\n")
    with pytest.raises(ValueError, match="2\\+ frames"):
        read_gaps([tmp_path / "short.dat"], 5.0)


def test_unreadable_gap_files_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no energy-gap files"):
        read_gaps([], 1.0)
    for name, text in {
        "ragged": "1 2\n3\n",
        "empty": "",
        "header": "A,B\n# missing rows\n",
        "invalid": "A,B\n1,2\n3,oops\n",
        "names": "A A\n1 2\n",
    }.items():
        path = tmp_path / name
        path.write_text(text)
        with pytest.raises(ValueError, match=name):
            read_gaps([path], 1.0)
    np.save(tmp_path / "cube.npy", np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="two-dimensional"):
        read_gaps([tmp_path / "cube.npy"], 1.0)
