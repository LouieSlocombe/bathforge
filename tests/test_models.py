"""Tests for analytic baths, fits and discrete modes."""

import numpy as np
import pytest

from bathforge.models import (
    DrudeLorentz,
    Fit,
    FitWarning,
    Term,
    UnderdampedBrownian,
    classical_correlation,
    discretise,
    discretise_fit,
    evaluate,
    fit,
)
from bathforge.spectral import Correlation, SpectralDensity, spectral_density
from bathforge.units import HBAR

GRID = np.arange(0.0, 3000.0, 1.0)
DRUDE = DrudeLorentz(35.0, 53.0)
VIBRATIONS = (
    UnderdampedBrownian(12.0, 190.0, 15.0),
    UnderdampedBrownian(8.0, 740.0, 12.0),
    UnderdampedBrownian(20.0, 1580.0, 25.0),
)


@pytest.mark.parametrize("term", [DRUDE, *VIBRATIONS])
def test_terms_integrate_to_their_reorganisation_energy(term: Term) -> None:
    grid = np.append(0.0, np.geomspace(1e-3, 1e7, 200_001))
    total = evaluate([term], grid).reorganisation_energy
    assert total == pytest.approx(term.reorganisation_energy, rel=1e-4)


@pytest.mark.parametrize(
    "term", [DRUDE, *VIBRATIONS, UnderdampedBrownian(9.0, 100.0, 300.0)]
)
def test_decay_and_spectral_density_belong_together(term: Term) -> None:
    correlation = classical_correlation([term], 300.0, frames=20000, timestep=0.5)
    density = spectral_density(correlation, 300.0)
    low = density.energy < 2000.0
    exact = term.over_energy(density.energy[low])
    assert density.over_energy[low] == pytest.approx(
        exact, abs=1e-3 * float(exact.max())
    )
    assert density.reorganisation_energy == pytest.approx(term.reorganisation_energy)


def test_critical_damping_is_finite() -> None:
    term = UnderdampedBrownian(9.0, 100.0, 200.0)
    times = np.array([0.0, 50.0])
    x = 100.0 * times / HBAR
    assert term.decay(times) == pytest.approx(9.0 * (1.0 + x) * np.exp(-x))


@pytest.mark.parametrize("length", [600.0, 4000.0])
def test_fit_recovers_known_parameters(length: float) -> None:
    # At 600 fs no vibration has decayed, so J itself is badly distorted.
    correlation = classical_correlation(
        [DRUDE, *VIBRATIONS], 300.0, round(length / 5.0), 5.0
    )
    result = fit(correlation, 300.0, drude=1, brownian=3)
    assert result.drude[0].reorganisation_energy == pytest.approx(35.0, rel=1e-3)
    assert result.drude[0].width == pytest.approx(53.0, rel=1e-3)
    for found, exact in zip(result.brownian, VIBRATIONS, strict=True):
        assert found.reorganisation_energy == pytest.approx(
            exact.reorganisation_energy, rel=1e-3
        )
        assert found.energy == pytest.approx(exact.energy, rel=1e-4)
        assert found.width == pytest.approx(exact.width, rel=1e-3)
    assert result.difference < 1e-4
    assert result.target == pytest.approx(75.0)
    assert result.reorganisation_energy == pytest.approx(75.0, rel=1e-3)
    assert len(result.terms) == 4


def test_fit_survives_noise() -> None:
    exact = classical_correlation([DRUDE, *VIBRATIONS], 300.0, 400, 5.0)
    noise = np.random.default_rng(4).normal(size=400)
    noisy = Correlation(exact.values + 0.03 * exact.values[0] * noise, 5.0)
    result = fit(noisy, 300.0, drude=1, brownian=3)
    assert result.reorganisation_energy == pytest.approx(75.0, rel=0.05)
    assert result.difference == pytest.approx(0.03, rel=0.2)
    assert [v.energy for v in result.brownian] == pytest.approx(
        [v.energy for v in VIBRATIONS], rel=0.01
    )


def test_fit_works_with_one_kind_of_term() -> None:
    alone = classical_correlation(VIBRATIONS[:1], 300.0, 400, 5.0)
    vibration = fit(alone, 300.0, drude=0, brownian=1)
    assert vibration.drude == ()
    assert vibration.brownian[0].energy == pytest.approx(190.0, rel=1e-4)
    slow, fast = DrudeLorentz(20.0, 30.0), DrudeLorentz(30.0, 400.0)
    pair = fit(classical_correlation([slow, fast], 300.0, 800, 2.0), 300.0, drude=2)
    widths = sorted(term.width for term in pair.drude)
    assert widths == pytest.approx([30.0, 400.0], rel=0.01)


def test_bad_fits_are_rejected() -> None:
    correlation = classical_correlation([DRUDE], 300.0, 100, 5.0)
    with pytest.raises(ValueError, match="at least one term"):
        fit(correlation, 300.0, drude=0)
    with pytest.raises(ValueError, match="must be positive"):
        fit(Correlation(-correlation.values, 5.0), 300.0)


@pytest.mark.parametrize("count", [1, 7, 200])
def test_modes_keep_the_integrals_of_the_bath(count: int) -> None:
    density = evaluate([DRUDE, *VIBRATIONS], GRID)
    modes = discretise(density, count)
    assert modes.energy.size == count
    assert (np.diff(modes.energy) > 0.0).all()
    lam = density.reorganisation_energy
    assert modes.reorganisation.sum() == pytest.approx(lam, rel=1e-12)
    moment = np.trapezoid(density.values, density.energy)
    assert (modes.coupling**2).sum() == pytest.approx(moment, rel=1e-12)
    assert modes.huang_rhys * modes.energy == pytest.approx(modes.reorganisation)


def test_modes_follow_a_sharp_vibration() -> None:
    modes = discretise(evaluate([UnderdampedBrownian(10.0, 750.0, 4.0)], GRID), 50)
    assert np.median(modes.energy) == pytest.approx(750.0, abs=1.0)


@pytest.mark.parametrize(
    "vibrations",
    [
        # The first peak lies on a point of a grid with steps of 8 cm^-1, and the
        # second one between two points.
        (UnderdampedBrownian(48.0, 744.0, 0.008),),
        (UnderdampedBrownian(48.0, 740.0, 0.008),),
        (*VIBRATIONS, UnderdampedBrownian(5.0, 1583.0, 0.01)),
        # Without oscillation, the peaks are all at zero.
        (UnderdampedBrownian(9.0, 100.0, 200.0), UnderdampedBrownian(9.0, 5.0, 900.0)),
    ],
)
def test_modes_of_a_fit_resolve_every_peak(
    vibrations: tuple[UnderdampedBrownian, ...],
) -> None:
    total = sum(term.reorganisation_energy for term in vibrations)
    modes = discretise_fit(Fit((), vibrations, total, 0.0), 50, 3300.0)
    assert modes.reorganisation.sum() == pytest.approx(total, rel=1e-3)
    assert modes.cutoff == 3300.0


def test_modes_leave_out_what_lies_above_their_cutoff() -> None:
    slow, fast = DrudeLorentz(40.0, 30.0), DrudeLorentz(40.0, 1500.0)
    kept = 2.0 / np.pi * np.arctan(3300.0 / np.array([slow.width, fast.width]))
    modes = discretise_fit(Fit((slow,), (), 40.0, 0.0), 20, 3300.0)
    assert modes.reorganisation.sum() == pytest.approx(40.0 * kept[0], rel=1e-3)
    assert modes.energy.max() < 3300.0
    with pytest.warns(FitWarning, match=r"leave out 14% .* cutoff of 3300 cm\^-1"):
        modes = discretise_fit(Fit((slow, fast), (), 80.0, 0.0), 20, 3300.0)
    assert modes.reorganisation.sum() == pytest.approx(40.0 * kept.sum(), rel=1e-3)


def test_unusable_densities_cannot_be_discretised() -> None:
    with pytest.raises(ValueError, match="at least one mode"):
        discretise(evaluate([DRUDE], GRID), 0)
    values = np.where(GRID == 500.0, -1.0, GRID)
    with pytest.raises(ValueError, match="fit"):
        discretise(SpectralDensity(GRID, values, 1.0), 5)
