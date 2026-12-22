"""Tests for analytic baths, fits and discrete modes."""

import numpy as np
import pytest

from bathforge.models import (
    DrudeLorentz,
    Term,
    UnderdampedBrownian,
    discretise,
    evaluate,
    fit,
)
from bathforge.spectral import SpectralDensity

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


def test_fit_recovers_known_parameters() -> None:
    result = fit(evaluate([DRUDE, *VIBRATIONS], GRID), drude=1, brownian=3)
    assert result.drude[0].reorganisation_energy == pytest.approx(35.0, rel=1e-3)
    assert result.drude[0].width == pytest.approx(53.0, rel=1e-3)
    for found, exact in zip(result.brownian, VIBRATIONS, strict=True):
        assert found.reorganisation_energy == pytest.approx(
            exact.reorganisation_energy, rel=1e-3
        )
        assert found.energy == pytest.approx(exact.energy, rel=1e-4)
        assert found.width == pytest.approx(exact.width, rel=1e-3)
    assert result.difference < 1e-3
    assert result.reorganisation_energy == pytest.approx(75.0, rel=1e-3)
    assert result.target == pytest.approx(75.0, rel=0.02)
    assert len(result.terms) == 4


def test_fit_survives_noise() -> None:
    exact = evaluate([DRUDE, *VIBRATIONS], GRID)
    noise = np.random.default_rng(4).normal(size=GRID.size)
    noisy = SpectralDensity(GRID, exact.values * (1.0 + 0.1 * noise), exact.slope)
    result = fit(noisy, drude=1, brownian=3)
    assert result.reorganisation_energy == pytest.approx(75.0, rel=0.02)
    assert [v.energy for v in result.brownian] == pytest.approx(
        [v.energy for v in VIBRATIONS], rel=0.01
    )


def test_fit_works_with_one_kind_of_term() -> None:
    vibration = fit(evaluate(VIBRATIONS[:1], GRID), drude=0, brownian=1)
    assert vibration.drude == ()
    assert vibration.brownian[0].energy == pytest.approx(190.0, rel=1e-4)
    slow, fast = DrudeLorentz(20.0, 30.0), DrudeLorentz(30.0, 400.0)
    pair = fit(evaluate([slow, fast], GRID), drude=2)
    widths = sorted(term.width for term in pair.drude)
    assert widths == pytest.approx([30.0, 400.0], rel=0.01)


def test_bad_fits_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least one term"):
        fit(evaluate([DRUDE], GRID), drude=0)
    with pytest.raises(ValueError, match="must be positive"):
        fit(SpectralDensity(GRID, -GRID, -1.0))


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


def test_unusable_densities_cannot_be_discretised() -> None:
    with pytest.raises(ValueError, match="at least one mode"):
        discretise(evaluate([DRUDE], GRID), 0)
    values = np.where(GRID == 500.0, -1.0, GRID)
    with pytest.raises(ValueError, match="fit"):
        discretise(SpectralDensity(GRID, values, 1.0), 5)
