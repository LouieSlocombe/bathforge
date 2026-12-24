"""Tests for plain files and exports to other codes."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from bathforge.export import (
    QUTIP_TIME_UNIT,
    Bath,
    qutip_environments,
    read_bath,
    read_spectrum,
    write_bath,
    write_spectrum,
)
from bathforge.models import (
    DrudeLorentz,
    Term,
    UnderdampedBrownian,
    classical_correlation,
    discretise,
    evaluate,
    fit,
)
from bathforge.series import FloatArray
from bathforge.spectra import Spectrum
from bathforge.spectral import quantum_correlation

GRID = np.arange(0.0, 3000.0, 2.0)
TERMS = (DrudeLorentz(35.0, 53.0), UnderdampedBrownian(20.0, 740.0, 30.0))
# A width of 200 cm^-1 is the critical damping of a vibration at 100 cm^-1.
DAMPED = [
    UnderdampedBrownian(50.0, 100.0, width) for width in (199.0, 200.0, 201.0, 1000.0)
]


class Unknown:
    """A term that no other code knows."""

    reorganisation_energy = 1.0

    def over_energy(self, energy: FloatArray) -> FloatArray:
        """Return a flat J/(hbar*w)."""
        return np.ones_like(energy)

    def decay(self, times: FloatArray) -> FloatArray:
        """Return a constant."""
        return np.ones_like(times)


@pytest.mark.parametrize("term", [*TERMS, *DAMPED])
def test_qutip_recovers_the_reorganisation_energy(term: Term) -> None:
    environments = qutip_environments([term], 300.0)
    x = np.geomspace(1e-3, 1e7, 200_001)
    total = sum(e.spectral_density(x) for e in environments)
    lam = np.trapezoid(total / x, x) / np.pi
    assert lam == pytest.approx(term.reorganisation_energy, rel=1e-3)
    # The export raises the width at critical damping by 0.01%.
    assert sum(e.spectral_density(GRID[1:]) for e in environments) == pytest.approx(
        np.pi * evaluate([term], GRID).values[1:], rel=2e-4
    )


@pytest.mark.parametrize("term", [*TERMS, *DAMPED])
def test_qutip_expansion_has_the_same_correlation_function(term: Term) -> None:
    # HEOM uses this expansion. QuTiP's correlation_function() is less accurate for
    # vibrations, because it cuts the frequency integral off at w0 + 25 gamma.
    times = np.array([20.0, 50.0, 120.0, 300.0])
    theirs = sum(
        environment.approximate("matsubara", Nk=100).correlation_function(
            times / QUTIP_TIME_UNIT
        )
        for environment in qutip_environments([term], 300.0)
    )
    wide = np.append(0.0, np.geomspace(0.01, 60000.0, 40000))
    ours = quantum_correlation(evaluate([term], wide), 300.0, times)
    # The slow Drude tail beyond the end of the grid accounts for the 0.1%.
    assert theirs == pytest.approx(ours, rel=1e-3)


def test_qutip_rejects_unknown_terms() -> None:
    with pytest.raises(TypeError, match="Unknown"):
        qutip_environments([Unknown()], 300.0)


def test_files_hold_everything(tmp_path: Path) -> None:
    density = evaluate(TERMS, GRID)
    bath = Bath(
        density,
        300.0,
        error=0.1 * density.values,
        reorganisation_error=1.5,
        fit=fit(classical_correlation(TERMS, 300.0, 400, 5.0), 300.0, 1, 1),
        modes=discretise(density, 5),
        metadata={"source": "test"},
    )
    paths = write_bath(bath, tmp_path / "BCL.371")
    assert [path.name for path in paths] == ["BCL.371.csv", "BCL.371.json"]
    text = json.loads(paths[1].read_text())
    assert text["units"]["energy"] == "cm^-1"
    assert "lambda = int_0^inf J(w)/w dw" in text["convention"]

    back = read_bath(tmp_path / "BCL.371")
    assert back.density.reorganisation_energy == density.reorganisation_energy
    assert back.error is not None
    assert (back.error == bath.error).all()
    assert (back.density.values == density.values).all()
    assert back.fit is not None
    assert bath.fit is not None
    assert back.fit.terms == bath.fit.terms
    assert back.modes is not None
    assert back.modes.reorganisation.sum() == pytest.approx(
        density.reorganisation_energy
    )
    assert back.modes.cutoff == GRID[-1]
    assert (back.temperature, back.reorganisation_error) == (300.0, 1.5)
    assert back.metadata == {"source": "test"}


def test_files_without_optional_parts(tmp_path: Path) -> None:
    write_bath(Bath(evaluate(TERMS, GRID), 77.0), tmp_path / "plain")
    back = read_bath(tmp_path / "plain")
    assert (back.error, back.fit, back.modes) == (None, None, None)


def test_files_from_earlier_versions_are_read(tmp_path: Path) -> None:
    fitted = fit(classical_correlation(TERMS, 300.0, 400, 5.0), 300.0, 1, 1)
    known = replace(fitted, errors=({"width": 1.0}, {"width": 2.0}))
    stem, density = tmp_path / "bath", evaluate(TERMS, GRID)
    bath = Bath(density, 300.0, fit=known, modes=discretise(density, 5))
    _, path = write_bath(bath, stem)
    back = read_bath(stem).fit
    assert back is not None
    assert asdict(back) == asdict(known)
    text = json.loads(path.read_text())
    del text["fit"]["errors"], text["modes"]["cutoff"]
    path.write_text(json.dumps(text))
    old = read_bath(stem)
    assert old.fit is not None
    assert asdict(old.fit) == asdict(fitted)
    assert old.modes is not None
    assert old.modes.cutoff is None


def test_other_conventions_are_not_read(tmp_path: Path) -> None:
    _, path = write_bath(Bath(evaluate(TERMS, GRID), 77.0), tmp_path / "bath")
    text = json.loads(path.read_text())
    text["convention"] = "lambda = (1/pi) int J(w)/w dw"
    path.write_text(json.dumps(text))
    with pytest.raises(ValueError, match="unknown convention"):
        read_bath(tmp_path / "bath")


@pytest.mark.parametrize(
    ("csv", "problem"),
    [
        ("energy,J,J_error\n", "no data rows"),
        ("energy,J,J_error\n0,0\n1,2\n", "3 column names but 2 columns"),
        ("energy,J,J_error\n0,0,nan\n1,2\n", "invalid rows"),
        ("J,energy,J_error\n0,0,nan\n1,2,nan\n", "energy, J, J_error"),
    ],
)
def test_wrong_bath_columns_are_explained(
    tmp_path: Path, csv: str, problem: str
) -> None:
    (tmp_path / "bath.csv").write_text(csv)
    with pytest.raises(ValueError, match=rf"bath\.csv.*{problem}"):
        read_bath(tmp_path / "bath")


def test_a_bath_with_missing_values_is_rejected(tmp_path: Path) -> None:
    stem = tmp_path / "bath"
    csv, _ = write_bath(Bath(evaluate(TERMS, GRID), 77.0), stem)
    rows = csv.read_text().splitlines()
    energy, _, error = rows[5].split(",")
    rows[5] = f"{energy},nan,{error}"
    csv.write_text("\n".join(rows))
    with pytest.raises(ValueError, match=r"bath does not hold .* J must be finite"):
        read_bath(stem)


def test_incomplete_bath_description_names_the_missing_field(tmp_path: Path) -> None:
    stem = tmp_path / "bath"
    _, path = write_bath(Bath(evaluate(TERMS, GRID), 77.0), stem)
    text = json.loads(path.read_text())
    del text["temperature"]
    path.write_text(json.dumps(text))
    with pytest.raises(ValueError, match=r"bath\.json.*missing.*temperature"):
        read_bath(stem)


def test_one_row_spectrum_keeps_its_arrays_and_error_columns(tmp_path: Path) -> None:
    stem = tmp_path / "BCL.371"
    lines = Spectrum(*(np.array([v]) for v in (12000.0, 1.0, 2.0, 0.25, 0.5)))
    csv, text = write_spectrum(lines, stem, {"site": "BCL.371"})
    assert (csv.name, text.name) == ("BCL.371.csv", "BCL.371.json")
    assert csv.read_text().splitlines() == [
        "energy,absorption,fluorescence,absorption_error,fluorescence_error",
        "12000,1,2,0.25,0.5",
    ]
    back, metadata = read_spectrum(stem)
    assert metadata == {"site": "BCL.371"}
    assert back.energy.shape == (1,)
    assert back.fluorescence_error is not None
    assert back.fluorescence_error.tolist() == [0.5]


def test_a_bath_cannot_be_read_as_a_spectrum(tmp_path: Path) -> None:
    stem = tmp_path / "bath"
    write_bath(Bath(evaluate(TERMS, GRID), 77.0), stem)
    with pytest.raises(ValueError, match="invalid spectrum"):
        read_spectrum(stem)
