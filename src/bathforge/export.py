"""Export baths to plain files and to other codes."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._files import json_text, read_json
from .models import DrudeLorentz, Fit, Modes, Term, UnderdampedBrownian
from .series import FloatArray
from .spectra import Spectrum
from .spectral import SpectralDensity
from .units import HBAR, thermal_energy

if TYPE_CHECKING:
    from qutip import Qobj
    from qutip.core.environment import BosonicEnvironment

    from .hamiltonian import ExcitonHamiltonian

QUTIP_TIME_UNIT = HBAR
"""Length in fs of one time unit in a QuTiP calculation with energies in cm^-1."""

CONVENTION = (
    "lambda = int_0^inf J(w)/w dw; C(t) = hbar int_0^inf J(w) "
    "[coth(beta hbar w/2) cos(w t) - i sin(w t)] dw"
)
_NEARLY_CRITICAL = 1e-4
"""Relative distance that exports to QuTiP keep from critical damping.

QuTiP's expansions divide by the frequency of the damped vibration, which is zero there.
"""
_BATH_COLUMNS = ("energy", "J", "J_error")
_LINESHAPE = (
    "lineshapes without frequency prefactors: absorption cross-sections need a further "
    "factor of the photon energy, and emission rates a factor of its cube"
)
_LINES = ("absorption", "fluorescence", "absorption_error", "fluorescence_error")


@dataclass(frozen=True, eq=False)
class Bath:
    """The bath of one site, ready to be saved or exported.

    Attributes:
        density: The spectral density.
        temperature: Temperature of the simulation in K.
        error: Standard error of J in cm^-1, if known.
        reorganisation_error: Standard error of lambda in cm^-1, if known.
        fit: Analytic terms fitted to the spectral density, if any.
        modes: Discrete modes, if any.
        metadata: Where the bath came from. It must be possible to store as JSON.
    """

    density: SpectralDensity
    temperature: float
    error: FloatArray | None = None
    reorganisation_error: float | None = None
    fit: Fit | None = None
    modes: Modes | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


def write_bath(bath: Bath, stem: str | Path) -> tuple[Path, Path]:
    """Write a bath to ``stem.csv`` (the spectral density) and ``stem.json``.

    Every energy is in cm^-1. The JSON file states the convention for J, and holds
    the temperature, reorganisation energy, fit, modes and metadata.

    Returns:
        The paths of the two files.
    """
    density, fit, modes = bath.density, bath.fit, bath.modes
    error = np.full_like(density.values, np.nan) if bath.error is None else bath.error
    description = {
        "units": {"energy": "cm^-1", "temperature": "K"},
        "convention": CONVENTION,
        "temperature": bath.temperature,
        "reorganisation_energy": density.reorganisation_energy,
        "reorganisation_error": bath.reorganisation_error,
        "slope": density.slope,
        "fit": None if fit is None else asdict(fit),
        "modes": None
        if modes is None
        else {
            "energy": modes.energy.tolist(),
            "reorganisation": modes.reorganisation.tolist(),
            "huang_rhys": modes.huang_rhys.tolist(),
            "cutoff": modes.cutoff,
        },
        "metadata": dict(bath.metadata),
    }
    columns = (density.energy, density.values, error)
    return _write_result(stem, _BATH_COLUMNS, columns, description)


def read_bath(stem: str | Path) -> Bath:
    """Read a bath written by `write_bath`."""
    names, columns = _read_columns(Path(f"{stem}.csv"))
    if names != _BATH_COLUMNS:
        msg = f"{stem}.csv needs the bath columns {', '.join(_BATH_COLUMNS)}"
        raise ValueError(msg)
    text = read_json(Path(f"{stem}.json"))
    if (found := text.get("convention")) != CONVENTION:
        msg = f"{stem}.json uses an unknown convention: {found}"
        raise ValueError(msg)
    try:
        return _restore_bath(columns, text)
    except (KeyError, TypeError) as error:
        msg = f"{stem}.json has missing or invalid bath data: {error}"
        raise ValueError(msg) from error
    except ValueError as error:
        msg = f"{stem} does not hold a valid bath: {error}"
        raise ValueError(msg) from error


def _restore_bath(columns: FloatArray, text: dict[str, Any]) -> Bath:
    """Rebuild a bath from its numeric columns and JSON description."""
    energy, values, error = columns
    fit, modes = text["fit"], text["modes"]
    if fit is not None:
        fit = Fit(
            tuple(DrudeLorentz(**term) for term in fit["drude"]),
            tuple(UnderdampedBrownian(**term) for term in fit["brownian"]),
            fit["target"],
            fit["difference"],
            # Files written before errors were added have none.
            None if fit.get("errors") is None else tuple(fit["errors"]),
        )
    if modes is not None:
        modes = Modes(
            np.array(modes["energy"]),
            np.array(modes["reorganisation"]),
            # Files written before the cutoff was added have none.
            modes.get("cutoff"),
        )
    return Bath(
        SpectralDensity(energy, values, text["slope"]),
        text["temperature"],
        None if np.isnan(error).all() else error,
        text["reorganisation_error"],
        fit,
        modes,
        text["metadata"],
    )


def write_spectrum(
    spectrum: Spectrum, stem: str | Path, metadata: Mapping[str, Any]
) -> tuple[Path, Path]:
    """Write a spectrum to ``stem.csv`` and its description to ``stem.json``.

    Args:
        spectrum: The spectrum. Error columns are written if it has errors.
        stem: Path of the files without their suffix.
        metadata: Where the spectrum came from. It must be possible to store as JSON.

    Returns:
        The paths of the two files.
    """
    lines = {
        name: line for name in _LINES if (line := getattr(spectrum, name)) is not None
    }
    description = {
        "units": {"energy": "cm^-1", "lineshape": "D^2/cm^-1"},
        "quantity": _LINESHAPE,
        "metadata": dict(metadata),
    }
    return _write_result(
        stem, ("energy", *lines), (spectrum.energy, *lines.values()), description
    )


def read_spectrum(stem: str | Path) -> tuple[Spectrum, dict[str, Any]]:
    """Read a spectrum and its metadata, as written by `write_spectrum`."""
    names, columns = _read_columns(Path(f"{stem}.csv"))
    text = read_json(Path(f"{stem}.json"))
    try:
        return Spectrum(**dict(zip(names, columns, strict=True))), text["metadata"]
    except (KeyError, TypeError) as error:
        msg = f"{stem} has missing or invalid spectrum data: {error}"
        raise ValueError(msg) from error


def _write_result(
    stem: str | Path,
    names: Sequence[str],
    columns: Sequence[FloatArray],
    description: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Write numeric columns and their JSON description without losing dots in names."""
    csv, text = Path(f"{stem}.csv"), Path(f"{stem}.json")
    table = np.column_stack(columns)
    record = json_text(description)
    np.savetxt(
        csv, table, fmt="%.17g", delimiter=",", header=",".join(names), comments=""
    )
    text.write_text(record, encoding="utf-8")
    return csv, text


def _read_columns(path: Path) -> tuple[tuple[str, ...], FloatArray]:
    """Return the column names and one array per column, even for a single row."""
    with path.open(encoding="utf-8") as file:
        names = tuple(file.readline().strip().split(","))
        first = next((line for line in file if line.strip()), None)
        if first is None:
            msg = f"{path} has no data rows"
            raise ValueError(msg)
        rows = chain([first], file)
        try:
            columns = np.loadtxt(rows, delimiter=",", unpack=True, ndmin=2)
        except ValueError as error:
            msg = f"{path} has invalid rows: {error}"
            raise ValueError(msg) from error
    if len(names) != len(columns):
        msg = f"{path} has {len(names)} column names but {len(columns)} columns"
        raise ValueError(msg)
    return names, columns


def qutip_environments(
    terms: Sequence[Term], temperature: float
) -> list[BosonicEnvironment]:
    """Return QuTiP environments that add up to the analytic terms, for use with HEOM.

    QuTiP writes C(t) with a leading factor 1/pi, so its J is pi times larger than
    J in bathforge. The environments use hbar = k_B = 1 with energies in cm^-1:
    write the system Hamiltonian in cm^-1, and multiply QuTiP times by
    `QUTIP_TIME_UNIT` to get fs.

    Each term gives one environment, or two if it is a vibration whose width is at
    least twice its energy. Such a vibration does not oscillate, and the expansions
    of QuTiP only work for those that do. Use both environments together: one of
    them has a negative J that cancels part of the other.

    Raises:
        TypeError: If QuTiP has no analytic form for a term.
    """
    from qutip.core.environment import (  # noqa: PLC0415
        DrudeLorentzEnvironment,
        UnderDampedEnvironment,
    )

    thermal = thermal_energy(temperature)
    environments: list[BosonicEnvironment] = []
    for term in terms:
        lam = term.reorganisation_energy
        match term:
            case DrudeLorentz(width=width):
                environments.append(DrudeLorentzEnvironment(thermal, lam, width))
            case UnderdampedBrownian(energy=energy, width=width) if (
                width > 2.0 * (1.0 - _NEARLY_CRITICAL) * energy
            ):
                environments += [
                    DrudeLorentzEnvironment(
                        thermal, part.reorganisation_energy, part.width
                    )
                    for part in _overdamped_parts(term)
                ]
            case UnderdampedBrownian(energy=energy, width=width):
                # Matching pi J to QuTiP's lam^2 g x / (...) gives lam^2 = 2 lambda e^2.
                strength = float(np.sqrt(2.0 * lam) * energy)
                environments.append(
                    UnderDampedEnvironment(thermal, strength, width, energy)
                )
            case _:
                msg = f"QuTiP has no analytic environment for {type(term).__name__}"
                raise TypeError(msg)
    return environments


def _overdamped_parts(
    term: UnderdampedBrownian,
) -> tuple[DrudeLorentz, DrudeLorentz]:
    """Return the two overdamped terms whose sum is a vibration that never oscillates.

    Their widths are the two decay rates of the vibration. At critical damping these
    are equal and both reorganisation energies would be infinite, so the width is
    raised by 0.01%. HEOM stays stable that close to it.
    """
    energy = term.energy
    half = max(0.5 * term.width, (1.0 + _NEARLY_CRITICAL) * energy)
    fast = half + math.sqrt(half**2 - energy**2)
    slow = energy**2 / fast
    scale = term.reorganisation_energy / (fast - slow)
    return DrudeLorentz(scale * fast, slow), DrudeLorentz(-scale * slow, fast)


def qutip_system(
    hamiltonian: ExcitonHamiltonian, baths: Mapping[str, Bath]
) -> tuple[Qobj, list[tuple[BosonicEnvironment, Qobj]]]:
    """Return a QuTiP Hamiltonian and the environments of its sites, for HEOM.

    Energies are in cm^-1 with hbar = k_B = 1, as for `qutip_environments`. Each
    environment comes with the operator that couples it to the system. Choose an
    expansion for it, such as ``environment.approximate("matsubara", Nk=2)``, before
    giving the pair to ``HEOMSolver``. The states are single excitations of each site.

    Args:
        hamiltonian: Site energies and couplings.
        baths: Bath of each site, with a fit.
    """
    from qutip import Qobj, basis  # noqa: PLC0415

    hamiltonian.check_sites(baths)
    pairs = []
    for index, (name, bath) in enumerate(baths.items()):
        if bath.fit is None:
            msg = f"the bath of {name} has no fit; set drude or brownian"
            raise ValueError(msg)
        projector = basis(len(baths), index).proj()
        environments = qutip_environments(bath.fit.terms, bath.temperature)
        pairs += [(environment, projector) for environment in environments]
    return Qobj(hamiltonian.matrix), pairs
