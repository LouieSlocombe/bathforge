"""Export baths to plain files and to other codes."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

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
_COLUMNS = "energy,J,J_error"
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
    table = np.column_stack([density.energy, density.values, error])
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
        },
        "metadata": dict(bath.metadata),
    }
    # Suffixes are added by hand because a site name may itself contain a dot.
    csv, text = Path(f"{stem}.csv"), Path(f"{stem}.json")
    np.savetxt(csv, table, fmt="%.17g", delimiter=",", header=_COLUMNS, comments="")
    text.write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
    return csv, text


def read_bath(stem: str | Path) -> Bath:
    """Read a bath written by `write_bath`."""
    table = np.loadtxt(f"{stem}.csv", delimiter=",", skiprows=1)
    text = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
    if text["convention"] != CONVENTION:
        msg = f"{stem}.json uses an unknown convention: {text['convention']}"
        raise ValueError(msg)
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
        modes = Modes(np.array(modes["energy"]), np.array(modes["reorganisation"]))
    return Bath(
        SpectralDensity(table[:, 0], table[:, 1], text["slope"]),
        text["temperature"],
        None if np.isnan(table[:, 2]).all() else table[:, 2],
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
    lines = {name: getattr(spectrum, name) for name in _LINES}
    lines = {name: line for name, line in lines.items() if line is not None}
    description = {
        "units": {"energy": "cm^-1", "lineshape": "D^2/cm^-1"},
        "quantity": _LINESHAPE,
        "metadata": dict(metadata),
    }
    csv, text = Path(f"{stem}.csv"), Path(f"{stem}.json")
    np.savetxt(
        csv,
        np.column_stack([spectrum.energy, *lines.values()]),
        fmt="%.17g",
        delimiter=",",
        header=",".join(["energy", *lines]),
        comments="",
    )
    text.write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
    return csv, text


def read_spectrum(stem: str | Path) -> tuple[Spectrum, dict[str, Any]]:
    """Read a spectrum and its metadata, as written by `write_spectrum`."""
    with Path(f"{stem}.csv").open(encoding="utf-8") as file:
        names = file.readline().strip().split(",")
        columns = np.loadtxt(file, delimiter=",", unpack=True)
    text = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
    return Spectrum(**dict(zip(names, columns, strict=True))), text["metadata"]


def qutip_environments(
    terms: Sequence[Term], temperature: float
) -> list[BosonicEnvironment]:
    """Return one QuTiP environment per analytic term, for use with HEOM.

    QuTiP writes C(t) with a leading factor 1/pi, so its J is pi times larger than
    J in bathforge. The environments use hbar = k_B = 1 with energies in cm^-1:
    write the system Hamiltonian in cm^-1, and multiply QuTiP times by
    `QUTIP_TIME_UNIT` to get fs.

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
