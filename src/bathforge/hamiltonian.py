"""The exciton Hamiltonian of a group of coupled sites.

The diagonal holds vertical excitation energies: the mean energy gap of each site along
a ground-state trajectory. `bathforge.spectra.exciton_spectrum` expects these, and so
does HEOM in QuTiP, where the bath couples to each site without a counter-term. Some
codes instead expect the energy after the bath has relaxed, which is lower by the
reorganisation energy. `ExcitonHamiltonian.relaxed` gives those.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ._files import json_text, read_json, write_text
from .export import Bath
from .series import FloatArray

_UNITS = {"energy": "cm^-1", "dipole": "D"}
_ARRAYS = ("energies", "couplings", "dipoles", "energy_errors", "coupling_errors")
_DIAGONAL = "vertical excitation energies, with the reorganisation energy included"


@dataclass(frozen=True, eq=False)
class ExcitonHamiltonian:
    """Site energies, couplings and transition dipoles of coupled sites.

    Attributes:
        sites: Name of each site. Every array uses this order.
        energies: Vertical excitation energies in cm^-1.
        couplings: Symmetric matrix of couplings in cm^-1, with a zero diagonal.
        dipoles: Transition dipole vector of each site in debye, one per row.
        energy_errors: Standard error of each energy in cm^-1, if known.
        coupling_errors: Standard error of each coupling in cm^-1, if known.
        metadata: Where the numbers came from. It must be possible to store as JSON.
    """

    sites: tuple[str, ...]
    energies: FloatArray
    couplings: FloatArray
    dipoles: FloatArray
    energy_errors: FloatArray | None = None
    coupling_errors: FloatArray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check that every array describes the same sites."""
        count = len(self.sites)
        if len(set(self.sites)) != count:
            msg = f"every site needs its own name, got {', '.join(self.sites)}"
            raise ValueError(msg)
        shapes = {
            "energies": (count,),
            "energy_errors": (count,),
            "couplings": (count, count),
            "coupling_errors": (count, count),
            "dipoles": (count, 3),
        }
        for name, shape in shapes.items():
            value = getattr(self, name)
            if value is not None and (
                value.shape != shape or not np.isfinite(value).all()
            ):
                msg = f"{count} sites need finite {name} of shape {shape}"
                raise ValueError(msg)
        if np.diag(self.couplings).any() or (self.couplings != self.couplings.T).any():
            msg = "couplings must be symmetric with a zero diagonal"
            raise ValueError(msg)

    @property
    def matrix(self) -> FloatArray:
        """The Hamiltonian in cm^-1, with vertical energies on the diagonal."""
        return np.diag(self.energies) + self.couplings

    def relaxed(self, baths: Mapping[str, Bath]) -> FloatArray:
        """Return the Hamiltonian for codes that add the reorganisation energy.

        Its diagonal holds the energy of each excited site after its bath has relaxed.
        Do not use it with `bathforge.spectra` or with HEOM in QuTiP.

        Args:
            baths: Bath of each site.
        """
        self.check_sites(baths)
        lams = [bath.density.reorganisation_energy for bath in baths.values()]
        return self.matrix - np.diag(lams)

    def check_sites(self, names: Iterable[str]) -> None:
        """Raise an error unless ``names`` are the sites in the same order."""
        others = tuple(names)
        if others != self.sites:
            msg = (
                f"the Hamiltonian has sites {', '.join(self.sites)}, but the other "
                f"data have {', '.join(others)}; names and order must agree"
            )
            raise ValueError(msg)


def build_hamiltonian(
    baths: Mapping[str, Bath],
    couplings: Mapping[tuple[str, str], float],
    dipoles: Mapping[str, Iterable[float]],
    metadata: Mapping[str, Any] | None = None,
    coupling_errors: Mapping[tuple[str, str], float] | None = None,
) -> ExcitonHamiltonian:
    """Combine analysed sites with couplings and transition dipoles.

    Args:
        baths: Bath of each site, as saved by the analysis. The site energy is the mean
            gap in its metadata. The order of the sites is kept.
        couplings: Coupling of every pair of sites in cm^-1, in either order.
        dipoles: Transition dipole vector of each site in debye.
        metadata: Where the couplings and dipoles came from.
        coupling_errors: Standard error of every coupling in cm^-1, if known.

    Raises:
        ValueError: If a pair or a dipole is missing, given twice or unknown.
    """
    sites = tuple(baths)
    if set(dipoles) != set(sites):
        msg = f"dipoles are for {', '.join(dipoles)}, but baths for {', '.join(sites)}"
        raise ValueError(msg)
    records = [bath.metadata for bath in baths.values()]
    return ExcitonHamiltonian(
        sites,
        np.array([record["mean_gap"] for record in records]),
        _pair_matrix(sites, couplings),
        np.array([list(dipoles[site]) for site in sites], dtype=np.float64),
        np.array([record["mean_gap_error"] for record in records]),
        None if coupling_errors is None else _pair_matrix(sites, coupling_errors),
        metadata={
            **(metadata or {}),
            "sites": {
                site: {key: record.get(key) for key in ("inputs", "code", "versions")}
                for site, record in zip(sites, records, strict=True)
            },
        },
    )


def _pair_matrix(
    sites: tuple[str, ...], values: Mapping[tuple[str, str], float]
) -> FloatArray:
    """Return a symmetric matrix with a value for every pair of sites."""
    matrix = np.full((len(sites), len(sites)), np.nan)
    np.fill_diagonal(matrix, 0.0)
    for (a, b), value in values.items():
        if a == b or a not in sites or b not in sites:
            msg = f"there is no pair of sites {a} and {b}"
            raise ValueError(msg)
        i, j = sites.index(a), sites.index(b)
        if not np.isnan(matrix[i, j]):
            msg = f"the coupling of {a} and {b} is given twice"
            raise ValueError(msg)
        matrix[i, j] = matrix[j, i] = value
    if missing := np.argwhere(np.isnan(matrix)).tolist():
        i, j = missing[0]
        msg = f"the coupling of {sites[i]} and {sites[j]} is missing"
        raise ValueError(msg)
    return matrix


def write_hamiltonian(hamiltonian: ExcitonHamiltonian, path: str | Path) -> None:
    """Write a Hamiltonian to a JSON file, with units and metadata."""
    arrays = {
        name: None if value is None else value.tolist()
        for name in _ARRAYS
        for value in [getattr(hamiltonian, name)]
    }
    description = {
        "units": _UNITS,
        "energies_are": _DIAGONAL,
        "sites": hamiltonian.sites,
        **arrays,
        "metadata": dict(hamiltonian.metadata),
    }
    write_text(Path(path), json_text(description))


def read_hamiltonian(path: str | Path) -> ExcitonHamiltonian:
    """Read a Hamiltonian written by `write_hamiltonian`."""
    text = read_json(Path(path))
    if text.get("units") != _UNITS or text.get("energies_are") != _DIAGONAL:
        msg = f"{path} is not a Hamiltonian written by bathforge"
        raise ValueError(msg)
    try:
        # Only the errors may be null, so the class reports any other array.
        arrays: dict[str, Any] = {
            name: np.array(text[name], dtype=np.float64)
            for name in _ARRAYS
            if text[name] is not None
        }
        return ExcitonHamiltonian(
            sites=tuple(text["sites"]), metadata=text["metadata"], **arrays
        )
    except (KeyError, TypeError, ValueError) as error:
        msg = f"{path} has missing or invalid data: {error}"
        raise ValueError(msg) from error
