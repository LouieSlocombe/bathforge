"""The exciton Hamiltonian of a group of coupled sites.

The diagonal holds vertical excitation energies: the mean energy gap of each site along
a ground-state trajectory. `bathforge.spectra.exciton_spectrum` expects these, and so
does HEOM in QuTiP, where the bath couples to each site without a counter-term. Some
codes instead expect the energy after the bath has relaxed, which is lower by the
reorganisation energy. `ExcitonHamiltonian.relaxed` gives those.

The energies are a copy of those in the baths, so build the Hamiltonian again after
repeating the analysis. A warning is given when the two differ, unless the energies
were set on purpose with `ExcitonHamiltonian.with_energies`.
"""

import math
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ._files import json_text, read_json, write_text
from .export import Bath
from .provenance import ResultWarning
from .series import FloatArray

_UNITS = {"energy": "cm^-1", "dipole": "D"}
_ARRAYS = ("energies", "couplings", "dipoles", "energy_errors", "coupling_errors")
_DIAGONAL = "vertical excitation energies, with the reorganisation energy included"
_ROUNDING = 1e-9
"""Relative difference of two energies that rounding can explain."""


class OutdatedWarning(ResultWarning):
    """A Hamiltonian does not have the site energies of the baths it is used with."""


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
            ``sites`` holds the inputs behind each energy that comes from a bath, and
            ``energies_from`` the source of each energy that was set afterwards.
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
            baths: Bath of each site; see `check_baths`.
        """
        self.check_baths(baths)
        lams = [bath.density.reorganisation_energy for bath in baths.values()]
        return self.matrix - np.diag(lams)

    def with_energies(
        self, energies: Mapping[str, float], source: str
    ) -> ExcitonHamiltonian:
        """Return a copy with other energies, which `check_baths` then accepts.

        The copy has no energy errors, because those of the new energies are unknown.

        Args:
            energies: Vertical energy in cm^-1 of each site to change.
            source: Where the new energies come from, which is saved in the metadata.
        """
        if unknown := [site for site in energies if site not in self.sites]:
            msg = f"there is no site called {', '.join(unknown)}"
            raise ValueError(msg)
        old = zip(self.sites, self.energies, strict=True)
        sources = {
            **self.metadata.get("energies_from", {}),
            **dict.fromkeys(energies, source),
        }
        return replace(
            self,
            energies=np.array([energies.get(site, energy) for site, energy in old]),
            energy_errors=None,
            metadata={**self.metadata, "energies_from": sources},
        )

    def check_baths(self, baths: Mapping[str, Bath]) -> None:
        """Compare the sites with those of the baths they are used with.

        Raises:
            ValueError: If the names or their order differ.

        Warns:
            OutdatedWarning: If `build_hamiltonian` took an energy from a bath with
                another mean gap, for example because the analysis was repeated.
        """
        others = tuple(baths)
        if others != self.sites:
            msg = (
                f"the Hamiltonian has sites {', '.join(self.sites)}, but the other "
                f"data have {', '.join(others)}; names and order must agree"
            )
            raise ValueError(msg)
        built = self.metadata.get("sites", {})
        chosen = self.metadata.get("energies_from", {})
        gaps = {site: bath.metadata.get("mean_gap") for site, bath in baths.items()}
        shifts = {
            site: abs(energy - gap)
            for site, energy in zip(self.sites, self.energies, strict=True)
            if site in built and site not in chosen and (gap := gaps[site]) is not None
            if not math.isclose(energy, gap, rel_tol=_ROUNDING)
        }
        if not shifts:
            return
        if any(
            _checksums(built[site]) != _checksums(baths[site].metadata)
            for site in shifts
        ):
            cause = "The input files have changed since the Hamiltonian was built."
        else:
            cause = (
                "The input files are the same, but the settings or energies are not."
            )
        msg = (
            f"the Hamiltonian has energies for {', '.join(shifts)} up to "
            f"{max(shifts.values()):.4g} cm^-1 away from the mean gaps of the baths. "
            f"{cause} Build it again with build_hamiltonian, or use with_energies to "
            "keep other energies"
        )
        warnings.warn(msg, OutdatedWarning, stacklevel=3)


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


def _checksums(record: Mapping[str, Any]) -> list[str]:
    """Return the checksums of the inputs of one site, wherever the files are."""
    return sorted((record.get("inputs") or {}).values())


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
            sites=tuple(text["sites"]), metadata=dict(text["metadata"]), **arrays
        )
    except (KeyError, TypeError, ValueError) as error:
        msg = f"{path} has missing or invalid data: {error}"
        raise ValueError(msg) from error
