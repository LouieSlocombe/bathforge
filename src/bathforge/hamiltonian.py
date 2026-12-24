"""The exciton Hamiltonian of a group of coupled sites.

The diagonal holds vertical excitation energies: the mean energy gap of each site along
a ground-state trajectory. `bathforge.spectra.exciton_spectrum` expects these, and so
does HEOM in QuTiP, where the bath couples to each site without a counter-term. Some
codes instead expect the energy after the bath has relaxed, which is lower by the
reorganisation energy. `ExcitonHamiltonian.relaxed` gives those.

`hamiltonian_from_frames` takes the couplings and dipoles from HDF5 files, and
`build_hamiltonian` takes any others, such as published values. The energies are a copy
of those in the baths, so build the Hamiltonian again after repeating the analysis. A
warning is given when the two differ, unless the energies were set on purpose with
`ExcitonHamiltonian.with_energies`.
"""

import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from ._files import json_text, read_json, write_text
from .analysis import Settings, block_error
from .export import Bath
from .frames import FrameData
from .provenance import ResultWarning
from .series import FloatArray

_UNITS = {"energy": "cm^-1", "dipole": "D"}
_ARRAYS = ("energies", "couplings", "dipoles")
_ERRORS = ("energy_errors", "coupling_errors", "dipole_errors")
_DIAGONAL = "vertical excitation energies, with the reorganisation energy included"
_ROUNDING = 1e-9
"""Relative difference of two energies that rounding can explain."""
_LEAST_STRENGTH = 0.9
"""Smallest share of the mean dipole strength that a mean dipole should have."""


class OutdatedWarning(ResultWarning):
    """A Hamiltonian does not have the site energies of the baths it is used with."""


class DipoleWarning(ResultWarning):
    """The transition dipoles of a site do not share one direction."""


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
        dipole_errors: Standard error of each component of the dipoles, if known.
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
    dipole_errors: FloatArray | None = None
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
            "dipole_errors": (count, 3),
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


def hamiltonian_from_frames(
    baths: Mapping[str, Bath],
    trajectories: Sequence[FrameData],
    metadata: Mapping[str, Any] | None = None,
    max_missing: float = Settings.max_missing,
) -> ExcitonHamiltonian:
    """Combine analysed sites with the mean couplings and dipoles of many frames.

    The sign of a transition dipole can change between frames that were computed one by
    one. The dipoles of a site are therefore turned to the same side before the average
    is taken, and the couplings change sign with them. The standard errors include the
    differences between trajectories; see `bathforge.analysis.mean_error`.

    The spectra and HEOM use the mean couplings only. ``coupling_deviations`` in the
    metadata shows how far each one fluctuates about its mean, in cm^-1.

    Args:
        baths: Bath of each site, as saved by the analysis. The site energy is the mean
            gap in its metadata.
        trajectories: Dipoles of one state and couplings, for the sites of the baths.
            They can come from other trajectories than the energies.
        metadata: Where the data came from.
        max_missing: Largest fraction of the frames that may lack a value.

    Warns:
        DipoleWarning: If the mean dipole of a site has less than 90% of the mean dipole
            strength, so the dipoles point in different directions.
    """
    sites = tuple(baths)
    _check_frames(sites, trajectories)
    dipoles = np.concatenate([d.quantities["dipoles"][:, :, 0] for d in trajectories])
    couplings = np.concatenate([d.quantities["couplings"] for d in trajectories])
    signs = np.stack([_signs(dipoles[:, i]) for i in range(len(sites))], axis=1)
    dipoles = signs[:, :, np.newaxis] * dipoles
    couplings = signs[:, :, np.newaxis] * signs[:, np.newaxis, :] * couplings
    couplings[:, range(len(sites)), range(len(sites))] = 0.0
    frames = len(signs)
    for name, values in (("dipole", dipoles[:, :, 0]), ("coupling", couplings)):
        counts = np.isnan(values).sum(axis=0)
        worst = np.unravel_index(counts.argmax(), counts.shape)
        if counts[worst] > max_missing * frames:
            msg = (
                f"{counts[worst]} of {frames} frames have no {name} for "
                f"{' and '.join(sites[i] for i in worst)}, more than the allowed "
                f"fraction of {max_missing:g}"
            )
            raise ValueError(msg)

    vectors, matrix = np.nanmean(dipoles, axis=0), np.nanmean(couplings, axis=0)
    strengths = np.nanmean((dipoles**2).sum(axis=2), axis=0)
    for site, kept, strength in zip(
        sites, (vectors**2).sum(axis=1), strengths, strict=True
    ):
        if kept < _LEAST_STRENGTH * strength:
            msg = (
                f"the mean transition dipole of {site} has only {kept / strength:.0%} "
                "of the mean dipole strength, because its direction changes between "
                "frames. The axes must turn with the complex, and every frame must "
                "hold the same state"
            )
            warnings.warn(msg, DipoleWarning, stacklevel=2)
    lengths = [data.times.size for data in trajectories]
    errors = _errors(couplings, lengths)
    pairs = list(combinations(range(len(sites)), 2))
    built = build_hamiltonian(
        baths,
        {(sites[i], sites[j]): matrix[i, j] for i, j in pairs},
        dict(zip(sites, vectors, strict=True)),
        {
            **(metadata or {}),
            "trajectories": [data.trajectory for data in trajectories],
            "frames": frames,
            "coupling_deviations": np.nanstd(couplings, axis=0).tolist(),
        },
        {(sites[i], sites[j]): errors[i, j] for i, j in pairs},
    )
    return replace(built, dipole_errors=_errors(dipoles, lengths))


def _errors(values: FloatArray, lengths: Sequence[int]) -> FloatArray:
    """Return the standard error of the mean over all frames, for every column."""
    lags = max(min(lengths) // 10, 1)
    starts = np.cumsum(lengths)[:-1]
    columns = values.reshape(len(values), -1).T
    errors = [block_error(np.split(column, starts), lags) for column in columns]
    return np.reshape(errors, values.shape[1:])


def _check_frames(sites: tuple[str, ...], trajectories: Sequence[FrameData]) -> None:
    """Reject frames that cannot give the couplings and dipoles of these sites."""
    if not trajectories:
        msg = "at least one trajectory with dipoles and couplings is needed"
        raise ValueError(msg)
    for data in trajectories:
        name = f"trajectory {data.trajectory}"
        if data.sites != sites:
            msg = (
                f"{name} has sites {', '.join(data.sites)}, but the baths have "
                f"{', '.join(sites)}; names and order must agree"
            )
            raise ValueError(msg)
        if data.dipoles is None or data.couplings is None or data.states != 1:
            msg = f"{name} needs couplings, and the dipole of one state for each site"
            raise ValueError(msg)
        off = data.couplings * (1.0 - np.eye(len(sites)))
        if not np.allclose(off, off.transpose(0, 2, 1), equal_nan=True):
            msg = f"{name} has couplings that are not symmetric"
            raise ValueError(msg)


def _signs(dipoles: FloatArray) -> FloatArray:
    """Return the factors that turn every dipole of a site to the same side.

    The first dipole keeps its sign. Frames without a dipole give NaN, because the sign
    of their couplings is unknown.
    """
    missing = np.isnan(dipoles).any(axis=1)
    if missing.all():
        return np.full(missing.shape, np.nan)
    valid = dipoles[~missing]
    # These products do not depend on the signs, so they show the common axis.
    axis = np.linalg.eigh(valid.T @ valid).eigenvectors[:, -1]
    side = np.where(dipoles @ axis < 0.0, -1.0, 1.0)
    return np.where(missing, np.nan, side * side[missing.argmin()])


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
        for name in _ARRAYS + _ERRORS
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
        # Earlier versions did not save the errors of the dipoles.
        errors = {name: text.get(name) for name in _ERRORS}
        given = {name: value for name, value in errors.items() if value is not None}
        arrays: dict[str, Any] = {
            name: np.array(value, dtype=np.float64)
            for name, value in ({name: text[name] for name in _ARRAYS} | given).items()
        }
        return ExcitonHamiltonian(
            sites=tuple(text["sites"]), metadata=dict(text["metadata"]), **arrays
        )
    except (KeyError, TypeError, ValueError) as error:
        msg = f"{path} has missing or invalid data: {error}"
        raise ValueError(msg) from error
