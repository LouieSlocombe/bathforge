"""Energy-gap time series and how to read them from files."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .units import energy_factor

FloatArray = NDArray[np.floating]

_MIN_FRAMES = 2


@dataclass(frozen=True, eq=False)
class GapSeries:
    """The excitation energy of one site along one or more trajectories.

    Attributes:
        replicas: One array of excitation energies in cm^-1 per trajectory. The
            trajectories may have different lengths.
        timestep: Time between frames in fs, the same for every trajectory.
    """

    replicas: tuple[FloatArray, ...]
    timestep: float

    def __post_init__(self) -> None:
        """Reject series that cannot give a meaningful correlation function."""
        if not (math.isfinite(self.timestep) and self.timestep > 0.0):
            msg = f"timestep must be positive and finite, got {self.timestep}"
            raise ValueError(msg)
        if not self.replicas:
            msg = "at least one trajectory is needed"
            raise ValueError(msg)
        for index, replica in enumerate(self.replicas):
            if replica.ndim != 1 or replica.size < _MIN_FRAMES:
                msg = f"trajectory {index} must be one-dimensional with 2+ frames"
                raise ValueError(msg)
            if not np.isfinite(replica).all():
                msg = f"trajectory {index} contains missing or infinite energies"
                raise ValueError(msg)

    @classmethod
    def from_arrays(
        cls, replicas: Sequence[object], timestep: float, unit: str = "cm-1"
    ) -> GapSeries:
        """Build a series from array-likes with energies in ``unit``."""
        factor = energy_factor(unit)
        arrays = tuple(np.asarray(r, dtype=np.float64) * factor for r in replicas)
        return cls(arrays, timestep)

    @property
    def mean(self) -> float:
        """Mean excitation energy over all frames, in cm^-1."""
        return float(np.concatenate(self.replicas).mean())

    @property
    def shortest(self) -> int:
        """Number of frames in the shortest trajectory."""
        return min(replica.size for replica in self.replicas)

    def truncated(self, fraction: float) -> GapSeries:
        """Return the first ``fraction`` of every trajectory."""
        if not 0.0 < fraction <= 1.0:
            msg = f"fraction must be above 0 and at most 1, got {fraction}"
            raise ValueError(msg)
        kept = tuple(r[: round(fraction * r.size)] for r in self.replicas)
        return GapSeries(kept, self.timestep)

    def thinned(self, stride: int) -> GapSeries:
        """Return every ``stride``-th frame of every trajectory."""
        if stride < 1:
            msg = f"stride must be at least 1, got {stride}"
            raise ValueError(msg)
        kept = tuple(r[::stride] for r in self.replicas)
        return GapSeries(kept, self.timestep * stride)


def read_gaps(
    paths: Sequence[str | Path], timestep: float, unit: str = "cm-1"
) -> dict[str, GapSeries]:
    """Read excitation energies for one or more sites.

    Each file is one trajectory with one row per frame and one column per site.
    ``.npy`` files hold a one- or two-dimensional array. Any other file is read as
    text with columns separated by commas or white space; ``#`` starts a comment,
    and a first row that is not numeric names the sites.

    Args:
        paths: One file per trajectory. All must have the same sites.
        timestep: Time between frames in fs.
        unit: Energy unit used in the files.

    Returns:
        A series for each site, keyed by site name (``site1``, ``site2``, ... when
        the files do not name them).
    """
    if not paths:
        msg = "no energy-gap files were given"
        raise ValueError(msg)
    tables = [_read_table(Path(path)) for path in paths]
    names = tables[0][0]
    for path, (other, _) in zip(paths, tables, strict=True):
        if other != names:
            msg = f"{path} has sites {other}, but {paths[0]} has {names}"
            raise ValueError(msg)
    return {
        name: GapSeries.from_arrays([data[:, i] for _, data in tables], timestep, unit)
        for i, name in enumerate(names)
    }


def _read_table(path: Path) -> tuple[list[str], FloatArray]:
    """Return the site names and a (frames, sites) array from one file."""
    names: list[str] = []
    if path.suffix == ".npy":
        data = np.load(path, allow_pickle=False).astype(np.float64)
    else:
        text = path.read_text(encoding="utf-8").replace(",", " ")
        lines = (line.split("#", 1)[0].split() for line in text.splitlines())
        rows = [row for row in lines if row]
        if rows and not _is_numeric(rows[0]):
            names = rows.pop(0)
        if len({len(row) for row in rows}) != 1:
            msg = f"{path} must have the same number of columns in every row"
            raise ValueError(msg)
        data = np.array(rows, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, np.newaxis]
    if data.ndim != 2:  # noqa: PLR2004
        msg = f"{path} must hold a one- or two-dimensional array"
        raise ValueError(msg)
    names = names or [f"site{i + 1}" for i in range(data.shape[1])]
    if len(names) != data.shape[1] or len(set(names)) != len(names):
        msg = f"{path} needs one unique name per column, got {names}"
        raise ValueError(msg)
    return names, data


def _is_numeric(row: list[str]) -> bool:
    """Return whether every entry in a row is a number."""
    try:
        [float(entry) for entry in row]
    except ValueError:
        return False
    return True
