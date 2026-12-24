"""Energy-gap time series and how to read them from files."""

import dataclasses
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import chain
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .fluctuations import Fluctuation, fill_missing
from .frames import EVEN, FrameData, frame_spacing, is_frame_file, read_frames
from .units import energy_factor, time_factor

FloatArray = NDArray[np.floating]

_MIN_FRAMES = 2
_MIN_RAMP = 10
"""Fewest frames for which a column of energies cannot rise evenly by chance."""


@dataclass(frozen=True, eq=False)
class GapSeries:
    """The excitation energy of one site along one or more trajectories.

    A frame without an energy, such as a failed calculation, is marked by NaN. It must
    not be left out, because that would shift every later frame in time. Failures that
    favour distorted geometries bias the result, and nothing here can correct that.

    Attributes:
        replicas: One array of excitation energies in cm^-1 per trajectory. The
            trajectories may have different lengths.
        timestep: Time between frames in fs, the same for every trajectory.
        trajectories: Name of the trajectory behind each replica, if known. Sites with
            the same names share their frames, so their fluctuations can be compared.
    """

    replicas: tuple[FloatArray, ...]
    timestep: float
    trajectories: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Reject series that cannot give a meaningful correlation function."""
        if not (math.isfinite(self.timestep) and self.timestep > 0.0):
            msg = f"timestep must be positive and finite, got {self.timestep}"
            raise ValueError(msg)
        if not self.replicas:
            msg = "at least one trajectory is needed"
            raise ValueError(msg)
        if self.trajectories and len(self.trajectories) != len(self.replicas):
            msg = "each trajectory needs one name"
            raise ValueError(msg)
        for index, replica in enumerate(self.replicas):
            known = self.trajectories
            name = known[index] if known else f"trajectory {index}"
            if replica.ndim != 1:
                msg = f"{name} must be one-dimensional"
                raise ValueError(msg)
            if np.count_nonzero(~np.isnan(replica)) < _MIN_FRAMES:
                msg = f"{name} needs an energy in {_MIN_FRAMES}+ frames"
                raise ValueError(msg)
            if np.isinf(replica).any():
                msg = f"{name} contains infinite energies"
                raise ValueError(msg)

    @classmethod
    def from_arrays(
        cls,
        replicas: Sequence[object],
        timestep: float,
        unit: str = "cm-1",
        trajectories: Sequence[str] = (),
    ) -> GapSeries:
        """Build a series from array-likes with energies in ``unit``."""
        factor = energy_factor(unit)
        arrays = tuple(np.asarray(r, dtype=np.float64) * factor for r in replicas)
        return cls(arrays, timestep, tuple(trajectories))

    @property
    def mean(self) -> float:
        """Mean excitation energy over all frames that have one, in cm^-1."""
        return float(np.nanmean(np.concatenate(self.replicas)))

    @property
    def frames(self) -> int:
        """Number of frames in all trajectories, including those without an energy."""
        return sum(replica.size for replica in self.replicas)

    @property
    def missing(self) -> int:
        """Number of frames without an energy."""
        return sum(int(np.isnan(replica).sum()) for replica in self.replicas)

    @cached_property
    def fluctuations(self) -> tuple[Fluctuation, ...]:
        """Deviation of each trajectory from its mean, with missing frames filled in."""
        return fill_missing(self.replicas)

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
        return dataclasses.replace(self, replicas=kept)

    def without_start(self, time: float) -> GapSeries:
        """Return every trajectory without its first ``time`` fs."""
        if not (math.isfinite(time) and time >= 0.0):
            msg = f"the time to discard must be zero or more, got {time}"
            raise ValueError(msg)
        frames = math.ceil(time / self.timestep)
        if frames > self.shortest - _MIN_FRAMES:
            longest = (self.shortest - _MIN_FRAMES) * self.timestep
            msg = f"at most {longest:g} fs of the shortest trajectory can be discarded"
            raise ValueError(msg)
        kept = tuple(r[frames:] for r in self.replicas)
        return dataclasses.replace(self, replicas=kept)

    def thinned(self, stride: int) -> GapSeries:
        """Return every ``stride``-th frame of every trajectory."""
        if stride < 1:
            msg = f"stride must be at least 1, got {stride}"
            raise ValueError(msg)
        kept = tuple(r[::stride] for r in self.replicas)
        return dataclasses.replace(self, replicas=kept, timestep=self.timestep * stride)


def read_gaps(
    paths: Sequence[str | Path],
    timestep: float | None = None,
    unit: str = "cm-1",
    time_column: str | None = None,
    time_unit: str = "fs",
) -> dict[str, GapSeries]:
    """Read excitation energies for one or more sites.

    Files that end in ``.h5`` or ``.hdf5`` have the layout described in
    `bathforge.frames`. They hold their own units, times and site names, and several
    files can hold the parts of one trajectory.

    Any other file is one trajectory with one row per frame and one column per site.
    ``.npy`` files hold a one- or two-dimensional array. The rest are read as
    text with columns separated by commas or white space; ``#`` starts a comment,
    and a first row that is not numeric names the sites. The entry ``nan`` marks a
    frame without an energy.

    In these tables, a column of times is checked against ``timestep`` and left out.
    It is recognised by the name ``time`` in any case, by ``time_column``, or because
    it rises by ``timestep`` in every frame. A column that rises evenly by any other
    amount is an error, because it cannot be an energy.

    Args:
        paths: Files with the same sites. Each trajectory must be listed only once,
            because repeated data would make every standard error too small.
        timestep: Time between frames in fs. HDF5 files do not need it, but are
            checked against it if it is given.
        unit: Energy unit used in the tables.
        time_column: Name of the column that holds times, if it is not ``time``.
        time_unit: Unit of the times in the tables: ``fs``, ``ps`` or ``ns``.

    Returns:
        A series for each site, keyed by site name (``site1``, ``site2``, ... when
        the files do not name them).
    """
    if not paths:
        msg = "no energy-gap files were given"
        raise ValueError(msg)
    stored = read_frames(path for path in paths if is_frame_file(path))
    tables = [path for path in paths if not is_frame_file(path)]
    if timestep is None:
        if tables:
            msg = f"{tables[0]} needs a timestep, because it is not an HDF5 file"
            raise ValueError(msg)
        timestep = stored[0].timestep
    times = _TimeColumn(timestep, time_column, time_factor(time_unit))
    factor = energy_factor(unit)
    trajectories = []
    for path in tables:
        names, data = times.remove(path, *_read_table(Path(path)))
        data *= factor
        trajectories.append((str(path), names, data))
    trajectories += [_stored_gaps(data, timestep) for data in stored]
    first, names, _ = trajectories[0]
    known: dict[bytes, str] = {}
    for label, other, data in trajectories:
        if other != names:
            msg = f"{label} has sites {other}, but {first} has {names}"
            raise ValueError(msg)
        # Comparing the energies also finds links to a file and copies of it.
        checksum = hashlib.sha256(data.tobytes()).digest()
        if checksum in known:
            msg = (
                f"{known[checksum]} and {label} hold the same energies; each "
                "trajectory can be listed only once"
            )
            raise ValueError(msg)
        known[checksum] = label
    labels = tuple(label for label, _, _ in trajectories)
    sites = {}
    for i, name in enumerate(names):
        replicas = tuple(data[:, i] for _, _, data in trajectories)
        try:
            sites[name] = GapSeries(replicas, timestep, labels)
        except ValueError as error:
            msg = f"site {name}: {error}"
            raise ValueError(msg) from error
    return sites


def _stored_gaps(data: FrameData, timestep: float) -> tuple[str, list[str], FloatArray]:
    """Return the label, site names and energies of a trajectory from HDF5 files."""
    label = f"trajectory {data.trajectory}"
    if data.energies is None or data.states != 1:
        msg = f"{label} needs the energy of one state per site, but has {data.states}"
        raise ValueError(msg)
    if abs(data.timestep - timestep) > EVEN * timestep:
        msg = f"{label} has frames every {data.timestep:g} fs, not {timestep:g} fs"
        raise ValueError(msg)
    return label, list(data.sites), data.energies[:, :, 0]


@dataclass(frozen=True)
class _TimeColumn:
    """How to recognise a column of times and what it should hold.

    Attributes:
        timestep: Expected time between frames in fs.
        name: Name of the column, if it is not ``time``.
        factor: Unit of the times in fs.
    """

    timestep: float
    name: str | None
    factor: float

    def remove(
        self, path: str | Path, names: list[str], data: FloatArray
    ) -> tuple[list[str], FloatArray]:
        """Return the site names and energies from the columns of one file."""
        if self.name is not None and self.name not in names:
            msg = f"{path} has no column called {self.name}"
            raise ValueError(msg)
        labels = names or [str(i + 1) for i in range(data.shape[1])]
        kept = []
        for i, label in enumerate(labels):
            where = f"{path}: column {label}"
            if names and (label == self.name or label.lower() == "time"):
                self._check(where, data[:, i])
            elif not self._is_ramp(where, data[:, i]):
                kept.append(i)
        if not kept:
            msg = f"{path} has no column of energies"
            raise ValueError(msg)
        if names:
            return [names[i] for i in kept], data[:, kept]
        return [f"site{i + 1}" for i in range(len(kept))], data[:, kept]

    def _check(self, where: str, column: FloatArray) -> None:
        """Reject times that are uneven or disagree with the timestep."""
        if column.size == 1:
            return
        step, uneven = frame_spacing(column * self.factor)
        if uneven is not None:
            msg = (
                f"{where} holds uneven or repeated times, first after frame "
                f"{uneven + 1}. Analyse each continuous part as its own trajectory"
            )
            raise ValueError(msg)
        if abs(step - self.timestep) > EVEN * self.timestep:
            msg = (
                f"{where} has frames every {step:g} fs, but timestep is "
                f"{self.timestep:g} fs; check timestep and time_unit"
            )
            raise ValueError(msg)

    def _is_ramp(self, where: str, column: FloatArray) -> bool:
        """Return whether a column that is not known to hold times does so anyway."""
        if column.size < _MIN_RAMP:
            return False
        step, uneven = frame_spacing(column)
        if uneven is not None:
            return False
        if abs(step * self.factor - self.timestep) <= EVEN * self.timestep:
            return True
        msg = (
            f"{where} rises by {step:g} in every frame, so it holds times or frame "
            "numbers and not energies. Remove it, or check timestep and time_unit"
        )
        raise ValueError(msg)


def _read_table(path: Path) -> tuple[list[str], FloatArray]:
    """Return the column names, if any, and a (frames, columns) array from one file."""
    if path.suffix.lower() != ".npy":
        return _read_text(path)
    data = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    if data.ndim == 1:
        data = data[:, np.newaxis]
    if data.ndim != 2:  # noqa: PLR2004
        msg = f"{path} must hold a one- or two-dimensional array"
        raise ValueError(msg)
    return [], data


def _read_text(path: Path) -> tuple[list[str], FloatArray]:
    """Inspect the first row for names, then stream the numeric rows to NumPy."""
    names: list[str] = []
    with path.open(encoding="utf-8") as file:
        lines = (line.partition("#")[0].replace(",", " ").strip() for line in file)
        rows = (line for line in lines if line)
        first = next(rows, "")
        fields = first.split()
        if not _is_numeric(fields):
            names = fields
            first = next(rows, "")
        if not first:
            msg = f"{path} has no rows of energies"
            raise ValueError(msg)
        try:
            data = np.loadtxt(chain([first], rows), ndmin=2)
        except ValueError as error:
            msg = (
                f"{path}: {error}. Use the same number of columns in every row "
                "and write nan for a missing energy"
            )
            raise ValueError(msg) from error
    if names and (len(names) != data.shape[1] or len(set(names)) != len(names)):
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
