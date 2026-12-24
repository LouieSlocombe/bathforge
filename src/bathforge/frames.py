"""HDF5 files with one row of results for each frame of a trajectory.

These files carry energies, transition dipoles and couplings from one stage of
bathforge to the next. A file holds one trajectory or a continuous part of it, so jobs
that run at the same time can each write their own part. A file only gets its final
name once it is complete, which means that every file that exists is finished.

Other programs can write the same layout:

========== ======================== ================================================
Name       Shape                    Content
========== ======================== ================================================
time       frames                   Time of each frame. Parts of a trajectory share
                                    one clock.
sites      sites                    Name of each site, as text.
energy     frames, sites, states    Excitation energies.
dipole     frames, sites, states, 3 Transition dipoles. The unit must be ``D``.
coupling   frames, sites, sites     Coupling between each pair of sites. The diagonal
                                    is ignored.
provenance one text                 JSON record of how the data were made. Optional.
========== ======================== ================================================

A file needs ``time``, ``sites`` and at least one of ``energy``, ``dipole`` and
``coupling``. These and ``time`` have an attribute ``unit``, with a name listed in
`bathforge.units`. The file itself has the attributes ``format`` (always
``bathforge-frames``), ``version`` (1) and ``trajectory``, the name that all parts of
one trajectory share.

A frame whose calculation failed holds NaN. It must not be left out.

The sign of a transition dipole has no meaning and may change between frames. A coupling
must follow the signs of both dipoles in its frame. The axes of the dipoles must turn
with the complex, because averages over the frames would otherwise be too small.
"""

import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

from ._files import atomic_output
from .units import energy_factor, time_factor

if TYPE_CHECKING:
    from .series import FloatArray

EVEN = 0.01
"""Relative variation allowed between time steps that count as equal."""

_FORMAT = "bathforge-frames"
_VERSION = 1
_SUFFIXES = (".h5", ".hdf5")


@dataclass(frozen=True, eq=False)
class FrameData:
    """Results for each frame of one trajectory, or of a continuous part of it.

    Attributes:
        trajectory: Name of the trajectory.
        sites: Name of each site.
        times: Time of each frame in fs, evenly spaced.
        energies: Excitation energies in cm^-1, by frame, site and state.
        dipoles: Transition dipoles in debye, by frame, site, state and direction.
        couplings: Couplings in cm^-1, by frame and the two sites.
        provenance: Records of how the data were made, one for each part.
    """

    trajectory: str
    sites: tuple[str, ...]
    times: FloatArray
    energies: FloatArray | None = None
    dipoles: FloatArray | None = None
    couplings: FloatArray | None = None
    provenance: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        """Reject data that do not fit together."""
        if not self.sites or len(set(self.sites)) != len(self.sites):
            msg = f"trajectory {self.trajectory} needs unique site names"
            raise ValueError(msg)
        if (
            self.times.ndim != 1
            or not self.times.size
            or not np.isfinite(self.times).all()
        ):
            msg = (
                f"trajectory {self.trajectory} needs a list of times with finite values"
            )
            raise ValueError(msg)
        frames, sites, states = self.times.size, len(self.sites), self.states
        shapes = {
            "energies": (frames, sites, states),
            "dipoles": (frames, sites, states, 3),
            "couplings": (frames, sites, sites),
        }
        if not self.quantities:
            msg = f"trajectory {self.trajectory} has no {', '.join(shapes)}"
            raise ValueError(msg)
        for name, values in self.quantities.items():
            if values.shape != shapes[name]:
                msg = (
                    f"trajectory {self.trajectory} has {name} of shape {values.shape}, "
                    f"but its frames, sites and states need {shapes[name]}"
                )
                raise ValueError(msg)
        if frames > 1 and (after := frame_spacing(self.times)[1]) is not None:
            msg = (
                f"trajectory {self.trajectory} has uneven or repeated times, first "
                f"after {self.times[after]:.10g} fs. A part may be missing or be "
                "given twice"
            )
            raise ValueError(msg)

    @property
    def quantities(self) -> dict[str, FloatArray]:
        """The energies, dipoles and couplings that are present, by name."""
        values = {
            "energies": self.energies,
            "dipoles": self.dipoles,
            "couplings": self.couplings,
        }
        return {name: v for name, v in values.items() if v is not None}

    @property
    def states(self) -> int:
        """Number of excited states of each site, or 0 with couplings only."""
        for values in (self.energies, self.dipoles):
            if values is not None and values.ndim > 2:  # noqa: PLR2004
                return int(values.shape[2])
        return 0

    @property
    def timestep(self) -> float:
        """Time between frames in fs."""
        if self.times.size == 1:
            msg = f"trajectory {self.trajectory} has a single frame"
            raise ValueError(msg)
        return frame_spacing(self.times)[0]

    def without_start(self, time: float) -> FrameData:
        """Return the trajectory without its first ``time`` fs."""
        # Keeping every frame must also work for a single one, which has no spacing.
        first = frames_before(time, self.timestep) if time else 0
        if first >= self.times.size:
            msg = f"trajectory {self.trajectory} has no frames after {time:g} fs"
            raise ValueError(msg)
        kept: dict[str, Any] = {k: v[first:] for k, v in self.quantities.items()}
        return replace(self, times=self.times[first:], **kept)


def is_frame_file(path: str | Path) -> bool:
    """Return whether a file name ends like that of an HDF5 file."""
    return Path(path).suffix.lower() in _SUFFIXES


def frame_spacing(times: FloatArray) -> tuple[float, int | None]:
    """Return the time between frames, and the first frame with another time after it.

    The second value is ``None`` when the times are evenly spaced.
    """
    finite = np.isfinite(times)
    if not finite.all():
        return math.nan, max(0, int(finite.argmin()) - 1)
    steps = np.diff(times)
    step = float(np.median(steps))
    uneven = (steps <= 0.0) | (np.abs(steps - step) > EVEN * step)
    return step, int(uneven.argmax()) if uneven.any() else None


def frames_before(time: float, timestep: float) -> int:
    """Return the number of frames in the first ``time`` fs of a trajectory.

    A frame at ``time`` itself does not count, even if rounding puts it a bit earlier.
    """
    if not (math.isfinite(time) and time >= 0.0):
        msg = f"the time to discard must be zero or more, got {time}"
        raise ValueError(msg)
    return math.ceil(time / timestep - EVEN)


def write_frames(data: FrameData, path: str | Path) -> None:
    """Save the results for some or all frames of a trajectory.

    An existing file is replaced. The same data always give the same bytes.
    """
    path = Path(path)
    if not is_frame_file(path):
        msg = f"{path} must end in {' or '.join(_SUFFIXES)}"
        raise ValueError(msg)
    with atomic_output(path) as part, h5py.File(part, "w") as file:
        file.attrs["format"] = _FORMAT
        file.attrs["version"] = _VERSION
        file.attrs["trajectory"] = data.trajectory
        file["sites"] = list(data.sites)
        file["provenance"] = json.dumps(list(data.provenance))
        columns = {"time": (data.times, "fs"), "energy": (data.energies, "cm-1")}
        columns["dipole"] = (data.dipoles, "D")
        columns["coupling"] = (data.couplings, "cm-1")
        for name, (values, unit) in columns.items():
            if values is not None:
                file[name] = np.asarray(values, dtype=np.float64)
                file[name].attrs["unit"] = unit


def read_frames(paths: Iterable[str | Path]) -> list[FrameData]:
    """Read files and join the parts of each trajectory in the order of their times.

    A missing first or last part cannot be noticed here. It gives a shorter trajectory.

    Returns:
        One entry for each trajectory, in the order in which they first appear.

    Raises:
        ValueError: If a file has another layout, or if parts overlap or leave a gap.
    """
    parts: dict[str, list[FrameData]] = {}
    for path in paths:
        data = _read_file(Path(path))
        parts.setdefault(data.trajectory, []).append(data)
    return [_join(group) for group in parts.values()]


def _read_file(path: Path) -> FrameData:
    """Read one file and convert its units."""
    try:
        file = h5py.File(path, "r")
    except OSError as error:
        msg = f"cannot read {path}: {error}"
        raise OSError(msg) from error
    with file:
        if file.attrs.get("format") != _FORMAT or file.attrs.get("version") != _VERSION:
            msg = f"{path} does not have the layout described in bathforge.frames"
            raise ValueError(msg)
        absent = {"trajectory"} - set(file.attrs) | {"time", "sites"} - set(file)
        if absent:
            msg = f"{path} is missing: {', '.join(sorted(absent))}"
            raise ValueError(msg)

        def read(name: str, factor: Callable[[str], float]) -> FloatArray:
            unit = str(file[name].attrs.get("unit", "not given"))
            try:
                scale = factor(unit)
            except ValueError as error:
                msg = f"{path}: {name}: {error}"
                raise ValueError(msg) from None
            values = np.asarray(file[name][()], dtype=np.float64)
            values *= scale
            return values

        try:
            sites = tuple(file["sites"].asstr()[()])
            text = file["provenance"].asstr()[()] if "provenance" in file else "[]"
            records = tuple(json.loads(text))
        except (TypeError, ValueError) as error:
            msg = f"{path} needs text for sites and provenance: {error}"
            raise ValueError(msg) from error
        return FrameData(
            str(file.attrs["trajectory"]),
            sites,
            read("time", time_factor),
            read("energy", energy_factor) if "energy" in file else None,
            read("dipole", _dipole_factor) if "dipole" in file else None,
            read("coupling", energy_factor) if "coupling" in file else None,
            records,
        )


def _dipole_factor(unit: str) -> float:
    """Return the factor that converts a dipole in ``unit`` to debye."""
    if unit != "D":
        msg = f"unknown dipole unit {unit!r}; it must be 'D'"
        raise ValueError(msg)
    return 1.0


def _join(parts: Sequence[FrameData]) -> FrameData:
    """Join the parts of one trajectory."""
    first, *others = parts = sorted(parts, key=lambda part: part.times[0])
    kind = (first.sites, first.states, set(first.quantities))
    if any((o.sites, o.states, set(o.quantities)) != kind for o in others):
        msg = (
            f"the parts of trajectory {first.trajectory} have different sites, states "
            "or quantities"
        )
        raise ValueError(msg)
    if not others:
        return first
    return FrameData(
        first.trajectory,
        first.sites,
        np.concatenate([part.times for part in parts]),
        provenance=tuple(record for part in parts for record in part.provenance),
        **{
            name: np.concatenate([part.quantities[name] for part in parts])
            for name in first.quantities
        },
    )
