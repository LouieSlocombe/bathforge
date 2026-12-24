"""Calculations that may fail, for every frame and site of a trajectory.

Some engines, such as DFTB+, end the whole process when an input is wrong or their
charges do not converge. A `Worker` keeps the engine in a process of its own, so that
only this one ends. The caller gets an `EngineError` with the last words of the engine,
and the next calculation starts a new process::

    def create() -> Callable[[FloatArray], float]:
        return Engine("input.txt").energy


    with Worker(create, "engine") as energy:
        print(energy(positions))

`bathforge.dftb.isolated_dftb` returns such a worker for DFTB+.

Independent calculations, such as excitation energies, can go on after a failure.
`compute_frames` marks the frame as missing and saves the results in parts, so an
interrupted run continues where it stopped. The next step of a molecular dynamics run
needs the last one, so there a failure must stop the run. That happens by itself when a
force raises an `EngineError`, and the run continues from its last checkpoint.
"""

import io
import json
import multiprocessing
import os
import signal
import sys
import traceback
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from ._files import json_text
from .frames import FrameData, read_frames, write_frames
from .provenance import ResultWarning, provenance
from .results import SAFE_NAME

if TYPE_CHECKING:
    from multiprocessing.context import SpawnProcess

    from .series import FloatArray

_LOG = "engine.log"
_LAST_LINES = 5
_LAST_BYTES = 4000
_SECONDS_TO_END = 5.0


class EngineError(ValueError):
    """One calculation failed, but the next one may work."""


class FailedFramesWarning(ResultWarning):
    """Some calculations failed, so their frames have no result."""


class Worker[**P, R]:
    """A function that runs in a process of its own.

    The process works in its own directory, because some engines write files into the
    current one. There, ``engine.log`` gets everything that the engine prints. A script
    that uses a worker must start with ``if __name__ == "__main__":``, because the new
    process imports it.
    """

    def __init__(
        self, create: Callable[[], Callable[P, R]], directory: str | Path
    ) -> None:
        """Set up the worker. The process starts with the first call.

        Args:
            create: Called without arguments in the new process, to return the function
                that does the calculations. It must be possible to pickle it, so it
                cannot be a ``lambda``. Relative paths start at ``directory``.
            directory: Directory for the process. It is created if needed.
        """
        self._create = create
        self.log = Path(directory).absolute() / _LOG
        self._running: tuple[SpawnProcess, Connection] | None = None

    def __enter__(self) -> Self:
        """Return the worker."""
        return self

    def __exit__(self, *_: object) -> None:
        """Stop the process on leaving the block."""
        self.close()

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Run one calculation and return its result.

        Raises:
            EngineError: If the process ended during the calculation.
            ValueError: If the process ended before the engine was ready.
        """
        if self._running is None:
            self._start()
        return self._exchange((args, kwargs))

    def close(self) -> None:
        """End the process if it is running. A later call starts a new one."""
        if self._running is not None:
            process, connection = self._running
            self._running = None
            # The process now ends by itself, so the engine can complete its files.
            connection.close()
            process.join(_SECONDS_TO_END)
            process.terminate()
            process.join()

    def _start(self) -> None:
        """Start the process and wait until the engine is ready."""
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.log.touch()
        # A copy made by fork would share the threads and files of this process.
        context = multiprocessing.get_context("spawn")
        connection, other = context.Pipe()
        process = context.Process(
            target=_serve, args=(self._create, other, self.log), daemon=True
        )
        process.start()
        # The end of the process only shows once nobody else holds its connection.
        other.close()
        self._running = process, connection
        try:
            self._exchange(None)
        except EngineError as error:
            msg = f"the engine cannot start: {error}"
            raise ValueError(msg) from None
        except Exception:
            # This process has no engine, so the next call must not use it.
            self.close()
            raise

    def _exchange(self, request: object) -> Any:
        """Send a request to the process and return its answer."""
        assert self._running is not None  # noqa: S101
        process, connection = self._running
        try:
            connection.send(request)
            result, error = connection.recv()
        except EOFError, ConnectionError:
            process.join()
            self._running = None
            connection.close()
            raise EngineError(self._explain(process.exitcode)) from None
        except BaseException:
            # The answer is still to come, and must not be taken for the next one.
            process.terminate()
            self.close()
            raise
        if error is not None:
            raise error
        return result

    def _explain(self, code: int | None) -> str:
        """Describe how the process ended, with the last lines of its log."""
        how = f"ended with exit code {code}"
        if code is not None and code < 0:
            how = f"was stopped by {signal.Signals(-code).name}"
        text = self.log.read_bytes()[-_LAST_BYTES:].decode(errors="replace")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        last = " | ".join(lines[-_LAST_LINES:]) or "nothing"
        return f"the engine {how}. The end of {self.log} says: {last}"


def _serve(
    create: Callable[[], Callable[..., object]], connection: Connection, log: Path
) -> None:
    """Answer requests until the other side closes the connection."""
    os.chdir(log.parent)
    # Native code writes to the descriptors of standard output and standard error.
    with log.open("ab", buffering=0) as file:
        for descriptor in (1, 2):
            os.dup2(file.fileno(), descriptor)
    # An engine that ends the process would lose text that Python still holds back.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
    calculate: Callable[..., object] | None = None
    while True:
        try:
            request = connection.recv()
        except EOFError:
            return
        result, failure = None, None
        try:
            if calculate is None:
                calculate = create()
            else:
                args, kwargs = request
                result = calculate(*args, **kwargs)
        except Exception as error:  # noqa: BLE001
            # The caller sees the exception, but would not see where it came from.
            error.add_note(traceback.format_exc())
            failure = error
        connection.send((result, failure))


@dataclass(frozen=True, eq=False)
class FrameJob:
    """The same calculation for every frame and site of one trajectory.

    Attributes:
        trajectory: Name of the trajectory, which must also work as a file name.
        sites: Name of each site.
        times: Time of each frame in fs, evenly spaced.
        directory: Directory for the results.
        settings: What the results depend on, such as the method. It must be possible
            to store as JSON.
        inputs: Files that the results depend on, such as the trajectory.
        states: Number of excited states of each site.
        frames_per_file: Frames in each file. An interruption loses at most the
            results of this many frames.
    """

    trajectory: str
    sites: tuple[str, ...]
    times: FloatArray
    directory: Path
    settings: Mapping[str, Any] = field(default_factory=dict)
    inputs: tuple[Path, ...] = ()
    states: int = 1
    frames_per_file: int = 100

    def __post_init__(self) -> None:
        """Reject jobs that cannot be saved."""
        if not SAFE_NAME.fullmatch(self.trajectory):
            msg = f"{self.trajectory!r} does not work as a file name"
            raise ValueError(msg)
        if min(self.states, self.frames_per_file) < 1:
            msg = "states and frames_per_file must be at least 1"
            raise ValueError(msg)
        # Find unusable sites and times now, not once the first part is computed.
        shape = (self.times.size, len(self.sites), 1)
        FrameData(self.trajectory, self.sites, self.times, np.zeros(shape))

    def files(self) -> dict[Path, range]:
        """Return the file for each part of the trajectory, and its frames."""
        total, size = self.times.size, self.frames_per_file
        return {
            self.directory / f"{self.trajectory}-{first:07d}.h5": range(
                first, min(first + size, total)
            )
            for first in range(0, total, size)
        }


def compute_frames(
    job: FrameJob,
    calculate: Callable[[int, int], tuple[FloatArray, FloatArray]],
    *,
    retry: bool = False,
    patience: int = 20,
) -> list[Path]:
    """Compute energies and transition dipoles, and save them in parts.

    Every part is written once it is complete, and a part that exists is not computed
    again. After an interruption, call this again with the same job.

    A calculation that raises an `EngineError` leaves NaN at its frame and site, so the
    other frames keep their times. The file records what failed and why. Any other
    exception stops the job.

    Args:
        job: What to compute.
        calculate: Called with the index of a site and of a frame, to return the
            energies in cm^-1, one for each state, and the transition dipoles in debye,
            one row for each state. It usually passes the work to a `Worker`.
        retry: Repeat the calculations that failed in an earlier run.
        patience: Stop after this many failures in a row, because the cause is then
            unlikely to be a few distorted geometries.

    Returns:
        The files in order of time, for `bathforge.frames.read_frames`.

    Raises:
        EngineError: If ``patience`` runs out. The unfinished part is not saved.
        ValueError: If an earlier part has other settings or inputs.

    Warns:
        FailedFramesWarning: If any calculation failed, now or in an earlier run.
    """
    job.directory.mkdir(parents=True, exist_ok=True)
    origin = provenance(job.inputs)
    record = {"settings": json.loads(json_text(dict(job.settings))), **origin}
    in_a_row = 0
    for path, frames in job.files().items():
        shape = (len(frames), len(job.sites), job.states)
        energies, dipoles = np.full(shape, np.nan), np.full((*shape, 3), np.nan)
        if path.exists():
            saved = _read_part(job, path, frames, record)
            if not (retry and saved.provenance[0].get("failed")):
                continue
            energies, dipoles = (
                saved.quantities["energies"],
                saved.quantities["dipoles"],
            )
        failed = []
        for row, site in np.ndindex(shape[:2]):
            if np.isfinite(energies[row, site, 0]):
                in_a_row = 0
                continue
            try:
                values = calculate(site, frames[row])
                energies[row, site], dipoles[row, site] = _checked(values, job.states)
                in_a_row = 0
            except EngineError as error:
                failed.append(
                    {
                        "trajectory": job.trajectory,
                        "site": job.sites[site],
                        "frame": frames[row],
                        "time_fs": float(job.times[frames[row]]),
                        "reason": str(error),
                    }
                )
                in_a_row += 1
                if in_a_row >= patience:
                    msg = (
                        f"{in_a_row} calculations failed in a row. {_name(failed[-1])}"
                    )
                    raise EngineError(msg) from error
        part = FrameData(
            job.trajectory,
            job.sites,
            job.times[frames.start : frames.stop],
            energies,
            dipoles,
            provenance=({**record, "failed": failed},),
        )
        write_frames(part, path)
    files = list(job.files())
    if failures := failed_calculations(files):
        total = job.times.size * len(job.sites)
        msg = f"{len(failures)} of {total} calculations failed. {_name(failures[0])}"
        warnings.warn(msg, FailedFramesWarning, stacklevel=2)
    return files


def _name(failure: Mapping[str, Any]) -> str:
    """Describe one failed calculation."""
    return (
        f"{failure['site']} in frame {failure['frame']} of trajectory "
        f"{failure['trajectory']}, at {failure['time_fs']:g} fs: {failure['reason']}"
    )


def failed_calculations(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """List the calculations that failed, from files written by `compute_frames`.

    Returns:
        The trajectory, site, frame, time in fs and reason of each failure.
    """
    return [
        failure
        for data in read_frames(paths)
        for record in data.provenance
        for failure in record.get("failed", [])
    ]


def _checked(
    values: tuple[FloatArray, FloatArray], states: int
) -> tuple[FloatArray, FloatArray]:
    """Return the energies and dipoles of one calculation if they can be used."""
    energies, dipoles = (np.asarray(v, dtype=np.float64) for v in values)
    if energies.shape != (states,) or dipoles.shape != (states, 3):
        msg = (
            f"{states} states need as many energies and rows of dipoles, got shapes "
            f"{energies.shape} and {dipoles.shape}"
        )
        raise TypeError(msg)
    if not (np.isfinite(energies).all() and np.isfinite(dipoles).all()):
        msg = "the energies or dipoles are not finite"
        raise EngineError(msg)
    return energies, dipoles


def _read_part(
    job: FrameJob, path: Path, frames: range, record: Mapping[str, Any]
) -> FrameData:
    """Read a finished part, and check that it belongs to this job."""
    [data] = read_frames([path])
    saved = data.provenance[0] if data.provenance else {}
    same = (
        (data.trajectory, data.sites) == (job.trajectory, job.sites)
        and set(data.quantities) == {"energies", "dipoles"}
        and data.states == job.states
        and np.array_equal(data.times, job.times[frames.start : frames.stop])
        and saved.get("settings") == record["settings"]
        # The inputs may have moved, but must have the same content.
        and list(saved.get("inputs", {}).values()) == list(record["inputs"].values())
    )
    if not same:
        msg = (
            f"{path} belongs to a job with other settings or inputs; choose another "
            "directory"
        )
        raise ValueError(msg)
    return data
