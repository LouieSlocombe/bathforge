"""Tests for calculations that may end their process, and for jobs made of them."""

import importlib
import json
import os
import signal
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bathforge.config import AnalysisConfig
from bathforge.frames import FrameData, read_frames, write_frames
from bathforge.series import FloatArray
from bathforge.stages import run_analysis
from bathforge.workers import (
    EngineError,
    FailedFramesWarning,
    FrameJob,
    Worker,
    compute_frames,
    failed_calculations,
)

ENGINE = '''
"""A stand-in for a native engine, which a new process can import."""

import atexit
import os
import signal
import time
from pathlib import Path


def start():
    print("engine started in", os.getcwd())
    atexit.register(Path("summary.txt").write_text, "finished")
    return calculate


def start_with_input():
    Path("input.txt").read_text()
    return start()


def calculate(number, action="add"):
    print("working on", number)
    if action == "exit":
        # Native code does not go through sys.stdout.
        os.write(1, b"ERROR!\\\\n-> charges did not converge\\\\n")
        os._exit(3)
    if action == "crash":
        os.kill(os.getpid(), signal.SIGSEGV)
    if action == "raise":
        raise KeyError("no such element")
    if action == "wait":
        time.sleep(100)
    return number + 1, os.getpid()


def fail():
    os.write(2, b"-> unknown keyword\\\\n")
    os._exit(1)
'''
FRAMES, SITES = 25, ("A", "B")
Outcome = tuple[FloatArray, FloatArray]


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Return a module that the process of a worker can import."""
    (tmp_path / "fake_engine.py").write_text(ENGINE)
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "fake_engine", raising=False)
    return importlib.import_module("fake_engine")


@pytest.fixture
def worker(engine: Any, tmp_path: Path) -> Iterator[Worker[..., tuple[int, int]]]:
    with Worker(engine.start, tmp_path / "work") as started:
        yield started


def test_a_worker_outlives_the_end_of_its_process(
    worker: Worker[..., tuple[int, int]], tmp_path: Path
) -> None:
    first, process = worker(1)
    assert first == 2
    assert process != os.getpid()
    assert worker(2) == (3, process)
    with pytest.raises(EngineError, match=r"exit code 3.*did not converge") as error:
        worker(3, action="exit")
    assert str(tmp_path / "work" / "engine.log") in str(error.value)
    again, other = worker(4)
    assert again == 5
    assert other != process
    with pytest.raises(EngineError, match=f"stopped by {signal.SIGSEGV.name}"):
        worker(5, action="crash")
    # Every process adds to the log, also what Python had not written out yet.
    text = worker.log.read_text()
    assert text.count(f"engine started in {tmp_path / 'work'}") == 2
    assert "working on 5" in text


def test_exceptions_reach_the_caller_with_their_origin(
    worker: Worker[..., tuple[int, int]],
) -> None:
    _, process = worker(1)
    with pytest.raises(KeyError, match="no such element") as error:
        worker(2, action="raise")
    [note] = error.value.__notes__
    assert "fake_engine.py" in note
    assert worker(3) == (4, process)


def test_an_idle_engine_can_complete_its_files(
    worker: Worker[..., tuple[int, int]], tmp_path: Path
) -> None:
    worker(1)
    worker.close()
    assert (tmp_path / "work" / "summary.txt").read_text() == "finished"
    assert worker(2)[0] == 3


def test_an_interrupted_calculation_is_not_mistaken_for_the_next(
    worker: Worker[..., tuple[int, int]],
) -> None:
    _, process = worker(1)
    previous = signal.signal(signal.SIGALRM, signal.default_int_handler)
    signal.setitimer(signal.ITIMER_REAL, 0.2)
    try:
        with pytest.raises(KeyboardInterrupt):
            worker(2, action="wait")
    finally:
        signal.signal(signal.SIGALRM, previous)
    answer, other = worker(3)
    assert answer == 4
    assert other != process


def test_an_engine_that_cannot_start_is_not_a_failed_frame(
    engine: Any, tmp_path: Path
) -> None:
    broken: Worker[[], None] = Worker(engine.fail, tmp_path / "work")
    with pytest.raises(ValueError, match=r"cannot start.*unknown keyword") as error:
        broken()
    assert not isinstance(error.value, EngineError)


def test_an_engine_can_start_once_its_input_is_there(
    engine: Any, tmp_path: Path
) -> None:
    with Worker(engine.start_with_input, tmp_path / "work") as worker:
        with pytest.raises(FileNotFoundError, match=r"input\.txt"):
            worker(1)
        (tmp_path / "work" / "input.txt").touch()
        assert worker(2)[0] == 3


def make_job(directory: Path, **changes: Any) -> FrameJob:
    """Return a job of 25 frames in files of 10, 10 and 5."""
    options: dict[str, Any] = {"settings": {"basis": "test"}, "frames_per_file": 10}
    times = 1000.0 + 5.0 * np.arange(FRAMES)
    return FrameJob("run1", SITES, times, directory, **options | changes)


def exact(site: int, frame: int) -> Outcome:
    """Return a result that identifies the site and the frame."""
    number = 12000.0 + 100.0 * site + frame
    return np.array([number]), np.array([[number, 0.0, -number]])


class Recorder:
    """Results that are exact, except for calculations chosen to fail."""

    def __init__(
        self,
        failures: Mapping[tuple[int, int], BaseException] | None = None,
        first: Callable[[int, int], object] = exact,
    ) -> None:
        self.failures = failures or {}
        self.first = first
        self.calls: list[tuple[int, int]] = []

    def __call__(self, site: int, frame: int) -> Outcome:
        self.calls.append((site, frame))
        if (site, frame) in self.failures:
            raise self.failures[site, frame]
        self.first(site, frame)
        return exact(site, frame)


def read(files: list[Path]) -> FrameData:
    [data] = read_frames(files)
    return data


def test_a_job_goes_on_when_the_engine_ends_its_process(
    worker: Worker[..., tuple[int, int]], tmp_path: Path
) -> None:
    lost = [(0, 3), (1, 3), (1, 17)]

    def run(site: int, frame: int) -> None:
        worker(frame, action="exit" if (site, frame) in lost else "add")

    job = make_job(tmp_path / "gaps")
    with pytest.warns(FailedFramesWarning, match=r"3 of 50 .* A in frame 3 .* 1015 fs"):
        files = compute_frames(job, Recorder(first=run))
    assert [path.name for path in files] == [
        "run1-0000000.h5",
        "run1-0000010.h5",
        "run1-0000020.h5",
    ]
    data = read(files)
    # Missing results leave the times and every other result where they belong.
    assert (data.times == job.times).all()
    assert data.energies is not None
    assert data.dipoles is not None
    for site, frame in np.ndindex(len(SITES), FRAMES):
        energy, dipole = exact(site, frame)
        if (site, frame) in lost:
            energy, dipole = energy * np.nan, dipole * np.nan
        np.testing.assert_array_equal(data.energies[frame, site], energy)
        np.testing.assert_array_equal(data.dipoles[frame, site], dipole)

    failures = failed_calculations(files)
    assert [(f["site"], f["frame"], f["time_fs"]) for f in failures] == [
        ("A", 3, 1015.0),
        ("B", 3, 1015.0),
        ("B", 17, 1085.0),
    ]
    assert all(f["trajectory"] == "run1" for f in failures)
    assert str(worker.log) in failures[0]["reason"]

    # A new run has nothing left to do, unless it is asked to try again.
    idle = Recorder()
    with pytest.warns(FailedFramesWarning, match="3 of 50"):
        assert compute_frames(job, idle) == files
    assert idle.calls == []
    second = Recorder({(1, 17): EngineError("still no convergence")})
    with pytest.warns(FailedFramesWarning, match=r"1 of 50 .* still no convergence"):
        compute_frames(job, second, retry=True)
    assert second.calls == lost
    third = Recorder()
    compute_frames(job, third, retry=True)
    assert third.calls == [(1, 17)]
    assert np.isfinite(read(files).quantities["energies"]).all()
    assert failed_calculations(files) == []


@pytest.mark.parametrize("stop", [KeyboardInterrupt(), OSError("disk full")])
def test_an_interrupted_job_neither_skips_nor_repeats_a_finished_part(
    tmp_path: Path, stop: BaseException
) -> None:
    whole = read(compute_frames(make_job(tmp_path / "whole"), Recorder()))
    job = make_job(tmp_path / "gaps")
    first, second = Recorder({(0, 14): stop}), Recorder()
    with pytest.raises(type(stop)):
        compute_frames(job, first)
    [part] = job.directory.iterdir()
    before = part.read_bytes()
    assert (read([part]).times == job.times[:10]).all()

    data = read(compute_frames(job, second))
    assert part.read_bytes() == before
    assert first.calls[:20] + second.calls == [
        (site, frame) for frame in range(FRAMES) for site in range(2)
    ]
    assert (data.times == whole.times).all()
    for name, values in whole.quantities.items():
        np.testing.assert_array_equal(data.quantities[name], values)


def test_a_job_stops_when_nothing_works_any_more(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    broken = {
        (site, frame): EngineError("no licence")
        for site in range(2)
        for frame in range(12, FRAMES)
    }
    with pytest.raises(EngineError, match=r"6 calc.* in a row.* frame 14 .*no licence"):
        compute_frames(job, Recorder(broken), patience=6)
    assert [path.name for path in tmp_path.iterdir()] == ["run1-0000000.h5"]
    # Values that are not finite count as a failure too.
    with pytest.raises(EngineError, match="not finite"):
        compute_frames(
            job, lambda *_: (np.array([np.nan]), np.zeros((1, 3))), patience=1
        )


def test_frames_that_keep_failing_do_not_stop_a_retry(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    broken = {(0, frame): EngineError("no convergence") for frame in range(FRAMES)}
    for retry in (False, True):
        recorder = Recorder(broken)
        with pytest.warns(FailedFramesWarning, match="25 of 50"):
            compute_frames(job, recorder, retry=retry, patience=2)
        assert len(recorder.calls) == (FRAMES if retry else 2 * FRAMES)


def test_parts_of_another_job_are_not_mixed_in(tmp_path: Path) -> None:
    trajectory, moved = tmp_path / "a.dcd", tmp_path / "b.dcd"
    trajectory.write_text("frames")
    moved.write_text("frames")
    directory = tmp_path / "gaps"
    compute_frames(make_job(directory, inputs=(trajectory,)), Recorder())
    idle = Recorder()
    compute_frames(make_job(directory, inputs=(moved,)), idle)
    assert idle.calls == []
    moved.write_text("other frames")
    for changes in (
        {"inputs": (moved,)},
        {"inputs": (trajectory,), "settings": {"basis": "other"}},
        {"inputs": (trajectory,), "frames_per_file": 5},
        {"inputs": (trajectory,), "states": 2},
    ):
        with pytest.raises(ValueError, match="other settings or inputs"):
            compute_frames(make_job(directory, **changes), Recorder())
    path = directory / "run1-0000000.h5"
    write_frames(FrameData("run1", SITES, np.arange(10.0), np.zeros((10, 2, 1))), path)
    with pytest.raises(ValueError, match="other settings or inputs"):
        compute_frames(make_job(directory), Recorder())


def test_unusable_jobs_and_results_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not work as a file name"):
        FrameJob("a/b", SITES, np.arange(3.0), tmp_path)
    with pytest.raises(ValueError, match="at least 1"):
        make_job(tmp_path, frames_per_file=0)
    with pytest.raises(ValueError, match="uneven or repeated times"):
        FrameJob("run1", SITES, np.array([0.0, 5.0, 5.0]), tmp_path)
    with pytest.raises(TypeError, match="2 states need"):
        compute_frames(make_job(tmp_path, states=2), Recorder())


def test_the_analysis_reads_a_job_with_failures(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    gaps = 12000.0 + rng.normal(0.0, 100.0, 400)
    job = FrameJob("run1", ("A",), 5.0 * np.arange(400), tmp_path / "gaps")

    def compute(_: int, frame: int) -> Outcome:
        if frame in {40, 301}:
            msg = "no convergence"
            raise EngineError(msg)
        return gaps[frame : frame + 1], np.ones((1, 3))

    with pytest.warns(FailedFramesWarning, match="2 of 400"):
        files = compute_frames(job, compute)
    config = AnalysisConfig(tuple(files), 300.0, tmp_path / "results", max_lag=200.0)
    bath = run_analysis(config)["A"]
    assert (bath.metadata["missing_frames"], bath.metadata["frames"]) == (2, 400)
    kept = np.delete(gaps, [40, 301])
    assert bath.metadata["mean_gap"] == pytest.approx(kept.mean())
    assert json.loads((tmp_path / "results" / "A.json").read_text())
