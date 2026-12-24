"""Tests for the HDF5 files that hold results for each frame."""

import dataclasses
import itertools
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from bathforge.__main__ import main
from bathforge.frames import FrameData, read_frames, write_frames
from bathforge.series import FloatArray, GapSeries, read_gaps

FRAMES = 1200


def make_data(name: str = "run1") -> FrameData:
    """Return slowly varying energies, dipoles and couplings of two sites."""
    rng = np.random.default_rng(3)
    noise = np.cumsum(rng.normal(size=(FRAMES, 2, 1)), axis=0)
    energies = 12000.0 + noise - 0.02 * np.cumsum(noise, axis=0)
    energies[7, 1] = np.nan
    couplings = rng.normal(100.0, 5.0, size=(FRAMES, 2, 2))
    return FrameData(
        name,
        ("BChl 1", "BChl 2"),
        5.0 * np.arange(1, FRAMES + 1),
        energies,
        rng.normal(size=(FRAMES, 2, 1, 3)),
        couplings + couplings.transpose(0, 2, 1),
        ({"stage": "test", "input": "λ"},),
    )


def part(data: FrameData, start: int, stop: int) -> FrameData:
    """Return some of the frames."""
    kept: dict[str, Any] = {
        name: values[start:stop] for name, values in data.quantities.items()
    }
    return dataclasses.replace(data, times=data.times[start:stop], **kept)


def write_parts(data: FrameData, directory: Path) -> list[Path]:
    """Save the frames in parts of different lengths, and return the files."""
    edges = [0, 1, 500, 1100, FRAMES]
    paths = []
    for start, stop in itertools.pairwise(edges):
        paths.append(directory / f"part{start}.h5")
        write_frames(part(data, start, stop), paths[-1])
    return paths


def assert_same(first: FrameData, second: FrameData) -> None:
    assert (first.trajectory, first.sites) == (second.trajectory, second.sites)
    np.testing.assert_array_equal(first.times, second.times)
    assert first.quantities.keys() == second.quantities.keys()
    for name, values in first.quantities.items():
        np.testing.assert_array_equal(values, second.quantities[name])


def test_a_file_returns_what_was_written(tmp_path: Path) -> None:
    data = make_data()
    write_frames(data, tmp_path / "a.h5")
    write_frames(data, tmp_path / "b.hdf5")
    [stored] = read_frames([tmp_path / "a.h5"])
    assert_same(stored, data)
    assert stored.provenance == data.provenance
    assert (stored.timestep, stored.states) == (5.0, 1)
    # Checksums identify the inputs of a run, so they must not depend on the time.
    assert (tmp_path / "a.h5").read_bytes() == (tmp_path / "b.hdf5").read_bytes()
    assert not list(tmp_path.glob("*.part"))


def test_parts_read_back_like_a_whole_file(tmp_path: Path) -> None:
    data, other = make_data(), make_data("run2")
    parts = write_parts(data, tmp_path)
    write_frames(other, tmp_path / "other.h5")
    joined, second = read_frames(
        [parts[2], tmp_path / "other.h5", *parts[:2], parts[3]]
    )
    assert_same(joined, data)
    assert_same(second, other)
    assert joined.provenance == data.provenance * 4


def test_the_analysis_needs_no_unit_or_timestep(tmp_path: Path) -> None:
    data = dataclasses.replace(make_data(), sites=("A", "B"))
    assert data.energies is not None
    write_parts(data, tmp_path)
    write_frames(data, tmp_path / "whole.h5")
    np.savetxt(
        tmp_path / "table.csv", data.energies[:, :, 0], header="A B", comments=""
    )
    slow = dataclasses.replace(data, times=1e3 * data.times)
    write_frames(slow, tmp_path / "slow.h5")
    inputs = {
        "whole": 'files = ["whole.h5"]\nsnapshots = ["slow.h5"]',
        "parts": 'files = ["part1.h5", "part0.h5", "part500.h5", "part1100.h5"]\n'
        'snapshots = ["slow.h5"]\nsnapshot_spacing = 5e3',
        "text": 'files = ["table.csv"]\nunit = "cm-1"\ntimestep = 5.0\n'
        'snapshots = ["table.csv"]\nsnapshot_spacing = 5e3',
    }
    results = {}
    for name, files in inputs.items():
        config = tmp_path / f"{name}.toml"
        config.write_text(
            f'[analysis]\n{files}\ntemperature = 300.0\noutput = "{name}"\n'
            "max_lag = 300.0\nmax_missing = 0.1\n"
        )
        assert main(["analyse", str(config)]) == 0
        details = json.loads((tmp_path / name / "B.json").read_text())["metadata"]
        assert details["disorder"] is not None
        del details["inputs"]
        results[name] = (tmp_path / name / "B.csv").read_bytes(), details
        # The record of the run must work as a configuration file too.
        record = str(tmp_path / name / "config.toml")
        assert main(["analyse", "--overwrite", record]) == 0
    assert results["whole"] == results["parts"] == results["text"]


@pytest.mark.parametrize("step", [0.1, 0.3, 0.7, 2.0])
def test_the_same_frames_are_left_out_of_energies_and_couplings(step: float) -> None:
    gaps = np.arange(100.0)
    series = GapSeries((gaps,), step)
    # Long runs have times with large rounding errors.
    data = FrameData("run", ("A",), 1e9 + step * gaps, gaps.reshape(100, 1, 1))
    for count in range(98):
        for time in (count * step, float(f"{count * step:.6g}")):
            assert series.without_start(time).shortest == 100 - count
            assert data.without_start(time).times.size == 100 - count
    assert data.without_start(1.5 * step).times.size == 98
    for time in (-step, 100 * step):
        with pytest.raises(ValueError, match=r"to discard|no frames after"):
            data.without_start(time)


def test_a_renamed_copy_of_a_trajectory_is_rejected(tmp_path: Path) -> None:
    data = make_data()
    copy = dataclasses.replace(data, trajectory="copy")
    paths = [tmp_path / "run.h5", tmp_path / "copy.h5"]
    for values, path in zip((data, copy), paths, strict=True):
        write_frames(values, path)
    with pytest.raises(ValueError, match="trajectory copy hold the same energies"):
        read_gaps(paths)


def test_an_interrupted_write_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "run.h5"

    def stop(*_: object) -> None:
        # The new file is open at this point.
        assert list(tmp_path.iterdir())
        raise KeyboardInterrupt

    monkeypatch.setattr(json, "dumps", stop)
    with pytest.raises(KeyboardInterrupt):
        write_frames(make_data(), path)
    assert not list(tmp_path.iterdir())
    path.write_bytes(b"previous data")
    with pytest.raises(KeyboardInterrupt):
        write_frames(make_data(), path)
    assert path.read_bytes() == b"previous data"
    assert list(tmp_path.iterdir()) == [path]
    monkeypatch.undo()
    write_frames(make_data(), path)
    assert_same(read_frames([path])[0], make_data())


def test_missing_and_repeated_parts_are_rejected(tmp_path: Path) -> None:
    data = make_data()
    paths = write_parts(data, tmp_path)
    with pytest.raises(ValueError, match=r"after 5 fs\. A part may be missing"):
        read_frames([paths[0], paths[2], paths[3]])
    with pytest.raises(ValueError, match="uneven or repeated times"):
        read_frames([*paths, paths[1]])
    # Only a gap can be noticed. Without the last part, the trajectory is shorter.
    assert_same(read_frames(paths[:3])[0], part(data, 0, 1100))
    changed = dataclasses.replace(part(data, 1, 500), couplings=None)
    write_frames(changed, paths[1])
    with pytest.raises(ValueError, match="different sites, states or quantities"):
        read_frames(paths)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"sites": ("A", "A")}, "unique site names"),
        ({"times": np.empty(0)}, "list of times"),
        ({"times": np.full(FRAMES, np.nan)}, "finite"),
        ({"times": np.full(FRAMES, 5.0)}, "uneven or repeated times"),
        (
            {"energies": None, "dipoles": None, "couplings": None},
            "has no energies, dipoles, couplings",
        ),
        ({"energies": np.ones((FRAMES, 2))}, "energies of shape"),
        ({"energies": np.ones((FRAMES, 2, 2))}, "dipoles of shape"),
        ({"couplings": np.ones((FRAMES, 1))}, "couplings of shape"),
    ],
)
def test_data_that_do_not_fit_together_are_rejected(
    changes: Mapping[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(make_data(), **changes)


def write_foreign(path: Path, energies: FloatArray, units: Mapping[str, str]) -> None:
    """Write a file by hand, as another program would."""
    with h5py.File(path, "w") as file:
        file.attrs.update(format="bathforge-frames", version=1, trajectory="other")
        file["sites"] = ["A"]
        file["time"] = 0.002 * np.arange(len(energies))
        file["energy"] = energies
        for name, unit in units.items():
            file[name].attrs["unit"] = unit


def test_units_come_from_the_file(tmp_path: Path) -> None:
    path = tmp_path / "other.h5"
    energies = np.array([1.5, 1.6, np.nan]).reshape(3, 1, 1)
    write_foreign(path, energies, {"time": "ps", "energy": "eV"})
    series = read_gaps([path])["A"]
    assert series.timestep == pytest.approx(2.0)
    assert series.replicas[0][:2] == pytest.approx([12098.316, 12904.870], abs=1e-3)
    assert series.missing == 1
    write_foreign(path, energies, {"time": "ps"})
    with pytest.raises(ValueError, match=r"other.h5: energy: .*'not given'"):
        read_gaps([path])
    write_foreign(path, energies, {"time": "ps", "energy": "eV"})
    with h5py.File(path, "a") as file:
        file["dipole"] = np.ones((3, 1, 1, 3))
        file["dipole"].attrs["unit"] = "au"
    with pytest.raises(ValueError, match="dipole: unknown dipole unit 'au'"):
        read_gaps([path])


def test_files_with_another_layout_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "a.h5"
    with pytest.raises(OSError, match=r"cannot read .*a\.h5"):
        read_frames([path])
    path.write_text("site1\n12000\n")
    with pytest.raises(OSError, match=r"cannot read .*a\.h5"):
        read_frames([path])
    with h5py.File(path, "w") as file:
        file["energy"] = [1.0]
    with pytest.raises(ValueError, match=r"layout described in bathforge\.frames"):
        read_frames([path])
    with h5py.File(path, "a") as file:
        file.attrs.update(format="bathforge-frames", version=1)
    with pytest.raises(ValueError, match="is missing: sites, time, trajectory"):
        read_frames([path])
    with h5py.File(path, "a") as file:
        file.attrs["trajectory"] = "other"
        file["time"], file["sites"] = [0.0], [1.0]
    with pytest.raises(ValueError, match=r"a\.h5 needs text for sites"):
        read_frames([path])
    with pytest.raises(ValueError, match=r"must end in \.h5 or \.hdf5"):
        write_frames(make_data(), tmp_path / "a.csv")


def test_energies_that_cannot_be_analysed_are_rejected(tmp_path: Path) -> None:
    data, path = make_data(), tmp_path / "a.h5"
    write_frames(data, path)
    with pytest.raises(ValueError, match="frames every 5 fs, not 2 fs"):
        read_gaps([path], 2.0)
    (tmp_path / "b.csv").write_text("1 2\n3 4\n")
    with pytest.raises(ValueError, match=r"b\.csv needs a timestep"):
        read_gaps([path, tmp_path / "b.csv"])
    write_frames(part(data, 0, 1), path)
    with pytest.raises(ValueError, match="single frame"):
        read_gaps([path])
    write_frames(dataclasses.replace(data, energies=None, dipoles=None), path)
    with pytest.raises(ValueError, match="energy of one state per site, but has 0"):
        read_gaps([path])
