"""Tests for the configuration file and the analysis stage."""

import json
from pathlib import Path

import numpy as np
import pytest

from bathforge.__main__ import main
from bathforge.config import dump_config, load_config
from bathforge.export import read_bath
from bathforge.provenance import ResultWarning, code_state
from bathforge.stages import run_analysis
from bathforge.units import BOLTZMANN, HBAR


@pytest.fixture
def config(tmp_path: Path) -> Path:
    """Write two trajectories of a two-site system and a configuration file."""
    rng = np.random.default_rng(8)
    time = np.arange(6000) * 5.0
    for run in (1, 2):
        columns = []
        for lam, mode in ((30.0, 180.0), (15.0, 740.0)):
            size = np.sqrt(2.0 * lam * BOLTZMANN * 300.0)
            # Phase noise gives the vibration a finite width.
            phase = mode / HBAR * time + np.cumsum(rng.normal(0.0, 0.08, time.size))
            columns.append(12500.0 + np.sqrt(2.0) * size * np.cos(phase))
        np.savetxt(
            tmp_path / f"run{run}.csv", np.transpose(columns), header="A B", comments=""
        )
    path = tmp_path / "bath.toml"
    path.write_text(
        '[analysis]\nfiles = ["run1.csv", "run2.csv"]\ntimestep = 5\n'
        'temperature = 300.0\nunit = "cm-1"\noutput = "results"\nmax_lag = 1500.0\n'
        "brownian = 1\nmodes = 4\n"
    )
    return path


def test_analysis_runs_from_a_file(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["analyse", str(config)]) == 0
    assert "A  30." in capsys.readouterr().out
    output = config.parent / "results"
    assert sorted(p.name for p in output.iterdir()) == [
        "A.csv",
        "A.json",
        "B.csv",
        "B.json",
        "config.toml",
        "correlations.json",
        "manifest.txt",
    ]
    bath = read_bath(output / "B")
    assert bath.density.reorganisation_energy == pytest.approx(15.0, rel=0.02)
    assert bath.fit is not None
    assert bath.fit.brownian[0].energy == pytest.approx(740.0, abs=5.0)
    # The phase noise gives a width of 0.08^2 hbar/dt = 6.8 cm^-1. Fitting smoothed
    # data would give about 25 cm^-1.
    assert bath.fit.brownian[0].width == pytest.approx(6.8, abs=3.0)
    assert bath.fit.errors is not None
    assert 0.0 < bath.fit.errors[0]["width"] < 3.0
    assert bath.modes is not None
    assert bath.modes.energy.size == 4
    assert set(bath.metadata["versions"]) == {"python", "bathforge", "numpy", "scipy"}
    assert bath.metadata["code"] == code_state()
    assert bath.metadata["warnings"] == []
    assert len(bath.metadata["inputs"]) == 2
    assert bath.metadata["settings"] == {
        "correction": "harmonic",
        "window": "gaussian",
        "max_lag": 1500.0,
        "timestep": 5,
        "discard": 0,
    }


def test_a_run_can_be_repeated_from_its_own_record(config: Path) -> None:
    assert main(["analyse", str(config)]) == 0
    output = config.parent / "results"
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    assert main(["analyse", str(output / "config.toml"), "--overwrite"]) == 0
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before
    record = load_config(output / "config.toml")
    assert record == load_config(config)
    assert dump_config(record) == (output / "config.toml").read_text()


def test_results_are_not_overwritten_by_accident(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["analyse", str(config)]) == 0
    assert main(["analyse", str(config)]) == 1
    assert "already holds results" in capsys.readouterr().err


def test_a_trajectory_with_the_name_of_a_site_is_kept(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = (config.parent / "run1.csv").rename(config.parent / "A.csv")
    before = source.read_bytes()
    text = config.read_text().replace("run1.csv", "A.csv")
    config.write_text(text.replace('output = "results"', 'output = "."'))
    for extra in ([], ["--overwrite"]):
        assert main(["analyse", str(config), *extra]) == 1
        assert "A.csv is an input" in capsys.readouterr().err
    assert source.read_bytes() == before
    assert not (config.parent / "manifest.txt").exists()


def test_overwriting_removes_the_files_of_the_earlier_run(config: Path) -> None:
    assert main(["analyse", str(config)]) == 0
    output = config.parent / "results"
    (output / "notes.csv").write_text("mine")
    (output / "A-copy.json").write_text((output / "A.json").read_text())
    outside = config.parent / "run1.csv"
    with (output / "manifest.txt").open("a") as manifest:
        manifest.write("../run1.csv\n")

    broken = config.read_text().replace("max_lag = 1500.0", "max_lag = 1e9")
    working = config.read_text()
    config.write_text(broken)
    assert main(["analyse", str(config), "--overwrite"]) == 1
    assert (output / "A.json").exists()

    config.write_text(working)
    for run in (1, 2):
        path = config.parent / f"run{run}.csv"
        path.write_text(path.read_text().replace("A B", "C B"))
    assert main(["analyse", str(config), "--overwrite"]) == 0
    assert sorted(p.name for p in output.iterdir()) == [
        "A-copy.json",
        "B.csv",
        "B.json",
        "C.csv",
        "C.json",
        "config.toml",
        "correlations.json",
        "manifest.txt",
        "notes.csv",
    ]
    assert outside.exists()


def test_a_time_column_does_not_change_the_results(config: Path) -> None:
    assert main(["analyse", str(config)]) == 0
    output = config.parent / "results"
    before = {p.name: p.read_bytes() for p in output.glob("*.csv")}
    for run in (1, 2):
        path = config.parent / f"run{run}.csv"
        names, *rows = path.read_text().splitlines()
        lines = [f"{5 * i} {row}" for i, row in enumerate(rows)]
        path.write_text("\n".join([f"time {names}", *lines]))
    assert main(["analyse", str(config), "--overwrite"]) == 0
    assert {p.name: p.read_bytes() for p in output.glob("*.csv")} == before


def test_convergence_checks_are_saved(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config.write_text(
        config.read_text() + "fractions = [0.5, 0.75]\nstrides = [2]\n"
        "highest_mode = 1000\n"
    )
    assert main(["analyse", str(config)]) == 0
    output = config.parent / "results"
    points = read_bath(output / "A").metadata["convergence"]
    assert [(p["fraction"], p["timestep"]) for p in points] == [
        (0.5, 5.0),
        (0.75, 5.0),
        (1.0, 10.0),
    ]
    assert points[1]["reorganisation_energy"] == pytest.approx(30.0, rel=0.02)
    assert 0.0 < points[1]["difference"] < 0.1
    assert "100% of each trajectory, frames every 10 fs: 30." in capsys.readouterr().out
    assert load_config(output / "config.toml") == load_config(config)


def test_slow_disorder_is_reported_apart_from_the_bath(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = np.random.default_rng(3)
    variances = 2.0 * BOLTZMANN * 300.0 * np.array([30.0, 15.0]) + 90.0**2
    frames = rng.normal(12500.0, np.sqrt(variances), size=(4000, 2))
    path = config.parent / "long.csv"
    np.savetxt(path, frames, header="A B", comments="")
    config.write_text(
        config.read_text() + 'snapshots = ["long.csv"]\nsnapshot_spacing = 1e5\n'
    )
    assert main(["analyse", str(config)]) == 0
    assert "disorder slower than 30 ps, which is not in J: " in capsys.readouterr().out
    for site in "AB":
        bath = read_bath(config.parent / "results" / site)
        disorder = bath.metadata["disorder"]
        assert disorder["width"] == pytest.approx(90.0, rel=0.05)
        assert str(path) in bath.metadata["inputs"]

    path.write_text(path.read_text().replace("A B", "A C"))
    assert main(["analyse", str(config), "--overwrite"]) == 1
    assert "snapshots have sites ['A', 'C']" in capsys.readouterr().err


def test_the_table_of_the_stage_is_needed(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config.write_text("")
    assert main(["analyse", str(config)]) == 1
    assert "has no [analysis] table" in capsys.readouterr().err
    config.write_text("analysis = 1")
    assert main(["analyse", str(config)]) == 1
    assert "must have a table [analysis]" in capsys.readouterr().err


def test_correlated_sites_are_reported(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for run in (1, 2):
        path = config.parent / f"run{run}.csv"
        a, b = np.loadtxt(path, skiprows=1).T
        np.savetxt(path, np.transpose([a, b, a + b]), header="A B C", comments="")
    assert main(["analyse", str(config)]) == 0
    output = config.parent / "results"
    saved = json.loads((output / "correlations.json").read_text())
    assert saved["sites"] == ["A", "B", "C"]
    # A has twice the variance of B.
    assert saved["coefficients"][0][2] == pytest.approx(np.sqrt(2.0 / 3.0), abs=0.02)
    assert abs(saved["coefficients"][0][1]) < 4.0 * saved["errors"][0][1]
    found = [w for w in capsys.readouterr().err.splitlines() if "correlated" in w]
    assert [w.split(": ")[2] for w in found] == ["A, C", "B, C"]
    assert any("A and C" in w for w in read_bath(output / "C").metadata["warnings"])


def test_one_site_needs_no_correlations(config: Path) -> None:
    for run in (1, 2):
        path = config.parent / f"run{run}.csv"
        np.savetxt(path, np.loadtxt(path, skiprows=1)[:, 0])
    assert main(["analyse", str(config)]) == 0
    assert not (config.parent / "results" / "correlations.json").exists()


def test_modes_keep_a_vibration_narrower_than_the_grid(config: Path) -> None:
    time = 5.0 * np.arange(6000)
    gaps = 12500.0 + 200.0 * np.cos(740.0 * time / HBAR)
    np.savetxt(config.parent / "run1.csv", gaps, header="A", comments="")
    text = config.read_text().replace(', "run2.csv"', "")
    config.write_text(text.replace("modes = 4", "modes = 50"))
    assert main(["analyse", str(config)]) == 0
    bath = read_bath(config.parent / "results" / "A")
    assert bath.fit is not None
    assert bath.fit.brownian[0].width < 0.01 * bath.density.energy[1]
    assert bath.modes is not None
    assert bath.modes.reorganisation.sum() == pytest.approx(
        bath.fit.reorganisation_energy, rel=0.01
    )
    assert bath.modes.cutoff == pytest.approx(np.pi * HBAR / 5.0)


def test_modes_that_lose_part_of_the_bath_are_reported(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A width of 800 cm^-1 is a relaxation time of 6.6 fs, little more than a frame.
    noise = np.random.default_rng(5).normal(size=6000) * np.sqrt(1.0 - 0.47**2)
    for frame in range(1, noise.size):
        noise[frame] += 0.47 * noise[frame - 1]
    np.savetxt(config.parent / "run1.csv", noise, header="A", comments="")
    text = config.read_text().replace(', "run2.csv"', "")
    config.write_text(text.replace("brownian = 1", "drude = 1"))
    assert main(["analyse", str(config)]) == 0
    assert "warning: A: the modes leave out 14%" in capsys.readouterr().err
    [warning] = read_bath(config.parent / "results" / "A").metadata["warnings"]
    assert "above their cutoff of 3336 cm^-1" in warning


def test_a_poor_fit_is_reported(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config.write_text(config.read_text().replace("brownian = 1", "drude = 1"))
    assert main(["analyse", str(config)]) == 0
    shown = capsys.readouterr()
    assert "    fit: " in shown.out
    assert "bathforge: warning: A: the fit misses C(t) by" in shown.err
    # One broad term for a vibration also reaches beyond the cutoff of the modes.
    fit, modes = read_bath(config.parent / "results" / "B").metadata["warnings"]
    assert "try other numbers of terms" in fit
    assert "the modes leave out 21%" in modes


def test_missing_frames_are_reported(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = config.parent / "run1.csv"
    names, first, *rows = path.read_text().splitlines()
    path.write_text("\n".join([names, first, "nan " + rows[0].split()[1], *rows[1:]]))
    assert main(["analyse", str(config)]) == 0
    metadata = read_bath(config.parent / "results" / "A").metadata
    assert (metadata["missing_frames"], metadata["frames"]) == (1, 12000)
    [site_a, site_b] = capsys.readouterr().out.splitlines()[1:3]
    assert site_a.endswith("(1 of 12000 frames missing)")
    assert "missing" not in site_b
    config.write_text(config.read_text() + "max_missing = 0.0\n")
    assert main(["analyse", str(config), "--overwrite"]) == 1
    assert "1 of 12000 frames have no energy" in capsys.readouterr().err


def test_a_constant_site_is_analysed_with_the_others(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for run in (1, 2):
        path = config.parent / f"run{run}.csv"
        values = np.loadtxt(path, skiprows=1)
        values[:, 1] = 12500.1
        np.savetxt(path, values, header="A B", comments="")
    text = config.read_text().replace("brownian = 1\nmodes = 4\n", "")
    config.write_text(text + "fractions = [0.75]\nstrides = [2]\n")
    assert main(["analyse", str(config)]) == 0
    shown = capsys.readouterr()
    assert "B  0.0 +/- 0.0\n" in shown.out
    assert shown.out.count("0.0, J differs by 0%") == 2
    assert shown.err == ""
    shared = json.loads((config.parent / "results" / "correlations.json").read_text())
    assert shared["coefficients"][0][1] == shared["errors"][0][1] == 0.0


def test_too_few_energies_name_the_site(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    snapshots = config.parent / "snapshots.csv"
    config.write_text(
        config.read_text() + 'snapshots = ["snapshots.csv"]\nsnapshot_spacing = 1e5\n'
    )
    values = np.random.default_rng(2).normal(12500.0, 100.0, (40, 2))
    for kept, message in (
        (2, "error: B: 38 of 40 snapshots have no energy"),
        (0, "snapshots.csv needs an energy in 2+ frames"),
    ):
        values[kept:, 1] = np.nan
        np.savetxt(snapshots, values, header="A B", comments="")
        assert main(["analyse", str(config)]) == 1
        assert message in (shown := capsys.readouterr().err)
        assert "B: " in shown
        assert not (config.parent / "results").exists()


def test_the_discarded_time_is_recorded(config: Path) -> None:
    config.write_text(config.read_text() + "discard = 4998.0\n")
    assert main(["analyse", str(config)]) == 0
    bath = read_bath(config.parent / "results" / "A")
    assert bath.metadata["settings"]["discard"] == 5000.0


def test_warnings_are_saved_with_every_affected_site(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config.write_text(config.read_text().replace("timestep = 5", "timestep = 10"))
    assert main(["analyse", str(config)]) == 0
    message = (
        "frames every 10 fs resolve modes up to 1668 cm^-1, below the highest mode "
        "of 3200 cm^-1"
    )
    for site in "AB":
        saved = read_bath(config.parent / "results" / site).metadata["warnings"]
        assert saved == [message]
    assert capsys.readouterr().err == f"bathforge: warning: A, B: {message}\n"
    with pytest.warns(ResultWarning) as shown:
        run_analysis(load_config(config), overwrite=True)
    assert [str(w.message) for w in shown] == [f"A, B: {message}"]


def test_fit_and_modes_are_optional(config: Path) -> None:
    text = config.read_text().replace("brownian = 1\nmodes = 4\n", "")
    text = text.replace("max_lag = 1500.0\n", "")
    config.write_text(text)
    assert main(["analyse", str(config)]) == 0
    data = json.loads((config.parent / "results" / "A.json").read_text())
    assert (data["fit"], data["modes"]) == (None, None)
    assert data["metadata"]["settings"]["max_lag"] == 3000.0


def test_the_quantum_correction_is_recorded(config: Path) -> None:
    text = config.read_text().replace("brownian = 1\nmodes = 4\n", "")
    config.write_text(text + 'correction = "standard"\n')
    assert main(["analyse", str(config)]) == 0
    bath = read_bath(config.parent / "results" / "B")
    assert bath.metadata["settings"]["correction"] == "standard"
    assert bath.density.reorganisation_energy < 11.0


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("temperature = 300.0\n", "", "is missing: temperature"),
        ("timestep = 5\n", "", "missing: timestep"),
        ('unit = "cm-1"\n', "", "missing: unit"),
        ("modes = 4", 'correction = "standard"', "need correction = 'harmonic'"),
        ("timestep = 5", "timestep = '5'", "wrong type of value for timestep"),
        ("timestep = 5", "timestep = true", "wrong type of value for timestep"),
        ("modes = 4", "mode = 4", "unknown setting: mode"),
        ("brownian = 1", "brownian = 0", "computed from a fit"),
        ("brownian = 1", "brownian = -1", "cannot be negative"),
        ("[analysis]", "[analyses]", "unknown table or setting: analyses"),
        ("[analysis]", "analysis = 1\n[analysis.x]", "is not valid TOML"),
        ("[analysis]", "", "unknown table or setting: files"),
        ('["run1.csv", "run2.csv"]', "[]", "at least one file name"),
        ("modes = 4", 'snapshots = ["run1.csv"]', "missing: snapshot_spacing"),
        ("modes = 4", "snapshot_spacing = 1e5", "snapshot_spacing needs snapshots"),
        ('"run1.csv", "run2.csv"', '"run1.h5"', "unit has no effect"),
        ("run1.csv", "missing.csv", "missing.csv"),
        ('["run1.csv", "run2.csv"]', "[1]", "wrong type of value for files"),
        ("modes = 4", "strides = [1.5]", "wrong type of value for strides"),
        ("modes = 4", "strides = [1]", "strides must be 2 or more"),
        ("modes = 4", "fractions = [1.0]", "between 0 and 1"),
        ("[analysis]", "[analysis", "bath.toml is not valid TOML"),
    ],
)
def test_mistakes_in_the_file_are_explained(
    config: Path, capsys: pytest.CaptureFixture[str], old: str, new: str, message: str
) -> None:
    config.write_text(config.read_text().replace(old, new))
    assert main(["analyse", str(config)]) == 1
    assert message in capsys.readouterr().err


def test_site_names_cannot_leave_the_output_directory(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for run in (1, 2):
        path = config.parent / f"run{run}.csv"
        path.write_text(path.read_text().replace("A B", "../A B"))
    assert main(["analyse", str(config)]) == 1
    assert "file names" in capsys.readouterr().err
    for run in (1, 2):
        path = config.parent / f"run{run}.csv"
        path.write_text(path.read_text().replace("../A B", "correlations B"))
    assert main(["analyse", str(config)]) == 1
    assert "cannot be called correlations" in capsys.readouterr().err
    assert not (config.parent / "results").exists()
