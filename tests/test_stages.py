"""Tests for the spectra stage, which reads the results of the analysis."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from qutip.solver.heom import HEOMSolver

from bathforge.__main__ import main
from bathforge.config import load_config, load_spectra_config
from bathforge.export import Bath, qutip_system, read_spectrum, write_bath
from bathforge.frames import FrameData, write_frames
from bathforge.hamiltonian import (
    build_hamiltonian,
    read_hamiltonian,
    write_hamiltonian,
)
from bathforge.stages import read_baths, run_analysis, run_spectra
from bathforge.units import BOLTZMANN

ENERGIES = (12600.0, 12400.0)
DIPOLES = {"P": [6.0, 0.0, 0.0], "A": [6.0, 0.0, 0.0]}


@pytest.fixture
def config(tmp_path: Path) -> Path:
    """Analyse two overdamped sites and return the configuration of both stages."""
    rng = np.random.default_rng(61)
    size = np.sqrt(2.0 * 40.0 * BOLTZMANN * 300.0)
    noise = rng.normal(size=(8000, 2)) * np.sqrt(1.0 - 0.95**2)
    for frame in range(1, len(noise)):
        noise[frame] += 0.95 * noise[frame - 1]
    # The names are not in alphabetical order, to test that the order is kept.
    gaps = size * noise + ENERGIES
    np.savetxt(tmp_path / "gaps.csv", gaps, header="P A", comments="")
    long = rng.normal(ENERGIES, np.hypot(size, 80.0), size=(2000, 2))
    np.savetxt(tmp_path / "long.csv", long, header="P A", comments="")
    path = tmp_path / "bath.toml"
    path.write_text(
        '[analysis]\nfiles = ["gaps.csv"]\ntimestep = 5.0\ntemperature = 300.0\n'
        'unit = "cm-1"\noutput = "results"\nmax_lag = 1000.0\n'
        'snapshots = ["long.csv"]\nsnapshot_spacing = 1e5\n'
        '[spectra]\nbaths = "results"\noutput = "spectra"\nstep = 2.0\n'
    )
    run_analysis(load_config(path))
    return path


def add_hamiltonian(config: Path, extra: str = "") -> None:
    """Couple the two sites and add the Hamiltonian to the configuration."""
    baths = read_baths(config.parent / "results")
    hamiltonian = build_hamiltonian(baths, {("A", "P"): -150.0}, DIPOLES)
    write_hamiltonian(hamiltonian, config.parent / "hamiltonian.json")
    config.write_text(config.read_text() + 'hamiltonian = "hamiltonian.json"\n' + extra)


def test_saved_baths_become_saved_spectra(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["spectra", str(config)]) == 0
    output = config.parent / "spectra"
    assert "P  12" in capsys.readouterr().out
    assert not (output / "coupled.csv").exists()
    for site, energy in zip("PA", ENERGIES, strict=True):
        result, metadata = read_spectrum(output / site)
        assert metadata["vertical"] == pytest.approx(energy, abs=20.0)
        mean = np.trapezoid(result.energy * result.absorption, result.energy)
        assert mean == pytest.approx(metadata["vertical"], abs=2.0)
        assert metadata["settings"] == {
            "step": 2.0,
            "length": 2000.0,
            "broadening": 0.0,
        }
        assert len(metadata["inputs"]) == 4
        assert metadata["warnings"] == []
        assert "commit" in metadata["code"]
    assert "frequency prefactors" in (output / "A.json").read_text()
    record = load_spectra_config(output / "config.toml")
    assert record == load_spectra_config(config)

    assert main(["spectra", str(config)]) == 1
    assert "already holds results" in capsys.readouterr().err
    assert main(["spectra", str(output / "config.toml"), "--overwrite"]) == 0


def test_coupled_spectra_need_no_copied_numbers(config: Path) -> None:
    add_hamiltonian(config)
    assert main(["spectra", str(config)]) == 0
    result, metadata = read_spectrum(config.parent / "spectra" / "coupled")
    area = np.trapezoid(result.absorption, result.energy)
    assert area == pytest.approx(72.0, rel=1e-6)
    # Parallel dipoles and a negative coupling make the lower exciton bright.
    assert result.energy[result.absorption.argmax()] < min(ENERGIES)
    assert metadata["disorder"] is None
    assert metadata["hamiltonian"][0][1] == -150.0
    assert str(config.parent / "hamiltonian.json") in metadata["inputs"]


def write_coupled_frames(directory: Path) -> None:
    """Write two trajectories of coupled sites in two parts each.

    Every frame has its own signs, like the results of separate calculations.
    """
    rng = np.random.default_rng(43)
    size = np.sqrt(2.0 * 40.0 * BOLTZMANN * 300.0)
    for name in ("one", "two"):
        noise = rng.normal(size=(4000, 2)) * np.sqrt(1.0 - 0.95**2)
        for frame in range(1, len(noise)):
            noise[frame] += 0.95 * noise[frame - 1]
        signs = rng.choice([-1.0, 1.0], (len(noise), 2))
        dipoles = signs[:, :, np.newaxis] * [DIPOLES["P"], DIPOLES["A"]]
        couplings = np.zeros((len(noise), 2, 2))
        couplings[:, 0, 1] = signs.prod(axis=1) * rng.normal(-150.0, 5.0, len(noise))
        couplings += couplings.transpose(0, 2, 1)
        for part in (slice(0, 2500), slice(2500, None)):
            data = FrameData(
                name,
                ("P", "A"),
                5.0 * np.arange(len(noise))[part],
                (size * noise + ENERGIES)[part, :, np.newaxis],
                dipoles[part, :, np.newaxis],
                couplings[part],
            )
            write_frames(data, directory / f"{name}-{part.start}.h5")


def test_frame_files_lead_to_a_spectrum_and_heom_without_copied_numbers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_coupled_frames(tmp_path)
    path = tmp_path / "bath.toml"
    path.write_text(
        '[analysis]\nfiles = ["one-0.h5", "one-2500.h5", "two-0.h5", "two-2500.h5"]\n'
        'temperature = 300.0\noutput = "results"\nmax_lag = 1000.0\ndrude = 1\n'
        '[spectra]\nbaths = "results"\nhamiltonian = "results/hamiltonian.json"\n'
        'output = "spectra"\nstep = 2.0\n'
    )
    assert main(["analyse", str(path)]) == 0
    assert "couplings and dipoles are in" in capsys.readouterr().out
    assert main(["spectra", str(path)]) == 0
    result, metadata = read_spectrum(tmp_path / "spectra" / "coupled")
    assert metadata["warnings"] == metadata["hamiltonian_warnings"] == []
    assert np.trapezoid(result.absorption, result.energy) == pytest.approx(72.0)
    # Parallel dipoles and a negative coupling make the lower exciton bright.
    assert result.energy[result.absorption.argmax()] < min(ENERGIES)

    baths = read_baths(tmp_path / "results")
    hamiltonian = read_hamiltonian(tmp_path / "results" / "hamiltonian.json")
    assert hamiltonian.couplings[0, 1] == pytest.approx(-150.0, abs=0.3)
    assert hamiltonian.metadata["trajectories"] == ["one", "two"]
    system, environments = qutip_system(hamiltonian, baths)
    expanded = [(e.approximate("matsubara", Nk=1), q) for e, q in environments]
    state, _ = HEOMSolver(system, expanded, max_depth=3).steady_state()
    # The bath is weak, so the state is close to that of the sites on their own.
    thermal = (-system / (BOLTZMANN * 300.0)).expm().unit()
    assert state.full() == pytest.approx(thermal.full(), abs=0.03)


def test_couplings_can_come_from_other_trajectories(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_coupled_frames(config.parent)
    text = config.read_text()

    def analyse(files: str) -> int:
        setting = f"couplings = [{files}]\n"
        config.write_text(text.replace("[spectra]", setting + "[spectra]"))
        return main(["analyse", str(config), "--overwrite"])

    results = config.parent / "results"
    assert not (results / "hamiltonian.json").exists()
    assert analyse('"one-0.h5", "two-0.h5"') == 0
    baths = read_baths(results)
    built = read_hamiltonian(results / "hamiltonian.json")
    built.check_baths(baths)
    assert built.couplings[0, 1] == pytest.approx(-150.0, abs=0.5)
    assert str(config.parent / "two-0.h5") in built.metadata["inputs"]
    assert analyse('"gaps.csv"') == 1
    assert "couplings must be HDF5 files, got gaps.csv" in capsys.readouterr().err
    config.write_text(text)
    assert main(["analyse", str(config), "--overwrite"]) == 0
    assert not (results / "hamiltonian.json").exists()


def test_an_outdated_hamiltonian_is_reported(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    add_hamiltonian(config)
    gaps = config.parent / "gaps.csv"
    values = np.loadtxt(gaps, skiprows=1)
    values[:, 1] += 2000.0
    np.savetxt(gaps, values, header="P A", comments="")
    assert main(["analyse", str(config), "--overwrite"]) == 0
    capsys.readouterr()
    assert main(["spectra", str(config)]) == 0
    assert "warning: coupled: the Hamiltonian has ener" in capsys.readouterr().err
    _, metadata = read_spectrum(config.parent / "spectra" / "coupled")
    [warning] = metadata["warnings"]
    assert "energies for A up to 2000 cm^-1 away" in warning
    assert "input files have changed" in warning


def test_saved_or_given_disorder_is_sampled(config: Path) -> None:
    add_hamiltonian(config, "samples = 50\nseed = 5\nlength = 1000.0\n")
    assert main(["spectra", str(config)]) == 0
    stem = config.parent / "spectra" / "coupled"
    saved, metadata = read_spectrum(stem)
    # One trajectory of 40 ps gives widths of 80 +/- 9 cm^-1.
    assert metadata["disorder"]["widths"] == pytest.approx([80.0, 80.0], abs=27.0)
    assert (metadata["disorder"]["samples"], metadata["disorder"]["seed"]) == (50, 5)
    assert saved.absorption_error is not None
    assert saved.absorption_error.max() > 0.0

    config.write_text(config.read_text() + "disorder = [0.0, 0.0]\n")
    assert main(["spectra", str(config), "--overwrite"]) == 0
    still, _ = read_spectrum(stem)
    assert still.absorption_error == pytest.approx(0.0, abs=1e-7)
    assert still.absorption.max() > saved.absorption.max()


def test_warnings_reach_the_spectra(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = config.read_text()
    config.write_text(
        text.replace("snapshot_spacing", "highest_mode = 4000\nsnapshot_spacing")
    )
    assert main(["analyse", str(config), "--overwrite"]) == 0
    capsys.readouterr()
    config.write_text(config.read_text() + "length = 60.0\n")
    assert main(["spectra", str(config)]) == 0
    shown = capsys.readouterr().err
    assert shown.count("of the lineshape is left after 60 fs") >= 1
    _, metadata = read_spectrum(config.parent / "spectra" / "A")
    assert "left after 60 fs" in metadata["warnings"][0]
    assert "resolve modes up to" in metadata["bath_warnings"]["A"][0]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("samples = 5\n", "samples need a hamiltonian"),
        ('hamiltonian = "h.json"\ndisorder = [1.0, 1.0]\n', "set samples as well"),
        ('hamiltonian = "h.json"\nsamples = 1\n', "at least 2 samples"),
        ("length = 1.0\n", "step must lie between 0 and length"),
        ('hamiltonian = "h.json"\n', "h.json"),
    ],
)
def test_mistakes_are_explained(
    config: Path, capsys: pytest.CaptureFixture[str], extra: str, message: str
) -> None:
    config.write_text(config.read_text() + extra)
    assert main(["spectra", str(config)]) == 1
    assert message in capsys.readouterr().err
    assert not (config.parent / "spectra").exists()


def test_repeated_snapshots_are_rejected(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = config.read_text()
    config.write_text(text.replace('["long.csv"]', '["long.csv", "./long.csv"]'))
    assert main(["analyse", str(config), "--overwrite"]) == 1
    assert "long.csv hold the same energies" in capsys.readouterr().err


def test_a_step_too_long_for_a_line_names_the_site(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config.write_text(config.read_text().replace("step = 2.0", "step = 30.0"))
    assert main(["spectra", str(config)]) == 1
    assert "error: P: the lines reach" in capsys.readouterr().err
    assert not (config.parent / "spectra").exists()


def test_unsuitable_baths_are_explained(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    add_hamiltonian(config, "samples = 5\n")
    results = config.parent / "results"
    baths = read_baths(results)

    def fails(changed: Bath, site: str = "A") -> str:
        write_bath(changed, results / site)
        assert main(["spectra", str(config)]) == 1
        return capsys.readouterr().err

    bare = replace(baths["A"], metadata={**baths["A"].metadata, "disorder": None})
    assert "lacks analysis metadata" in fails(replace(bare, metadata={}))
    unknown = replace(bare, metadata={**bare.metadata, "mean_gap": None})
    assert "lacks analysis metadata: mean_gap" in fails(unknown)
    assert "no disorder was saved for A" in fails(bare)
    assert "different temperatures: [77.0, 300.0]" in fails(
        replace(baths["A"], temperature=77.0)
    )
    (results / "manifest.txt").write_text("P.csv\ncoupled.csv\n")
    assert "cannot be called coupled" in fails(baths["A"], "coupled")
    (results / "manifest.txt").unlink()
    assert "no results of the analysis stage" in fails(baths["A"])


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("P.csv\n../A.csv\n", "invalid site names"),
        ("P.csv\nP.csv\n", "each site only once"),
        ("correlations.json\n", "at least one site"),
    ],
)
def test_bad_manifests_are_rejected_before_reading_baths(
    tmp_path: Path, contents: str, message: str
) -> None:
    (tmp_path / "config.toml").write_text("[analysis]\n")
    (tmp_path / "manifest.txt").write_text(contents)
    with pytest.raises(ValueError, match=message):
        read_baths(tmp_path)


def test_spectra_need_a_completed_analysis(config: Path) -> None:
    results = config.parent / "results"
    record = results / "config.toml"
    record.unlink()
    with pytest.raises(FileNotFoundError, match="incomplete results"):
        read_baths(results)
    record.write_text("[spectra]\n")
    with pytest.raises(ValueError, match="analysis stage"):
        read_baths(results)
    record.write_text("[analysis]\n")
    for name in ("A.json", "P.csv"):
        (results / name).rename(results / "moved")
        with pytest.raises(FileNotFoundError, match=f"incomplete .*, missing {name}"):
            read_baths(results)
        (results / "moved").rename(results / name)
    assert list(read_baths(results)) == ["P", "A"]


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("A.json", "{", r"A\.json is not valid JSON"),
        ("A.json", "[]", r"A\.json must hold a JSON object"),
        ("config.toml", "[analysis", r"config\.toml is not valid TOML"),
    ],
)
def test_damaged_results_name_the_file(
    config: Path, name: str, content: str, message: str
) -> None:
    results = config.parent / "results"
    (results / name).write_text(content)
    with pytest.raises(ValueError, match=message):
        read_baths(results)


def test_overwrite_protects_inputs_and_unrelated_files(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = config.parent / "spectra"
    output.mkdir()
    note = output / "P.csv"
    note.write_text("other data")
    command = ["spectra", str(config), "--overwrite"]
    assert main(command) == 1
    assert "P.csv already exists" in capsys.readouterr().err
    assert note.read_text() == "other data"
    assert list(output.iterdir()) == [note]

    config.write_text(
        config.read_text().replace('output = "spectra"', 'output = "results"')
    )
    assert main(command) == 1
    assert "different directory" in capsys.readouterr().err
    assert list(read_baths(config.parent / "results")) == ["P", "A"]


def test_spectra_never_replace_the_baths_they_read(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = config.parent / "results"
    baths = {p.name: p.read_bytes() for p in results.iterdir()}
    settings = load_spectra_config(config)
    (config.parent / "alias").symlink_to(results)
    for output in (results, config.parent / "alias"):
        with pytest.raises(FileExistsError, match="is an input"):
            run_spectra(replace(settings, output=output), overwrite=True)

    run_spectra(settings)
    before = {p.name: p.read_bytes() for p in settings.output.iterdir()}

    def fail(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("bathforge.stages.write_spectrum", fail)
    with pytest.raises(OSError, match="disk full"):
        run_spectra(replace(settings, broadening=80.0), overwrite=True)
    assert {p.name: p.read_bytes() for p in settings.output.iterdir()} == before
    assert {p.name: p.read_bytes() for p in results.iterdir()} == baths


def test_a_failed_export_preserves_the_previous_analysis(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = config.parent / "results"
    before = {p.name: p.read_bytes() for p in output.iterdir()}

    def fail_on_second_bath(bath: Bath, stem: Path) -> None:
        if stem.name == "A":
            raise OSError("disk full")
        write_bath(bath, stem)

    monkeypatch.setattr("bathforge.stages.write_bath", fail_on_second_bath)
    with pytest.raises(OSError, match="disk full"):
        run_analysis(replace(load_config(config), window="hann"), overwrite=True)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before
