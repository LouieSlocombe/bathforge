"""Tests for classical dynamics with OpenMM, on a small box of water."""

import csv
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import openmm
import pytest
from openmm import app, unit

from bathforge.__main__ import main
from bathforge.config import load_dynamics_config
from bathforge.dynamics import restrained_atoms, run_dynamics, start_frames

SOLUTE = """<ForceField>
 <AtomTypes><Type name="c" class="c" element="C" mass="12.0"/>
  <Type name="h" class="h" element="H" mass="1.0"/></AtomTypes>
 <Residues><Residue name="LIG"><Atom name="C1" type="c"/><Atom name="C2" type="c"/>
  <Atom name="H1" type="h"/><Bond from="0" to="1"/><Bond from="1" to="2"/></Residue>
 </Residues>
 <HarmonicBondForce><Bond class1="c" class2="c" length="0.15" k="200000"/>
  <Bond class1="c" class2="h" length="0.11" k="200000"/></HarmonicBondForce>
 <NonbondedForce coulomb14scale="0.8333333333333334" lj14scale="0.5">
  <Atom type="c" charge="0" sigma="0.34" epsilon="0.4"/>
  <Atom type="h" charge="0" sigma="0.25" epsilon="0.1"/></NonbondedForce>
</ForceField>"""


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write a system with one three-atom solute in water, and its structure."""
    directory = tmp_path_factory.mktemp("system")
    topology = app.Topology()
    residue = topology.addResidue("LIG", topology.addChain())
    atoms = [
        topology.addAtom(name, app.Element.getBySymbol(name[0]), residue)
        for name in ("C1", "C2", "H1")
    ]
    topology.addBond(atoms[0], atoms[1])
    topology.addBond(atoms[1], atoms[2])
    places = [openmm.Vec3(0.6 + x, 0.6, 0.6) for x in (0.0, 0.15, 0.26)]
    field = app.ForceField("amber14/tip3p.xml", io.StringIO(SOLUTE))
    model = app.Modeller(topology, places * unit.nanometer)
    model.addSolvent(field, boxSize=openmm.Vec3(1.3, 1.3, 1.3) * unit.nanometer)
    system = field.createSystem(
        model.topology,
        nonbondedMethod=app.CutoffPeriodic,
        nonbondedCutoff=0.5 * unit.nanometer,
        constraints=app.HBonds,
    )
    (directory / "system.xml").write_text(openmm.XmlSerializer.serialize(system))
    with (directory / "system.cif").open("w") as file:
        app.PDBxFile.writeFile(model.topology, model.positions, file)
    return directory


def write_config(prepared: Path, directory: Path, extra: str = "") -> Path:
    """Write a configuration for a run of 6 frames in 3 chunks."""
    path = directory / "bath.toml"
    path.write_text(
        f'[dynamics]\nsystem = "{prepared}/system.xml"\n'
        f'structure = "{prepared}/system.cif"\noutput = "dynamics"\n'
        "temperature = 300.0\nduration = 60.0\ncheckpoint_every = 20.0\n"
        "save_every = 10.0\nstage_time = 10.0\nrestraints = [5000.0, 0.0]\n"
        # The Reference platform gives the same numbers every time.
        'starts = 2\nplatform = "Reference"\n' + extra
    )
    return path


def frames(directory: Path) -> list[bytes]:
    """Return the coordinates in each trajectory file, without the dated header."""
    atoms = len(coordinates(directory / "start-1.cif"))
    size = 2 * (56 + 3 * (4 * atoms + 8))
    return [p.read_bytes()[-size:] for p in sorted(directory.glob("frames-*.dcd"))]


def log(directory: Path) -> list[list[float]]:
    """Return the rows of every log file in order."""
    rows: list[list[float]] = []
    for path in sorted(directory.glob("log-*.csv")):
        with path.open() as file:
            rows += [[float(v) for v in row] for row in list(csv.reader(file))[1:]]
    return rows


def coordinates(path: Path) -> np.ndarray:
    """Return the positions in a structure file in nm."""
    return np.array(
        app.PDBxFile(str(path)).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    )


@pytest.fixture(scope="module")
def whole(prepared: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the results of a run without an interruption."""
    directory = tmp_path_factory.mktemp("whole")
    config = load_dynamics_config(write_config(prepared, directory))
    files = run_dynamics(config)
    assert [file.name for file in files] == [f"frames-0000{i}.dcd" for i in (1, 2, 3)]
    return config.output


@pytest.mark.parametrize("moment", ["equilibration", "frame", "checkpoint"])
def test_an_interrupted_run_gives_the_same_result(
    prepared: Path,
    whole: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    moment: str,
) -> None:
    parts = load_dynamics_config(write_config(prepared, tmp_path))

    target, name, allowed = {
        "equilibration": (app.Simulation, "step", 1),
        "frame": (app.DCDFile, "writeModel", 3),
        "checkpoint": (openmm.Context, "createCheckpoint", 2),
    }[moment]
    original, calls = getattr(target, name), []

    def fail_later(*args: object, **options: object) -> object:
        calls.append(name)
        if len(calls) > allowed:
            raise KeyboardInterrupt
        return original(*args, **options)

    monkeypatch.setattr(target, name, fail_later)
    with pytest.raises(KeyboardInterrupt):
        run_dynamics(parts)
    monkeypatch.undo()
    assert not (parts.output / "config.toml").exists()
    run_dynamics(parts)

    assert log(parts.output) == log(whole)
    assert [row[0] for row in log(parts.output)] == [10, 20, 30, 40, 50, 60]
    assert frames(parts.output) == frames(whole)
    last = [coordinates(path / "start-2.cif") for path in (whole, parts.output)]
    assert (last[0] == last[1]).all()
    sessions = json.loads((parts.output / "run.json").read_text())["sessions"]
    assert len(sessions) == (1 if moment == "equilibration" else 2)
    assert "openmm" in sessions[0]["versions"]
    assert [p.name for p in parts.output.glob("checkpoint*")] == [
        "checkpoint-00003.chk"
    ]


def test_restraints_hold_the_solute_during_equilibration(
    prepared: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(prepared, tmp_path, "pressure = 0.0\n")
    text = config.read_text().replace("[5000.0, 0.0]", "[1e6, 1e6]")
    config.write_text(text.replace("stage_time = 10.0", "stage_time = 100.0"))
    assert main(["dynamics", str(config)]) == 0
    assert "3 trajectory files" in capsys.readouterr().out
    before = coordinates(prepared / "system.cif")
    after = coordinates(tmp_path / "dynamics" / "start-1.cif")
    moved = np.linalg.norm(after - before, axis=1)
    # The carbons are released only 30 fs before this frame. Water moves freely.
    assert moved[:2].max() < 0.05
    assert moved[3:].max() > 0.05
    with (tmp_path / "dynamics" / "equilibration.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [float(row["restraint_kJ_mol_nm2"]) for row in rows] == [1e6, 1e6]
    assert [float(row["volume_nm3"]) for row in rows] == pytest.approx([1.3**3] * 2)
    # The temperature of 168 atoms fluctuates by about 25 K.
    assert float(rows[-1]["temperature_K"]) == pytest.approx(300.0, abs=100.0)


def test_only_heavy_atoms_of_the_solute_are_restrained(prepared: Path) -> None:
    structure = app.PDBxFile(str(prepared / "system.cif"))
    assert restrained_atoms(structure.topology) == [0, 1]


def test_starting_structures_are_spread_over_the_run(
    prepared: Path, tmp_path: Path
) -> None:
    config = load_dynamics_config(write_config(prepared, tmp_path))
    assert start_frames(config) == {3: 1, 6: 2}


def test_logging_reads_masses_once_and_shares_the_trajectory_state(
    prepared: Path, tmp_path: Path
) -> None:
    config = load_dynamics_config(write_config(prepared, tmp_path))
    with (
        patch.object(
            openmm.System,
            "getParticleMass",
            autospec=True,
            side_effect=openmm.System.getParticleMass,
        ) as mass,
        patch.object(
            openmm.Context,
            "getState",
            autospec=True,
            side_effect=openmm.Context.getState,
        ) as state,
    ):
        run_dynamics(config)

    assert mass.call_count == len(coordinates(config.structure))
    # The initial energy check and equilibration stages need no positions.
    requests = [call.kwargs for call in state.call_args_list]
    production = requests[1 + len(config.restraints) :]
    assert len(production) == len(log(config.output))
    assert all(request["positions"] and request["energy"] for request in production)


def test_an_unfinished_run_with_other_settings_is_kept(
    prepared: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = write_config(prepared, tmp_path)

    def stop(*_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("bathforge.dynamics._run_chunk", stop)
    with pytest.raises(KeyboardInterrupt):
        main(["dynamics", str(config)])
    monkeypatch.undo()
    text = config.read_text()
    config.write_text(text + "friction = 2.0\n")
    assert main(["dynamics", str(config)]) == 1
    assert "unfinished run with other settings" in capsys.readouterr().err

    config.write_text(text)
    checkpoint = tmp_path / "dynamics" / "checkpoint-00000.chk"
    # The five digits in a checkpoint name are a minimum width.
    later = checkpoint.with_name("checkpoint-100000.chk")
    checkpoint.rename(later)
    assert main(["dynamics", str(config)]) == 1
    assert "checkpoint 100000 is past the end" in capsys.readouterr().err
    later.rename(checkpoint)
    saved = checkpoint.read_bytes()
    checkpoint.write_bytes(b"damaged" * 20)
    assert main(["dynamics", str(config)]) == 1
    assert "cannot be used here" in capsys.readouterr().err
    saved_run = json.loads((checkpoint.parent / "run.json").read_text())
    assert len(saved_run["sessions"]) == 1
    checkpoint.write_bytes(saved)
    # Unrelated files must neither affect checkpoint selection nor be deleted.
    note = checkpoint.parent / "checkpoint-backup.chk"
    note.write_text("unrelated")
    assert main(["dynamics", str(config)]) == 0
    assert note.read_text() == "unrelated"
    assert main(["dynamics", str(config)]) == 1
    assert "already holds results" in capsys.readouterr().err


def test_unsuitable_systems_are_rejected(
    prepared: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    system = openmm.System()
    system.addParticle(1.0)
    path = write_config(prepared, tmp_path)
    path.write_text(path.read_text().replace(f"{prepared}/system.xml", "other.xml"))

    def message() -> str:
        (tmp_path / "other.xml").write_text(openmm.XmlSerializer.serialize(system))
        assert main(["dynamics", str(path)]) == 1
        return capsys.readouterr().err

    assert "has 1 particles, but" in message()
    system.addForce(openmm.MonteCarloBarostat(1.0, 300.0))
    assert "already has a barostat" in message()


def test_unreadable_inputs_name_the_file(
    prepared: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_config(prepared, tmp_path)
    text = path.read_text()

    def message(name: str, content: str) -> str:
        (tmp_path / name).write_text(content)
        original = {"other.xml": "system.xml", "other.cif": "system.cif"}[name]
        path.write_text(text.replace(f"{prepared}/{original}", name))
        assert main(["dynamics", str(path)]) == 1
        return capsys.readouterr().err

    integrator = openmm.XmlSerializer.serialize(openmm.VerletIntegrator(0.001))
    assert "other.xml is not an OpenMM XML file" in message("other.xml", "text")
    assert "holds an OpenMM VerletIntegrator" in message("other.xml", integrator)
    assert "other.cif is not a readable structure" in message("other.cif", "text")
    path.write_text(text.replace('"Reference"', '"Abacus"'))
    assert main(["dynamics", str(path)]) == 1
    assert 'no registered Platform called "Abacus"' in capsys.readouterr().err
    assert not (tmp_path / "dynamics").exists()


def test_a_structure_without_a_finite_energy_is_rejected(
    prepared: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(prepared, tmp_path)
    system = openmm.XmlSerializer.deserialize((prepared / "system.xml").read_text())
    force = openmm.CustomExternalForce("log(x - 100)")
    force.addParticle(0, [])
    system.addForce(force)
    (tmp_path / "system.xml").write_text(openmm.XmlSerializer.serialize(system))
    text = config.read_text().replace(f"{prepared}/system.xml", "system.xml")
    config.write_text(text)
    # OpenMM itself would run on without an error.
    assert main(["dynamics", str(config)]) == 1
    assert "energy is not finite after 0 fs" in capsys.readouterr().err


def test_a_failure_of_openmm_is_explained(
    prepared: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def explode(*_: object) -> None:
        message = "Particle coordinate is NaN"
        raise openmm.OpenMMException(message)

    monkeypatch.setattr(app.Simulation, "step", explode)
    assert main(["dynamics", str(write_config(prepared, tmp_path))]) == 1
    assert "failed: Particle coordinate is NaN" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("save_every = 10.0", "save_every = 8.0", "multiple of save_every"),
        ("save_every = 10.0", "save_every = 1.0", "save_every must be a multiple"),
        ("stage_time = 10.0", "stage_time = 3.0", "stage_time must be a multiple"),
        ("starts = 2", "starts = 7", "7 starts need"),
        ("starts = 2", "starts = -1", "cannot be negative"),
        ("temperature = 300.0", "temperature = 0", "temperature must be above zero"),
        ("starts = 2", "seed = 0", "seed must be above zero"),
        ("starts = 2", "seed = 2147483648", "seed must be at most 2147483647"),
    ],
)
def test_mistakes_are_explained(
    prepared: Path, tmp_path: Path, old: str, new: str, message: str
) -> None:
    path = write_config(prepared, tmp_path)
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError, match=message):
        load_dynamics_config(path)


def test_a_run_finishes_on_the_cpu_platform(prepared: Path, tmp_path: Path) -> None:
    # The other tests use the Reference platform, which repeats a run exactly.
    path = write_config(prepared, tmp_path)
    text = path.read_text()
    assert 'platform = "Reference"' in text
    path.write_text(text.replace('platform = "Reference"', 'platform = "CPU"'))
    config = load_dynamics_config(path)
    files = run_dynamics(config)
    assert [file.name for file in files] == [f"frames-0000{i}.dcd" for i in (1, 2, 3)]
    assert (config.output / "config.toml").exists()
