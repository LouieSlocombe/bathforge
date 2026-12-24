"""Classical molecular dynamics with OpenMM.

The production run is split into chunks that end with a checkpoint. Each chunk has its
own files, and its checkpoint replaces the last one only when those files are complete.
After an interruption, the unfinished chunk is repeated from the last checkpoint, so no
frame is lost or saved twice. The files of the finished chunks must still be there.

A failed force calculation is such an interruption as well, because the next step needs
its result. The error then says which frame the run was working on.
"""

import csv
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import openmm
from openmm import app, unit

from ._files import atomic_output, json_text, read_json, write_text
from .config import DynamicsConfig, dump_config
from .provenance import provenance
from .results import RUN, Output, finished_files

if TYPE_CHECKING:
    from .series import FloatArray

_CHECKPOINT = "checkpoint-{:05d}.chk"
_RESTRAINT = "restraint"
_WATER = frozenset({"HOH", "WAT", "TIP3", "SOL", "H2O"})
_COLUMNS = ("time_fs", "potential_kJ_mol", "temperature_K", "volume_nm3")
_DCD_HEADER = 276
"""Size in bytes of the header that OpenMM writes in front of the frames."""


def run_dynamics(config: DynamicsConfig, *, overwrite: bool = False) -> list[Path]:
    """Equilibrate a system, run production dynamics and save frames.

    The output directory gets ``frames-<n>.dcd`` and ``log-<n>.csv`` for each chunk of
    the production run, ``equilibration.csv``, and ``start-<n>.cif`` for each starting
    structure. Molecules are not wrapped into the periodic box. ``run.json`` records
    the software and inputs of every session that worked on the run, and the size in
    bytes of each finished file.

    A run that was interrupted continues from its last checkpoint. This needs the same
    settings and input files, OpenMM version and type of hardware, and every file that
    was finished before. An interrupted equilibration starts again. OpenMM checkpoints
    leave out the random numbers of the barostat, so at constant pressure the frames
    after an interruption differ from those of a run without one. Both sample the same
    ensemble.

    Args:
        config: What to run.
        overwrite: Discard an earlier run in the output directory, finished or not.

    Returns:
        The trajectory files in order.
    """
    inputs = [config.system, config.structure]
    output = Output(config, _file_names(config), inputs, overwrite)
    output.check()
    session = provenance(inputs, ["numpy", "openmm"])
    # OpenMM checkpoints do not say which run they belong to, so run.json does.
    identity = {"config": dump_config(config), "inputs": session["inputs"]}
    simulation = _create_simulation(config)
    freedom = _degrees_of_freedom(simulation.system)
    done = None if overwrite else _finished_chunks(config.output)
    if done is None:
        if not overwrite and any(config.output.glob("frames-*.dcd")):
            msg = (
                f"{config.output} has trajectories but no checkpoint to continue from; "
                "choose another output directory"
            )
            raise FileExistsError(msg)
        output.start()
        saved = {**identity, "sessions": [session], "chunks": []}
        write_text(config.output / RUN, json_text(saved))
        _equilibrate(simulation, config, freedom)
        _finish_chunk(simulation, config, saved, 0)
        done = 0
    else:
        saved = _resume(simulation, config, identity, done)
        saved["sessions"].append(session)
        write_text(config.output / RUN, json_text(saved))
    simulation.context.setParameter(_RESTRAINT, 0.0)
    starts = start_frames(config)
    for chunk in range(done + 1, config.chunks + 1):
        _run_chunk(simulation, config, chunk, freedom, starts)
        _finish_chunk(simulation, config, saved, chunk)
    _check_files(config.output, saved["chunks"])
    output.finish()
    return [
        config.output / f"frames-{chunk:05d}.dcd"
        for chunk in range(1, config.chunks + 1)
    ]


def read_trajectory(
    directory: str | Path, atoms: Sequence[int] | None = None
) -> tuple[FloatArray, FloatArray]:
    """Read the frames of a finished run, for calculations along the trajectory.

    Molecules are whole, because a run does not wrap them into the periodic box.

    Args:
        directory: Output directory of the run.
        atoms: Indices of the atoms to read, counted from 0. By default all of them,
            which can need a lot of memory.

    Returns:
        The time of each frame in fs, and the positions in angstrom by frame, atom and
        direction.
    """
    directory = Path(directory)
    names = finished_files(directory, "dynamics")
    _check_files(directory, read_json(directory / RUN).get("chunks", []))
    logs = [directory / name for name in names if name.startswith("log-")]
    times = [np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)[:, 0] for p in logs]
    frames = [directory / name for name in names if name.startswith("frames-")]
    return np.concatenate(times), np.concatenate([_read_dcd(p, atoms) for p in frames])


def restrained_atoms(topology: app.Topology) -> list[int]:
    """Return the indices of the heavy atoms outside water and ions."""
    return [
        atom.index
        for residue in topology.residues()
        if residue.name not in _WATER and len(list(residue.atoms())) > 1
        for atom in residue.atoms()
        if atom.element is not None and atom.element is not app.element.hydrogen
    ]


def start_frames(config: DynamicsConfig) -> dict[int, int]:
    """Return which saved frames become starting structures.

    Both frames and structures are counted from 1. The structures are as far apart as
    possible, and the last one is the last frame. Whether that is far enough for them
    to be independent depends on the system.
    """
    frames = config.chunks * config.frames_per_chunk
    return {
        round(index * frames / config.starts): index
        for index in range(1, config.starts + 1)
    }


def _file_names(config: DynamicsConfig) -> list[str]:
    """List every file that a run can leave behind."""
    chunks = range(1, config.chunks + 1)
    return [
        RUN,
        "equilibration.csv",
        _CHECKPOINT.format(0),
        *(_CHECKPOINT.format(chunk) for chunk in chunks),
        *(f"frames-{chunk:05d}.dcd" for chunk in chunks),
        *(f"log-{chunk:05d}.csv" for chunk in chunks),
        *(f"start-{index}.cif" for index in range(1, config.starts + 1)),
    ]


def _chunk_files(config: DynamicsConfig, chunk: int) -> list[str]:
    """List the results of one chunk, where chunk 0 is the equilibration."""
    if not chunk:
        return ["equilibration.csv"]
    last = chunk * config.frames_per_chunk
    starts = start_frames(config).items()
    return [
        f"frames-{chunk:05d}.dcd",
        f"log-{chunk:05d}.csv",
        *(
            f"start-{index}.cif"
            for frame, index in starts
            if last - config.frames_per_chunk < frame <= last
        ),
    ]


def _create_simulation(config: DynamicsConfig) -> app.Simulation:
    """Set up the system with restraints, a thermostat and a barostat."""
    system = _read_system(config.system)
    # The type of a force is fixed, but anyone can change the name in getName().
    if any(type(force).__name__.endswith("Barostat") for force in system.getForces()):
        msg = f"{config.system} already has a barostat; set pressure instead"
        raise ValueError(msg)
    structure = _read_structure(config.structure)
    topology, positions = structure.topology, structure.positions
    if system.getNumParticles() != topology.getNumAtoms():
        msg = (
            f"{config.system} has {system.getNumParticles()} particles, but "
            f"{config.structure} has {topology.getNumAtoms()} atoms"
        )
        raise ValueError(msg)
    box = topology.getPeriodicBoxVectors()
    squared = "periodicdistance(x, y, z, x0, y0, z0)^2"
    if not system.usesPeriodicBoundaryConditions():
        if config.pressure:
            msg = f"{config.system} is not periodic, so it needs pressure = 0"
            raise ValueError(msg)
        # Ignore a box that means nothing, such as the unit cube of an NMR structure.
        topology.setPeriodicBoxVectors(None)
        squared = "((x-x0)^2 + (y-y0)^2 + (z-z0)^2)"
    elif box is None:
        msg = f"{config.system} is periodic, but {config.structure} has no periodic box"
        raise ValueError(msg)
    else:
        # OpenMM compares cutoffs with this box, which can differ in the XML file.
        system.setDefaultPeriodicBoxVectors(*box)
    restraint = openmm.CustomExternalForce(f"0.5*{_RESTRAINT}*{squared}")
    restraint.addGlobalParameter(_RESTRAINT, 0.0)
    for name in ("x0", "y0", "z0"):
        restraint.addPerParticleParameter(name)
    for atom in restrained_atoms(topology):
        restraint.addParticle(atom, positions[atom].value_in_unit(unit.nanometer))
    system.addForce(restraint)
    if config.pressure:
        barostat = openmm.MonteCarloBarostat(config.pressure, config.temperature)
        barostat.setRandomNumberSeed(config.seed)
        system.addForce(barostat)
    integrator = openmm.LangevinMiddleIntegrator(
        config.temperature, config.friction, config.timestep / 1000.0
    )
    integrator.setRandomNumberSeed(config.seed)
    try:
        platform = (
            None
            if config.platform is None
            else openmm.Platform.getPlatform(config.platform)
        )
        simulation = app.Simulation(topology, system, integrator, platform)
        simulation.context.setPositions(positions)
    except openmm.OpenMMException as error:
        msg = f"OpenMM cannot set up the simulation: {error}"
        raise ValueError(msg) from error
    return simulation


def _read_system(path: Path) -> openmm.System:
    """Read an OpenMM system from an XML file."""
    text = path.read_text(encoding="utf-8")
    try:
        system = openmm.XmlSerializer.deserialize(text)
    except (ValueError, openmm.OpenMMException) as error:
        msg = f"{path} is not an OpenMM XML file: {error}"
        raise ValueError(msg) from error
    if not isinstance(system, openmm.System):
        msg = f"{path} holds an OpenMM {type(system).__name__}, not a System"
        raise ValueError(msg)
    return system


def _read_structure(path: Path) -> app.PDBFile | app.PDBxFile:
    """Read the atoms, positions and box from a PDB or mmCIF file."""
    reader = app.PDBFile if path.suffix.lower() == ".pdb" else app.PDBxFile
    try:
        return reader(str(path))
    except Exception as error:
        # The readers of OpenMM fail in many ways, such as with an IndexError.
        msg = f"{path} is not a readable structure: {type(error).__name__}: {error}"
        raise ValueError(msg) from error


def _equilibrate(
    simulation: app.Simulation, config: DynamicsConfig, freedom: int
) -> None:
    """Minimise the energy, then release the restraints in stages."""
    context = simulation.context
    context.setParameter(_RESTRAINT, max(config.restraints, default=0.0))
    with _explained(config, "in the minimisation"):
        # OpenMM can minimise and run on without an error if the energy is not finite.
        _measure(context.getState(energy=True), 0.0, freedom)
        simulation.minimizeEnergy()
    context.setVelocitiesToTemperature(config.temperature, config.seed)
    path = config.output / "equilibration.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        table = csv.writer(file)
        table.writerow(["restraint_kJ_mol_nm2", *_COLUMNS])
        for stage, strength in enumerate(config.restraints, 1):
            context.setParameter(_RESTRAINT, strength)
            with _explained(config, f"in equilibration stage {stage}"):
                simulation.step(config.steps_per_stage)
                state = context.getState(energy=True)
            time = stage * config.stage_time
            table.writerow([strength, *_measure(state, time, freedom)])


def _run_chunk(
    simulation: app.Simulation,
    config: DynamicsConfig,
    chunk: int,
    freedom: int,
    starts: dict[int, int],
) -> None:
    """Run up to the next checkpoint and save the frames on the way."""
    frames = config.output / f"frames-{chunk:05d}.dcd"
    log = config.output / f"log-{chunk:05d}.csv"
    before = (chunk - 1) * config.frames_per_chunk
    with frames.open("wb") as binary, log.open("w", encoding="utf-8") as text:
        # Count time in frames, because long runs have more steps than DCD can hold.
        trajectory = app.DCDFile(
            binary, simulation.topology, config.save_every / 1000.0, before + 1
        )
        table = csv.writer(text, lineterminator="\n")
        table.writerow(_COLUMNS)
        for frame in range(before + 1, before + config.frames_per_chunk + 1):
            with _explained(config, f"before frame {frame}"):
                simulation.step(config.steps_per_frame)
                # Wrapping would put molecules, such as counterions, in another image.
                state = simulation.context.getState(
                    positions=True, energy=True, enforcePeriodicBox=False
                )
            positions, box = state.getPositions(), state.getPeriodicBoxVectors()
            trajectory.writeModel(positions, periodicBoxVectors=box)
            table.writerow(_measure(state, frame * config.save_every, freedom))
            if frame in starts:
                # The writer of the trajectory reads the box of the topology as well.
                topology = copy(simulation.topology)
                if topology.getPeriodicBoxVectors() is not None:
                    topology.setPeriodicBoxVectors(box)
                path = config.output / f"start-{starts[frame]}.cif"
                with path.open("w", encoding="utf-8") as file:
                    app.PDBxFile.writeFile(topology, positions, file, keepIds=True)


@contextmanager
def _explained(config: DynamicsConfig, moment: str) -> Iterator[None]:
    """Say which run failed and when, if OpenMM or a force raises an error.

    OpenMM passes on the message of an exception from a force in Python, such as a
    `bathforge.workers.EngineError`.
    """
    try:
        yield
    except openmm.OpenMMException as error:
        msg = f"the run in {config.output} failed {moment}: {error}"
        raise ValueError(msg) from error


def _degrees_of_freedom(system: openmm.System) -> int:
    """Count the degrees of freedom used to convert kinetic energy to temperature."""
    particles = range(system.getNumParticles())
    moving = sum(system.getParticleMass(i) > 0.0 * unit.dalton for i in particles)
    freedom = 3 * moving - system.getNumConstraints()
    if any(isinstance(f, openmm.CMMotionRemover) for f in system.getForces()):
        freedom -= 3
    return freedom


def _measure(state: openmm.State, time: float, freedom: int) -> list[float]:
    """Return a row of the log, and stop if the simulation has become unstable."""
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    if not math.isfinite(energy):
        msg = f"the energy is not finite after {time:g} fs; check the structure"
        raise ValueError(msg)
    kinetic = state.getKineticEnergy() / unit.MOLAR_GAS_CONSTANT_R
    volume = state.getPeriodicBoxVolume()
    return [
        time,
        energy,
        2.0 * kinetic.value_in_unit(unit.kelvin) / freedom,
        volume.value_in_unit(unit.nanometer**3),
    ]


def _finished_chunks(directory: Path) -> int | None:
    """Return the number of the last checkpoint, or ``None`` if there is none."""
    numbers = []
    for path in directory.glob("checkpoint-*.chk"):
        label = path.stem.removeprefix("checkpoint-")
        if label.isdecimal() and path.name == _CHECKPOINT.format(int(label)):
            numbers.append(int(label))
    return max(numbers, default=None)


def _resume(
    simulation: app.Simulation,
    config: DynamicsConfig,
    identity: dict[str, Any],
    done: int,
) -> dict[str, Any]:
    """Load the last checkpoint of a run, if its record and its files allow that."""
    record = config.output / RUN
    saved = read_json(record)
    if any(saved.get(key) != value for key, value in identity.items()):
        msg = (
            f"{config.output} holds an unfinished run with other settings or "
            "inputs; choose another output directory"
        )
        raise ValueError(msg)
    if done > config.chunks:
        msg = f"checkpoint {done} is past the end of this {config.chunks}-chunk run"
        raise ValueError(msg)
    if "chunks" not in saved:
        # Earlier versions did not record sizes, so only a missing file is noticed.
        saved["chunks"] = [_file_sizes(config, chunk) for chunk in range(done + 1)]
    # The interruption can come between the record of a chunk and its checkpoint.
    del saved["chunks"][done + 1 :]
    if len(saved["chunks"]) <= done:
        msg = f"{record} does not describe the files up to checkpoint {done}"
        raise ValueError(msg)
    _check_files(config.output, saved["chunks"])
    _load_checkpoint(simulation, config.output / _CHECKPOINT.format(done))
    return saved


def _file_sizes(config: DynamicsConfig, chunk: int) -> dict[str, int]:
    """Return the size in bytes of each file of a chunk."""
    names = _chunk_files(config, chunk)
    return {name: (config.output / name).stat().st_size for name in names}


def _check_files(directory: Path, chunks: list[dict[str, int]]) -> None:
    """Raise an error unless every file of the finished chunks is still complete."""
    for sizes in chunks:
        for name, size in sizes.items():
            path = directory / name
            found = path.stat().st_size if path.is_file() else None
            if found != size:
                state = "missing" if found is None else f"{found} bytes, not {size}"
                msg = f"{path} is {state}; restore this finished file to continue"
                raise ValueError(msg)


def _finish_chunk(
    simulation: app.Simulation,
    config: DynamicsConfig,
    saved: dict[str, Any],
    chunk: int,
) -> None:
    """Record the files of a chunk before the checkpoint that follows them."""
    saved["chunks"].append(_file_sizes(config, chunk))
    write_text(config.output / RUN, json_text(saved))
    _save_checkpoint(simulation, config.output, chunk)


def _save_checkpoint(simulation: app.Simulation, directory: Path, chunk: int) -> None:
    """Save a checkpoint, then remove the one before it."""
    path = directory / _CHECKPOINT.format(chunk)
    with atomic_output(path) as temporary:
        temporary.write_bytes(simulation.context.createCheckpoint())
    if chunk:
        (directory / _CHECKPOINT.format(chunk - 1)).unlink(missing_ok=True)


def _load_checkpoint(simulation: app.Simulation, path: Path) -> None:
    """Restore positions, velocities, box and random numbers."""
    try:
        simulation.context.loadCheckpoint(path.read_bytes())
    except openmm.OpenMMException as error:
        msg = (
            f"{path} cannot be used here ({error}). A checkpoint needs the same OpenMM "
            "version, platform and type of hardware"
        )
        raise ValueError(msg) from error


def _read_dcd(path: Path, atoms: Sequence[int] | None) -> FloatArray:
    """Return the positions in a trajectory that OpenMM wrote, in angstrom."""
    header = np.fromfile(path, "<i4", _DCD_HEADER // 4)
    frames, has_box, count = header[2], header[12], header[67]
    # Every record starts and ends with its size.
    box = [("", "<i4"), ("box", "<f8", 6), ("", "<i4")] if has_box else []
    axes = [
        field
        for axis in "xyz"
        for field in (("", "<i4"), (axis, "<f4", count), ("", "<i4"))
    ]
    layout = np.dtype([*box, *axes])
    data = np.memmap(path, layout, "r", _DCD_HEADER, (frames,))
    chosen = slice(None) if atoms is None else list(atoms)
    return np.stack([data[axis][:, chosen] for axis in "xyz"], axis=2, dtype=np.float64)
