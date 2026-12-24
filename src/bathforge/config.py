"""Settings for each stage, read from one TOML file."""

import json
import math
import os
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any, get_args, get_origin

from ._files import read_toml
from .analysis import Settings
from .frames import is_frame_file
from .spectra import DisorderSampling, TimeGrid

_ROUNDING = 1e-9
"""Relative rounding error allowed when one time must be a multiple of another."""
_LARGEST_SEED = 2**31 - 1
"""Largest seed that OpenMM accepts."""


@dataclass(frozen=True)
class AnalysisConfig:
    """The ``[analysis]`` table of a configuration file.

    Attributes:
        files: Energy-gap files, one per trajectory. See `bathforge.series.read_gaps`.
        temperature: Temperature of the simulation in K.
        output: Directory for the results.
        unit: Energy unit used in text and ``.npy`` files. They need it, because a
            wrong guess would go unnoticed. HDF5 files hold their own unit.
        timestep: Time between frames in fs. HDF5 files do not need it, but are
            checked against it if it is given.
        time_column: Name of the column that holds times, if it is not ``time``.
        time_unit: Unit of the times in text files: ``fs``, ``ps`` or ``ns``.
        discard: Time in fs to leave out at the start of each trajectory.
        max_lag: Longest lag of C(t) in fs; by default a tenth of the shortest
            trajectory.
        window: Damping of C(t): ``none``, ``gaussian`` or ``hann``.
        correction: Quantum correction: ``harmonic`` or ``standard``.
        highest_mode: Highest vibration in the simulation, in cm^-1.
        max_missing: Largest fraction of the frames of a site that may be ``nan``. It
            holds for the snapshots as well.
        fractions: Fractions of each trajectory to repeat the analysis with, as a
            check of convergence. None by default.
        strides: Frame spacings to repeat the analysis with, as multiples of
            ``timestep``. None by default.
        snapshots: Energy-gap files with widely spaced frames of long trajectories,
            to estimate the slow disorder that J leaves out. They need the same sites,
            units and method as ``files``. See `bathforge.disorder`.
        snapshot_spacing: Time between the frames of ``snapshots`` in fs, needed under
            the same conditions as ``timestep``.
        couplings: HDF5 files with a transition dipole and couplings for each frame, to
            build the Hamiltonian of the sites. By default, any trajectories in
            ``files`` that hold both.
        drude: Number of overdamped terms to fit.
        brownian: Number of damped vibrations to fit.
        modes: Number of discrete modes to compute from the fit, which needs at
            least one term. See `bathforge.models.discretise_fit`.
    """

    files: tuple[Path, ...]
    temperature: float
    output: Path
    unit: str | None = None
    timestep: float | None = None
    time_column: str | None = None
    time_unit: str = "fs"
    discard: float = 0.0
    max_lag: float | None = None
    window: str = "gaussian"
    correction: str = "harmonic"
    highest_mode: float = Settings.highest_mode
    max_missing: float = Settings.max_missing
    fractions: tuple[float, ...] = ()
    strides: tuple[int, ...] = ()
    snapshots: tuple[Path, ...] = ()
    snapshot_spacing: float | None = None
    couplings: tuple[Path, ...] = ()
    drude: int = 0
    brownian: int = 0
    modes: int = 0

    def __post_init__(self) -> None:
        """Reject combinations that cannot work before any work is done."""
        _check_finite(self)
        if not self.files:
            msg = "files must hold at least one file name"
            raise ValueError(msg)
        if not self.snapshots and self.snapshot_spacing is not None:
            msg = "snapshot_spacing needs snapshots"
            raise ValueError(msg)
        if others := [path for path in self.couplings if not is_frame_file(path)]:
            msg = f"couplings must be HDF5 files, got {others[0].name}"
            raise ValueError(msg)
        self._check_tables()
        if any(not 0.0 < fraction < 1.0 for fraction in self.fractions):
            msg = "fractions must lie between 0 and 1"
            raise ValueError(msg)
        if any(stride <= 1 for stride in self.strides):
            msg = "strides must be 2 or more"
            raise ValueError(msg)
        if min(self.drude, self.brownian, self.modes) < 0:
            msg = "drude, brownian and modes cannot be negative"
            raise ValueError(msg)
        if self.modes and not self.drude + self.brownian:
            msg = "modes are computed from a fit; set drude or brownian as well"
            raise ValueError(msg)
        if self.correction != "harmonic" and self.drude + self.brownian:
            msg = "fits describe a harmonic bath and need correction = 'harmonic'"
            raise ValueError(msg)

    def _check_tables(self) -> None:
        """Reject text files without the settings that only HDF5 files can leave out."""
        files, snapshots = (
            [path for path in paths if not is_frame_file(path)]
            for paths in (self.files, self.snapshots)
        )
        needed = {
            "unit": files + snapshots,
            "timestep": files,
            "snapshot_spacing": snapshots,
        }
        for name, tables in needed.items():
            if tables and getattr(self, name) is None:
                msg = f"missing: {name}, which {tables[0].name} needs"
                raise ValueError(msg)
        if self.unit is not None and not needed["unit"]:
            msg = "unit has no effect, because HDF5 files hold their own; remove it"
            raise ValueError(msg)

    @property
    def settings(self) -> Settings:
        """The part that controls the transform."""
        return Settings(
            self.temperature,
            self.max_lag,
            self.window,
            self.correction,
            self.highest_mode,
            self.max_missing,
        )


@dataclass(frozen=True)
class SpectraConfig:
    """The ``[spectra]`` table of a configuration file.

    Attributes:
        baths: Directory with the results of the analysis stage.
        output: Directory for the spectra.
        hamiltonian: Hamiltonian of the coupled sites, as written by
            `bathforge.hamiltonian.write_hamiltonian`. Without it, only the spectra of
            single sites are computed.
        step: Time step in fs; see `bathforge.spectra.TimeGrid`.
        length: Total time in fs.
        broadening: Gaussian broadening of every line in cm^-1.
        samples: Number of samples of the static disorder for the coupled spectrum. By
            default there is no disorder.
        disorder: Standard deviation of each site energy in cm^-1. By default, the
            widths that the analysis saved, which need its ``snapshots`` setting.
        seed: Seed of the random numbers.
    """

    baths: Path
    output: Path
    hamiltonian: Path | None = None
    step: float = TimeGrid.step
    length: float = TimeGrid.length
    broadening: float = TimeGrid.broadening
    samples: int = 0
    disorder: tuple[float, ...] = ()
    seed: int = 0

    def __post_init__(self) -> None:
        """Reject combinations that cannot work before any work is done."""
        _check_finite(self)
        # Creating the grid checks its settings.
        _ = self.grid
        if self.samples and self.hamiltonian is None:
            msg = "samples need a hamiltonian; use broadening for single sites"
            raise ValueError(msg)
        if self.disorder and not self.samples:
            msg = "disorder is sampled; set samples as well"
            raise ValueError(msg)
        if self.samples:
            DisorderSampling(self.disorder, self.samples, self.seed)

    @property
    def grid(self) -> TimeGrid:
        """The times used for the spectra."""
        return TimeGrid(self.step, self.length, self.broadening)


@dataclass(frozen=True)
class DynamicsConfig:
    """The ``[dynamics]`` table of a configuration file. Times are in fs.

    Attributes:
        system: OpenMM system as an XML file, without a barostat.
        structure: PDB or mmCIF file with the atoms and positions. A periodic system
            also needs its box here.
        output: Directory for the results.
        temperature: Temperature in K.
        duration: Length of the production run.
        save_every: Time between saved frames.
        checkpoint_every: Time between checkpoints. An interrupted run loses at most
            this much.
        timestep: Integration step.
        friction: Friction of the thermostat in 1/ps.
        pressure: Pressure in bar, or 0 for a fixed volume. A system that is not
            periodic needs 0.
        restraints: Force constant in kJ/mol/nm^2 for each stage of the equilibration.
            They hold every heavy atom outside water and ions near its first position.
        stage_time: Length of each stage of the equilibration.
        starts: Number of structures to save as starting points for other runs. They
            are spread evenly over the production run.
        seed: Seed of the random numbers, from 1 to 2147483647.
        platform: OpenMM platform; by default the fastest.
    """

    system: Path
    structure: Path
    output: Path
    temperature: float
    duration: float
    save_every: float
    checkpoint_every: float
    timestep: float = 2.0
    friction: float = 1.0
    pressure: float = 1.0
    restraints: tuple[float, ...] = (1000.0, 300.0, 100.0, 30.0, 10.0, 0.0)
    stage_time: float = 1e5
    starts: int = 0
    seed: int = 1
    platform: str | None = None

    def __post_init__(self) -> None:
        """Reject combinations that cannot work before any work is done."""
        _check_finite(self)
        positive = ("temperature", "duration", "save_every", "checkpoint_every")
        for name in (*positive, "timestep", "stage_time", "seed"):
            if getattr(self, name) <= 0.0:
                msg = f"{name} must be above zero"
                raise ValueError(msg)
        if min(self.friction, self.pressure, self.starts, *self.restraints) < 0.0:
            msg = "friction, pressure, starts and restraints cannot be negative"
            raise ValueError(msg)
        if self.seed > _LARGEST_SEED:
            msg = f"seed must be at most {_LARGEST_SEED}"
            raise ValueError(msg)
        # Validate the integration intervals even when no starts are requested.
        _ = self.steps_per_frame, self.steps_per_stage
        if self.starts > self.chunks * self.frames_per_chunk:
            msg = f"{self.starts} starts need at least as many saved frames"
            raise ValueError(msg)

    @property
    def steps_per_frame(self) -> int:
        """Integration steps between saved frames."""
        return _multiple(self, "save_every", "timestep")

    @property
    def frames_per_chunk(self) -> int:
        """Saved frames between checkpoints."""
        return _multiple(self, "checkpoint_every", "save_every")

    @property
    def chunks(self) -> int:
        """Checkpoints in the production run."""
        return _multiple(self, "duration", "checkpoint_every")

    @property
    def steps_per_stage(self) -> int:
        """Integration steps in each stage of the equilibration."""
        return _multiple(self, "stage_time", "timestep")


def _multiple(config: DynamicsConfig, longer: str, shorter: str) -> int:
    """Return how often one time fits into another, which must be a whole number."""
    ratio = getattr(config, longer) / getattr(config, shorter)
    if (
        not math.isfinite(ratio)
        or ratio < 1.0 - _ROUNDING
        or abs(ratio - round(ratio)) > _ROUNDING * ratio
    ):
        msg = f"{longer} must be a multiple of {shorter}"
        raise ValueError(msg)
    return round(ratio)


StageConfig = AnalysisConfig | SpectraConfig | DynamicsConfig
_TABLES: dict[str, type[StageConfig]] = {
    "analysis": AnalysisConfig,
    "spectra": SpectraConfig,
    "dynamics": DynamicsConfig,
}


def _check_finite(config: StageConfig) -> None:
    """Reject non-finite scalar and array settings before doing arithmetic."""
    for field in fields(config):
        value = getattr(config, field.name)
        items = value if isinstance(value, tuple) else (value,)
        if any(isinstance(v, float) and not math.isfinite(v) for v in items):
            msg = f"{field.name} must be finite"
            raise ValueError(msg)


def table_name(kind: type) -> str:
    """Return the TOML table for a configuration class."""
    return next(name for name, cls in _TABLES.items() if issubclass(kind, cls))


def load_config(path: str | Path) -> AnalysisConfig:
    """Read and check the ``[analysis]`` table of a configuration file.

    Relative paths in the file are taken from the directory that contains it.

    Raises:
        ValueError: If a setting is missing, unknown or of the wrong type.
    """
    return _load(Path(path), AnalysisConfig)


def load_spectra_config(path: str | Path) -> SpectraConfig:
    """Read and check the ``[spectra]`` table; see `load_config`."""
    return _load(Path(path), SpectraConfig)


def load_dynamics_config(path: str | Path) -> DynamicsConfig:
    """Read and check the ``[dynamics]`` table; see `load_config`."""
    return _load(Path(path), DynamicsConfig)


def dump_config(config: StageConfig) -> str:
    """Return a TOML file that reproduces ``config``, with absolute paths."""
    lines = [f"[{table_name(type(config))}]"]
    for item in fields(config):
        value = getattr(config, item.name)
        if value is None:
            continue
        # Strings, finite numbers and arrays of them look the same in JSON and TOML.
        encoded = json.dumps(value, default=os.fspath, ensure_ascii=False)
        lines.append(f"{item.name} = {encoded}")
    return "\n".join(lines) + "\n"


def _load[Config: StageConfig](path: Path, kind: type[Config]) -> Config:
    """Read one table of a configuration file, and check the others as well."""
    document = read_toml(path)
    if unknown := [name for name in document if name not in _TABLES]:
        msg = f"{path} has an unknown table or setting: {', '.join(unknown)}"
        raise ValueError(msg)
    requested = None
    outputs: dict[Path, str] = {}
    for name, table in document.items():
        config = _read_table(path, name, table)
        # Every stage keeps a record of the files in its own directory.
        if (other := outputs.setdefault(config.output.resolve(), name)) != name:
            msg = f"{path}: [{name}] needs a different directory from [{other}]"
            raise ValueError(msg)
        if isinstance(config, kind):
            requested = config
    if requested is None:
        msg = f"{path} has no [{table_name(kind)}] table"
        raise ValueError(msg)
    return requested


def _read_table(path: Path, name: str, table: object) -> StageConfig:
    """Turn a table into a configuration object of the given kind."""
    if not isinstance(table, dict):
        msg = f"{path} must have a table [{name}], not a setting"
        raise ValueError(msg)
    kind = _TABLES[name]
    settings = {field.name: field for field in fields(kind)}
    required = {key for key, field in settings.items() if field.default is MISSING}
    if missing := required - table.keys():
        msg = f"{path} is missing: {', '.join(sorted(missing))}"
        raise ValueError(msg)
    base = path.parent.resolve()
    values: dict[str, Any] = {}
    for key, value in table.items():
        if key not in settings:
            msg = f"{path} has an unknown setting: {key}"
            raise ValueError(msg)
        try:
            values[key] = _convert(value, settings[key].type, base)
        except TypeError as error:
            msg = f"{path} has the wrong type of value for {key}: {value!r}"
            raise ValueError(msg) from error
    return kind(**values)


def _convert(value: object, hint: object, base: Path) -> object:
    """Check a TOML value against a field type, resolving paths and arrays."""
    parts = get_args(hint)
    if get_origin(hint) is tuple:
        if not isinstance(value, list):
            raise TypeError
        return tuple(_convert(entry, parts[0], base) for entry in value)

    accepted = parts or (hint,)
    if Path in accepted and isinstance(value, str):
        return base / value
    # Match exact types so TOML booleans cannot pass as integers.
    if type(value) in accepted or (type(value) is int and float in accepted):
        return value
    raise TypeError
