"""Settings for each stage, read from one TOML file."""

import dataclasses
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .analysis import Settings


@dataclass(frozen=True)
class AnalysisConfig:
    """The ``[analysis]`` table of a configuration file.

    Attributes:
        files: Energy-gap files, one per trajectory. See `bathforge.series.read_gaps`.
        unit: Energy unit used in the files. It has no default, because a wrong guess
            would go unnoticed.
        timestep: Time between frames in fs.
        temperature: Temperature of the simulation in K.
        output: Directory for the results.
        time_column: Name of the column that holds times, if it is not ``time``.
        time_unit: Unit of the times in the files: ``fs``, ``ps`` or ``ns``.
        discard: Time in fs to leave out at the start of each trajectory.
        max_lag: Longest lag of C(t) in fs; by default a tenth of the shortest
            trajectory.
        window: Damping of C(t): ``none``, ``gaussian`` or ``hann``.
        correction: Quantum correction: ``harmonic`` or ``standard``.
        highest_mode: Highest vibration in the simulation, in cm^-1.
        max_missing: Largest fraction of the frames of a site that may be ``nan``.
        fractions: Fractions of each trajectory to repeat the analysis with, as a
            check of convergence. None by default.
        strides: Frame spacings to repeat the analysis with, as multiples of
            ``timestep``. None by default.
        drude: Number of overdamped terms to fit.
        brownian: Number of damped vibrations to fit.
        modes: Number of discrete modes to compute from the fit, which needs at
            least one term.
    """

    files: tuple[Path, ...]
    unit: str
    timestep: float
    temperature: float
    output: Path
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
    drude: int = 0
    brownian: int = 0
    modes: int = 0

    def __post_init__(self) -> None:
        """Reject combinations that cannot work before any work is done."""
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


_TYPES: dict[str, type | tuple[type, ...]] = {
    "files": list,
    "fractions": list,
    "strides": list,
    "timestep": (int, float),
    "temperature": (int, float),
    "output": str,
    "unit": str,
    "time_column": str,
    "time_unit": str,
    "discard": (int, float),
    "max_lag": (int, float),
    "window": str,
    "correction": str,
    "highest_mode": (int, float),
    "max_missing": (int, float),
    "drude": int,
    "brownian": int,
    "modes": int,
}
_ENTRIES: dict[str, type | tuple[type, ...]] = {
    "files": str,
    "fractions": (int, float),
    "strides": int,
}


def load_config(path: str | Path) -> AnalysisConfig:
    """Read and check a configuration file.

    Relative paths in the file are taken from the directory that contains it.

    Raises:
        ValueError: If a setting is missing, unknown or of the wrong type.
    """
    path = Path(path)
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        msg = f"{path} is not valid TOML: {error}"
        raise ValueError(msg) from error
    unknown = set(document) - {"analysis"}
    table = document.get("analysis")
    if unknown or not isinstance(table, dict):
        msg = f"{path} must have one table, [analysis]"
        raise ValueError(msg)
    fields = dataclasses.fields(AnalysisConfig)
    required = {f.name for f in fields if f.default is dataclasses.MISSING}
    if missing := required - set(table):
        msg = f"{path} is missing: {', '.join(sorted(missing))}"
        raise ValueError(msg)
    for key, value in table.items():
        if key not in _TYPES:
            msg = f"{path} has an unknown setting: {key}"
            raise ValueError(msg)
        if not isinstance(value, _TYPES[key]) or isinstance(value, bool):
            msg = f"{path} has the wrong type of value for {key}: {value!r}"
            raise ValueError(msg)
        if isinstance(value, list) and not all(
            isinstance(entry, _ENTRIES[key]) and not isinstance(entry, bool)
            for entry in value
        ):
            msg = f"{path} has the wrong type of entry in {key}: {value!r}"
            raise ValueError(msg)
    if not table["files"]:
        msg = f"{path} needs a list of file names in files"
        raise ValueError(msg)
    values: dict[str, Any] = {
        key: tuple(value) if isinstance(value, list) else value
        for key, value in table.items()
    }
    base = path.parent.resolve()
    values["files"] = tuple(base / name for name in table["files"])
    values["output"] = base / table["output"]
    return AnalysisConfig(**values)


def dump_config(config: AnalysisConfig) -> str:
    """Return a TOML file that reproduces ``config``, with absolute paths."""
    lines = ["[analysis]"]
    for item in dataclasses.fields(config):
        value = getattr(config, item.name)
        if value is None:
            continue
        if isinstance(value, Path):
            value = str(value)
        elif isinstance(value, tuple):
            value = [
                str(entry) if isinstance(entry, Path) else entry for entry in value
            ]
        # Strings, numbers and lists of them look the same in JSON and TOML.
        lines.append(f"{item.name} = {json.dumps(value, ensure_ascii=False)}")
    return "\n".join(lines) + "\n"
