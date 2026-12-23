"""The output directory of a stage.

``manifest.txt`` lists the files of a run, so that a later run can remove them.
``config.toml`` repeats the run. It is written last, so it marks a complete run.
"""

import re
import tomllib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from ._files import write_text
from .config import StageConfig, dump_config

MANIFEST = "manifest.txt"
SAFE_NAME = re.compile(r"\w[\w.+-]*")
"""Names that are safe to use for files."""
_RECORD = "config.toml"


def check_free(directory: Path, overwrite: bool) -> None:
    """Raise an error if a directory holds results that must be kept."""
    if (directory / _RECORD).exists() and not overwrite:
        msg = f"{directory} already holds results; choose another output directory"
        raise FileExistsError(msg)


def finish_output(config: StageConfig) -> None:
    """Save the configuration, which marks the results as complete."""
    write_text(config.output / _RECORD, dump_config(config))


def analysis_sites(directory: Path) -> list[str]:
    """Read site names in order from a completed analysis, before opening any bath."""
    manifest = directory / MANIFEST
    record = directory / _RECORD
    if not manifest.is_file():
        msg = f"{directory} has no results of the analysis stage"
        raise FileNotFoundError(msg)
    if not record.is_file():
        msg = f"{directory} has incomplete results, missing {_RECORD}"
        raise FileNotFoundError(msg)
    # Check the stage without requiring an older run to use today's settings.
    with record.open("rb") as file:
        if not isinstance(tomllib.load(file).get("analysis"), dict):
            msg = f"{directory} does not hold results of the analysis stage"
            raise ValueError(msg)
    names = manifest.read_text(encoding="utf-8").splitlines()
    sites = [name.removesuffix(".csv") for name in names if name.endswith(".csv")]
    if not sites or len(sites) != len(set(sites)):
        msg = f"{manifest} must list at least one site and each site only once"
        raise ValueError(msg)
    if bad := [name for name in sites if not SAFE_NAME.fullmatch(name)]:
        msg = f"{manifest} has invalid site names: {', '.join(bad)}"
        raise ValueError(msg)
    return sites


def _previous_files(directory: Path, names: Sequence[str]) -> set[str]:
    """Identify old results and prevent collisions with unrelated files."""
    manifest = directory / MANIFEST
    previous: set[str] = set()
    if manifest.is_file():
        # An edited manifest must not reach files outside the directory.
        lines = manifest.read_text(encoding="utf-8").splitlines()
        previous = {name for name in lines if SAFE_NAME.fullmatch(name)}
    for name in names:
        if name not in previous and (directory / name).exists(follow_symlinks=False):
            msg = f"{directory / name} already exists outside the previous manifest"
            raise FileExistsError(msg)
    return previous


def _manifest(names: Sequence[str]) -> str:
    return "".join(f"{name}\n" for name in names)


def start_output(directory: Path, names: Sequence[str]) -> None:
    """Remove the files of an earlier run and record the names of the new ones.

    Files that bathforge did not write are kept. The directory no longer counts as
    complete until `finish_output` is called.
    """
    directory.mkdir(parents=True, exist_ok=True)
    previous = _previous_files(directory, names)
    (directory / _RECORD).unlink(missing_ok=True)
    for name in previous:
        (directory / name).unlink(missing_ok=True)
    write_text(directory / MANIFEST, _manifest(names))


@contextmanager
def staged_output(config: StageConfig, names: Sequence[str]) -> Iterator[Path]:
    """Write a batch of results before replacing any files from the previous run."""
    directory = config.output
    directory.mkdir(parents=True, exist_ok=True)
    previous = _previous_files(directory, names)
    with TemporaryDirectory(dir=directory) as temporary:
        pending = Path(temporary)
        yield pending
        (pending / MANIFEST).write_text(_manifest(names), encoding="utf-8")
        (pending / _RECORD).write_text(dump_config(config), encoding="utf-8")

        # Each rename is atomic. Publish the completion record only after the set.
        (directory / _RECORD).unlink(missing_ok=True)
        for name in previous.difference(names):
            (directory / name).unlink(missing_ok=True)
        for name in (MANIFEST, *names, _RECORD):
            (pending / name).replace(directory / name)
