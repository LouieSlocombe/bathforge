"""The output directory of a stage.

``manifest.txt`` lists the files of a run, so that a later run can remove them.
``config.toml`` repeats the run. It is written last, so it marks a complete run.
"""

import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from ._files import read_toml, write_text
from .config import StageConfig, dump_config, table_name

MANIFEST = "manifest.txt"
RUN = "run.json"
"""Record of a dynamics run, which lets it continue after an interruption."""
SAFE_NAME = re.compile(r"\w[\w.+-]*")
"""Names that are safe to use for files."""
_RECORD = "config.toml"


@dataclass(frozen=True)
class Output:
    """The files that one run of a stage reads and writes.

    Attributes:
        config: Settings of the run, which include its output directory.
        names: Names of the files that the run writes there.
        inputs: Files that the run reads.
        overwrite: Whether the results of an earlier run may be replaced.
    """

    config: StageConfig
    names: Sequence[str]
    inputs: Sequence[Path]
    overwrite: bool = False

    def check(self) -> set[str]:
        """Make sure that this run cannot destroy any other data.

        Call this before any expensive work. `start` and `staged` call it once more
        before they remove anything, because the directory can change in the meantime.

        Returns:
            The files of an earlier run, which can be removed.

        Raises:
            FileExistsError: If the directory holds results that must be kept, an input
                of this run, or files with the same names that bathforge did not write.
        """
        directory = self.config.output
        previous = _listed_files(directory)
        inputs = {_identity(path) for path in self.inputs}
        for name in sorted(previous.union(self.names, (MANIFEST, _RECORD))):
            path = directory / name
            # Compare the files themselves, because a link can give them two names.
            if path.exists() and _identity(path) in inputs:
                msg = f"{path} is an input; choose a different directory for the output"
                raise FileExistsError(msg)
        self._check_record(bool(previous))
        # An unfinished dynamics run has no record yet, but can hold weeks of work.
        if previous and (RUN in previous) != (RUN in self.names):
            msg = f"{directory} holds a run of another stage; choose another directory"
            raise FileExistsError(msg)
        for name in self.names:
            path = directory / name
            if name not in previous and path.exists(follow_symlinks=False):
                msg = f"{path} already exists outside the previous manifest"
                raise FileExistsError(msg)
        others = sorted(previous.difference(self.names))
        others = [name for name in others if (directory / name).exists()]
        if others and not self.overwrite:
            msg = (
                f"{directory} holds files of another run that did not finish, such as "
                f"{others[0]}; choose another output directory"
            )
            raise FileExistsError(msg)
        return previous

    def _check_record(self, listed: bool) -> None:
        """Only let a finished run of the same stage be replaced, and only if asked."""
        directory = self.config.output
        record = directory / _RECORD
        if not record.exists(follow_symlinks=False):
            return
        stage = table_name(type(self.config))
        if not listed or list(read_toml(record)) != [stage]:
            msg = (
                f"{record} is not the record of an earlier run of the {stage} stage; "
                "choose another output directory"
            )
            raise FileExistsError(msg)
        if not self.overwrite:
            msg = f"{directory} already holds results; choose another output directory"
            raise FileExistsError(msg)

    def start(self) -> None:
        """Remove the files of an earlier run and record the names of the new ones.

        This suits a run that writes its results one by one. The directory does not
        count as complete until `finish` is called.
        """
        directory = self.config.output
        previous = self.check()
        directory.mkdir(parents=True, exist_ok=True)
        (directory / _RECORD).unlink(missing_ok=True)
        for name in previous:
            (directory / name).unlink(missing_ok=True)
        write_text(directory / MANIFEST, _manifest(self.names))

    def finish(self) -> None:
        """Save the configuration, which marks the results as complete."""
        write_text(self.config.output / _RECORD, dump_config(self.config))

    @contextmanager
    def staged(self) -> Iterator[Path]:
        """Write all results to a temporary directory, then replace the earlier ones."""
        directory = self.config.output
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as temporary:
            pending = Path(temporary)
            yield pending
            (pending / MANIFEST).write_text(_manifest(self.names), encoding="utf-8")
            (pending / _RECORD).write_text(dump_config(self.config), encoding="utf-8")

            previous = self.check()
            # Each rename is atomic. Publish the completion record only after the set.
            (directory / _RECORD).unlink(missing_ok=True)
            for name in previous.difference(self.names):
                (directory / name).unlink(missing_ok=True)
            for name in (MANIFEST, *self.names, _RECORD):
                (pending / name).replace(directory / name)


def finished_files(directory: Path, stage: str) -> list[str]:
    """Return the names of the files of a finished run, in the order of the manifest.

    Raises:
        FileNotFoundError: If the directory has no results, or an unfinished run.
        ValueError: If the results are those of another stage.
    """
    manifest = directory / MANIFEST
    record = directory / _RECORD
    if not manifest.is_file():
        msg = f"{directory} has no results of the {stage} stage"
        raise FileNotFoundError(msg)
    if not record.is_file():
        msg = f"{directory} has incomplete results, missing {_RECORD}"
        raise FileNotFoundError(msg)
    # Check the stage without requiring an older run to use today's settings.
    if not isinstance(read_toml(record).get(stage), dict):
        msg = f"{directory} does not hold results of the {stage} stage"
        raise ValueError(msg)
    return manifest.read_text(encoding="utf-8").splitlines()


def analysis_sites(directory: Path) -> list[str]:
    """Read site names in order from a completed analysis, before opening any bath."""
    names = finished_files(directory, "analysis")
    manifest = directory / MANIFEST
    sites = [name.removesuffix(".csv") for name in names if name.endswith(".csv")]
    if not sites or len(sites) != len(set(sites)):
        msg = f"{manifest} must list at least one site and each site only once"
        raise ValueError(msg)
    if bad := [name for name in sites if not SAFE_NAME.fullmatch(name)]:
        msg = f"{manifest} has invalid site names: {', '.join(bad)}"
        raise ValueError(msg)
    files = [f"{name}{suffix}" for name in sites for suffix in (".csv", ".json")]
    if missing := [name for name in files if not (directory / name).is_file()]:
        msg = f"{directory} has incomplete results, missing {', '.join(missing)}"
        raise FileNotFoundError(msg)
    return sites


def _listed_files(directory: Path) -> set[str]:
    """Return the names that an earlier run listed in its manifest."""
    manifest = directory / MANIFEST
    if not manifest.is_file():
        return set()
    # An edited manifest must not reach files outside the directory.
    lines = manifest.read_text(encoding="utf-8", errors="replace").splitlines()
    names = {name for name in lines if SAFE_NAME.fullmatch(name)}
    # Another program could list data here. Bathforge describes its results in JSON.
    sites = {name.removesuffix(".csv") for name in names if name.endswith(".csv")}
    described = bool(sites) and all(f"{site}.json" in names for site in sites)
    if RUN not in names and not described:
        msg = (
            f"{manifest} does not list results of bathforge; choose another output "
            "directory"
        )
        raise FileExistsError(msg)
    return names


def _identity(path: Path) -> tuple[int, int]:
    """Return numbers that identify a file, whichever path leads to it."""
    status = path.stat()
    return status.st_dev, status.st_ino


def _manifest(names: Sequence[str]) -> str:
    return "".join(f"{name}\n" for name in names)
