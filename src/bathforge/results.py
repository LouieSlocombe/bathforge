"""The output directory of a stage.

``manifest.txt`` lists the files of a run, so that a later run can remove them.
``config.toml`` repeats the run. It is written last, so it marks a complete run.
"""

import re
from collections.abc import Sequence
from pathlib import Path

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


def start_output(directory: Path, names: Sequence[str]) -> None:
    """Remove the files of an earlier run and record the names of the new ones.

    Files that bathforge did not write are kept. The directory no longer counts as
    complete until `finish_output` is called.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / _RECORD).unlink(missing_ok=True)
    manifest = directory / MANIFEST
    if manifest.exists():
        for name in manifest.read_text(encoding="utf-8").splitlines():
            # An edited manifest must not reach files outside the directory.
            if SAFE_NAME.fullmatch(name):
                (directory / name).unlink(missing_ok=True)
    write_text(manifest, "".join(f"{name}\n" for name in names))
