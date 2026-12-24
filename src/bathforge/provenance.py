"""Records of the code, inputs and warnings behind a result."""

import hashlib
import os
import platform
import shutil
import subprocess
import warnings
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Any

_PACKAGE = Path(__file__).parent
_TIMEOUT = 30.0


class ResultWarning(UserWarning):
    """A result may be unreliable. The message is saved with the result."""


@contextmanager
def recorded_warnings() -> Iterator[list[str]]:
    """Collect the text of each `ResultWarning` instead of showing it.

    A repeated text is listed once. The list is complete once the ``with`` block has
    ended. Other warnings are shown as usual.
    """
    messages: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResultWarning)
        yield messages
    for item in caught:
        text = str(item.message)
        if issubclass(item.category, ResultWarning):
            if text not in messages:
                messages.append(text)
        else:
            warnings.warn_explicit(
                item.message, item.category, item.filename, item.lineno
            )


def provenance(
    inputs: Iterable[Path], packages: Iterable[str] = ("numpy", "scipy")
) -> dict[str, Any]:
    """Describe the software and the input files of a run.

    Args:
        inputs: Files that the run reads. Each is identified by its SHA-256 checksum.
        packages: Installed packages that the run uses, besides bathforge.
    """
    return {
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("bathforge", *packages)},
        },
        "code": code_state(),
        "inputs": {str(path): checksum(path) for path in inputs},
    }


def checksum(path: Path) -> str:
    """Return the SHA-256 checksum of a file, without reading all of it at once."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def code_state(package: Path = _PACKAGE) -> dict[str, str | bool | None]:
    """Return the git commit of bathforge and whether its files had been changed.

    Both values are ``None`` when they are unknown, because bathforge is not running
    from a git clone or git does not work. Untracked files do not count as changes.

    Args:
        package: Directory that holds the package.
    """
    unknown: dict[str, str | bool | None] = {"commit": None, "modified": None}
    # An installed copy can sit inside the clone of another project, whose commit
    # says nothing about bathforge. Git does not track such a copy.
    if not _git(package, "ls-files", "__init__.py"):
        return unknown
    commit = _git(package, "rev-parse", "HEAD")
    changes = _git(package, "status", "--porcelain", "--untracked-files=no")
    if not commit or changes is None:
        return unknown
    return {"commit": commit, "modified": bool(changes)}


def _git(directory: Path, *arguments: str) -> str | None:
    """Return the output of a git command, or ``None`` if it fails."""
    program = shutil.which("git")
    if program is None:
        return None
    # Git sets variables such as GIT_DIR in hooks, which would select another clone.
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        result = subprocess.run(  # noqa: S603
            [program, "--no-optional-locks", *arguments],
            cwd=directory,
            env=environment,
            capture_output=True,
            check=True,
            text=True,
            timeout=_TIMEOUT,
        )
    except OSError, subprocess.SubprocessError:
        return None
    return result.stdout.strip()
