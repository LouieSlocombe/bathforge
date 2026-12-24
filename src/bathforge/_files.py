"""Write files in one step and read them back with errors that name the file.

New files are written next to their destination, so that a rename can publish them.
"""

import json
import tomllib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


@contextmanager
def atomic_output(path: Path) -> Iterator[Path]:
    """Yield a temporary path and replace the destination only on success."""
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        yield temporary
        temporary.replace(path)


def write_text(path: Path, text: str) -> None:
    """Replace a UTF-8 file once the new text has been written in full."""
    with atomic_output(path) as temporary:
        temporary.write_text(text, encoding="utf-8")


def json_text(content: Mapping[str, Any]) -> str:
    """Return JSON that every reader accepts, which rules out NaN and infinity."""
    return json.dumps(content, indent=2, allow_nan=False) + "\n"


def read_json(path: Path) -> dict[str, Any]:
    """Read a file that holds a JSON object."""
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        msg = f"{path} is not valid JSON: {error}"
        raise ValueError(msg) from error
    if not isinstance(content, dict):
        msg = f"{path} must hold a JSON object"
        raise ValueError(msg)
    return content


def read_toml(path: Path) -> dict[str, Any]:
    """Read a TOML file."""
    try:
        with path.open("rb") as file:
            return tomllib.load(file)
    except ValueError as error:
        msg = f"{path} is not valid TOML: {error}"
        raise ValueError(msg) from error
