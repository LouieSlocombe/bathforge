"""Write files next to their destination so a rename can publish them in one step."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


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
