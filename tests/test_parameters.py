"""Tests for the download of parameter files for DFTB3."""

import gzip
import io
import json
import shutil
import sys
import tarfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import pytest

from bathforge import parameters
from bathforge.__main__ import main
from bathforge.parameters import CITATIONS, ParameterSet, fetch_parameters

GENERAL = {
    "README": b"general",
    "skfiles/C-C.skf": b"general C-C",
    "skfiles/C-H.skf": b"general C-H",
    "extras/wfc.hsd": b"not a parameter file",
}
# This name would leave the directory if it were used as it is.
BETTER = {"../../../C-C.skf": b"better C-C"}
# This is what ``sha256sum *.skf | sha256sum`` printed for the two files to keep.
CHECKSUM = "779f0304efdb0d21925fca885e7d7b4d66177c01d79601e8b0c97d8a42d2b6c2"


def write_archive(path: Path, files: Mapping[str, bytes]) -> None:
    """Write an archive like those of GitHub, with everything in one folder."""
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(f"set-c5e165c/{name}")
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))


def cut(path: Path, size: int) -> None:
    """Keep only the start of an archive."""
    # Without compression, the result does not depend on the version of zlib.
    path.write_bytes(gzip.decompress(path.read_bytes())[:size])


@pytest.fixture
def archives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Use a small set instead of the default one, and return its archives."""
    paths = [tmp_path / "general.tar.gz", tmp_path / "better.tar.gz"]
    for path, files in zip(paths, (GENERAL, BETTER), strict=True):
        write_archive(path, files)
    names = ("general-1", "better-2")
    urls = {name: path.as_uri() for name, path in zip(names, paths, strict=True)}
    small = {"3ob-freq": ParameterSet(urls, CHECKSUM)}
    monkeypatch.setattr(parameters, "PARAMETER_SETS", small)
    return paths


def test_a_set_is_downloaded_once(
    archives: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = tmp_path / "new" / "parameters"
    assert main(["parameters", str(directory)]) == 0
    printed = capsys.readouterr().out
    assert f"{directory} holds general-1 with better-2" in printed
    assert all(paper in printed for paper in CITATIONS.values())
    files = {path.name: path.read_bytes() for path in directory.iterdir()}
    source = json.loads(files.pop("source.json"))
    assert files == {"C-C.skf": b"better C-C", "C-H.skf": b"general C-H"}
    assert source["archives"]["better-2"] == archives[1].as_uri()
    assert source["checksum"] == CHECKSUM

    for path in archives:
        path.unlink()
    assert fetch_parameters(directory) == source
    assert [path.name for path in tmp_path.iterdir()] == ["new"]


def test_the_copy_in_the_conda_environment_is_the_real_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Any attempt to download something would fail.
    monkeypatch.setattr(parameters, "urlopen", None)
    record = fetch_parameters(f"{sys.prefix}/dat/slko/3ob-3-1", "3ob")
    assert list(record["archives"]) == ["3ob-3-1"]


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (Path.unlink, "cannot download"),
        # The header of the second file starts at 1024, and its content at 1536.
        (lambda path: cut(path, 1300), "3ob-freq are incomplete or have changed"),
        (lambda path: cut(path, 1540), "cannot download"),
        (lambda path: path.write_text("<html>Sorry</html>"), "cannot download"),
        (lambda path: write_archive(path, {}), "incomplete or have changed"),
        (lambda path: write_archive(path, BETTER), "incomplete or have changed"),
    ],
    ids=["missing", "cut in header", "cut in file", "web page", "empty", "other"],
)
def test_a_damaged_download_leaves_nothing_behind(
    archives: list[Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    damage: Callable[[Path], object],
    message: str,
) -> None:
    damage(archives[0])
    before = sorted(tmp_path.iterdir())
    assert main(["parameters", str(tmp_path / "parameters")]) == 1
    assert message in capsys.readouterr().err
    assert sorted(tmp_path.iterdir()) == before


@pytest.mark.usefixtures("archives")
def test_nothing_that_exists_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full, empty = tmp_path / "full", tmp_path / "empty"
    full.mkdir()
    empty.mkdir()
    monkeypatch.chdir(empty)
    notes = full / "notes.txt"
    notes.write_text("mine")
    for path in (full, notes, empty, Path()):
        with pytest.raises(ValueError, match="choose a new directory"):
            fetch_parameters(path)
    assert [path.read_text() for path in full.iterdir()] == ["mine"]

    changed = tmp_path / "changed"
    fetch_parameters(changed)
    (changed / "C-H.skf").write_text("mine")
    with pytest.raises(ValueError, match="does not hold 3ob-freq"):
        fetch_parameters(changed)
    assert (changed / "C-H.skf").read_text() == "mine"
    with pytest.raises(ValueError, match="'mio'; choose one of: 3ob-freq"):
        fetch_parameters(tmp_path / "new", "mio")


@pytest.mark.usefixtures("archives")
def test_another_process_can_finish_the_same_download_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, directory = tmp_path / "first", tmp_path / "parameters"
    record = fetch_parameters(first)

    def overtaken(url: str, timeout: float) -> Any:
        """Open an address after the other process has finished."""
        shutil.copytree(first, directory, dirs_exist_ok=True)
        return urlopen(url, timeout=timeout)  # noqa: S310

    monkeypatch.setattr(parameters, "urlopen", overtaken)
    before = len(list(tmp_path.iterdir()))
    assert fetch_parameters(directory) == record
    assert len(list(tmp_path.iterdir())) == before + 1
