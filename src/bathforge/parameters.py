"""Parameter files for DFTB3, downloaded from their authors when they are needed.

DFTB+ reads one file for each pair of elements. bathforge does not contain any, because
they have another licence (CC BY-SA 4.0). `fetch_parameters` downloads a fixed version,
compares it with a checksum and returns a record for the metadata of a run::

    record = fetch_parameters("parameters")
    settings = {"method": "DFTB3", "parameters": record}
    job = FrameJob("run1", sites, times, Path("parts"), settings)

In the input of DFTB+, these files need ``Prefix = "parameters/"``, ``Separator = "-"``
and ``Suffix = ".skf"``.

There are two sets, for the elements in `CITATIONS`. ``3ob`` is for general use.
``3ob-freq`` has other files for C-C, C-N and C-O. They improve the frequencies of
vibrations, which matter for J(w), but give less accurate energies.
"""

import hashlib
import tarfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Final
from urllib.request import urlopen

from ._files import atomic_output, json_text
from .provenance import checksum

_TIMEOUT = 60.0
_ARCHIVE = "https://codeload.github.com/dftbparams/{}/tar.gz/{}"
"""Address of all files at one commit of a repository on GitHub."""


@dataclass(frozen=True)
class ParameterSet:
    """Files of a fixed version, from one or more archives.

    Attributes:
        archives: Address of each archive, by the name and version of its files. A later
            archive replaces files of the ones before it.
        checksum: What ``sha256sum *.skf | sha256sum`` prints for the files.
    """

    archives: Mapping[str, str]
    checksum: str


_GENERAL = _ARCHIVE.format("3ob", "c5e165cb65f80f6b4e054c99e3f770ac3b8a4ecc")
_FREQUENCIES = _ARCHIVE.format("3ob-freq", "387c0de28b79b995885802ad0eef9a5bbb1b2c73")
PARAMETER_SETS: Final[Mapping[str, ParameterSet]] = MappingProxyType(
    {
        "3ob": ParameterSet(
            {"3ob-3-1": _GENERAL},
            "c8ca1daa3453167ee0439444e2217bb3fec78530baed461709efeff6af61bfc9",
        ),
        "3ob-freq": ParameterSet(
            {"3ob-3-1": _GENERAL, "3ob-freq-1-2": _FREQUENCIES},
            "eec8357b042a0e619ad046ae35997c82d215c1d341434f52c4ba584b91d55a49",
        ),
    }
)
"""The sets that `fetch_parameters` can download."""

CITATIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "C, H, N, O": "Gaus, Goez and Elstner, J. Chem. Theory Comput. 9, 338 (2013), "
        "https://doi.org/10.1021/ct300849w",
        "P, S": "Gaus, Lu, Elstner and Cui, J. Chem. Theory Comput. 10, 1518 (2014), "
        "https://doi.org/10.1021/ct401002w",
        "Mg, Zn": "Lu, Gaus, Elstner and Cui, J. Phys. Chem. B 119, 1062 (2015), "
        "https://doi.org/10.1021/jp506557r",
        "Br, Ca, Cl, F, I, K, Na": "Kubillus, Kubař, Gaus, Řezáč and Elstner, "
        "J. Chem. Theory Comput. 11, 332 (2015), https://doi.org/10.1021/ct5009137",
    }
)
"""Papers that the authors of the files want to be cited, by the elements in use."""


def fetch_parameters(directory: str | Path, name: str = "3ob-freq") -> dict[str, Any]:
    """Make sure that a directory holds a set of parameters, and describe them.

    Nothing is downloaded if the files are already there, so a computer without access
    to the internet can use a copy from another one. The Conda environment has a copy
    of ``3ob`` in ``dat/slko/3ob-3-1``.

    Args:
        directory: Directory for the files. It must be new or hold this set already.
        name: Name of the set in `PARAMETER_SETS`.

    Returns:
        The name, sources, checksum, licence and citations, to save with the results of
        a run. A download also saves them next to the files, in ``source.json``.

    Raises:
        OSError: If the download fails.
        ValueError: If the files in the directory or in the download are not this set.
    """
    if name not in PARAMETER_SETS:
        msg = f"unknown parameters {name!r}; choose one of: {', '.join(PARAMETER_SETS)}"
        raise ValueError(msg)
    chosen, directory = PARAMETER_SETS[name], Path(directory)
    record = {
        "name": name,
        "archives": dict(chosen.archives),
        "checksum": chosen.checksum,
        "licence": "CC BY-SA 4.0",
        "citations": dict(CITATIONS),
    }
    if _total(directory) == chosen.checksum:
        return record
    if directory.exists():
        # Even an empty one is not replaced, because a shell may be working in it.
        msg = f"{directory} exists but does not hold {name}; choose a new directory"
        raise ValueError(msg)
    directory.parent.mkdir(parents=True, exist_ok=True)
    try:
        with atomic_output(directory) as pending:
            pending.mkdir()
            for url in chosen.archives.values():
                _download(url, pending)
            if (found := _total(pending)) != chosen.checksum:
                # Only the checksum shows that an archive ended between two files.
                msg = (
                    f"the files for {name} are incomplete or have changed: "
                    f"their checksum is {found}"
                )
                raise ValueError(msg)
            (pending / "source.json").write_text(json_text(record), encoding="utf-8")
    except OSError:
        # Another process may have fetched the same files in the meantime.
        if _total(directory) != chosen.checksum:
            raise
    return record


def _total(directory: Path) -> str:
    """Return one checksum for the names and contents of all parameter files."""
    files = sorted(directory.glob("*.skf"))
    lines = [f"{checksum(path)}  {path.name}\n" for path in files]
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def _download(url: str, directory: Path) -> None:
    """Save the parameter files of an archive, and leave out everything else."""
    try:
        with (
            urlopen(url, timeout=_TIMEOUT) as response,  # noqa: S310
            tarfile.open(fileobj=response, mode="r|*") as archive,
        ):
            for member in archive:
                # Without its folders, no name can point outside the directory.
                name = PurePosixPath(member.name).name
                if name.endswith(".skf") and (file := archive.extractfile(member)):
                    (directory / name).write_bytes(file.read())
    except (OSError, EOFError, HTTPException, tarfile.TarError, zlib.error) as error:
        msg = f"cannot download {url}: {error}"
        raise OSError(msg) from error
