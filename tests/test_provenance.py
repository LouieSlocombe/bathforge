"""Tests for the record of the code and inputs behind a result."""

import hashlib
import shutil
import subprocess
import warnings
from pathlib import Path

import pytest

from bathforge.provenance import (
    ResultWarning,
    code_state,
    provenance,
    recorded_warnings,
)

UNKNOWN = {"commit": None, "modified": None}


def git(directory: Path, *arguments: str) -> str:
    """Run git with a fixed identity and return its output."""
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    program = shutil.which("git")
    assert program is not None
    return subprocess.run(  # noqa: S603
        [program, *identity, *arguments],
        cwd=directory,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def clone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return a package directory inside a git repository with one commit."""
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)
    package = tmp_path / "clone" / "src" / "package"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    git(tmp_path / "clone", "init", "-q")
    git(package, "add", ".")
    git(package, "commit", "-q", "--no-verify", "--no-gpg-sign", "-m", "First")
    return package


def test_the_commit_and_changes_to_it_are_recorded(clone: Path) -> None:
    commit = git(clone, "rev-parse", "HEAD")
    assert code_state(clone) == {"commit": commit, "modified": False}
    (clone / "results.csv").write_text("untracked")
    assert code_state(clone) == {"commit": commit, "modified": False}
    (clone / "__init__.py").write_text("changed = True\n")
    assert code_state(clone) == {"commit": commit, "modified": True}


def test_variables_set_by_git_hooks_are_ignored(
    clone: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commit = git(clone, "rev-parse", "HEAD")
    monkeypatch.setenv("GIT_DIR", "/nowhere")
    assert code_state(clone)["commit"] == commit


def test_the_commit_of_another_project_is_not_used(clone: Path) -> None:
    installed = clone.parent / "site-packages" / "package"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("")
    assert code_state(installed) == UNKNOWN


def test_the_commit_is_unknown_without_a_clone_or_git(
    clone: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert code_state(tmp_path) == UNKNOWN
    git(clone.parents[1], "init", "-q", "empty")
    (clone.parents[1] / "empty" / "__init__.py").write_text("")
    git(clone.parents[1] / "empty", "add", ".")
    assert code_state(clone.parents[1] / "empty") == UNKNOWN
    monkeypatch.setenv("PATH", "")
    assert code_state(clone) == UNKNOWN


def test_inputs_are_identified_by_their_contents(tmp_path: Path) -> None:
    path = tmp_path / "gaps.csv"
    path.write_text("1\n2\n")
    record = provenance([path], ["numpy"])
    assert record["inputs"] == {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
    }
    assert set(record["versions"]) == {"python", "bathforge", "numpy"}
    assert set(record["code"]) == {"commit", "modified"}


def collect_three_warnings() -> list[str]:
    """Raise two warnings about a result and an unrelated one."""
    with recorded_warnings() as messages:
        for _ in range(2):
            warnings.warn("unreliable", ResultWarning, stacklevel=1)
        warnings.warn("old", DeprecationWarning, stacklevel=1)
    return messages


def test_only_warnings_about_results_are_collected() -> None:
    with pytest.warns(DeprecationWarning, match="old") as shown:
        messages = collect_three_warnings()
    assert messages == ["unreliable", "unreliable"]
    assert len(shown) == 1
