"""Tests for the output directory of a stage, and for the data it must not destroy."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from bathforge.config import (
    AnalysisConfig,
    DynamicsConfig,
    SpectraConfig,
    StageConfig,
    load_config,
)
from bathforge.results import Output

SITE = ("A.csv", "A.json")


@pytest.fixture
def config(tmp_path: Path) -> AnalysisConfig:
    """Return the settings of an analysis whose input lies next to its output."""
    source = tmp_path / "gaps.csv"
    source.write_text("measured")
    return AnalysisConfig((source,), 300.0, tmp_path / "out", unit="eV", timestep=1.0)


def publish(
    config: StageConfig,
    inputs: Sequence[Path] = (),
    names: Sequence[str] = SITE,
    *,
    overwrite: bool = False,
) -> None:
    """Write results as a stage does, without the calculation."""
    output = Output(config, names, inputs, overwrite)
    output.check()
    with output.staged() as pending:
        for name in names:
            (pending / name).write_text("result")


def contents(directory: Path) -> dict[str, str]:
    """Return the text of every file in a directory."""
    return {path.name: path.read_text() for path in directory.iterdir()}


@pytest.mark.parametrize("kind", ["result", "link to a result", "linked directory"])
def test_an_input_is_never_replaced(
    config: AnalysisConfig, tmp_path: Path, kind: str
) -> None:
    publish(config)
    source = config.output / "A.csv"
    source.write_text("measured")
    if kind == "link to a result":
        source = tmp_path / "link.csv"
        source.symlink_to(config.output / "A.csv")
    elif kind == "linked directory":
        (tmp_path / "alias").symlink_to(config.output)
        config = replace(config, output=tmp_path / "alias")
    before = contents(config.output)
    with pytest.raises(FileExistsError, match=r"A\.csv is an input; .*different"):
        publish(config, [source], overwrite=True)
    assert contents(config.output) == before
    # An input next to the results is safe.
    publish(config, config.files, overwrite=True)
    assert config.files[0].read_text() == "measured"


@pytest.mark.parametrize("overwrite", [True, False])
def test_a_configuration_written_by_hand_is_kept(
    config: AnalysisConfig, tmp_path: Path, overwrite: bool
) -> None:
    config = replace(config, output=tmp_path)
    record = tmp_path / "config.toml"
    record.write_text('[analysis]\nfiles = ["gaps.csv"]  # my note\n')
    before = contents(tmp_path)
    with pytest.raises(FileExistsError, match="not the record of an earlier run"):
        publish(config, overwrite=overwrite)
    assert contents(tmp_path) == before

    record.unlink()
    publish(config)
    # The other stages of a completed record would be lost.
    record.write_text(record.read_text() + '[spectra]\nbaths = "."\noutput = "s"\n')
    before = contents(tmp_path)
    with pytest.raises(FileExistsError, match="not the record of an earlier run"):
        publish(config, overwrite=overwrite)
    assert contents(tmp_path) == before


@pytest.mark.parametrize("overwrite", [True, False])
@pytest.mark.parametrize(
    "manifest", ["run1.csv\nrun2.csv\n", "9ae0  run1.csv\n", "run1.h5\nrun1.json\n"]
)
def test_the_manifest_of_another_program_is_not_followed(
    config: AnalysisConfig, tmp_path: Path, manifest: str, overwrite: bool
) -> None:
    for name in ("run1.csv", "run2.csv", "run1.h5", "run1.json"):
        (tmp_path / name).write_text("data")
    (tmp_path / "manifest.txt").write_text(manifest)
    before = contents(tmp_path)
    with pytest.raises(FileExistsError, match="does not list results of bathforge"):
        publish(replace(config, output=tmp_path), overwrite=overwrite)
    assert contents(tmp_path) == before


def test_only_the_same_stage_can_replace_results(
    config: AnalysisConfig, tmp_path: Path
) -> None:
    spectra = SpectraConfig(tmp_path / "baths", config.output)
    publish(spectra)
    publish(spectra, overwrite=True)
    with pytest.raises(FileExistsError, match="earlier run of the analysis stage"):
        publish(config, overwrite=True)

    # An interrupted dynamics run has no record, but its frames are valuable.
    path = tmp_path / "system"
    dynamics = DynamicsConfig(path, path, tmp_path / "md", 300.0, 1e4, 1e3, 1e4)
    Output(dynamics, ["run.json", "frames-00001.dcd"], []).start()
    frames = dynamics.output / "frames-00001.dcd"
    frames.write_text("frames")
    for overwrite in (True, False):
        with pytest.raises(FileExistsError, match="holds a run of another stage"):
            publish(replace(config, output=dynamics.output), overwrite=overwrite)
    assert frames.read_text() == "frames"


def test_an_interrupted_replacement_can_be_repeated(config: AnalysisConfig) -> None:
    publish(config)
    (config.output / "config.toml").unlink()
    with pytest.raises(FileExistsError, match=r"did not finish, such as A\.csv"):
        publish(config, names=("B.csv", "B.json"))
    publish(config, names=("B.csv", "B.json"), overwrite=True)
    assert set(contents(config.output)) == {
        "B.csv",
        "B.json",
        "config.toml",
        "manifest.txt",
    }
    # The same files can be replaced without asking, because they are incomplete.
    (config.output / "config.toml").unlink()
    publish(config, names=("B.csv", "B.json"))


def test_a_file_that_appears_during_the_run_is_kept(config: AnalysisConfig) -> None:
    def publish_too_late() -> None:
        output = Output(config, SITE, config.files)
        output.check()
        with output.staged() as pending:
            for name in SITE:
                (pending / name).write_text("result")
            (config.output / "A.json").write_text("someone else's")

    with pytest.raises(FileExistsError, match="outside the previous manifest"):
        publish_too_late()
    assert contents(config.output) == {"A.json": "someone else's"}


def test_stages_cannot_share_an_output_directory(tmp_path: Path) -> None:
    path = tmp_path / "bath.toml"
    path.write_text(
        '[analysis]\nfiles = ["a.h5"]\ntemperature = 300.0\noutput = "results"\n'
        '[spectra]\nbaths = "results"\noutput = "other/../results"\n'
    )
    with pytest.raises(ValueError, match=r"\[spectra\] needs a different directory"):
        load_config(path)
