"""The stages of a bathforge run, as called by the command line."""

import json
import math
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from .analysis import convergence, estimate, fit_errors, mean_error
from .config import AnalysisConfig, SpectraConfig, StageConfig, dump_config
from .correlations import SiteCorrelations, correlate_sites
from .disorder import slow_disorder
from .export import Bath, read_bath, write_bath, write_spectrum
from .hamiltonian import ExcitonHamiltonian, read_hamiltonian
from .models import discretise, evaluate, fit
from .provenance import ResultWarning, provenance, recorded_warnings
from .series import GapSeries, read_gaps
from .spectra import (
    DisorderSampling,
    Spectrum,
    TimeGrid,
    disordered_spectrum,
    exciton_spectrum,
    spectrum,
)
from .spectral import autocorrelation, lag_count

_SAFE_NAME = re.compile(r"\w[\w.+-]*")
_MANIFEST = "manifest.txt"
_RECORD = "config.toml"
_CORRELATIONS = "correlations"
_COUPLED = "coupled"


def run_analysis(config: AnalysisConfig, *, overwrite: bool = False) -> dict[str, Bath]:
    """Analyse every site and save the results.

    The output directory gets ``<site>.csv`` and ``<site>.json`` for each site, and
    ``config.toml``, which repeats the run. Each JSON file records the software
    versions, the git commit of bathforge and a checksum of every input file. With two
    or more sites, ``correlations.json`` holds the correlation coefficients between
    their fluctuations. ``manifest.txt`` lists the result files, so that a later run
    with ``overwrite`` can remove those it does not replace.

    Args:
        config: What to analyse and how.
        overwrite: Replace the results of an earlier run, once this one has succeeded.
            Files that bathforge did not write are kept.

    Returns:
        The bath of each site.

    Warns:
        ResultWarning: If a result may be unreliable. The messages are also saved in
            the JSON file of each site they concern.
    """
    sites = _read(config, config.files, config.timestep)
    snapshots = {}
    if config.snapshot_spacing is not None:
        snapshots = _read(config, config.snapshots, config.snapshot_spacing)
        if list(snapshots) != list(sites):
            msg = f"snapshots have sites {list(snapshots)}, not {list(sites)}"
            raise ValueError(msg)
    if bad := [name for name in sites if not _SAFE_NAME.fullmatch(name)]:
        msg = f"site names must also work as file names, got {', '.join(bad)}"
        raise ValueError(msg)
    if _CORRELATIONS in sites:
        msg = f"a site cannot be called {_CORRELATIONS}, the name of another file"
        raise ValueError(msg)
    _check_free(config.output, overwrite)
    metadata = provenance([*config.files, *config.snapshots])
    sites = {name: s.without_start(config.discard) for name, s in sites.items()}
    baths = {}
    names = [f"{name}{end}" for name in sites for end in (".csv", ".json")]
    shared = None
    if len(sites) > 1:
        with recorded_warnings():
            shared = correlate_sites(sites, config.max_lag)
        names.append(f"{_CORRELATIONS}.json")
    for name, series in sites.items():
        with recorded_warnings() as messages:
            bath = _analyse_site(series, config, metadata, snapshots.get(name))
        if shared is not None:
            found = shared.significant().items()
            messages += [message for pair, message in found if name in pair]
        baths[name] = replace(bath, metadata={**bath.metadata, "warnings": messages})
    _start_output(config.output, names)
    if shared is not None:
        _write_correlations(shared, config.output / f"{_CORRELATIONS}.json", metadata)
    for name, bath in baths.items():
        write_bath(bath, config.output / name)
    _finish_output(config)
    _show_warnings({name: bath.metadata["warnings"] for name, bath in baths.items()})
    return baths


def read_baths(directory: str | Path) -> dict[str, Bath]:
    """Read every site saved by `run_analysis`, in the order of its input files."""
    manifest = Path(directory) / _MANIFEST
    if not manifest.exists():
        msg = f"{directory} has no results of the analysis stage"
        raise FileNotFoundError(msg)
    names = manifest.read_text(encoding="utf-8").splitlines()
    sites = [name.removesuffix(".csv") for name in names if name.endswith(".csv")]
    return {site: read_bath(Path(directory) / site) for site in sites}


def run_spectra(
    config: SpectraConfig, *, overwrite: bool = False
) -> dict[str, Spectrum]:
    """Compute spectra from the results of the analysis and save them.

    The output directory gets ``<site>.csv`` and ``<site>.json`` for each site, with a
    transition dipole of 1 D. The mean gap of the site is the vertical energy. With a
    Hamiltonian, ``coupled.csv`` and ``coupled.json`` hold the spectrum of the coupled
    sites. Each JSON file records the settings and the checksums of the inputs, and
    repeats the warnings saved with the baths.

    Args:
        config: What to compute and how.
        overwrite: Replace the spectra of an earlier run, once this one has succeeded.

    Returns:
        The spectrum of each site, and that of the coupled sites as ``coupled``.

    Warns:
        ResultWarning: If a spectrum may be unreliable. The messages are also saved.
    """
    baths = read_baths(config.baths)
    _check_free(config.output, overwrite)
    metadata = provenance(
        [config.baths / f"{site}{end}" for site in baths for end in (".csv", ".json")]
        + ([] if config.hamiltonian is None else [config.hamiltonian])
    )
    metadata["settings"] = asdict(config.grid)
    metadata["bath_warnings"] = {
        site: bath.metadata["warnings"] for site, bath in baths.items()
    }
    spectra, records = {}, {}
    for site, bath in baths.items():
        vertical = bath.metadata["mean_gap"]
        with recorded_warnings() as messages:
            spectra[site] = spectrum(
                bath.density, bath.temperature, vertical, config.grid
            )
        records[site] = {**metadata, "vertical": vertical, "warnings": messages}
    if config.hamiltonian is not None:
        if _COUPLED in baths:
            msg = f"a site cannot be called {_COUPLED}, the name of another file"
            raise ValueError(msg)
        hamiltonian = read_hamiltonian(config.hamiltonian)
        disorder = _disorder(config, baths) if config.samples else None
        with recorded_warnings() as messages:
            spectra[_COUPLED] = _coupled(hamiltonian, baths, disorder, config.grid)
        records[_COUPLED] = {
            **metadata,
            "hamiltonian": hamiltonian.matrix.tolist(),
            "disorder": None if disorder is None else asdict(disorder),
            "warnings": messages,
        }
    names = [f"{name}{end}" for name in spectra for end in (".csv", ".json")]
    _start_output(config.output, names)
    for name, result in spectra.items():
        write_spectrum(result, config.output / name, records[name])
    _finish_output(config)
    _show_warnings({name: record["warnings"] for name, record in records.items()})
    return spectra


def _disorder(config: SpectraConfig, baths: dict[str, Bath]) -> DisorderSampling:
    """Return the disorder given in the configuration, or else that of the baths."""
    widths = config.disorder
    if not widths:
        saved = {site: bath.metadata["disorder"] for site, bath in baths.items()}
        if missing := [site for site, value in saved.items() if value is None]:
            msg = (
                f"no disorder was saved for {', '.join(missing)}; set disorder, or "
                "snapshots in the analysis"
            )
            raise ValueError(msg)
        widths = tuple(value["width"] for value in saved.values())
    return DisorderSampling(widths, config.samples, config.seed)


def _coupled(
    hamiltonian: ExcitonHamiltonian,
    baths: dict[str, Bath],
    disorder: DisorderSampling | None,
    grid: TimeGrid,
) -> Spectrum:
    """Compute the spectrum of coupled sites, with disorder if there is any."""
    hamiltonian.check_sites(baths)
    if len(temperatures := {bath.temperature for bath in baths.values()}) > 1:
        msg = f"the baths have different temperatures: {sorted(temperatures)}"
        raise ValueError(msg)
    system = (
        [bath.density for bath in baths.values()],
        temperatures.pop(),
        hamiltonian.matrix,
        hamiltonian.dipoles,
    )
    if disorder is None:
        return exciton_spectrum(*system, grid)
    return disordered_spectrum(*system, disorder, grid=grid)


def _check_free(directory: Path, overwrite: bool) -> None:
    """Raise an error if a directory holds results that must be kept."""
    if (directory / _RECORD).exists() and not overwrite:
        msg = f"{directory} already holds results; choose another output directory"
        raise FileExistsError(msg)


def _finish_output(config: StageConfig) -> None:
    """Save the configuration, which marks the results as complete."""
    text = dump_config(config)
    (config.output / _RECORD).write_text(text, encoding="utf-8")


def _show_warnings(messages: Mapping[str, Sequence[str]]) -> None:
    """Give each saved warning once, with the names of the results it concerns."""
    names: dict[str, list[str]] = {}
    for name, texts in messages.items():
        for text in texts:
            names.setdefault(text, []).append(name)
    for text, concerned in names.items():
        warnings.warn(f"{', '.join(concerned)}: {text}", ResultWarning, stacklevel=3)


def _read(
    config: AnalysisConfig, files: Sequence[Path], timestep: float
) -> dict[str, GapSeries]:
    """Read energy gaps with the units and time column of the configuration."""
    return read_gaps(files, timestep, config.unit, config.time_column, config.time_unit)


def _start_output(directory: Path, names: Sequence[str]) -> None:
    """Remove the files of an earlier run and record the names of the new ones."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / _MANIFEST
    if manifest.exists():
        for name in manifest.read_text(encoding="utf-8").splitlines():
            # An edited manifest must not reach files outside the directory.
            if _SAFE_NAME.fullmatch(name):
                (directory / name).unlink(missing_ok=True)
    manifest.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")


def _write_correlations(
    shared: SiteCorrelations, path: Path, metadata: dict[str, Any]
) -> None:
    """Save the correlation coefficients between sites."""
    description = {
        "quantity": "equal-time correlation coefficient of the energy gaps",
        "sites": shared.sites,
        "coefficients": shared.coefficients.tolist(),
        "errors": shared.errors.tolist(),
        "blocks": shared.blocks,
        "metadata": metadata,
    }
    path.write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")


def _analyse_site(
    series: GapSeries,
    config: AnalysisConfig,
    metadata: dict[str, Any],
    snapshots: GapSeries | None,
) -> Bath:
    """Compute the bath of one site, with a fit and modes if asked for."""
    result = estimate(series, config.settings)
    points = []
    if config.fractions or config.strides:
        points = convergence(series, config.settings, config.fractions, config.strides)
    disorder = None
    if snapshots is not None:
        slow = slow_disorder(snapshots, series, config.max_lag)
        disorder = {**asdict(slow), "width": slow.width}
    fitted = modes = None
    if config.drude + config.brownian:
        correlation = autocorrelation(series, config.max_lag)
        fitted = fit(correlation, config.temperature, config.drude, config.brownian)
        fitted = fit_errors(series, config.settings, fitted)
    if fitted is not None and config.modes:
        modes = discretise(evaluate(fitted.terms, result.density.energy), config.modes)
    return Bath(
        result.density,
        config.temperature,
        result.error,
        result.reorganisation_error,
        fitted,
        modes,
        {
            **metadata,
            "settings": {
                "correction": config.correction,
                "window": config.window,
                "max_lag": lag_count(series, config.max_lag) * series.timestep,
                "timestep": series.timestep,
                "discard": math.ceil(config.discard / series.timestep)
                * series.timestep,
            },
            "frames": series.frames,
            "missing_frames": series.missing,
            "mean_gap": series.mean,
            "mean_gap_error": mean_error(series, config.max_lag),
            "blocks": result.blocks,
            "disorder": disorder,
            "convergence": [
                {
                    "fraction": point.fraction,
                    "timestep": point.timestep,
                    "reorganisation_energy": point.density.reorganisation_energy,
                    "difference": point.difference,
                }
                for point in points
            ],
        },
    )
