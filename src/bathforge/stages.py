"""The stages of a bathforge run, as called by the command line."""

import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from ._files import json_text
from .analysis import convergence, estimate, fit_errors, mean_error
from .config import AnalysisConfig, SpectraConfig
from .correlations import SiteCorrelations, correlate_sites
from .disorder import slow_disorder
from .export import Bath, read_bath, write_bath, write_spectrum
from .frames import FrameData, frames_before, is_frame_file, read_frames
from .hamiltonian import (
    ExcitonHamiltonian,
    hamiltonian_from_frames,
    read_hamiltonian,
    write_hamiltonian,
)
from .models import discretise_fit, fit
from .provenance import ResultWarning, provenance, recorded_warnings
from .results import SAFE_NAME, Output, analysis_sites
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
from .units import nyquist_energy

HAMILTONIAN = "hamiltonian.json"
"""File for the Hamiltonian, in the output directory of the analysis."""
_CORRELATIONS = "correlations.json"
_COUPLED = "coupled"


def _result_files(sites: Iterable[str]) -> list[str]:
    """List the data and metadata files in site order, preserving dotted names."""
    return [f"{name}{suffix}" for name in sites for suffix in (".csv", ".json")]


@contextmanager
def _recorded(name: str) -> Iterator[list[str]]:
    """Collect the warnings about one result, and start any error with its name."""
    try:
        with recorded_warnings() as messages:
            yield messages
    except ValueError as error:
        msg = f"{name}: {error}"
        raise ValueError(msg) from error


def run_analysis(config: AnalysisConfig, *, overwrite: bool = False) -> dict[str, Bath]:
    """Analyse every site and save the results.

    The output directory gets ``<site>.csv`` and ``<site>.json`` for each site, and
    ``config.toml``, which repeats the run. Each JSON file records the software
    versions, the git commit of bathforge and a checksum of every input file. With two
    or more sites, ``correlations.json`` holds the correlation coefficients between
    their fluctuations. If the inputs hold transition dipoles and couplings,
    ``hamiltonian.json`` holds the Hamiltonian of the sites. ``manifest.txt`` lists the
    result files, so that a later run with ``overwrite`` can remove those it does not
    replace.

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
    sites, snapshots = _read_sites(config)
    coupled = _read_couplings(config)
    inputs = [*config.files, *config.snapshots, *config.couplings]
    names = _result_files(sites)
    if len(sites) > 1:
        names.append(_CORRELATIONS)
    if coupled:
        names.append(HAMILTONIAN)
    output = Output(config, names, inputs, overwrite)
    output.check()
    metadata = provenance(inputs)
    sites = {name: s.without_start(config.discard) for name, s in sites.items()}
    baths = {}
    shared = None
    correlations: dict[str, list[str]] = {name: [] for name in sites}
    if len(sites) > 1:
        with recorded_warnings():
            shared = correlate_sites(sites, config.max_lag)
        for pair, message in shared.significant().items():
            for name in pair:
                correlations[name].append(message)
    for name, series in sites.items():
        with _recorded(name) as messages:
            bath = _analyse_site(series, config, metadata, snapshots.get(name))
        messages.extend(correlations[name])
        baths[name] = replace(bath, metadata={**bath.metadata, "warnings": messages})
    shown = {name: bath.metadata["warnings"] for name, bath in baths.items()}
    hamiltonian = None
    if coupled:
        with _recorded("Hamiltonian") as messages:
            hamiltonian = hamiltonian_from_frames(
                baths, coupled, metadata, config.max_missing
            )
        description = {**hamiltonian.metadata, "warnings": messages}
        hamiltonian = replace(hamiltonian, metadata=description)
        shown["Hamiltonian"] = messages
    with output.staged() as pending:
        if shared is not None:
            _write_correlations(shared, pending / _CORRELATIONS, metadata)
        if hamiltonian is not None:
            write_hamiltonian(hamiltonian, pending / HAMILTONIAN)
        for name, bath in baths.items():
            write_bath(bath, pending / name)
    _show_warnings(shown)
    return baths


def read_baths(directory: str | Path) -> dict[str, Bath]:
    """Read every site saved by `run_analysis`, in the order of its input files."""
    directory = Path(directory)
    return {site: read_bath(directory / site) for site in analysis_sites(directory)}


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
    for site, bath in baths.items():
        needed = ("mean_gap", "warnings")
        if missing := [key for key in needed if bath.metadata.get(key) is None]:
            msg = f"{site}.json lacks analysis metadata: {', '.join(missing)}"
            raise ValueError(msg)
    inputs = [config.baths / name for name in _result_files(baths)]
    names = list(baths)
    if config.hamiltonian is not None:
        if _COUPLED in baths:
            msg = f"a site cannot be called {_COUPLED}, the name of another file"
            raise ValueError(msg)
        inputs.append(config.hamiltonian)
        names.append(_COUPLED)
    output = Output(config, _result_files(names), inputs, overwrite)
    output.check()
    metadata = provenance(inputs)
    grid = config.grid
    metadata["settings"] = asdict(grid)
    metadata["bath_warnings"] = {
        site: bath.metadata["warnings"] for site, bath in baths.items()
    }
    spectra, records = {}, {}
    for site, bath in baths.items():
        vertical = bath.metadata["mean_gap"]
        with _recorded(site) as messages:
            spectra[site] = spectrum(bath.density, bath.temperature, vertical, grid)
        records[site] = {**metadata, "vertical": vertical, "warnings": messages}
    if config.hamiltonian is not None:
        hamiltonian = read_hamiltonian(config.hamiltonian)
        disorder = _disorder(config, baths) if config.samples else None
        with _recorded(_COUPLED) as messages:
            spectra[_COUPLED] = _coupled(hamiltonian, baths, disorder, grid)
        records[_COUPLED] = {
            **metadata,
            "hamiltonian": hamiltonian.matrix.tolist(),
            "hamiltonian_warnings": hamiltonian.metadata.get("warnings", []),
            "disorder": None if disorder is None else asdict(disorder),
            "warnings": messages,
        }
    with output.staged() as pending:
        for name, result in spectra.items():
            write_spectrum(result, pending / name, records[name])
    _show_warnings({name: record["warnings"] for name, record in records.items()})
    return spectra


def _disorder(config: SpectraConfig, baths: dict[str, Bath]) -> DisorderSampling:
    """Return the disorder given in the configuration, or else that of the baths."""
    widths = config.disorder
    if not widths:
        saved = {
            site: slow["width"]
            for site, bath in baths.items()
            if (slow := bath.metadata.get("disorder")) is not None
        }
        if missing := [site for site in baths if site not in saved]:
            msg = (
                f"no disorder was saved for {', '.join(missing)}; set disorder, or "
                "snapshots in the analysis"
            )
            raise ValueError(msg)
        widths = tuple(saved.values())
    return DisorderSampling(widths, config.samples, config.seed)


def _coupled(
    hamiltonian: ExcitonHamiltonian,
    baths: dict[str, Bath],
    disorder: DisorderSampling | None,
    grid: TimeGrid,
) -> Spectrum:
    """Compute the spectrum of coupled sites, with disorder if there is any."""
    hamiltonian.check_baths(baths)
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


def _show_warnings(messages: Mapping[str, Sequence[str]]) -> None:
    """Give each saved warning once, with the names of the results it concerns."""
    names: dict[str, list[str]] = {}
    for name, texts in messages.items():
        for text in texts:
            names.setdefault(text, []).append(name)
    for text, concerned in names.items():
        warnings.warn(f"{', '.join(concerned)}: {text}", ResultWarning, stacklevel=3)


def _read_sites(
    config: AnalysisConfig,
) -> tuple[dict[str, GapSeries], dict[str, GapSeries]]:
    """Read the energies and any snapshots of every site, and check the site names."""
    sites = _read(config, config.files, config.timestep)
    snapshots = {}
    if config.snapshots:
        snapshots = _read(config, config.snapshots, config.snapshot_spacing)
        if list(snapshots) != list(sites):
            msg = f"snapshots have sites {list(snapshots)}, not {list(sites)}"
            raise ValueError(msg)
    if bad := [name for name in sites if not SAFE_NAME.fullmatch(name)]:
        msg = f"site names must also work as file names, got {', '.join(bad)}"
        raise ValueError(msg)
    others = {_CORRELATIONS, HAMILTONIAN}
    if taken := [name for name in sites if f"{name}.json" in others]:
        msg = f"a site cannot be called {taken[0]}, the name of another file"
        raise ValueError(msg)
    return sites, snapshots


def _read(
    config: AnalysisConfig, files: Sequence[Path], timestep: float | None
) -> dict[str, GapSeries]:
    """Read energy gaps with the units and time column of the configuration."""
    # The configuration only lacks a unit when every file holds its own.
    unit = config.unit or "cm-1"
    return read_gaps(files, timestep, unit, config.time_column, config.time_unit)


def _read_couplings(config: AnalysisConfig) -> list[FrameData]:
    """Read the frames with dipoles and couplings, if there are any."""
    if config.couplings:
        frames = read_frames(config.couplings)
    else:
        needed = {"dipoles", "couplings"}
        files = [path for path in config.files if is_frame_file(path)]
        frames = [d for d in read_frames(files) if needed <= d.quantities.keys()]
    return [data.without_start(config.discard) for data in frames]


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
    path.write_text(json_text(description), encoding="utf-8")


def _analyse_site(
    series: GapSeries,
    config: AnalysisConfig,
    metadata: dict[str, Any],
    snapshots: GapSeries | None,
) -> Bath:
    """Compute the bath of one site, with a fit and modes if asked for."""
    settings = config.settings
    result = estimate(series, settings)
    points = []
    if config.fractions or config.strides:
        points = convergence(series, settings, config.fractions, config.strides)
    disorder = None
    if snapshots is not None:
        slow = slow_disorder(snapshots, series, config.max_lag, config.max_missing)
        disorder = {**asdict(slow), "width": slow.width}
    fitted = modes = None
    if config.drude + config.brownian:
        correlation = autocorrelation(series, config.max_lag)
        fitted = fit(correlation, config.temperature, config.drude, config.brownian)
        fitted = fit_errors(series, settings, fitted)
    if fitted is not None and config.modes:
        modes = discretise_fit(fitted, config.modes, nyquist_energy(series.timestep))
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
                "discard": frames_before(config.discard, series.timestep)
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
