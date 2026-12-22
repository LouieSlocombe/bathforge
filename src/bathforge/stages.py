"""The stages of a bathforge run, as called by the command line."""

import json
import math
import re
import warnings
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from .analysis import convergence, estimate, fit_errors, mean_error
from .config import AnalysisConfig, dump_config
from .correlations import SiteCorrelations, correlate_sites
from .disorder import slow_disorder
from .export import Bath, write_bath
from .models import discretise, evaluate, fit
from .provenance import ResultWarning, provenance, recorded_warnings
from .series import GapSeries, read_gaps
from .spectral import autocorrelation, lag_count

_SAFE_NAME = re.compile(r"\w[\w.+-]*")
_MANIFEST = "manifest.txt"
_CORRELATIONS = "correlations"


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
    record = config.output / "config.toml"
    if record.exists() and not overwrite:
        msg = f"{config.output} already holds results; choose another output directory"
        raise FileExistsError(msg)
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
    record.write_text(dump_config(config), encoding="utf-8")
    for name, bath in baths.items():
        for message in bath.metadata["warnings"]:
            warnings.warn(f"{name}: {message}", ResultWarning, stacklevel=2)
    return baths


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
