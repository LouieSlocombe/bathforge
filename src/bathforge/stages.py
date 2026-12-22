"""The stages of a bathforge run, as called by the command line."""

import hashlib
import platform
import re
from importlib.metadata import version
from typing import Any

from .analysis import estimate
from .config import AnalysisConfig, dump_config
from .export import Bath, write_bath
from .models import discretise, evaluate, fit
from .series import GapSeries, read_gaps
from .spectral import autocorrelation, lag_count

_SAFE_NAME = re.compile(r"\w[\w.+-]*")


def run_analysis(config: AnalysisConfig, *, overwrite: bool = False) -> dict[str, Bath]:
    """Analyse every site and save the results.

    The output directory gets ``<site>.csv`` and ``<site>.json`` for each site, and
    ``config.toml``, which repeats the run. Each JSON file records the software
    versions and a checksum of every input file.

    Args:
        config: What to analyse and how.
        overwrite: Replace the results of an earlier run.

    Returns:
        The bath of each site.
    """
    sites = read_gaps(config.files, config.timestep, config.unit)
    if bad := [name for name in sites if not _SAFE_NAME.fullmatch(name)]:
        msg = f"site names must also work as file names, got {', '.join(bad)}"
        raise ValueError(msg)
    record = config.output / "config.toml"
    if record.exists() and not overwrite:
        msg = f"{config.output} already holds results; choose another output directory"
        raise FileExistsError(msg)
    metadata = {
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("bathforge", "numpy", "scipy")},
        },
        "inputs": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in config.files
        },
    }
    baths = {
        name: _analyse_site(series, config, metadata) for name, series in sites.items()
    }
    config.output.mkdir(parents=True, exist_ok=True)
    for name, bath in baths.items():
        write_bath(bath, config.output / name)
    record.write_text(dump_config(config), encoding="utf-8")
    return baths


def _analyse_site(
    series: GapSeries, config: AnalysisConfig, metadata: dict[str, Any]
) -> Bath:
    """Compute the bath of one site, with a fit and modes if asked for."""
    result = estimate(series, config.settings)
    fitted = modes = None
    if config.drude + config.brownian:
        correlation = autocorrelation(series, config.max_lag)
        fitted = fit(correlation, config.temperature, config.drude, config.brownian)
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
            },
            "mean_gap": series.mean,
            "blocks": result.blocks,
        },
    )
