"""Command-line interface for bathforge."""

import argparse
import sys
import warnings
from collections.abc import Mapping, Sequence

from . import __version__
from .config import load_config
from .export import Bath
from .provenance import ResultWarning
from .stages import run_analysis


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="bathforge",
        description="QM/MM molecular dynamics for constructing atomistic "
        "spectral densities and quantum bath models.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    stages = parser.add_subparsers(dest="stage", title="stages")
    analyse = stages.add_parser(
        "analyse",
        help="turn energy gaps into spectral densities",
        description="Turn energy gaps along trajectories into spectral densities, "
        "using the [analysis] table of a TOML file.",
    )
    analyse.add_argument("config", help="TOML configuration file")
    analyse.add_argument(
        "--overwrite",
        action="store_true",
        help="replace results already in the output directory",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface."""
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if arguments.stage is None:
        parser.print_help()
        return 0
    try:
        config = load_config(arguments.config)
        with warnings.catch_warnings():
            # The messages are saved with the results and printed below.
            warnings.simplefilter("ignore", ResultWarning)
            baths = run_analysis(config, overwrite=arguments.overwrite)
    except (OSError, ValueError) as error:
        print(f"bathforge: error: {error}", file=sys.stderr)
        return 1
    print("site  reorganisation energy (cm^-1)")
    for name, bath in baths.items():
        lam = bath.density.reorganisation_energy
        line = f"{name}  {lam:.1f} +/- {bath.reorganisation_error:.1f}"
        if missing := bath.metadata["missing_frames"]:
            line += f"  ({missing} of {bath.metadata['frames']} frames missing)"
        print(line)
        if slow := bath.metadata["disorder"]:
            print(
                f"    disorder slower than {slow['timescale'] / 1000.0:g} ps, which is "
                f"not in J: {slow['width']:.0f}"
            )
        if bath.fit is not None:
            print(
                f"    fit: {bath.fit.reorganisation_energy:.1f}, misses C(t) by "
                f"{bath.fit.difference:.1%} of C(0)"
            )
        for point in bath.metadata["convergence"]:
            print(
                f"    {point['fraction']:.0%} of each trajectory, frames every "
                f"{point['timestep']:g} fs: {point['reorganisation_energy']:.1f}, "
                f"J differs by {point['difference']:.0%}"
            )
    print(f"Results are in {config.output}")
    _print_warnings(baths)
    return 0


def _print_warnings(baths: Mapping[str, Bath]) -> None:
    """Print each saved warning once, with the sites it concerns."""
    sites: dict[str, list[str]] = {}
    for name, bath in baths.items():
        for message in bath.metadata["warnings"]:
            sites.setdefault(message, []).append(name)
    for message, names in sites.items():
        print(f"bathforge: warning: {', '.join(names)}: {message}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
