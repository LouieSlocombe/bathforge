"""Command-line interface for bathforge."""

import argparse
import sys
from collections.abc import Sequence

from . import __version__
from .config import load_config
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
        baths = run_analysis(config, overwrite=arguments.overwrite)
    except (OSError, ValueError) as error:
        print(f"bathforge: error: {error}", file=sys.stderr)
        return 1
    print("site  reorganisation energy (cm^-1)")
    for name, bath in baths.items():
        lam = bath.density.reorganisation_energy
        print(f"{name}  {lam:.1f} +/- {bath.reorganisation_error:.1f}")
    print(f"Results are in {config.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
