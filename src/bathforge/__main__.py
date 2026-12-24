"""Command-line interface for bathforge."""

# Keep help and version fast by importing each stage inside its command.
# ruff: noqa: PLC0415

import argparse
import sys
from collections.abc import Sequence

from . import __version__
from .provenance import recorded_warnings


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="bathforge",
        description="QM/MM molecular dynamics for constructing atomistic "
        "spectral densities and quantum bath models.",
        suggest_on_error=True,
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", title="commands")
    dynamics = commands.add_parser(
        "dynamics",
        help="run or resume classical molecular dynamics",
        description="Run or resume classical dynamics using the [dynamics] table.",
    )
    dynamics.set_defaults(run=_dynamics)
    analysis = commands.add_parser(
        "analyse",
        help="turn energy gaps into spectral densities",
        description="Turn gaps into spectral densities using the [analysis] table.",
    )
    analysis.set_defaults(run=_analyse)
    spectra = commands.add_parser(
        "spectra",
        help="compute spectra from spectral densities",
        description="Turn spectral densities into spectra using the [spectra] table.",
    )
    spectra.set_defaults(run=_spectra)
    for stage in (dynamics, analysis, spectra):
        stage.add_argument("config", help="TOML configuration file")
        stage.add_argument(
            "--overwrite",
            action="store_true",
            help="replace results already in the output directory",
        )
    parameters = commands.add_parser(
        "parameters",
        help="download the parameter files for DFTB3",
        description="Download the 3OB parameters for DFTB+ and print the papers to "
        "cite. Nothing is downloaded if the files are already there.",
    )
    parameters.set_defaults(run=_parameters)
    parameters.add_argument("directory", help="directory for the files")
    parameters.add_argument(
        "--set",
        default="3ob-freq",
        help="3ob for general use, or 3ob-freq for better frequencies (default)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface."""
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if arguments.command is None:
        parser.print_help()
        return 0
    try:
        with recorded_warnings() as messages:
            arguments.run(arguments)
    except (OSError, ValueError) as error:
        print(f"bathforge: error: {error}", file=sys.stderr)
        return 1
    for message in messages:
        print(f"bathforge: warning: {message}", file=sys.stderr)
    return 0


def _analyse(arguments: argparse.Namespace) -> None:
    """Run the analysis stage and print a summary."""
    from .config import load_config
    from .stages import HAMILTONIAN, run_analysis

    config = load_config(arguments.config)
    baths = run_analysis(config, overwrite=arguments.overwrite)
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
    if (hamiltonian := config.output / HAMILTONIAN).exists():
        print(f"The mean couplings and dipoles are in {hamiltonian}")
    print(f"Results are in {config.output}")


def _spectra(arguments: argparse.Namespace) -> None:
    """Run the spectra stage and print the peak positions."""
    from .config import load_spectra_config
    from .stages import run_spectra

    config = load_spectra_config(arguments.config)
    spectra = run_spectra(config, overwrite=arguments.overwrite)
    print("spectrum  absorption and fluorescence peaks (cm^-1)")
    for name, result in spectra.items():
        peaks = [
            result.energy[line.argmax()]
            for line in (result.absorption, result.fluorescence)
        ]
        print(f"{name}  {peaks[0]:.0f}  {peaks[1]:.0f}")
    print(f"Results are in {config.output}")


def _dynamics(arguments: argparse.Namespace) -> None:
    """Run or resume the classical dynamics stage."""
    from .config import load_dynamics_config

    config = load_dynamics_config(arguments.config)
    try:
        from .dynamics import run_dynamics
    except ModuleNotFoundError as error:
        if error.name != "openmm":
            raise
        msg = "dynamics needs OpenMM. Use Conda with build_tools/environment.yml"
        raise ValueError(msg) from error
    files = run_dynamics(config, overwrite=arguments.overwrite)
    print(f"{len(files)} trajectory files are in {config.output}")


def _parameters(arguments: argparse.Namespace) -> None:
    """Download parameters for DFTB+ and print the papers to cite."""
    from .parameters import fetch_parameters

    record = fetch_parameters(arguments.directory, arguments.set)
    print(f"{arguments.directory} holds {' with '.join(record['archives'])}")
    print(f"Licence: {record['licence']}")
    print("Publications must cite the papers for the elements that they use:")
    for elements, paper in record["citations"].items():
        print(f"  {elements}: {paper}")


if __name__ == "__main__":
    raise SystemExit(main())
