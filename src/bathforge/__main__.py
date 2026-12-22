"""Command-line interface for bathforge."""

import argparse
import sys
from collections.abc import Sequence

from . import __version__
from .config import load_config, load_dynamics_config, load_spectra_config
from .provenance import recorded_warnings
from .stages import run_analysis, run_spectra


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="bathforge",
        description="QM/MM molecular dynamics for constructing atomistic "
        "spectral densities and quantum bath models.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    stages = parser.add_subparsers(dest="stage", title="stages")
    for name, (_, text, description) in _STAGES.items():
        stage = stages.add_parser(name, help=text, description=description)
        stage.add_argument("config", help="TOML configuration file")
        stage.add_argument(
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
    run, *_ = _STAGES[arguments.stage]
    try:
        with recorded_warnings() as messages:
            run(arguments.config, arguments.overwrite)
    except (OSError, ValueError) as error:
        print(f"bathforge: error: {error}", file=sys.stderr)
        return 1
    for message in messages:
        print(f"bathforge: warning: {message}", file=sys.stderr)
    return 0


def _analyse(path: str, overwrite: bool) -> None:
    """Run the analysis stage and print a summary."""
    config = load_config(path)
    baths = run_analysis(config, overwrite=overwrite)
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


def _spectra(path: str, overwrite: bool) -> None:
    """Run the spectra stage and print the peak positions."""
    config = load_spectra_config(path)
    print("spectrum  absorption and fluorescence peaks (cm^-1)")
    for name, result in run_spectra(config, overwrite=overwrite).items():
        peaks = [
            result.energy[line.argmax()]
            for line in (result.absorption, result.fluorescence)
        ]
        print(f"{name}  {peaks[0]:.0f}  {peaks[1]:.0f}")
    print(f"Results are in {config.output}")


def _dynamics(path: str, overwrite: bool) -> None:
    """Run or resume the classical dynamics stage."""
    # OpenMM takes a while to load, and the other stages do not need it.
    from .dynamics import run_dynamics  # noqa: PLC0415

    config = load_dynamics_config(path)
    files = run_dynamics(config, overwrite=overwrite)
    print(f"{len(files)} trajectory files are in {config.output}")


_STAGES = {
    "dynamics": (
        _dynamics,
        "run or resume classical molecular dynamics",
        "Run classical dynamics, or continue it, using the [dynamics] table.",
    ),
    "analyse": (
        _analyse,
        "turn energy gaps into spectral densities",
        "Turn energy gaps into spectral densities, using the [analysis] table.",
    ),
    "spectra": (
        _spectra,
        "compute spectra from spectral densities",
        "Turn spectral densities into spectra, using the [spectra] table.",
    ),
}


if __name__ == "__main__":
    raise SystemExit(main())
