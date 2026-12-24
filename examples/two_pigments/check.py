"""Compare the results in the current directory with the values in ``expected.toml``.

Stages without results are listed as missing. The exit status is 1 if any value that was
found lies outside its tolerance. The tolerances allow for rounding and small changes
between versions. They say nothing about how close the results are to nature.
"""

import sys
import tomllib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import openmm
from openmm import app, unit

from bathforge.export import QUTIP_TIME_UNIT, qutip_system, read_spectrum
from bathforge.frames import read_frames
from bathforge.hamiltonian import read_hamiltonian
from bathforge.stages import read_baths

SITES = ("A", "B")
HAMILTONIAN = Path("results") / "hamiltonian.json"


def check_system() -> dict[str, float]:
    """Return the energy and largest force of the starting structure."""
    system = openmm.XmlSerializer.deserialize(Path("system.xml").read_text())
    platform = openmm.Platform.getPlatform("Reference")
    context = openmm.Context(system, openmm.VerletIntegrator(0.001), platform)
    context.setPositions(app.PDBFile("structure.pdb").positions)
    state = context.getState(energy=True, forces=True)
    forces = state.getForces(asNumpy=True)
    strength = np.abs(forces.value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    return {"energy": energy, "largest_force": strength.max()}


def check_frames() -> dict[str, float]:
    """Return the energies, coupling and dipole of the first frame."""
    [data] = read_frames(["frames.h5"])
    energies, dipoles = data.quantities["energies"], data.quantities["dipoles"]
    return {
        "energy_A": energies[0, 0, 0],
        "energy_B": energies[0, 1, 0],
        "coupling": data.quantities["couplings"][0, 0, 1],
        "dipole": float(np.linalg.norm(dipoles[0, 0, 0])),
    }


def check_analysis() -> dict[str, float]:
    """Return the main numbers for each bath, and those of the Hamiltonian.

    The correlation is the real part of C(t) after 50 fs, from the bath given to QuTiP.
    """
    baths, hamiltonian = read_baths("results"), read_hamiltonian(HAMILTONIAN)
    _, environments = qutip_system(hamiltonian, baths)
    values = {
        "energy_difference": hamiltonian.matrix[1, 1] - hamiltonian.matrix[0, 0],
        "mean_coupling": hamiltonian.matrix[0, 1],
    }
    for (site, bath), (environment, _) in zip(baths.items(), environments, strict=True):
        error = bath.reorganisation_error
        correlation = environment.correlation_function(50.0 / QUTIP_TIME_UNIT)
        values |= {
            f"reorganisation_{site}": bath.density.reorganisation_energy,
            f"reorganisation_error_{site}": np.nan if error is None else error,
            f"vibration_{site}": environment.w0,
            f"correlation_{site}": complex(correlation).real,
        }
    return values


def check_spectra() -> dict[str, float]:
    """Return the position of the highest absorption peak of each spectrum."""
    values = {}
    for name in (*SITES, "coupled"):
        spectrum, _ = read_spectrum(Path("spectra") / name)
        values[f"peak_{name}"] = spectrum.energy[spectrum.absorption.argmax()]
    return values


def check_transfer() -> dict[str, float]:
    """Return the population of the first pigment at a few times."""
    table = np.loadtxt("populations.csv", delimiter=",", skiprows=1)
    return {f"population_{t}": np.interp(t, *table.T[:2]) for t in (50, 200, 1000)}


STAGES: dict[str, Callable[[], dict[str, float]]] = {
    "system": check_system,
    "frames": check_frames,
    "analysis": check_analysis,
    "spectra": check_spectra,
    "transfer": check_transfer,
}


def main() -> int:
    """Print a table, and return the number of values outside their tolerance."""
    wrong = 0
    for stage, expected in tomllib.loads(Path("expected.toml").read_text()).items():
        print(f"\n{stage}")
        try:
            found = STAGES[stage]()
        except FileNotFoundError as error:
            print(f"  missing: {error}")
            continue
        for name, entry in expected.items():
            difference = abs(found[name] - entry["value"])
            bad = not difference <= entry["tolerance"]
            wrong += bad
            print(
                f"  {name:<24}{found[name]:>12.6g}, expected {entry['value']:g} "
                f"+- {entry['tolerance']:g} {entry['unit']}{'  WRONG' if bad else ''}"
            )
    return wrong


if __name__ == "__main__":
    sys.exit(min(main(), 1))
