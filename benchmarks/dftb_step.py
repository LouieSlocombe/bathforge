"""Measure what one DFTB3 step costs for bacteriochlorophyll a among point charges.

A step gives the energy, the forces on the 85 atoms and those on every point charge. Set
``OMP_NUM_THREADS`` to the number of cores to use::

    OMP_NUM_THREADS=1 python benchmarks/dftb_step.py

On one core of a 2.3 GHz Xeon, a step takes 126 ms with 1000 charges, 144 ms with 5000
and 232 ms with 20,000. Four cores save 5 to 13%. On the same computer,
``python_force.py`` finds that a force in Python adds less than 2 ms to a step of OpenMM
for up to 20,000 atoms. A compiled plugin would therefore save about 1% of a QM/MM step
there. The overhead on a GPU has not been measured yet.
"""

import argparse
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bathforge.dftb import isolated_dftb
from bathforge.series import FloatArray
from bathforge.units import BOHR

STRUCTURE = Path(__file__).with_name("bacteriochlorophyll_a.xyz")
SHELLS = {"C": "p", "H": "s", "Mg": "p", "N": "p", "O": "p"}
"""Highest angular momentum of each element in the 3OB parameters."""
HUBBARD = {"C": -0.1492, "H": -0.1857, "Mg": -0.02, "N": -0.1535, "O": -0.1575}
"""Derivative of the Hubbard parameter of each element in 3OB."""
SPACING = 3.1
"""Distance between water molecules in angstrom."""
CLEARANCE = 3.0
"""Smallest distance between a water molecule and an atom of the pigment in angstrom."""
WATER = np.array([[0.0, 0.0, 0.0], [0.76, 0.0, 0.59], [-0.76, 0.0, 0.59]])
WATER_CHARGES = np.array([-0.834, 0.417, 0.417])
MOVE = 0.005
"""Typical distance in angstrom that an atom moves in a step of 0.5 fs."""


def read_structure() -> tuple[list[str], FloatArray]:
    """Return the element and position in angstrom of each atom."""
    rows = [line.split() for line in STRUCTURE.read_text().splitlines()[2:]]
    return [row[0] for row in rows], np.array([row[1:4] for row in rows], dtype=float)


def write_input(elements: list[str], positions: FloatArray, path: Path) -> None:
    """Write the input of DFTB+, with the 3OB parameters from AmberTools."""
    kinds = list(SHELLS)
    atoms = "\n".join(
        f"{i} {kinds.index(element) + 1} {x} {y} {z}"
        for i, (element, (x, y, z)) in enumerate(
            zip(elements, positions, strict=True), start=1
        )
    )
    shells = "\n".join(f'{kind} = "{shell}"' for kind, shell in SHELLS.items())
    hubbard = "\n".join(f"{kind} = {value}" for kind, value in HUBBARD.items())
    path.write_text(
        f"""
Geometry = GenFormat {{
{len(elements)} C
{" ".join(kinds)}
{atoms}
}}
Hamiltonian = DFTB {{
  Scc = Yes
  SccTolerance = 1e-6
  ThirdOrderFull = Yes
  HubbardDerivs {{ {hubbard} }}
  HCorrection = Damping {{ Exponent = 4.0 }}
  MaxAngularMomentum {{ {shells} }}
  SlaterKosterFiles = Type2FileNames {{
    Prefix = "{sys.prefix}/dat/slko/3ob-3-1/"
    Separator = "-"
    Suffix = ".skf" }}
}}
Options {{ WriteDetailedOut = No }}
ParserOptions {{ ParserVersion = 14 }}
"""
    )


def surround(pigment: FloatArray, charges: int) -> tuple[FloatArray, FloatArray]:
    """Return the charges and positions of the water molecules nearest to a pigment."""
    molecules = charges // len(WATER)
    side = np.arange(-40, 41) * SPACING
    grid = np.stack(np.meshgrid(side, side, side), axis=-1).reshape(-1, 3)
    grid = grid + pigment.mean(axis=0)
    # The distance to the nearest atom is only needed for the grid points close by.
    grid = grid[np.argsort(np.linalg.norm(grid - pigment.mean(axis=0), axis=1))]
    grid = grid[: 2 * molecules + 1000]
    nearest = np.linalg.norm(grid[:, None] - pigment, axis=2).min(axis=1)
    grid = grid[nearest > CLEARANCE][:molecules]
    places = (grid[:, None] + WATER).reshape(-1, 3)
    return np.tile(WATER_CHARGES, molecules), places


def main() -> None:
    """Print the time per step for several numbers of point charges."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--charges", type=int, nargs="*", default=[1000, 5000, 20000])
    parser.add_argument("--steps", type=int, default=20)
    options = parser.parse_args()
    elements, positions = read_structure()
    rng = np.random.default_rng(1)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "input.hsd"
        write_input(elements, positions, path)
        with isolated_dftb(path, Path(directory) / "engine") as compute:
            for count in options.charges:
                charges, places = surround(positions, count)
                times = []
                for _ in range(options.steps + 1):
                    moved = positions + rng.normal(0.0, MOVE, positions.shape)
                    start = time.perf_counter()
                    compute(moved / BOHR, charges, places / BOHR)
                    times.append(1000.0 * (time.perf_counter() - start))
                # The first step also starts the process and finds the charges anew.
                mean = np.mean(times[1:])
                error = np.std(times[1:]) / np.sqrt(options.steps)
                print(f"{charges.size:>6} charges: {mean:.0f} +- {error:.0f} ms")


if __name__ == "__main__":
    main()
