"""Write the OpenMM system and the starting structure of two model pigments.

Each pigment is a molecule of vinylamine. In the dynamics it is a rigid triangle of its
three heavy atoms, which also carry the mass of their hydrogen atoms. A chloride ion
sits next to each pigment, and springs hold every atom near its place, as a protein
would. This is enough to follow the files from one stage to the next, but it does not
describe a real system.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import openmm
from openmm import app, unit

ATOMS = {"N1": 16.02, "C1": 13.02, "C2": 14.03}
"""Heavy atoms of a pigment, in the order of ``pigment.xyz``, and their masses."""
OFFSETS = {"A": (0.0, 0.0, 0.0), "B": (8.5, 0.0, 0.0)}
"""Position of the first atom of each pigment in angstrom."""
IONS = {"A": (0.0, -1.5, -2.9), "B": (0.0, -1.6, -3.1)}
"""Position of the chloride ion of each pigment, relative to its first atom."""
SPRINGS = {"pigment": 5000.0, "ion": 15000.0}
"""Force constants in kJ/mol/nm^2 of the springs that hold each atom."""


def main() -> None:
    """Write ``system.xml`` and ``structure.pdb`` to the current directory."""
    pigment = np.loadtxt("pigment.xyz", skiprows=2, usecols=(1, 2, 3))[: len(ATOMS)]
    topology, system, places = app.Topology(), openmm.System(), []
    charges = openmm.NonbondedForce()
    springs = openmm.CustomExternalForce("k/2*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    for name in ("k", "x0", "y0", "z0"):
        springs.addPerParticleParameter(name)

    def add(place: np.ndarray, mass: float, charge: float, spring: float) -> int:
        """Add an atom at a place in angstrom, and return its number."""
        atom = system.addParticle(mass)
        charges.addParticle(charge, 1.0, 0.0)
        springs.addParticle(atom, [spring, *(place / 10.0)])
        places.append(place)
        return atom

    for name, offset in OFFSETS.items():
        chain = topology.addChain(name)
        residue, first = topology.addResidue("VIN", chain), len(places)
        for (label, mass), place in zip(ATOMS.items(), pigment, strict=True):
            topology.addAtom(label, app.Element.getBySymbol(label[0]), residue)
            add(place + offset, mass, 0.0, SPRINGS["pigment"])
        for a, b in combinations(range(len(ATOMS)), 2):
            length = np.linalg.norm(pigment[a] - pigment[b]) / 10.0
            system.addConstraint(first + a, first + b, length)
        chlorine = app.Element.getBySymbol("Cl")
        topology.addAtom("CL", chlorine, topology.addResidue("CL", chain))
        add(np.add(offset, IONS[name]), 35.45, -1.0, SPRINGS["ion"])
    system.addForce(charges)
    system.addForce(springs)
    Path("system.xml").write_text(openmm.XmlSerializer.serialize(system))
    with Path("structure.pdb").open("w") as file:
        app.PDBFile.writeFile(topology, np.array(places) * unit.angstrom, file)


if __name__ == "__main__":
    main()
