"""Compute the energy, transition dipole and coupling of both pigments in each frame.

A site is a residue called ``VIN``. Its energy comes from a TDHF calculation of
vinylamine in the field of the charges in ``system.xml``. The molecule always has the
geometry in ``pigment.xyz``, placed on the atoms of the frame. The energies therefore
follow the motion of the surroundings, but leave out the vibrations of the pigment.

The dipoles and couplings come from transition charges. These are fitted once, to the
pigment without surroundings, and then follow the atoms.
"""

from pathlib import Path
from typing import Any

import numpy as np
import openmm
from openmm import app, unit
from pyscf import gto, qmmm, scf, tdscf
from scipy.spatial.transform import Rotation

from bathforge.couplings import Screening, pigment_couplings, pigment_dipoles
from bathforge.dynamics import read_trajectory
from bathforge.frames import FrameData, read_frames, write_frames
from bathforge.pigments import fit_transition_charges
from bathforge.series import FloatArray
from bathforge.units import DEBYE, ENERGY_UNITS
from bathforge.workers import EngineError, FrameJob, compute_frames

METHOD = {"method": "TDHF", "basis": "sto-3g", "states": 3}


def read_pigment() -> tuple[list[str], FloatArray]:
    """Return the element and position in angstrom of each atom of a pigment."""
    rows = [line.split() for line in Path("pigment.xyz").read_text().splitlines()[2:]]
    return [row[0] for row in rows], np.array([row[1:] for row in rows], dtype=float)


def read_system() -> tuple[dict[str, list[int]], FloatArray, FloatArray]:
    """Return the atoms of each site, the charges and the first positions."""
    structure = app.PDBFile("structure.pdb")
    sites = {
        residue.chain.id: [atom.index for atom in residue.atoms()]
        for residue in structure.topology.residues()
        if residue.name == "VIN"
    }
    system = openmm.XmlSerializer.deserialize(Path("system.xml").read_text())
    [force] = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)]
    charges = [
        force.getParticleParameters(atom)[0].value_in_unit(unit.elementary_charge)
        for atom in range(system.getNumParticles())
    ]
    positions = structure.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    return sites, np.array(charges), np.array(positions)


def place(pigment: FloatArray, atoms: FloatArray) -> FloatArray:
    """Return all atoms of a pigment, given the positions of the first ones."""
    first = pigment[: len(atoms)]
    turn, _ = Rotation.align_vectors(
        atoms - atoms.mean(axis=0), first - first.mean(axis=0)
    )
    return turn.apply(pigment - first.mean(axis=0)) + atoms.mean(axis=0)


def excite(
    elements: list[str], positions: FloatArray, charges: FloatArray, places: FloatArray
) -> tuple[Any, int]:
    """Return a finished TDHF calculation of a pigment, and the state to use.

    The state is the one with the largest transition dipole. For vinylamine that is the
    excitation of the double bond, which also is the lowest state here.

    Args:
        elements: Element of each atom.
        positions: Position of each atom in angstrom.
        charges: Point charges around the pigment, in units of e.
        places: Position of each point charge in angstrom.
    """
    atoms = list(zip(elements, positions.tolist(), strict=True))
    molecule = gto.M(atom=atoms, basis=METHOD["basis"], verbose=0)
    ground = scf.RHF(molecule)
    if charges.size:
        ground = qmmm.mm_charge(ground, places, charges)
    ground.run()
    excited = tdscf.TDHF(ground)
    excited.nstates = METHOD["states"]
    excited.kernel()
    if not (ground.converged and np.all(excited.converged)):
        msg = "the TDHF calculation did not converge"
        raise EngineError(msg)
    strengths = np.linalg.norm(excited.transition_dipole(), axis=1)
    return excited, int(strengths.argmax())


def main() -> None:
    """Write ``frames.h5`` to the current directory."""
    elements, pigment = read_pigment()
    sites, charges, start = read_system()
    times, positions = read_trajectory("dynamics")
    atoms = list(sites.values())

    def calculate(site: int, frame: int) -> tuple[FloatArray, FloatArray]:
        """Return the energy in cm^-1 and the dipole in debye of one site."""
        others = charges != 0.0
        others[atoms[site]] = False
        now = positions[frame]
        excited, state = excite(
            elements, place(pigment, now[atoms[site]]), charges[others], now[others]
        )
        energy = ENERGY_UNITS["hartree"] * excited.e[[state]]
        return energy, DEBYE * excited.transition_dipole()[[state]]

    inputs = [Path("system.xml"), *sorted(Path("dynamics").glob("frames-*.dcd"))]
    job = FrameJob("pair", tuple(sites), times, Path("parts"), METHOD, tuple(inputs))
    [data] = read_frames(compute_frames(job, calculate))

    alone = excite(elements, pigment, np.zeros(0), np.zeros((0, 3)))
    names = [f"{element}{number}" for number, element in enumerate(elements)]
    fitted = [fit_transition_charges(*alone, names)] * len(sites)
    moving = [positions[:, a] for a in atoms]
    dipoles = pigment_dipoles(fitted, moving, "angstrom", [start[a] for a in atoms])
    couplings = pigment_couplings(fitted, moving, "angstrom", Screening(1.0))
    write_frames(
        FrameData(
            data.trajectory,
            data.sites,
            data.times,
            data.energies,
            dipoles,
            couplings,
            data.provenance,
        ),
        "frames.h5",
    )


if __name__ == "__main__":
    main()
