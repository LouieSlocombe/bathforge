"""Compute the transition charges of bacteriochlorophyll a in `bathforge.pigments`.

``bacteriochlorophyll_a.xyz`` holds the ideal structure of BCL from the Protein Data
Bank, with a methyl group in place of the phytyl tail, after an optimisation with DFTB3
and the 3OB parameters. The Qy state is the lowest one from TDDFT with B3LYP and the
6-31G* basis. The script prints its energy and dipole, and the charge of each atom::

    OMP_NUM_THREADS=4 python benchmarks/transition_charges.py

It needs about 25 minutes on 4 cores, 10 GB of memory and 10 GB of disk. All charges can
come out with the opposite sign, because the sign of a transition density is arbitrary.
"""

from itertools import batched
from pathlib import Path

from pyscf import dft, gto, tdscf
from pyscf.tdscf import _lr_eig

from bathforge.pigments import fit_transition_charges
from bathforge.units import ENERGY_UNITS

STRUCTURE = Path(__file__).with_name("bacteriochlorophyll_a.xyz")
TOLERANCE = 3e-4
"""Residual of the excited state. The charges then change by less than 1%."""


def main() -> None:
    """Print the results. The names of the atoms are those in the Protein Data Bank."""
    rows = [line.split() for line in STRUCTURE.read_text().splitlines()[2:]]
    molecule = gto.M(atom="\n".join(" ".join(r[:4]) for r in rows), basis="6-31g*")
    ground = dft.RKS(molecule, xc="b3lyp").density_fit()
    ground.grids.level = 2
    ground.run()
    # The response to the excitation needs fewer points than the ground state.
    ground.grids = dft.Grids(molecule)
    ground.grids.atom_grid = (30, 110)
    # PySCF would work on 20 states in every step, to find a single one.
    _lr_eig.MAX_SPACE_INC = None
    excited = tdscf.TDDFT(ground)
    excited.nstates = 1
    excited.conv_tol = TOLERANCE
    excited.kernel()
    names = [row[4] if row[4:] else "" for row in rows]
    charges = fit_transition_charges(excited, 0, names)
    print(f"converged: {bool(excited.converged[0])}")
    print(f"energy: {ENERGY_UNITS['hartree'] * excited.e[0]:.0f} cm^-1")
    print(f"dipole: {charges.dipole:.3f} D")
    entries = zip(charges.atoms, charges.charges, strict=True)
    for row in batched(entries, 5, strict=False):
        print("   ".join(f"{name:<3} {charge:7.4f}" for name, charge in row))


if __name__ == "__main__":
    main()
