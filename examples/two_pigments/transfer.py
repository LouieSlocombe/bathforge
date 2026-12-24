"""Compute how an excitation moves between the two pigments, with HEOM in QuTiP.

The baths and the Hamiltonian come from the analysis. The excitation starts on the
pigment with the higher energy. ``populations.csv`` gets the time in fs and the
population of each pigment.
"""

import numpy as np
from qutip import basis
from qutip.solver.heom import HEOMSolver

from bathforge.export import QUTIP_TIME_UNIT, qutip_system
from bathforge.hamiltonian import read_hamiltonian
from bathforge.stages import read_baths

DEPTH = 12
"""Levels of the hierarchy. Increase it until the populations stop changing."""
MATSUBARA = 0
"""Extra exponentials for each bath, which only matter at lower temperatures."""
TIMES = np.arange(0.0, 1001.0, 10.0)
"""Times to save in fs."""


def main(depth: int = DEPTH, matsubara: int = MATSUBARA) -> None:
    """Write ``populations.csv`` to the current directory."""
    baths = read_baths("results")
    hamiltonian = read_hamiltonian("results/hamiltonian.json")
    system, environments = qutip_system(hamiltonian, baths)
    expansions = [
        (environment.approximate("matsubara", Nk=matsubara), operator)
        for environment, operator in environments
    ]
    solver = HEOMSolver(
        system, expansions, depth, options={"nsteps": 100_000, "progress_bar": ""}
    )
    states = [basis(len(baths), index).proj() for index in range(len(baths))]
    start = states[int(hamiltonian.matrix.diagonal().argmax())]
    result = solver.run(start, TIMES / QUTIP_TIME_UNIT, e_ops=states)
    np.savetxt(
        "populations.csv",
        np.column_stack([TIMES, *np.real(result.expect)]),
        fmt="%.6f",
        delimiter=",",
        header=",".join(["time", *baths]),
        comments="",
    )


if __name__ == "__main__":
    main()
