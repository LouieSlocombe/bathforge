"""Measure what a QM/MM force in Python costs per step of OpenMM.

The callback returns zero forces, so the difference from a run without it is the pure
overhead of `openmm.PythonForce`: copying positions out and forces back in. The size of
the system defaults to that of a solvated FMO trimer. Run it on the target GPU with::

    python benchmarks/python_force.py --platform CUDA --steps 500

On a CPU, use ``--atoms 27000``. A step of a larger system varies by more than the
overhead.
"""

import argparse
import time

import numpy as np
import openmm
from openmm import unit

SPACING = 0.215
"""Distance between particles in nm, which gives the atom density of water."""


def make_system(atoms: int) -> tuple[openmm.System, np.ndarray]:
    """Return charged Lennard-Jones particles on a cubic lattice, and the positions."""
    side = round(atoms ** (1.0 / 3.0))
    grid = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), axis=-1)
    grid = grid.reshape(-1, 3)
    system = openmm.System()
    force = openmm.NonbondedForce()
    force.setNonbondedMethod(openmm.NonbondedForce.PME)
    force.setCutoffDistance(0.9)
    for place in grid.tolist():
        system.addParticle(12.0)
        # Even sides keep the box neutral with alternating charges.
        force.addParticle(0.2 * (-1.0) ** sum(place), 0.19, 0.3)
    system.addForce(force)
    length = side * SPACING
    system.setDefaultPeriodicBoxVectors([length, 0, 0], [0, length, 0], [0, 0, length])
    return system, grid * SPACING


def zero_force(state: openmm.State) -> tuple[float, np.ndarray]:
    """Read the positions, as a QM/MM force would, and return no force."""
    positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    return 0.0, np.zeros_like(positions)


def make_context(atoms: int, covered: int, platform: str) -> openmm.Context:
    """Return a simulation with a callback that covers the first particles."""
    system, positions = make_system(atoms)
    if covered:
        force = openmm.PythonForce(zero_force)
        if covered < len(positions):
            force.setParticles(list(range(covered)))
        system.addForce(force)
    integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.0005)
    context = openmm.Context(system, integrator, openmm.Platform.getPlatform(platform))
    context.setPositions(positions)
    context.setVelocitiesToTemperature(300.0, 1)
    return context


def time_steps(context: openmm.Context, steps: int) -> float:
    """Return the time per step in ms."""
    start = time.perf_counter()
    context.getIntegrator().step(steps)
    # Reading the energy waits for the GPU to finish.
    context.getState(energy=True)
    return 1000.0 * (time.perf_counter() - start) / steps


def main() -> None:
    """Print the overhead per step for several sizes of the QM/MM region."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atoms", type=int, default=54**3)
    parser.add_argument("--covered", type=int, nargs="*", default=[1000, 5000, 20000])
    parser.add_argument("--steps", type=int, default=5, help="steps in each repeat")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--platform", default="CPU")
    options = parser.parse_args()
    sizes = [0, *options.covered, options.atoms]
    contexts = [make_context(options.atoms, n, options.platform) for n in sizes]
    for context in contexts:
        time_steps(context, options.steps)
    # Taking turns spreads slow changes in the speed of the machine over all sizes.
    times = np.array(
        [
            [time_steps(c, options.steps) for c in contexts]
            for _ in range(options.repeats)
        ]
    )
    print(f"{options.platform}, {options.atoms} atoms: {np.median(times[:, 0]):.2f} ms")
    extra = times[:, 1:] - times[:, :1]
    errors = 1.25 * extra.std(axis=0, ddof=1) / np.sqrt(options.repeats)
    for covered, value, error in zip(
        sizes[1:], np.median(extra, axis=0), errors, strict=True
    ):
        print(f"  callback on {covered:>6} atoms: {value:+.2f} +- {error:.2f} ms")


if __name__ == "__main__":
    main()
