# Two model pigments

This example takes a very small system through every stage: classical dynamics,
excitation energies and couplings for each frame, baths, spectra and a HEOM calculation.
Use it to check an installation and to see which files connect the stages.

The system has two vinylamine molecules, 8.5 Å apart, with a chloride ion next to each.
Springs hold every atom near its place. The two pigments are coupled, and each one
follows the motion of its own ion.

It is a check of the workflow and not a model of a real system. The pigments are rigid,
the quantum chemistry uses a minimal basis, and the trajectory is only 40 ps long.
`expected.toml` therefore tells you whether your installation gives the same numbers as
ours. It does not tell you whether they are converged or agree with an experiment.

## Run it

Create the Conda environment from the main [README](../../README.md). Then copy this
directory, so that the results stay out of the repository, and run the commands there.

```sh
cp -r examples/two_pigments pair
cd pair
```

| Command | Result | Time on one core |
| --- | --- | --- |
| `python prepare.py` | `system.xml`, `structure.pdb` | 1 s |
| `bathforge dynamics example.toml` | `dynamics/` | 1 s |
| `python excite.py` | `frames.h5` | 7 min |
| `bathforge analyse example.toml` | `results/` | 1 s |
| `bathforge spectra example.toml` | `spectra/` | 1 s |
| `python transfer.py` | `populations.csv` | 3 s |
| `python check.py` | a comparison with `expected.toml` | 1 s |

To start at the analysis, skip the first three commands and use the supplied file.

```sh
cp reference.h5 frames.h5
```

`check.py` can be run after any stage. It lists the stages without results as missing.

## From one stage to the next

**Sites.** Each residue called `VIN` in `structure.pdb` is a site, named after its chain.

**State.** `excite.py` computes three excited states and uses the one with the largest
transition dipole. Here this is always the lowest state. For a real pigment, check that
the choice does not jump between states from one frame to the next.

**Surroundings.** The point charges come from `system.xml`, so the dynamics and the
quantum chemistry have the same ones.

**Dipoles and couplings.** Transition charges are fitted once with
`bathforge.pigments.fit_transition_charges`. `bathforge.couplings` then places them on the
atoms of each frame. There is no screening here, because nothing lies between the
pigments.

**Frames.** `frames.h5` holds one row for each frame: the energy and transition dipole of
each site, and their coupling. The layout is described in `bathforge.frames`.

**Baths and Hamiltonian.** The analysis turns the fluctuations of each energy into J(ω)
and λ, in `results/A.json` and `results/B.json`. The mean energies, couplings and dipoles
go to `results/hamiltonian.json`. The spectra and `transfer.py` read these files, so there
is no number to copy by hand. They use the mean coupling, and leave out its fluctuations,
which `coupling_deviations` in the same file lists.

## If something goes wrong

**A run is incomplete.** Each command writes `config.toml` to its output directory last,
so a directory without this file holds an unfinished run. Give the same command again.
The dynamics continue from the last checkpoint, and `excite.py` from the last file in
`parts/`. The analysis and the spectra start again, which is quick.

**A calculation fails.** `excite.py` leaves a gap in the energies for a frame whose
calculation does not converge, prints a warning and records the reason in `frames.h5`.
The analysis stops if more than 5% of the frames are missing.

**A result comes with a warning.** The commands print warnings and save them with the
result, under `warnings` in the JSON files. The analysis of this example gives one: for
site B, half of the trajectory changes J(ω) by 10% of λ. This is correct, because 40 ps
are too short for a converged result. Any other warning means that something is wrong.

**You want to repeat a stage.** Add `--overwrite`. This replaces the results of the stage,
and nothing else.

## Checking convergence

A production calculation needs more than the same numbers as `expected.toml`:

- The error of λ in `results/A.json` is about 6% here. It falls with the square root of
  the total length of the trajectories.
- `convergence` in the same file compares J(ω) with that from half of the trajectory, and
  from every second frame.
- For HEOM, increase `DEPTH` and `MATSUBARA` in `transfer.py` until the populations stop
  changing. The values here are converged to about 0.001.
- The force field, the quantum chemistry and the rigid pigments usually matter more than
  all of these. Test them against better methods or experiments.
