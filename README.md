# bathforge

`bathforge` is a Python package in early development for constructing atomistic
spectral densities and quantum bath models from QM/MM molecular dynamics.

## Installation

Use Python 3.14 or later. For analysis and spectra, run these commands from the
repository root in a virtual environment.

```sh
python -m pip install .
bathforge --help
```

For simulations, QuTiP exports or development, the Conda environment includes
OpenMM, DFTB+, the force field parameters and the other dependencies used by the
test suite.

```sh
conda env create -f build_tools/environment.yml
conda activate bathforge
python -m pip install --group dev -e .
bathforge --help
```

Update an existing environment when [environment.yml](build_tools/environment.yml)
changes.

```sh
conda env update -f build_tools/environment.yml --prune
```

For PySCF calculations on an NVIDIA GPU, choose the GPU4PySCF package that
matches your CUDA version. This example targets CUDA 12.

```sh
python -m pip install gpu4pyscf-cuda12x
```

## Use

The stages share a TOML file. Paths in it are relative to the file's directory.
Each command checks all tables and runs the requested stage. Use a separate
output directory for each stage.

| Command | Table | Inputs |
| --- | --- | --- |
| `bathforge analyse bath.toml` | `[analysis]` | Energy gaps along one or more trajectories |
| `bathforge spectra bath.toml` | `[spectra]` | A completed analysis directory |
| `bathforge dynamics bath.toml` | `[dynamics]` | An OpenMM system and its starting structure |

The [example](examples/two_pigments/README.md) takes a small system through every stage
and lists the numbers to expect. Use it to check an installation.

Each finished run writes `config.toml` with the settings and `manifest.txt` with
the result filenames. Keep both files with the results. For example, to repeat
an analysis and replace its previous results, run

```sh
bathforge analyse results/config.toml --overwrite
```

`--overwrite` only replaces the files of an earlier run of the same stage. Inputs and
files that bathforge did not write are never replaced, and results stay in place until
the new ones are complete. A dynamics run instead discards the earlier run first.

### Analysis

The analysis stage turns excitation energies into spectral densities J(ω).
Each text or NumPy (`.npy`) file holds one trajectory, with a row per frame and
a column per site. Text files accept commas or whitespace between columns, an
optional row of site names and `#` comments. For example, save the following
settings in `bath.toml` alongside two trajectories sampled every 5 fs.

```toml
[analysis]
files = ["run1.csv", "run2.csv"]
unit = "eV"
timestep = 5.0       # fs between frames
discard = 0.0        # fs to skip at the start of each trajectory
temperature = 300.0  # K
max_lag = 2000.0     # fs, longest lag of the correlation function
drude = 1            # overdamped terms to fit
brownian = 3         # damped vibrations to fit
modes = 50           # discrete modes to compute from the fit
fractions = [0.5, 0.75]  # repeat with part of each trajectory, to check convergence
strides = [2, 4]     # repeat with every 2nd and 4th frame
output = "results"
```

```sh
bathforge analyse bath.toml
```

A column called `time` is checked against `timestep` and left out. Set `time_column`
if it has another name, and `time_unit` if the times are not in fs.

Files ending in `.h5` or `.hdf5` hold their unit, times and site names, so you can omit
`unit` and `timestep`. Several HDF5 files can hold the parts of one trajectory. A gap
between the parts is an error, but a missing first or last part only makes the
trajectory shorter. `bathforge.frames` writes these files and describes the layout. There
is no command for the excitation energies yet, but the
[example](examples/two_pigments/README.md) shows how to compute them with PySCF.

Write `nan` for a frame whose energy is missing, and do not delete the row, which
would shift every later frame in time. Up to 10 missing frames in a row are predicted
from the frames around them, and longer stretches are left out. In tests with 1% of the
frames missing at random, this changed J(ω) and λ by less than their errors. Up to 5% of
the frames of a site may be missing (`max_missing`). If calculations fail more often for
distorted geometries, the result is biased. `bathforge.workers.compute_frames` writes
such files: it marks the calculations that failed, saves the reasons and can repeat them
later. List each trajectory only once, because repeated data would make the errors too
small.

For each site, this writes J(ω) with error bars to a CSV file. A JSON file next to
it holds the reorganisation energy, fit, modes, software versions, git commit of
bathforge and checksums of the inputs. Warnings about a result are printed and also
saved in its JSON file. `results/config.toml` repeats the run.

Each fitted parameter has a standard error. A warning is given when the fit misses C(t)
by more than 10% of C(0), or λ by more than 10%. `bathforge.analysis.compare_fits`
helps to choose the number of terms, by testing each choice on data left out of the fit.

The discrete modes share the reorganisation energy of the fit equally. They leave out
the part of the fit above their `cutoff`, which is the highest energy that the frames
resolve (πħ/`timestep`, or 3336 cm⁻¹ for frames every 5 fs). A warning is given when
that part is more than 10% of λ.

The columns of a file must come from the same trajectory. With two or more sites,
`correlations.json` holds the correlation coefficients between their fluctuations. A
warning is given when a correlation is too large to be chance, because spectra and HEOM
calculations with a separate bath for each site would ignore it. In tests on two sites,
coefficients up to 0.1 hardly changed the results. The documentation of
`bathforge.correlations` describes what larger ones change, and which trajectories can
show them.

If the HDF5 files also hold couplings and transition dipoles, `hamiltonian.json` gets
the Hamiltonian of the sites. It holds the mean gaps, couplings and dipoles with their
standard errors. Set `couplings` to other HDF5 files if these come from other
trajectories than the energies. `bathforge.couplings` computes both from the positions
of the pigments and their transition charges. `bathforge.pigments` holds these charges
for bacteriochlorophyll a, and can fit them for other pigments.

Motion slower than the trajectories is not in J(ω), and acts as static disorder. To
estimate it, set `snapshots` to files with widely spaced frames of a long trajectory,
and `snapshot_spacing` to the time between them. The disorder is reported separately,
and leaves out the fluctuations already in J(ω). The snapshots must use the same
dynamics and method as `files`, or the difference counts as disorder.

The convergence checks report the integral of |J − J_part|/ω relative to λ, and warn
above 10% for the largest fraction or the smallest stride.

The saved J(ω) is smoothed by a window, which can be changed with `window`. Fits
use the correlation function before smoothing, so fitted peaks can look narrower
than the saved J(ω).

### Spectra

Add a `[spectra]` table to the same file and run `bathforge spectra bath.toml`
to compute absorption and fluorescence spectra for each site.

```toml
[spectra]
baths = "results"
output = "spectra"
broadening = 50.0    # cm⁻¹
# For coupled sites, supply a Hamiltonian.
# hamiltonian = "results/hamiltonian.json"
# To sample static disorder, also supply widths or use the analysis snapshots.
# samples = 1000
# disorder = [80.0, 90.0]  # cm⁻¹, one width per site in input order
# seed = 1
```

The spectra cover πħ/`step` on either side of the mean site energy, or 16,678 cm⁻¹ for
the default step of 1 fs. A step that is too long for a line is rejected. Longer steps
save time when many coupled sites are sampled: with `step = 4.0`, a sample takes about
1 s for 24 sites.

Spectra of coupled sites include relaxation between the excitons. At 300 K and with
reorganisation energies of up to 300 cm⁻¹, they differ from numerically exact ones by up
to 12% of the peak. The documentation of `bathforge.spectra` lists where the errors are
larger, such as for fluorescence at low temperatures.

The analysis writes the Hamiltonian if it is given couplings and dipoles. To use other
values, such as published ones, call `build_hamiltonian` and `write_hamiltonian` in
`bathforge.hamiltonian`. Do so again after repeating the analysis, because the file
holds a copy of the site energies. A warning is given when they differ from the mean
gaps of the baths. Set energies that should differ with
`ExcitonHamiltonian.with_energies`, which saves the reason.

The saved lineshapes leave out the frequency prefactors of absorption and emission.

### Classical dynamics

`bathforge dynamics bath.toml` equilibrates a system with restraints that are released
in stages, then runs dynamics with OpenMM. It needs a prepared OpenMM system, because
bathforge cannot build one from a PDB file yet.

```toml
[dynamics]
system = "system.xml"       # OpenMM system without a barostat
structure = "system.cif"    # atoms, positions and periodic box
output = "dynamics"
temperature = 300.0
duration = 1e8              # fs
save_every = 1e4
checkpoint_every = 1e6
starts = 16                 # starting structures for QM/MM, spread over the run
```

After an interruption or a failed force calculation, rerun the same command with the
same inputs, settings, OpenMM version and hardware type to continue from the last
checkpoint. Leave the finished files in place, because the run stops if one is missing
or cut short. Using `--overwrite` discards the checkpoints and starts over. Frames are
saved without wrapping molecules into the periodic box. Use
`bathforge.dynamics.read_trajectory` to read them.

OpenMM checkpoints leave out the random numbers of the barostat. At constant pressure,
the frames after an interruption therefore differ from those of a run without one, but
they sample the same ensemble. A system without periodic boundaries needs `pressure = 0`.

### DFTB3 parameters

DFTB+ needs parameter files, which are not part of bathforge because they have another
licence (CC BY-SA 4.0). This command downloads them into a new directory:

```sh
bathforge parameters 3ob-freq
```

You get the 3OB files, but those for C–C, C–N and C–O come from 3OB-freq. They give
better vibrational frequencies and less accurate energies. Use `--set 3ob` if energies
matter more. The command compares the files with a checksum and prints the papers that
publications must cite. It only checks files that are already there, so you can also copy
the directory to a computer without internet access.

There is no stage for DFTB3 dynamics yet. In Python, `bathforge.dftb` computes the forces,
and `bathforge.parameters` returns a record of the files for the metadata of a run.

### Python

The Python API uses energies in cm⁻¹, times in fs and temperatures in K unless
a module specifies other units. To run the analysis from Python, use

```python
from bathforge.config import load_config
from bathforge.stages import run_analysis

baths = run_analysis(load_config("bath.toml"))
for site, bath in baths.items():
    print(site, bath.density.reorganisation_energy)
```

| Module | Purpose |
| --- | --- |
| `bathforge.config` | Read, validate and save stage settings |
| `bathforge.stages` | Run analysis or spectra and read saved baths |
| `bathforge.series` | Read energy gaps |
| `bathforge.frames` | HDF5 files with energies, dipoles and couplings for each frame |
| `bathforge.analysis` | J(ω) with error bars, and convergence checks |
| `bathforge.correlations` | Correlations between the fluctuations of different sites |
| `bathforge.disorder` | Slow disorder that J(ω) leaves out |
| `bathforge.models` | Fit analytic terms and compute discrete modes |
| `bathforge.hamiltonian` | Site energies, couplings and transition dipoles of coupled sites |
| `bathforge.couplings` | Couplings and dipoles along a trajectory, from transition charges |
| `bathforge.pigments` | Transition charges of pigments, and fits to excited states from PySCF |
| `bathforge.spectra` | Absorption and fluorescence of single and coupled sites |
| `bathforge.cumulants` | How coupled sites respond to light, and relaxation rates |
| `bathforge.dynamics` | Classical dynamics with OpenMM |
| `bathforge.dftb` | DFTB+ forces on atoms and on the point charges around them |
| `bathforge.parameters` | Download the parameter files for DFTB3 and record their version |
| `bathforge.workers` | Run engines that may crash, and compute all frames in jobs that can resume |
| `bathforge.export` | Read and write results, and convert fits and coupled sites to QuTiP |

J(ω) is defined so that the reorganisation energy is λ = ∫ J(ω)/ω dω. Many
papers and codes, including QuTiP, use a J(ω) that is larger by a factor of π. The
documentation of `bathforge.spectral` gives the full convention.

## Development

Use the Conda environment above for the full suite. Run the local checks with

```sh
ruff check
ruff format --check
mypy
pytest
```

Tests must cover at least 80% of the code, including branches. Use `prek install`
to enable the Git hooks and `prek run --all-files` to check all tracked files.

## License

[MIT](LICENSE)
