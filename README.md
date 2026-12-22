# bathforge

`bathforge` is a Python package in early development for constructing atomistic
spectral densities and quantum bath models from QM/MM molecular dynamics.

## Installation

bathforge needs programs that are on conda-forge but not on PyPI, so it is
installed with Conda from a clone of this repository:

```sh
conda env create -f build_tools/environment.yml
conda activate bathforge
python -m pip install --group dev -e .
bathforge --help
```

To update an existing environment after `build_tools/environment.yml` changes:

```sh
conda env update -f build_tools/environment.yml --prune
```

Machines with an NVIDIA GPU also need GPU4PySCF, which is not on conda-forge.
Choose the package that matches your CUDA version:

```sh
python -m pip install gpu4pyscf-cuda12x
```

## Use

### Analysis

The analysis stage turns excitation energies along
trajectories into spectral densities J(ω). Each input file is one trajectory, with
a row per frame and a column per site. Describe the run in a TOML file:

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

Files that end in `.h5` hold their own unit, times and site names, so they need neither
`unit` nor `timestep`. Several HDF5 files can hold the parts of one trajectory. A gap
between the parts is an error, but a missing first or last part only makes the
trajectory shorter. `bathforge.frames` writes these files and describes the layout. The
planned stages for excitation energies and couplings will use it too.

Write `nan` for a frame whose energy is missing, and do not delete the row, which
would shift every later frame in time. Up to 5% of the frames of a site may be missing
(`max_missing`). Failed calculations may not be random: if they favour distorted
geometries, the result is biased.

For each site, this writes J(ω) with error bars to a CSV file. A JSON file next to
it holds the reorganisation energy, fit, modes, software versions, git commit of
bathforge and checksums of the inputs. Warnings about a result are printed and also
saved in its JSON file. `results/config.toml` repeats the run.

Each fitted parameter has a standard error. A warning is given when the fit misses C(t)
by more than 10% of C(0), or λ by more than 10%. `bathforge.analysis.compare_fits`
helps to choose the number of terms, by testing each choice on data left out of the fit.

The columns of a file must come from the same trajectory. With two or more sites,
`correlations.json` holds the correlation coefficients between their fluctuations. A
warning is given when a correlation is too large to be chance, because spectra and HEOM
calculations with a separate bath for each site would ignore it.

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

A `[spectra]` table in the same file turns the results into absorption and fluorescence
spectra with `bathforge spectra bath.toml`:

```toml
[spectra]
baths = "results"
output = "spectra"
broadening = 50.0    # cm⁻¹
hamiltonian = "hamiltonian.json"  # optional, for coupled sites
samples = 1000       # optional, samples of the static disorder
seed = 1
```

Each site gets its own spectrum. For coupled sites, write the Hamiltonian from Python
with `bathforge.hamiltonian`. Disorder uses the widths that the analysis found from
`snapshots`, or those given as `disorder = [80.0, 90.0]`. The saved lineshapes leave out
the frequency prefactors of absorption and emission.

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

If a run is interrupted, the same command continues it from the last checkpoint. Frames
are saved without wrapping molecules into the periodic box.

### Python

The same steps are available from Python, with energies in cm⁻¹, times in fs and
temperatures in K:

| Module | Purpose |
| --- | --- |
| `bathforge.series` | Read energy gaps |
| `bathforge.frames` | HDF5 files with energies, dipoles and couplings for each frame |
| `bathforge.analysis` | J(ω) with error bars, and convergence checks |
| `bathforge.correlations` | Correlations between the fluctuations of different sites |
| `bathforge.disorder` | Slow disorder that J(ω) leaves out |
| `bathforge.models` | Fit analytic terms and compute discrete modes |
| `bathforge.hamiltonian` | Site energies, couplings and transition dipoles of coupled sites |
| `bathforge.spectra` | Absorption and fluorescence of single and coupled sites |
| `bathforge.dynamics` | Classical dynamics with OpenMM |
| `bathforge.dftb` | DFTB+ forces on atoms and on the point charges around them |
| `bathforge.export` | Read and write results, and convert fits and coupled sites to QuTiP |

J(ω) is defined so that the reorganisation energy is λ = ∫ J(ω)/ω dω. Many
papers and codes, including QuTiP, use a J(ω) that is larger by a factor of π. The
documentation of `bathforge.spectral` gives the full convention.

## Development

```sh
prek install
prek run --all-files
mypy
pytest
```

CI runs the same checks in the same Conda environment. Tests must cover at least
80% of the code.

## License

[MIT](LICENSE)
