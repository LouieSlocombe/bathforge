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

The analysis core turns excitation energies along a trajectory into a spectral
density. Energies are in cm⁻¹, times in fs and temperatures in K:

```python
from bathforge.analysis import Settings, estimate
from bathforge.series import read_gaps

settings = Settings(temperature=300.0, max_lag=2000.0)
sites = read_gaps(["run1.csv", "run2.csv"], timestep=5.0, unit="eV")
for name, series in sites.items():
    result = estimate(series, settings)
    lam = result.density.reorganisation_energy
    print(f"{name}: {lam:.1f} +/- {result.reorganisation_error:.1f} cm^-1")
```

`bathforge.analysis.convergence` repeats the analysis with shorter trajectories
and wider frame spacing.

J(ω) is defined so that the reorganisation energy is λ = ∫ J(ω)/ω dω. Many
papers and codes use a J(ω) that is larger by a factor of π. The documentation of
`bathforge.spectral` gives the full convention.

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
