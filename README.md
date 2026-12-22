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
